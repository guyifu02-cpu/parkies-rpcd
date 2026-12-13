# -*- coding: utf-8 -*-
"""第三轮算法减法的统一测量探针。

两个用途：

1. ``metrics``  同一场景、同一种子下比较规则、纯 Lyapunov、固定预算与训练策略；
2. ``sensitivity``  沿训练策略轨迹，逐维把预算置 0 / 1，统计解码、协调、执行三层
   有多少时段真的改变了功率。它回答"网络输出有没有真的到达设备"。

``--repo`` 指定要导入哪一份 ``parkies``，因此同一份脚本可以在改动前后两个工作树
上跑完全相同的协议，得到可比的数字。

用法::

    python tools/measure_round3.py metrics --repo . --seeds 42 123 --episodes 25
    python tools/measure_round3.py sensitivity --repo . --seed 42 --episodes 25
    python tools/measure_round3.py all --step-minutes 15
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

CHANNELS = ("HVAC充", "HVAC放", "BES充", "BES放", "EV充", "EV放")
# 汇总口径：固定预算、学习策略和两层基线共用同一批指标。
REPORT_KEYS = ("NetCost", "CO2", "CheckpointOverallFeasible", "EV_V2G_Discharge",
               "EV_TerminalGap", "ComfortViolation", "BES_FinalSOCDev", "CarbonExcess", "PeakGrid")


def _bootstrap(repo: Path):
    """先钉死导入根，再导入项目模块；否则 ``--repo`` 会被本脚本所在树覆盖。"""
    repo = str(Path(repo).resolve())
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(repo)]
    sys.path.insert(0, repo)
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from experiments import time_overrides
    from parkies.framework.checkpoint import checkpoint_feasibility_metrics
    from parkies.framework.evaluate import compute_metrics, rollout_policy
    from parkies.framework.policies import purelyap_policy, rule_policy
    from parkies.framework.setup import make_env
    from specs.scenes import e1_medium_conflict_overrides

    return dict(np=np, torch=torch, time_overrides=time_overrides,
                feasibility=checkpoint_feasibility_metrics, compute_metrics=compute_metrics,
                rollout_policy=rollout_policy, rule_policy=rule_policy, purelyap_policy=purelyap_policy,
                make_env=make_env, scene_overrides=e1_medium_conflict_overrides)


def _scene(m, seed: int, step_minutes: int):
    return {**m["scene_overrides"](seed), **m["time_overrides"](step_minutes)}


def _env(m, seed: int, step_minutes: int):
    return m["make_env"](seed, overrides=_scene(m, seed, step_minutes))


def _fixed(m, value: float):
    return lambda state, env, t: m["np"].full(env.cfg.action_dim, float(value))


def _revision(repo: Path) -> str:
    """缓存必须绑定代码版本，否则"改动后"会悄悄复用"改动前"的权重。"""
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _cache_key(repo: Path, seed: int, episodes: int, step_minutes: int) -> dict:
    return {"revision": _revision(repo), "seed": seed, "episodes": episodes,
            "step_minutes": step_minutes}


def _trained(m, repo: Path, seed: int, episodes: int, step_minutes: int):
    """训练或复用检查点，返回(agent, 检查点路径)。

    复用条件包含代码版本：同一份缓存目录可能被改动前后两个版本共用，
    只比对回合数会把旧版本的权重喂给新代码（本轮真实发生过）。
    """
    from parkies.agents.registry import build_agent
    from parkies.framework.train import train_agent_final

    out = repo / "runs" / "round3" / f"sm{step_minutes}" / str(seed)
    marker = out / "trained.json"
    key = _cache_key(repo, seed, episodes, step_minutes)
    cfg, _ = _env(m, seed, step_minutes)
    agent = build_agent("lyddpg", cfg, cfg.state_dim, device="cpu")
    best = out / "checkpoints" / f"best_lyddpg_s{seed}.pth"
    if marker.exists() and best.exists():
        try:
            cached = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
        if cached == key:
            agent.load(best)
            return agent, best
    # 训练返回的 agent 已经恢复最优权重，但仍显式 load 一次：缓存命中与未命中
    # 必须用完全相同的权重，否则 RL 行会随缓存状态变化（曾经因此评估到未训练网络）。
    agent, _, _, _, best = train_agent_final(
        "lyddpg", seed, episodes, out, eval_every=max(1, min(25, episodes)),
        cfg_overrides=_scene(m, seed, step_minutes), device="cpu",
        record_curve=False, validation_scenes=(1001, 1002, 1003))
    agent.load(best)
    marker.write_text(json.dumps(key), encoding="utf-8")
    return agent, best


def _metrics_of(m, env, policy):
    traj = m["rollout_policy"](env, policy)
    if len(traj) != env.cfg.horizon:
        raise RuntimeError(f"轨迹不完整：{len(traj)} != {env.cfg.horizon}")
    metrics = m["compute_metrics"](traj, env.cfg, env)
    metrics.update(m["feasibility"](metrics))
    return metrics


def _pattern(m, vector):
    """方向性固定预算：六个通道分别给固定值，用来在 coord-off 下仍有净方向。"""
    array = m["np"].asarray(vector, dtype=float)
    return lambda state, env, t: array.copy()


# 六维常数预算的净预算恒为 0（充=放），关闭协调器后 direct_budgets 只看净预算，
# 三档会退化成完全相同的基线；方向性模式才能给出有净方向的固定预算对照。
DIRECTIONAL = {"fixed-ch": (1., 0., 1., 0., 1., 0.), "fixed-dis": (0., 1., 0., 1., 0., 1.)}


def run_metrics(m, repo: Path, args) -> dict:
    """固定预算与学习策略在同一天的对照。"""
    rows = []
    policies = []
    for value in args.budgets:
        policies.append((f"fixed{value:g}", _fixed(m, value)))
    # 只有聚合六维动作才有"净方向"的意义；逐设备布局下常数向量没有可比性。
    probe_cfg, _ = _env(m, args.test_seeds[0], args.step_minutes)
    if int(probe_cfg.action_dim) == 6 and bool(probe_cfg.aggregate_resource_action):
        policies += [(name, _pattern(m, vec)) for name, vec in DIRECTIONAL.items()]
    policies += [("rule", m["rule_policy"]), ("purelyap", m["purelyap_policy"])]
    for seed in args.seeds:
        agent, best = _trained(m, repo, seed, args.episodes, args.step_minutes)
        # rollout 传入 (state, env, t)，而 agent.act 只接受 (state, explore)。
        policies += [(f"rl_s{seed}", lambda s, e, t, ag=agent: ag.act(s, explore=False))]
        for test in args.test_seeds:
            for name, policy in policies:
                _, env = _env(m, test, args.step_minutes)
                metrics = _metrics_of(m, env, policy)
                rows.append(dict(policy=name, train_seed=seed, test_seed=test,
                                 **{k: float(metrics.get(k, 0.0)) for k in REPORT_KEYS}))
        policies = [p for p in policies if not p[0].startswith("rl_")]
    return {"rows": rows, "episodes": args.episodes, "step_minutes": args.step_minutes}


LAYERS = {"decoded": "decoded_actor_action", "coord": "coord_action", "executed": "executed_action"}


def _layers(m, info):
    """三层功率向量在 info 里以逗号分隔的字符串保存，避免重复存数组。"""
    return {name: m["np"].fromstring(str(info[key]), sep=",") for name, key in LAYERS.items()}


def run_sensitivity(m, repo: Path, args) -> dict:
    """逐维 0/1 扰动：只有该维自己的通道变化才算这一维影响了该层。"""
    np = m["np"]
    counts = {name: [0] * len(CHANNELS) for name in ("decoded", "coord", "executed")}
    active = [0] * len(CHANNELS)
    steps = 0
    for seed in args.seeds:
        agent, _ = _trained(m, repo, seed, args.episodes, args.step_minutes)
        _, env = _env(m, seed, args.step_minutes)
        state = env.reset()
        for _ in range(env.cfg.horizon):
            action = np.asarray(agent.act(state, explore=False), dtype=float)
            # 扰动用的是"本步之前"的环境副本，所以先复制再推进一步。
            at_t = copy.deepcopy(env)
            state, _, done, info = env.step(action)
            base = _layers(m, info)
            steps += 1
            for d in range(env.cfg.action_dim):
                if action[d] > 1e-6:
                    active[d] += 1
                seen = {"decoded": False, "coord": False, "executed": False}
                for value in (0.0, 1.0):
                    probe = action.copy()
                    probe[d] = value
                    layer = _layers(m, copy.deepcopy(at_t).step(probe)[3])
                    for name in seen:
                        if abs(layer[name][d] - base[name][d]) > 1e-3:
                            seen[name] = True
                for name in seen:
                    counts[name][d] += int(seen[name])
            if done:
                break
    return {"steps": steps, "active": active, "counts": counts,
            "channels": list(CHANNELS), "episodes": args.episodes,
            "step_minutes": args.step_minutes, "seeds": list(args.seeds)}



def render_metrics(payload: dict) -> str:
    rows = payload["rows"]
    names = []
    for row in rows:
        if row["policy"] not in names:
            names.append(row["policy"])
    head = "| 策略 | " + " | ".join(REPORT_KEYS) + " |"
    out = [head, "|" + "---|" * (len(REPORT_KEYS) + 1)]
    for name in names:
        picked = [r for r in rows if r["policy"] == name]
        cells = []
        for key in REPORT_KEYS:
            mean = sum(r[key] for r in picked) / len(picked)
            cells.append(f"{mean:.2f}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def render_sensitivity(payload: dict) -> str:
    steps = max(payload["steps"], 1)
    out = ["| 动作维度 | 有效步 | 解码变化 | 协调后 | 最终执行 | 响应占比 |",
           "|---|---:|---:|---:|---:|---:|"]
    for i, name in enumerate(payload["channels"]):
        counts = payload["counts"]
        out.append(f"| {name} | {payload['active'][i]} | {counts['decoded'][i]} | "
                   f"{counts['coord'][i]} | {counts['executed'][i]} | "
                   f"{counts['executed'][i] / steps * 100:.1f}% |")
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("metrics", "sensitivity", "all"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[2001, 2002, 2003])
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--step-minutes", type=int, choices=(15, 60), default=60)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    m = _bootstrap(args.repo)
    repo = Path(args.repo).resolve()
    out_dir = args.out or repo / "runs" / "round3"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {}
    if args.mode in ("metrics", "all"):
        payload["metrics"] = run_metrics(m, repo, args)
        print(render_metrics(payload["metrics"]))
    if args.mode in ("sensitivity", "all"):
        payload["sensitivity"] = run_sensitivity(m, repo, args)
        print(render_sensitivity(payload["sensitivity"]))
    target = out_dir / f"{args.mode}_sm{args.step_minutes}_ep{args.episodes}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
