# -*- coding: utf-8 -*-
"""W1 策略贡献证据协议：固定预算 × 协调器的 2×2 析因 + 动作敏感性。

## 为什么这样测

论文要回答"到底是谁在做优化决策"，只报一条（训练策略, 协调器开）对
（固定预算, 协调器开）的曲线不足以把两个机制拆开，所以把它做成 2×2 析因：

    RL 贡献    = 指标(RL, 协调器开) - 指标(最佳固定预算, 协调器开)
    协调器贡献 = 指标(固定预算, 协调器开) - 指标(固定预算, 协调器关)

## 协调器关到底走哪条代码路径（代码级确认方式）

``parkies/model/dispatch.py::_coordinate`` 的分支条件是
``if bool(cfg.unified_ges_coord_enabled) and bool(cfg.marginal_ges_coord_enabled):``
走 ``marginal_algorithm``（价格/碳边际值的候选排序）；否则进 else 分支：
``direct_budgets``（把 Actor 预算直接落到设备）+ ``physical_adapter``
（只做共享电网容量、强制充电、BES 终端恢复等物理裁剪），不再有经济排序。
因此把两个开关都置 False 即可确定性关闭协调器（任一为 False 已足够，置两个
是为了语义无歧义）。

不能只在文档里"声称"走了 else 分支，所以 ``_confirm_coord_path`` 会做运行时
确认：临时包装 ``parkies.model.coordination.marginal`` 模块里的
``marginal_algorithm`` / ``direct_budgets`` / ``physical_adapter`` 记录调用次数，
用同一场景分别在协调器开/关下推进一步。开启时应只看到 ``marginal_algorithm``
（且 direct_budgets 为 0），关闭时应只看到 ``direct_budgets`` + ``physical_adapter``
（且 marginal_algorithm 为 0）；不符合就抛 RuntimeError，不产出证据。包装在
``finally`` 中恢复，不修改任何模型代码。确认结果写进 JSON 的 ``path_check``。

## 训练预算的两档口径（重要）

``parkies.framework.train`` 里 ``WARMUP_EPISODES=20``：前 20 回合是随机动作
预热，之后才由策略驱动。所以 25 回合的训练只等价于 5 个策略回合，属于
"训练预算受限"档位，用来证明"预算不足时规则/协调器占优"，不能代表方法上限；
正式档用 300 回合（与 ``specs`` 的 EPISODES 常量一致，每 25 回合按验证集选
一次检查点），``--train-mode curve`` 会顺带记录每回合净成本曲线。两档口径
不同，除共享的固定预算格子外不可直接逐数比较，文档里分开列。

## 固定预算的两种编码（协调器关的协议要求）

协调器关闭后 dispatch 进 ``direct_budgets``，它只看"充-放"的**净**预算。
六维统一常数向量 (v,v,v,v,v,v) 的净预算恒为 0，所以三个常数档在 coord-off
列会退化成同一个"无净预算"基线，彼此不可辨识。因此本工具在 coord-on 列报
``fixed0 / fixed0.5 / fixed1 / fixed-ch / fixed-dis / RL`` 六行，在 coord-off
列只报 ``fixed0（=无净预算基线）/ fixed-ch / fixed-dis / RL`` 四行，其中
``fixed-ch=(1,0,1,0,1,0)``、``fixed-dis=(0,1,0,1,0,1)`` 是内核新增的方向性
固定预算（六维布局下为单向充电/单向放电）。"协调器贡献 = 同一固定预算
(on) - (off)"只在方向性预算与零预算上有定义。

## 测量内核与复现性（评估内核缓存缺陷的修正）

训练、场景、rollout、指标与敏感性分析全部复用 ``tools/measure_round3.py``
（``_bootstrap`` / ``_scene`` / ``_env`` / ``_fixed`` / ``_pattern`` /
``_metrics_of`` / ``_trained`` / ``run_sensitivity`` / ``render_sensitivity``）；
本工具只补析因、验证日选型与配对 bootstrap，不复制内核实现，也不修改
``measure_round3.py``。短程档直接复用它的检查点缓存（``runs/round3``）；
正式档因为要记录学习曲线，用 ``--train-mode curve`` 调项目原生
``train_agent_final`` 训练到 ``runs/policy_effect/checkpoints``，其余测量仍走
内核函数。

修复前的 ``measure_round3._trained`` 在缓存未命中时返回的是训练**前**构建的
空网络（训练返回的 agent 被丢弃），只有缓存命中才 ``load(best)``，导致同一
协议"第一次跑"与"第二次跑"评估到不同权重、RL 行随缓存状态漂移。之后还发现
同型的第二个缺陷：检查点 marker 只比对回合数、不比对代码版本，改动前后两个
树会复用同一份权重。两处都已在 dispatch-consistency 分支修正：
``agent, _, _, _, best = train_agent_final(...)`` 并在返回前显式
``agent.load(best)``；缓存键加入 ``git rev-parse --short=12 HEAD``。本工具在
拿到 best 后也显式 ``agent.load(best)``、sensitivity 前预热缓存，正式档
（``--train-mode curve``）的检查点 marker 同样绑定仓库提交，保证"改动前/改动
后"绝不混用权重。修复前后的数字差异见 ``docs/策略贡献验证.md``。

## 统计口径

* 最佳固定预算：只在验证日 1001/1002/1003（协调器开）上、用与检查点选型相同
  的 ``feasibility_first_checkpoint_score`` 从 coord-on 列全部固定预算里选出，
  测试日不参与选型（无选择泄漏）。另选一个"可辨识最佳固定预算"，只从
  ``fixed0 / fixed-ch / fixed-dis`` 中选，用于 coord-off 对照。
* 配对：同一测试日上逐格做差；bootstrap 同时重抽样训练种子与测试日
  （默认 10 000 次）给 95% 区间。固定预算与训练种子无关，只有测试日维度。
* EV 服务达成率：``EVSuccess`` 的日均值，即离站缺口为 0 的测试日占比；
  连续量同时报 ``EV_TerminalGap``（kWh）。
* 动作敏感性：``run_sensitivity`` 沿训练策略轨迹逐维把预算置 0/1，统计解码/
  协调/执行三层真的改变功率的时段数。轨迹场景沿用该探针约定（评估种子=训练
  种子），只用于"网络输出有没有到达设备"的机制诊断，不用于报告代价指标。

用法::

    python tools/check_policy_effect.py all --episodes 25 --seeds 42 123 2024
    python tools/check_policy_effect.py all --quick
    python tools/check_policy_effect.py factorial --episodes 300 --seeds 42 2024 --train-mode curve
    python tools/check_policy_effect.py all --step-minutes 15 --test-seeds 2001 2002 2003
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# BLAS/OMP 线程数钉死，避免与其他后台任务争抢时改变浮点归约顺序、影响可复现性。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
for _path in (str(_ROOT), str(_TOOLS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import measure_round3 as kernel  # noqa: E402  共用测量内核，不复制其实现

#: 协调器关闭用到的两个 cfg overrides；见模块 docstring 与 _confirm_coord_path。
COORD_OFF = {"unified_ges_coord_enabled": False, "marginal_ges_coord_enabled": False}

#: 固定预算候选与检查点选型/敏感性共用同一批验证日、测试日约定。
VALIDATION_SEEDS = (1001, 1002, 1003)
BUDGETS = (0.0, 0.5, 1.0)
#: 方向性固定预算：六维常数预算的净预算恒为 0，在 coord-off 下不可辨识；
#: fixed-ch/fixed-dis 给 coord-off 列一个仍有净方向的"规则"对照。
DIRECTIONAL = dict(getattr(kernel, "DIRECTIONAL", {
    "fixed-ch": (1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    "fixed-dis": (0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
}))
POLICY_ORDER = ("fixed0", "fixed0.5", "fixed1", "fixed-ch", "fixed-dis", "rl", "rule", "purelyap")
POLICY_LABELS = {
    "fixed0": "固定预算 0（无净预算）",
    "fixed0.5": "固定预算 0.5",
    "fixed1": "固定预算 1",
    "fixed-ch": "方向性固定预算：全充",
    "fixed-dis": "方向性固定预算：全放",
    "rl": "训练后 RL",
    "rule": "规则策略 rule_policy",
    "purelyap": "纯 Lyapunov purelyap_policy",
}

#: 每个格子要报的指标：净成本、CO₂、综合违约、综合可行率、V2G 放电量、
#: EV 服务达成率与离站缺口；其余用于上下文。
CELL_METRICS = (
    "NetCost", "CO2", "CheckpointViolationFOM", "CheckpointOverallFeasible",
    "EV_V2G_Discharge", "EVSuccess", "EV_TerminalGap", "ComfortViolation",
    "CarbonExcess", "PeakGrid", "BES_FinalSOCDev",
)

#: 配对贡献要算的指标；方向只影响"更优/更差"计数，不影响差值与区间。
PAIR_METRICS = (
    "NetCost", "CO2", "CheckpointViolationFOM", "CheckpointOverallFeasible",
    "EV_V2G_Discharge", "EVSuccess", "EV_TerminalGap", "PeakGrid",
)
LOWER_BETTER = frozenset({
    "NetCost", "CO2", "CheckpointViolationFOM", "EV_TerminalGap",
    "ComfortViolation", "CarbonExcess", "PeakGrid", "BES_FinalSOCDev",
})
HIGHER_BETTER = frozenset({"CheckpointOverallFeasible", "EVSuccess"})


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _jsonable(value):
    """把 numpy 标量转成 JSON 可写的 Python 标量。"""
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _git_head(repo: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _sha256(path: Path) -> str:
    """记录共用测量内核的哈希，保证证据可追溯到具体版本（内核缺陷修复前/后）。"""
    import hashlib

    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except Exception:
        return ""


def _pick(metrics: dict, keys=CELL_METRICS) -> dict:
    return {key: float(metrics.get(key, 0.0)) for key in keys}


# ---------------------------------------------------------------------------
# 场景与代码路径确认
# ---------------------------------------------------------------------------
def _env_variant(m, seed: int, step_minutes: int, coord_on: bool):
    """内核 _scene 加协调器开关；开=默认配置，关=两个协调器开关都置 False。"""
    overrides = dict(kernel._scene(m, seed, step_minutes))
    if not coord_on:
        overrides.update(COORD_OFF)
    return m["make_env"](seed, overrides=overrides)


def _rl_policy(agent):
    """rollout 传入 (state, env, t)，agent.act 只吃 (state, explore)。"""
    return lambda state, env, t: agent.act(state, explore=False)


def _pattern_policy(m, vector):
    """方向性固定预算：六维通道分别给固定值；优先用内核的 _pattern。"""
    if hasattr(kernel, "_pattern"):
        return kernel._pattern(m, vector)
    array = m["np"].asarray(vector, dtype=float)
    return lambda state, env, t: array.copy()


def _fixed_candidates(m, budgets):
    """返回 [(标签, policy, 是否在 coord-off 下有净方向)]。

    六维统一常数预算的净预算恒为 0，coord-off 下彼此不可辨识，只保留
    fixed0 作为"无净预算"基线；方向性预算在 coord-off 下仍然可辨识。
    """
    candidates = []
    for value in budgets:
        candidates.append((f"fixed{value:g}", kernel._fixed(m, value), float(value) == 0.0))
    for name, vector in DIRECTIONAL.items():
        candidates.append((name, _pattern_policy(m, vector), True))
    return candidates


def _aux_policies(m):
    """非学习的规则基线：rule_policy 与 纯 Lyapunov，作为固定预算之外的人工规则对照。"""
    return [("rule", m["rule_policy"]), ("purelyap", m["purelyap_policy"])]


_PATH_FUNCS = ("marginal_algorithm", "direct_budgets", "physical_adapter")


def _confirm_coord_path(m, step_minutes: int) -> dict:
    """运行时确认协调器开关真的切换了 dispatch 分支（见模块 docstring）。"""
    from parkies.model.coordination import marginal as coord_mod

    counts: dict = {}
    originals: dict = {}

    def _instrument(name: str) -> None:
        original = getattr(coord_mod, name)
        originals[name] = original

        def wrapper(*args, **kwargs):
            counts[name] = counts.get(name, 0) + 1
            return original(*args, **kwargs)

        setattr(coord_mod, name, wrapper)

    result: dict = {}
    try:
        for name in _PATH_FUNCS:
            _instrument(name)
        for coord_on in (True, False):
            counts.clear()
            _, env = _env_variant(m, VALIDATION_SEEDS[0], step_minutes, coord_on)
            state = env.reset()
            action = np.full(env.cfg.action_dim, 0.5, dtype=float)
            _, _, _, info = env.step(action)
            result["coord_on" if coord_on else "coord_off"] = {
                "marginal_algorithm": counts.get("marginal_algorithm", 0),
                "direct_budgets": counts.get("direct_budgets", 0),
                "physical_adapter": counts.get("physical_adapter", 0),
                "executed_action": str(info.get("executed_action", "")),
            }
    finally:
        for name, original in originals.items():
            setattr(coord_mod, name, original)

    on, off = result["coord_on"], result["coord_off"]
    problems = []
    if on["marginal_algorithm"] < 1 or on["direct_budgets"] != 0:
        problems.append(f"协调器开未走 marginal_algorithm 分支：{on}")
    if off["marginal_algorithm"] != 0 or off["direct_budgets"] < 1 or off["physical_adapter"] < 1:
        problems.append(f"协调器关未走 direct_budgets+physical_adapter 分支：{off}")
    if problems:
        raise RuntimeError("协调器开关的 dispatch 路径确认失败：" + "；".join(problems))
    result["expected"] = {
        "coord_on": "marginal_algorithm>=1, direct_budgets==0",
        "coord_off": "marginal_algorithm==0, direct_budgets>=1, physical_adapter>=1",
        "method": "临时包装 coordination.marginal 三个入口统计调用次数，推进一步后恢复",
    }
    return result


# ---------------------------------------------------------------------------
# 最佳固定预算：只在验证日上选
# ---------------------------------------------------------------------------
def _select_best_fixed(m, step_minutes: int, candidates) -> tuple:
    """用验证日的 feasibility_first CheckpointScore 选固定预算，测试日不参与。

    返回 (coord-on 列全部候选里的最佳标签, coord-off 可辨识候选里的最佳标签,
    验证日明细)。"coord-off 可辨识候选"只含 fixed0 / fixed-ch / fixed-dis，
    因为六维常数预算在关闭协调器后净预算恒为 0、彼此不可区分。
    """
    from parkies.framework.checkpoint import validation_summary  # 参数钉死后再导入

    rows = []
    for label, policy, identifiable in candidates:
        metrics_list = []
        for day in VALIDATION_SEEDS:
            _, env = _env_variant(m, day, step_minutes, True)
            metrics_list.append(kernel._metrics_of(m, env, policy))
        summary = validation_summary(metrics_list)
        rows.append({
            "policy": label,
            "available_off": int(identifiable),
            "CheckpointScore": float(summary["CheckpointScore"]),
            "CheckpointOverallFeasible": float(summary.get("CheckpointOverallFeasible", 0.0)),
            "CheckpointViolationFOM": float(summary.get("CheckpointViolationFOM", 0.0)),
            "NetCost": float(summary.get("NetCost", 0.0)),
            "CO2": float(summary.get("CO2", 0.0)),
        })
    best = min(rows, key=lambda row: row["CheckpointScore"])
    identifiable_rows = [row for row in rows if row["available_off"]]
    best_identifiable = min(identifiable_rows, key=lambda row: row["CheckpointScore"]) if identifiable_rows else best
    return best["policy"], best_identifiable["policy"], rows


# ---------------------------------------------------------------------------
# 训练：短程档复用内核缓存，正式档记录学习曲线
# ---------------------------------------------------------------------------
def _kernel_trainer(m, repo: Path, args):
    """短程档：用内核训练并取它写出的 best 检查点。

    dispatch-consistency 已修正内核缓存未命中时返回未训练网络的问题；这里仍显式
    ``agent.load(best)`` 一次作双保险，保证"缓存命中"与"缓存未命中"两次运行评的
    是同一份权重（修复前后的数字差异见 docs/策略贡献验证.md）。
    """
    def train(seed: int):
        agent, best = kernel._trained(m, repo, seed, args.episodes, args.step_minutes)
        agent.load(best)  # 双保险：不依赖内核缓存分支的一致性
        return agent, {"trainer": "measure_round3._trained(显式 load best)", "episodes": args.episodes,
                       "checkpoint": str(best), "eval_curve": [], "curve": []}
    return train


def _curve_trainer(m, repo: Path, args):
    """正式档：项目原生训练入口 + record_curve，检查点缓存到 runs/policy_effect。

    缓存 marker 绑定仓库提交（``git rev-parse``），避免改动前/后两个树复用同一
    份权重——这是本轮第二个评估内核缺陷的同型问题，正式档不能重犯。
    """
    from parkies.agents.registry import build_agent
    from parkies.framework.train import WARMUP_EPISODES, train_agent_final

    out_root = Path(args.out).resolve() / "checkpoints" / f"sm{args.step_minutes}" / f"ep{args.episodes}"
    head = _git_head(repo)

    def _read_curve(seed: int):
        log_path = out_root / f"s{seed}" / "train_episode_logs" / f"lyddpg_lyddpg_s{seed}_train_episode_log.csv"
        if not log_path.exists():
            return []
        with log_path.open(encoding="utf-8-sig") as handle:
            return [{key: (float(value) if key not in ("method",) else value)
                     for key, value in row.items()} for row in csv.DictReader(handle)]

    def train(seed: int):
        seed_dir = out_root / f"s{seed}"
        marker = seed_dir / "trained.json"
        best = seed_dir / "checkpoints" / f"best_lyddpg_s{seed}.pth"
        cfg, _ = _env_variant(m, seed, args.step_minutes, True)
        agent = build_agent("lyddpg", cfg, cfg.state_dim, device="cpu")
        if marker.exists() and best.exists():
            cached = json.loads(marker.read_text(encoding="utf-8"))
            if (cached.get("episodes") == args.episodes
                    and cached.get("step_minutes") == args.step_minutes
                    and cached.get("head") == head):
                agent.load(best)
                cached["checkpoint"] = str(best)
                cached["curve"] = _read_curve(seed)
                return agent, cached
        agent, _, result, eval_log, best = train_agent_final(
            "lyddpg", seed, args.episodes, seed_dir,
            eval_every=args.eval_every,
            cfg_overrides=kernel._scene(m, seed, args.step_minutes),
            device="cpu", record_curve=True,
            validation_scenes=tuple(VALIDATION_SEEDS),
        )
        info = {
            "trainer": "train_agent_final.record_curve",
            "head": head,
            "episodes": args.episodes,
            "step_minutes": args.step_minutes,
            "eval_every": args.eval_every,
            "warmup_episodes": WARMUP_EPISODES,
            "checkpoint": str(best),
            "selected_episode": int(result.get("SelectedCheckpointEpisode", 0)),
            "eval_curve": eval_log,
            "curve": _read_curve(seed),
        }
        marker.write_text(json.dumps(_jsonable({k: v for k, v in info.items() if k != "curve"}),
                                     ensure_ascii=False, indent=2), encoding="utf-8")
        return agent, info

    return train


def _make_trainer(m, repo: Path, args):
    return _curve_trainer(m, repo, args) if args.train_mode == "curve" else _kernel_trainer(m, repo, args)


# ---------------------------------------------------------------------------
# 析因表
# ---------------------------------------------------------------------------
def run_factorial(m, repo: Path, args) -> dict:
    started = time.time()
    print("[factorial] 确认协调器开关的 dispatch 路径 ...", flush=True)
    path_check = _confirm_coord_path(m, args.step_minutes)
    print(f"  协调器开: {path_check['coord_on']}")
    print(f"  协调器关: {path_check['coord_off']}")

    candidates = _fixed_candidates(m, args.budgets)
    best_fixed, best_identifiable, validation_rows = _select_best_fixed(
        m, args.step_minutes, candidates)
    print(f"[factorial] 验证日最佳固定预算 = {best_fixed}，"
          f"coord-off 可辨识最佳 = {best_identifiable}", flush=True)

    trainer = _make_trainer(m, repo, args)
    agents, training = {}, {}
    for seed in args.seeds:
        agent, info = trainer(seed)
        agents[seed] = agent
        training[str(seed)] = info
        print(f"[factorial] 训练种子 {seed} 就绪：{info.get('trainer')} ep={args.episodes}", flush=True)

    rows = []
    aux_policies = _aux_policies(m)
    for day in args.test_seeds:
        for coord_on in (True, False):
            for label, policy, identifiable in candidates:
                if not coord_on and not identifiable:
                    continue  # 六维常数预算在 coord-off 下不可辨识，只报零预算基线
                _, env = _env_variant(m, day, args.step_minutes, coord_on)
                metrics = kernel._metrics_of(m, env, policy)
                rows.append(dict(policy=label, train_seed=-1, test_seed=int(day),
                                 coord_on=int(coord_on), **_pick(metrics)))
            for label, policy in aux_policies:
                _, env = _env_variant(m, day, args.step_minutes, coord_on)
                metrics = kernel._metrics_of(m, env, policy)
                rows.append(dict(policy=label, train_seed=-1, test_seed=int(day),
                                 coord_on=int(coord_on), **_pick(metrics)))
            for seed in args.seeds:
                _, env = _env_variant(m, day, args.step_minutes, coord_on)
                metrics = kernel._metrics_of(m, env, _rl_policy(agents[seed]))
                rows.append(dict(policy="rl", train_seed=int(seed), test_seed=int(day),
                                 coord_on=int(coord_on), **_pick(metrics)))
        if day == args.test_seeds[0]:
            print("[factorial] 首个测试日完成，继续其余测试日的 rollout ...", flush=True)

    paired, paired_by_day, day_wins = _paired_analysis(
        rows, best_fixed, best_identifiable, args)
    print("[factorial] 配对 bootstrap 完成", flush=True)

    payload = {
        "mode": "factorial",
        "path_check": path_check,
        "best_fixed_policy": best_fixed,
        "best_identifiable_policy": best_identifiable,
        "fixed_candidates": [
            {"policy": label, "available_off": int(identifiable),
             "vector": list(DIRECTIONAL[label]) if label in DIRECTIONAL else "uniform"}
            for label, _, identifiable in candidates
        ],
        "aux_policies": [label for label, _ in aux_policies],
        "validation": validation_rows,
        "rows": rows,
        "paired": paired,
        "by_day": paired_by_day,
        "day_wins": day_wins,
        "training": training,
        "elapsed_s": round(time.time() - started, 1),
    }
    return payload, paired_by_day


def _matrix(getter, seeds, days, metric: str, seed_dim: bool) -> np.ndarray:
    if seed_dim:
        return np.array([[getter(seed, day)[metric] for day in days] for seed in seeds], dtype=float)
    return np.array([[getter(seeds[0], day)[metric] for day in days]], dtype=float)


def _direction(metric: str) -> str:
    if metric in LOWER_BETTER:
        return "lower_better"
    if metric in HIGHER_BETTER:
        return "higher_better"
    return "info"


def _bootstrap_ci(delta: np.ndarray, rng, samples: int) -> tuple:
    """同时重抽样训练种子与测试日，返回均值差的 95% 区间。"""
    n_seeds, n_days = delta.shape
    seed_idx = rng.integers(n_seeds, size=(samples, n_seeds, 1))
    day_idx = rng.integers(n_days, size=(samples, 1, n_days))
    boot = delta[seed_idx, day_idx].mean(axis=(1, 2))
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(low), float(high)


def _paired_analysis(rows, best_fixed: str, best_identifiable: str, args):
    index = {(row["policy"], row["train_seed"], row["test_seed"], row["coord_on"]): row for row in rows}
    seeds, days = [int(s) for s in args.seeds], [int(d) for d in args.test_seeds]

    def fixed(policy, day, coord_on):
        return index[(policy, -1, int(day), int(coord_on))]

    def rl(seed, day, coord_on):
        return index[("rl", int(seed), int(day), int(coord_on))]

    def fixed_on(policy):
        return lambda seed, day: fixed(policy, day, 1)

    def fixed_off(policy):
        return lambda seed, day: fixed(policy, day, 0)

    def rl_on(seed, day):
        return rl(seed, day, 1)

    def rl_off(seed, day):
        return rl(seed, day, 0)

    comparisons = [
        ("rl_minus_fixed0_coord_on", "RL - 固定0（协调器开）",
         rl_on, fixed_on("fixed0"), True),
        ("rl_minus_best_fixed_coord_on", f"RL - 最佳固定预算[{POLICY_LABELS[best_fixed]}]（协调器开）",
         rl_on, fixed_on(best_fixed), True),
        ("rl_minus_fixed-ch_coord_on", "RL - 方向性全充（协调器开）",
         rl_on, fixed_on("fixed-ch"), True),
        ("rl_minus_fixed-dis_coord_on", "RL - 方向性全放（协调器开）",
         rl_on, fixed_on("fixed-dis"), True),
        ("rl_minus_fixed0_coord_off", "RL - 固定0（协调器关）",
         rl_off, fixed_off("fixed0"), True),
        ("rl_minus_best_identifiable_coord_off",
         f"RL - 可辨识最佳固定预算[{POLICY_LABELS[best_identifiable]}]（协调器关）",
         rl_off, fixed_off(best_identifiable), True),
        ("rl_minus_fixed-ch_coord_off", "RL - 方向性全充（协调器关）",
         rl_off, fixed_off("fixed-ch"), True),
        ("rl_minus_fixed-dis_coord_off", "RL - 方向性全放（协调器关）",
         rl_off, fixed_off("fixed-dis"), True),
        ("coord_contrib_fixed0", "协调器贡献：固定0 开-关",
         fixed_on("fixed0"), fixed_off("fixed0"), False),
        ("coord_contrib_fixed-ch", "协调器贡献：方向性全充 开-关",
         fixed_on("fixed-ch"), fixed_off("fixed-ch"), False),
        ("coord_contrib_fixed-dis", "协调器贡献：方向性全放 开-关",
         fixed_on("fixed-dis"), fixed_off("fixed-dis"), False),
        ("coord_contrib_best_identifiable",
         f"协调器贡献：可辨识最佳固定预算[{POLICY_LABELS[best_identifiable]}] 开-关",
         fixed_on(best_identifiable), fixed_off(best_identifiable), False),
        ("coord_contrib_rl", "协调器贡献：RL 开-关", rl_on, rl_off, True),
        ("rl_minus_rule_coord_on", "RL - 规则策略（协调器开）", rl_on, fixed_on("rule"), True),
        ("rl_minus_rule_coord_off", "RL - 规则策略（协调器关）", rl_off, fixed_off("rule"), True),
        ("rl_minus_purelyap_coord_on", "RL - 纯 Lyapunov（协调器开）",
         rl_on, fixed_on("purelyap"), True),
        ("rl_minus_purelyap_coord_off", "RL - 纯 Lyapunov（协调器关）",
         rl_off, fixed_off("purelyap"), True),
        ("coord_contrib_rule", "协调器贡献：规则策略 开-关", fixed_on("rule"), fixed_off("rule"), False),
        ("coord_contrib_purelyap", "协调器贡献：纯 Lyapunov 开-关",
         fixed_on("purelyap"), fixed_off("purelyap"), False),
    ]

    rng = np.random.default_rng(1207)  # 固定随机数，保证区间可复现
    paired, by_day = [], []
    day_wins: dict = {}
    for name, description, lhs, rhs, seed_dim in comparisons:
        per_metric_delta = {}
        for metric in PAIR_METRICS:
            lhs_m = _matrix(lhs, seeds, days, metric, seed_dim)
            rhs_m = _matrix(rhs, seeds, days, metric, seed_dim)
            delta = lhs_m - rhs_m
            per_metric_delta[metric] = delta
            low, high = _bootstrap_ci(delta, rng, args.bootstrap_samples)
            direction = _direction(metric)
            better = equal = worse = 0
            for value in delta.ravel():
                if direction == "info":
                    continue
                if abs(value) <= 1e-12:
                    equal += 1
                elif (value < 0) == (direction == "lower_better"):
                    better += 1
                else:
                    worse += 1
            day_means = delta.mean(axis=0)
            paired.append({
                "comparison": name,
                "description": description,
                "metric": metric,
                "direction": direction,
                "learned_mean": float(lhs_m.mean()),
                "reference_mean": float(rhs_m.mean()),
                "difference": float(delta.mean()),
                "lower95": low,
                "upper95": high,
                "cells": int(delta.size),
                "better_cells": better,
                "equal_cells": equal,
                "worse_cells": worse,
                "better_days": int((day_means < 0).sum()) if direction == "lower_better"
                                else int((day_means > 0).sum()) if direction == "higher_better" else 0,
                "days": len(days),
            })
            for row_index in range(lhs_m.shape[0]):
                for day_index, day in enumerate(days):
                    by_day.append({
                        "comparison": name,
                        "metric": metric,
                        "train_seed": seeds[row_index] if seed_dim else -1,
                        "test_seed": day,
                        "learned": float(lhs_m[row_index, day_index]),
                        "reference": float(rhs_m[row_index, day_index]),
                        "difference": float(delta[row_index, day_index]),
                    })
        day_means = per_metric_delta["NetCost"].mean(axis=0)
        day_wins[name] = {
            "metric": "NetCost",
            "description": description,
            "better_days": int((day_means < 0).sum()),
            "equal_days": int((day_means == 0).sum()),
            "worse_days": int((day_means > 0).sum()),
            "days": len(days),
            "per_day": {str(day): float(day_means[i]) for i, day in enumerate(days)},
            "cells": int(per_metric_delta["NetCost"].size),
            "better_cells": int((per_metric_delta["NetCost"].ravel() < 0).sum()),
            "worse_cells": int((per_metric_delta["NetCost"].ravel() > 0).sum()),
        }
    return paired, by_day, day_wins


# ---------------------------------------------------------------------------
# 敏感性分析：直接复用内核
# ---------------------------------------------------------------------------
def run_sensitivity(m, repo: Path, args) -> dict:
    """复用内核敏感性探针；先预热检查点缓存。

    内核修复前的缓存未命中分支返回未训练网络；先自己调一次 ``_trained``（只
    训练/写缓存、不使用返回的 agent），让 ``run_sensitivity`` 内部总是走到缓存
    命中分支。修复后的内核两条路径权重一致，这个预热只作为防御性双保险。
    """
    if args.train_mode == "curve":
        print("[sensitivity] 注意：run_sensitivity 只认 measure_round3 的训练缓存，"
              "将按其口径训练/复用检查点。", flush=True)
    for seed in args.seeds:
        kernel._trained(m, repo, seed, args.episodes, args.step_minutes)
    namespace = argparse.Namespace(seeds=list(args.seeds), episodes=args.episodes,
                                   step_minutes=args.step_minutes)
    payload = dict(kernel.run_sensitivity(m, repo, namespace))
    payload["trainer"] = "measure_round3.run_sensitivity(缓存预热)"
    payload["budget_channels"] = list(kernel.CHANNELS)
    return payload


# ---------------------------------------------------------------------------
# Markdown 渲染
# ---------------------------------------------------------------------------
def _fmt(metric: str, value: float) -> str:
    if metric in ("CheckpointOverallFeasible", "EVSuccess"):
        return f"{value * 100:.1f}%"
    if metric == "CheckpointViolationFOM":
        return f"{value:.4f}"
    if metric in ("NetCost", "CO2", "EV_V2G_Discharge", "EV_TerminalGap", "PeakGrid",
                  "BES_FinalSOCDev", "CarbonExcess"):
        return f"{value:.1f}"
    return f"{value:.3f}"


def _cell_means(rows) -> dict:
    groups: dict = {}
    for row in rows:
        groups.setdefault((row["policy"], row["coord_on"]), []).append(row)
    out = {}
    for (policy, coord_on), picked in groups.items():
        out[(policy, coord_on)] = {metric: float(np.mean([r[metric] for r in picked]))
                                   for metric in CELL_METRICS}
    return out


def render_factorial_markdown(payload: dict) -> str:
    out = []
    path_check = payload["path_check"]
    out += ["## 协调器开关的代码级确认", "",
            "| 协调器 | marginal_algorithm 调用 | direct_budgets 调用 | physical_adapter 调用 |",
            "|---|---:|---:|---:|"]
    for key, label in (("coord_on", "开"), ("coord_off", "关")):
        info = path_check[key]
        out.append(f"| {label} | {info['marginal_algorithm']} | {info['direct_budgets']} | "
                   f"{info['physical_adapter']} |")
    out += ["", f"> 确认方式：{path_check['expected']['method']}；"
                f"开启分支预期 {path_check['expected']['coord_on']}，"
                f"关闭分支预期 {path_check['expected']['coord_off']}。", ""]

    out += ["## 固定预算的验证日选型（协调器开，测试日不参与）", "",
            "| 策略 | coord-off 可辨识 | CheckpointScore | 综合可行率 | 综合违约FOM | 验证净成本 | 验证CO2 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for row in payload["validation"]:
        out.append(f"| {POLICY_LABELS.get(row['policy'], row['policy'])} | "
                   f"{'是' if row['available_off'] else '否'} | "
                   f"{row['CheckpointScore']:.1f} | {row['CheckpointOverallFeasible'] * 100:.1f}% | "
                   f"{row['CheckpointViolationFOM']:.4f} | {row['NetCost']:.1f} | {row['CO2']:.1f} |")
    out += ["", f"coord-on 列最佳固定预算：**{POLICY_LABELS[payload['best_fixed_policy']]}**；"
                f"coord-off 可辨识最佳固定预算：**{POLICY_LABELS[payload['best_identifiable_policy']]}**。",
            "", "> 六维常数预算的净预算恒为 0，关闭协调器后彼此的 coord-off 行为相同，"
                "所以 `coord-off 可辨识` 只对 fixed0 与方向性预算为「是」；"
                "coord-off 列不重复报告互相等价的 fixed0.5/fixed1。", ""]

    means = _cell_means(payload["rows"])
    headers = "| 策略 | 净成本 | CO2 | 综合违约FOM | 综合可行率 | V2G放电(kWh) | EV服务达成率 | EV离站缺口(kWh) |"
    divider = "|---|---:|---:|---:|---:|---:|---:|---:|"
    for coord_on in (1, 0):
        out += [f"## 2×2 析因（协调器{'开' if coord_on else '关'}）", "", headers, divider]
        for policy in POLICY_ORDER:
            key = (policy, coord_on)
            if key not in means:
                continue
            values = means[key]
            out.append("| " + POLICY_LABELS.get(policy, policy) + " | "
                       + " | ".join(_fmt(metric, values[metric]) for metric in
                                    ("NetCost", "CO2", "CheckpointViolationFOM",
                                     "CheckpointOverallFeasible", "EV_V2G_Discharge",
                                     "EVSuccess", "EV_TerminalGap")) + " |")
        out.append("")
    out += ["> 固定预算行与训练种子无关（train_seed=-1），RL 行为全部训练种子 × 测试日的均值；"
            "EV服务达成率 = EVSuccess 日均值，即离站缺口为 0 的测试日占比。", ""]

    out += ["## 边际贡献（按测试日配对，bootstrap 95% 区间）", "",
            "| 对照 | 指标 | 处理组均值 | 参照组均值 | 差值 | 95% CI | 更优/持平/更差格数 | 更优日数/总日数 |",
            "|---|---|---:|---:|---:|---|---:|---:|"]
    for row in payload["paired"]:
        out.append(f"| {row['description']} | {row['metric']} | {row['learned_mean']:.2f} | "
                   f"{row['reference_mean']:.2f} | {row['difference']:+.2f} | "
                   f"[{row['lower95']:+.2f}, {row['upper95']:+.2f}] | "
                   f"{row['better_cells']}/{row['equal_cells']}/{row['worse_cells']} | "
                   f"{row['better_days']}/{row['days']} |")
    out += ["", "> 差值为处理组减参照组；负值对净成本/CO₂/违约/缺口类指标更优，"
                "正值对可行率/EVSuccess 更优。区间同时重抽样训练种子与测试日。", ""]

    out += ["## 逐日胜负汇总（净成本，按种子平均的测试日）", "",
            "| 对照 | 更优日 | 持平日 | 更差日 | 总日数 | 更优格(种子×日) | 总格数 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, wins in payload["day_wins"].items():
        out.append(f"| {wins['description']} | {wins['better_days']} | {wins['equal_days']} | "
                   f"{wins['worse_days']} | {wins['days']} | {wins['better_cells']} | {wins['cells']} |")
    out.append("")

    key_by_day = (
        ("rl_minus_fixed0_coord_on", "RL 对固定 0（协调器开）"),
        ("rl_minus_fixed-ch_coord_off", "RL 对方向性全充（协调器关）"),
        ("rl_minus_fixed-dis_coord_off", "RL 对方向性全放（协调器关）"),
    )
    for comparison, title in key_by_day:
        out += [f"## 逐日配对：{title}（净成本，kWh/日）", "",
                "| 训练种子 | 测试日 | 处理组 | 参照组 | 差值 |", "|---:|---:|---:|---:|---:|"]
        for row in payload.get("by_day", []):
            if row["metric"] != "NetCost" or row["comparison"] != comparison:
                continue
            out.append(f"| {row['train_seed']} | {row['test_seed']} | {row['learned']:.2f} | "
                       f"{row['reference']:.2f} | {row['difference']:+.2f} |")
        wins = payload["day_wins"][comparison]
        out += ["", f"> 处理组更优：**{wins['better_days']}/{wins['days']}** 天（按种子平均），"
                    f"逐格 {wins['better_cells']}/{wins['cells']}；更差 {wins['worse_days']}/{wins['days']} 天。",
                ""]

    training = payload.get("training", {})
    if any(info.get("eval_curve") for info in training.values()):
        out += ["## 学习曲线（验证日净成本，每 eval_every 回合）", "",
                "| 训练种子 | 回合 | 验证净成本 | 验证CO2 | 综合可行率 | CheckpointScore |",
                "|---|---:|---:|---:|---:|---:|"]
        for seed, info in training.items():
            for row in info.get("eval_curve", []):
                out.append(f"| {seed} | {int(row.get('episode', 0))} | {float(row.get('NetCost', 0)):.1f} | "
                           f"{float(row.get('CO2', 0)):.1f} | "
                           f"{float(row.get('CheckpointOverallFeasible', 0)) * 100:.1f}% | "
                           f"{float(row.get('CheckpointScore', 0)):.1f} |")
        out.append("")
        for seed, info in training.items():
            out.append(f"- 种子 {seed} 选中检查点：第 {info.get('selected_episode', 0)} 回合。")
        out.append("")
    return "\n".join(out)


def render_sensitivity_markdown(payload: dict) -> str:
    out = ["## 动作敏感性（沿训练策略轨迹，逐维置 0/1）", "",
           f"回合数 {payload['episodes']}，训练种子 {payload['seeds']}，"
           f"统计 {payload['steps']} 个时段。", "",
           kernel.render_sensitivity(payload), "",
           "> 解码=actor 输出换算的预算，协调=协调器/直接预算落地后的功率，"
           "执行=投影与执行后的实际功率；响应占比=最终执行变化时段 / 总时段。", ""]
    return "\n".join(out)


def render_report(payload: dict, meta: dict) -> str:
    out = ["# W1 策略贡献验证（自动生成）", ""]
    out += [f"- 仓库提交：`{meta['git_head']}`；训练器：`{meta['train_mode']}`",
            f"- 测量内核：`{meta['kernel']}` sha256=`{meta.get('kernel_sha256', '')[:16]}…`"
            f"（{meta.get('kernel_note', '')}）",
            f"- 训练种子：{meta['seeds']}；训练回合：{meta['episodes']}；"
            f"步长：{meta['step_minutes']} 分钟",
            f"- 测试日：{meta['test_seeds']}；验证日：{meta['validation_seeds']}",
            f"- 六维常数预算候选：{meta['budgets']} + 方向性 fixed-ch/fixed-dis；"
            f"bootstrap 次数：{meta['bootstrap_samples']}",
            f"- 生成时间：{meta['timestamp']}", ""]
    if "factorial" in payload:
        out.append(render_factorial_markdown(payload["factorial"]))
    if "sensitivity" in payload:
        out.append(render_sensitivity_markdown(payload["sensitivity"]))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, default=_ROOT, help="要导入 parkies 的工作树")
    parser.add_argument("--out", type=Path, default=None, help="输出根目录，默认 runs/policy_effect")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(2001, 2011)))
    parser.add_argument("--step-minutes", type=int, choices=(15, 60), default=60)
    parser.add_argument("--budgets", type=float, nargs="+", default=list(BUDGETS))
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--train-mode", choices=("kernel", "curve"), default="kernel",
                        help="kernel=复用 measure_round3 训练缓存（短程档）；"
                             "curve=项目原生训练并记录学习曲线（正式档）")
    parser.add_argument("--eval-every", type=int, default=25, help="curve 训练模式的检查点评估间隔")
    parser.add_argument("--tag", type=str, default=None, help="输出文件名后缀，默认 ep<回合数>")
    parser.add_argument("--quick", action="store_true", help="1 个种子 42、10 回合的冒烟档")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, help_text in (
        ("factorial", "2×2 析因 + 边际贡献配对 bootstrap"),
        ("sensitivity", "动作敏感性（复用 measure_round3.run_sensitivity）"),
        ("all", "两种模式都跑"),
    ):
        _add_common(sub.add_parser(name, help=help_text))
    args = parser.parse_args(argv)

    if args.quick:
        args.seeds = [42]
        args.episodes = 10

    repo = Path(args.repo).resolve()
    if args.out is None:
        args.out = repo / "runs" / "policy_effect"
    args.out = Path(args.out).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"ep{args.episodes}"
    step = args.step_minutes

    started = time.time()
    m = kernel._bootstrap(repo)
    meta = {
        "mode": args.mode,
        "git_head": _git_head(repo),
        "kernel": "tools/measure_round3.py",
        "kernel_sha256": _sha256(_TOOLS / "measure_round3.py"),
        "kernel_note": "dispatch-consistency 修复后的缓存一致版本（_trained 显式 load(best)）",
        "repo": str(repo),
        "seeds": [int(s) for s in args.seeds],
        "episodes": int(args.episodes),
        "test_seeds": [int(s) for s in args.test_seeds],
        "validation_seeds": list(VALIDATION_SEEDS),
        "budgets": [float(b) for b in args.budgets],
        "step_minutes": int(step),
        "bootstrap_samples": int(args.bootstrap_samples),
        "train_mode": args.train_mode,
        "quick": bool(args.quick),
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    payload: dict = {}
    paired_by_day = []
    if args.mode in ("factorial", "all"):
        factorial, paired_by_day = run_factorial(m, repo, args)
        payload["factorial"] = factorial
        _write_json(args.out / f"factorial_{tag}_sm{step}.json", {"meta": meta, **factorial})
        _write_csv(args.out / f"factorial_cells_{tag}_sm{step}.csv", factorial["rows"])
        _write_csv(args.out / f"factorial_paired_{tag}_sm{step}.csv", factorial["paired"])
        _write_csv(args.out / f"factorial_validation_{tag}_sm{step}.csv", factorial["validation"])
        _write_csv(args.out / f"factorial_paired_by_day_{tag}_sm{step}.csv", paired_by_day)
        _write_csv(args.out / f"factorial_day_wins_{tag}_sm{step}.csv",
                   [dict(comparison=name, **info) for name, info in factorial["day_wins"].items()])
        training_rows = []
        for seed, info in factorial["training"].items():
            training_rows.append({"train_seed": seed, "trainer": info.get("trainer"),
                                  "episodes": info.get("episodes"),
                                  "selected_episode": info.get("selected_episode"),
                                  "checkpoint": info.get("checkpoint")})
            for row in info.get("curve", []):
                training_rows[-1].setdefault("curve_first_NetCost", row.get("NetCost"))
        _write_csv(args.out / f"factorial_training_{tag}_sm{step}.csv", training_rows)
        for seed, info in factorial["training"].items():
            if info.get("curve"):
                _write_csv(args.out / f"curve_s{seed}_{tag}_sm{step}.csv", info["curve"])
            if info.get("eval_curve"):
                _write_csv(args.out / f"eval_curve_s{seed}_{tag}_sm{step}.csv", info["eval_curve"])
    if args.mode in ("sensitivity", "all"):
        sensitivity = run_sensitivity(m, repo, args)
        payload["sensitivity"] = sensitivity
        print(kernel.render_sensitivity(sensitivity))
        _write_json(args.out / f"sensitivity_{tag}_sm{step}.json", {"meta": meta, **sensitivity})
        rows = []
        for index, channel in enumerate(sensitivity["channels"]):
            rows.append({
                "channel": channel,
                "active_steps": sensitivity["active"][index],
                "decoded_changed_steps": sensitivity["counts"]["decoded"][index],
                "coord_changed_steps": sensitivity["counts"]["coord"][index],
                "executed_changed_steps": sensitivity["counts"]["executed"][index],
                "executed_rate": sensitivity["counts"]["executed"][index] / max(sensitivity["steps"], 1),
            })
        _write_csv(args.out / f"sensitivity_{tag}_sm{step}.csv", rows)

    report_path = args.out / f"report_{tag}_sm{step}.md"
    report_path.write_text(render_report(payload, meta), encoding="utf-8")
    meta["elapsed_s"] = round(time.time() - started, 1)
    _write_json(args.out / f"meta_{tag}_sm{step}.json", meta)
    print(f"\n已写入 {args.out}（{tag}, sm{step}，总耗时 {meta['elapsed_s']}s）")
    print(f"报告：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
