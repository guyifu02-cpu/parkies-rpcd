# -*- coding: utf-8 -*-
"""第四章项目总入口。

用法
----
    python main.py list            # 列出 16 个实验
    python main.py run E1 --step-minutes 15  # 日内 96 步，独立保存
    python main.py run E1          # 小时基线 24 步
    python main.py run E1 --episodes 10 --seeds 2024 --out runs
    python main.py all             # 按顺序跑全部实验
    python main.py figures         # 生成 21 张图（读取 results）
    python main.py full            # 自检 → 全部实验 → 出图

结构
----
    params.py         实验参数（唯一真源）
    experiments.py    全部实验（一个入口 run_case）
    parkies/          模型 / 算法 / 指标 / 框架（被实验调用）
    results/          实验结果
    plotting/         绘图（只读 results）
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import experiments  # noqa: E402
import specs as P  # noqa: E402


def _parse(argv: list[str]):
    """把命令行转成实验用 args 对象（带默认值）。"""

    class Args:
        pass

    a = Args()
    a.step_minutes = 60
    a.episodes = P.EPISODES
    a.seeds = None
    a.methods = None
    a.eval_every = None
    a.out = str(ROOT / "results")
    a.device = None
    a.dry_run = False
    a.e1_scenario = "conflict"
    a.include_boundary = False
    a.robust_levels = [0.1, 0.2, 0.3]
    a.policy_safety_layer = False
    a.comfort_threshold = 1e-9
    a.bes_threshold = 80.0
    a.ev_threshold = 1e-9
    a.carbon_threshold = 0.0
    a.cv_scale = 5.0
    a.bes_scale = 200.0
    a.ev_scale = 200.0
    a.carbon_scale = 1000.0

    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            key = tok[2:].replace("-", "_")
            if key == "step_minutes" and (i + 1 >= len(argv) or argv[i + 1] not in ("15", "60")):
                raise SystemExit("--step-minutes 只接受 15 或 60")
            if key in ("dry_run", "include_boundary", "policy_safety_layer"):
                setattr(a, key, True)
                i += 1
                continue
            if key in ("seeds", "methods", "robust_levels"):
                vals, i = [], i + 1
                while i < len(argv) and not argv[i].startswith("--"):
                    vals.append(argv[i])
                    i += 1
                vals = [int(v) if v.isdigit() else v for v in vals]
                setattr(a, key, tuple(vals) if key == "robust_levels" else vals)
                continue
            if i + 1 < len(argv):
                val = argv[i + 1]
                for cast in (int, float):
                    try:
                        val = cast(val)
                        break
                    except ValueError:
                        pass
                setattr(a, key, val)
                i += 2
                continue
        i += 1
    return a


def cmd_figures() -> int:
    """生成 21 张论文图（只读取 results/）。"""
    script = ROOT / "plotting" / "code" / "figures.py"
    return subprocess.call([sys.executable, str(script), "all"], cwd=str(script.parent))


def cmd_smoke(step_minutes=60) -> int:
    """30 秒自检：环境 + 规则基线。"""
    from parkies.framework.setup import make_env
    from parkies.framework.policies import rule_policy
    from parkies.framework.evaluate import rollout_policy
    from parkies.framework.evaluate import compute_metrics

    cfg, env = make_env(2024, overrides=experiments.time_overrides(step_minutes))
    m = compute_metrics(rollout_policy(env, rule_policy), cfg, env)
    print(f"env ok: horizon={cfg.horizon}, dt={cfg.dt}h, state_dim={cfg.state_dim}")
    print(f"rule baseline: net_cost={m['net_cost']:.1f} CNY, "
          f"carbon_excess={m['carbon_excess']:.0f} kg, feasible={bool(m['OverallFeasible'])}")
    print("SMOKE TEST PASSED.")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]

    if cmd == "list":
        experiments.list_cases()
        return 0

    if cmd == "run":
        if not rest:
            print("用法: python main.py run <ID>")
            return 2
        case_id = rest[0]
        if case_id not in experiments.CASES:
            print(f"未知实验 {case_id}；可用: {' '.join(experiments.CASES)}")
            return 2
        return experiments.run_case(case_id, _parse(rest[1:]))

    if cmd == "all":
        t0 = time.time()
        rc = experiments.run_all(_parse(rest))
        print(f"全部完成，用时 {time.time()-t0:.0f}s")
        return rc

    if cmd == "smoke":
        return cmd_smoke(_parse(rest).step_minutes)

    if cmd == "figures":
        return cmd_figures()

    if cmd == "full":
        args = _parse(rest)
        if args.step_minutes == 15:
            raise SystemExit("旧论文图仅适用小时数据，请用 all --step-minutes 15 运行日内实验")
        cmd_smoke()
        experiments.run_all(args)
        return cmd_figures()

    print(f"未知命令 {cmd}；可用: list / run / all / smoke / figures / full")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
