"""第四章实验。每个编号共用同一执行器，输出列按原文图表定义。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

import specs as P
from parkies.framework.setup import make_env
from parkies.framework.evaluate import (compute_metrics, rollout_agent,
                                        evaluate_baseline_policy)
from parkies.framework.train import train_agent_final
from parkies.framework.io import write_rows_csv, write_json
from parkies.framework.grid import Experiment
from parkies.metrics.schema import FeasibilityThresholds, COLUMNS
from specs import LEARNING_METHODS

RESULTS = Path(__file__).resolve().parent / "results"

RPCD = ("RPCD-LyDDPG",)


# ============================================================================
# 通用小工具
# ============================================================================
def _scene(fn: Callable[[], Dict[str, Any]]) -> Callable[[Any], Dict[str, Any]]:
    """把无参场景函数包成接受 args 的形式。"""
    return lambda _args=None: fn()


def _thresholds(args: argparse.Namespace) -> FeasibilityThresholds:
    return FeasibilityThresholds(
        comfort_violation=float(args.comfort_threshold),
        bes_final_soc_dev=float(args.bes_threshold),
        ev_terminal_gap=float(args.ev_threshold),
        carbon_excess=float(args.carbon_threshold),
        cv_scale=float(args.cv_scale),
        bes_scale=float(args.bes_scale),
        ev_scale=float(args.ev_scale),
        carbon_scale=float(args.carbon_scale),
    )


def _merge(*dicts: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for d in dicts:
        if d:
            out.update(d)
    return out


def _seeds_for(args: argparse.Namespace, exp: str) -> List[int]:
    """用户指定的种子，或该实验的冻结协议（E1/E2 五个，其余一个）。"""
    seeds = getattr(args, "seeds", None)
    if seeds:
        return [int(s) for s in seeds]
    return list(P.SEEDS_FIVE) if str(exp).upper() in ("E1", "E2") else list(P.SEEDS_ONE)


def experiment_dir(root: Path, name: str) -> Path:
    """结果目录：results/<实验输出名>。"""
    return Path(root) / name


def _subdir(root: Path, name: str) -> Path:
    p = experiment_dir(Path(root), name)
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir(out: Path) -> Path:
    """结果目录下的 raw/ 子目录（日志、轨迹、检查点）。"""
    p = Path(out) / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def time_overrides(step_minutes):
    """训练、冻结策略评估和实验设计共用同一个全天网格。"""
    if step_minutes not in (15, 60):
        raise ValueError("step_minutes must be 15 or 60")
    return dict(dt=step_minutes / 60, horizon=1440 // step_minutes)


def _experiment_base(exp, args):
    return _merge(exp.base(args), time_overrides(getattr(args, "step_minutes", 60)))


def _execute(exp, args, out, th):
    base = _experiment_base(exp, args)
    cases = exp.resolve_cases(args)
    rows = []
    for seed in exp.seeds:
        for method in exp.methods:
            agent = None
            for case in cases:
                ov = _merge(base, case.overrides)
                ly = case.flags.get("lyapunov", method == "RPCD-LyDDPG")
                safety = case.flags.get("safety", ly)
                name = "DDPG" if method == "RPCD-LyDDPG" and not ly else method
                if name in LEARNING_METHODS:
                    if agent is None or exp.train_per_case:
                        agent, *_ = train_agent_final(
                            LEARNING_METHODS[name], seed, args.episodes or P.EPISODES, raw_dir(out),
                            eval_every=exp.eval_every, cfg_overrides=ov if exp.train_per_case else base,
                            lyapunov_enabled=ly, ly_safety_layer=safety, device=getattr(args, "device", None),
                            label=case.label if exp.train_per_case else method, record_curve=exp.id == "E2")
                    if exp.id == "E2":
                        continue  # 图 4-5 只使用训练逐回合记录
                    cfg, env = make_env(seed, ly, safety, ov)
                    traj = rollout_agent(env, agent)
                    m = compute_metrics(traj, cfg, env)
                else:
                    m, traj = evaluate_baseline_policy(name, seed, raw_dir(out), ov, include_trace=exp.include_trace,
                                                       ly_safety_layer=getattr(args, "policy_safety_layer", False))
                identity = dict(method=name, seed=seed)
                if len(cases) > 1:
                    identity.update(config=case.label)
                    if case.group:
                        identity["spec_group"] = case.group
                    for k in ("stress_level", "parameter_name", "parameter_value"):
                        if k in case.flags:
                            identity[k] = case.flags[k]
                if exp.id == "E10":
                    identity["behavior_seed"] = ov.get("behavior_seed", "")
                if exp.id == "E1":
                    # 沿用原绘图代码的综合违约指标，区别于训练选型的 ViolationFOM。
                    m["CompositeViolationIndex"] = (m["ComfortViolation"] / 50 +
                        max(m["BES_FinalSOCDev"] - th.bes_final_soc_dev, 0.) / 100 +
                        m["EV_TerminalGap"] / 1000 + max(m["CarbonExcess"], 0.) / 1000)
                for record in (traj if exp.include_trace else [m]):
                    rows.append({**identity, **{key: record[key] for key in COLUMNS[exp.id]}})
    if rows:
        write_rows_csv(out / exp.filename, rows)
    return len(rows)


EXPERIMENTS: Dict[str, Experiment] = {e.id: e for e in [
    # ---------------- E 系列：主张成立 / 边界 / 机制 / 参数 ----------------
    Experiment(
        id="E1", title="主对比", out_label="E1_main_feasibility",
        base=_scene(P.scene_conflict), cases=P.base_case(),
        seeds=P.SEEDS_FIVE, methods=P.METHODS["main"],
        eval_every=P.EVAL_MAIN, train_per_case=True, filename="E1_episode_metrics.csv"),
    Experiment(
        id="E2", title="训练收敛曲线", out_label="E2_training_safety",
        base=_scene(P.scene_conflict), cases=P.base_case(),
        seeds=P.SEEDS_FIVE, methods=P.METHODS["learning"],
        eval_every=P.EVAL_MAIN, train_per_case=True),
    Experiment(
        id="E3", title="泛化性", out_label="E3_generalization",
        base=_scene(P.scene_generalization),
        cases=P.generalization_scenario_specs(),
        seeds=P.SEEDS_ONE, methods=P.METHODS["main"], eval_every=P.EVAL_GENERAL,
        train_per_case=False, filename="E3_metrics.csv"),
    Experiment(
        id="E4", title="鲁棒性", out_label="E4_robustness",
        base=_scene(P.scene_robustness),
        cases=P.robustness_cases,
        seeds=P.SEEDS_ONE, methods=P.METHODS["main"], eval_every=P.EVAL_GENERAL,
        train_per_case=False, filename="E4_metrics.csv"),
    Experiment(
        id="E5", title="压力边界", out_label="E5_pressure_boundary",
        base=_scene(P.scene_pressure),
        cases=P.safe_pressure_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_GENERAL,
        train_per_case=False, filename="E5_metrics.csv"),
    Experiment(
        id="E6", title="资源消融", out_label="E6_resource_ablation",
        base=_scene(P.scene_conflict),
        cases=P.safe_resource_ablation_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, filename="E6_by_seed.csv"),
    Experiment(
        id="E6b", title="机制消融", out_label="E6b_mechanism_ablation",
        base=_scene(P.scene_conflict),
        cases=P.safe_mechanism_ablation_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, filename="E6b_episode_metrics.csv"),
    Experiment(
        id="E7", title="典型日轨迹", out_label="E7_queue_trace",
        base=_scene(P.scene_conflict), cases=P.base_case("E7_trace"),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_MAIN,
        train_per_case=True, include_trace=True, filename="E7_trace_timeseries.csv"),
    Experiment(
        id="E8", title="在线决策时间", out_label="E8_runtime",
        base=_scene(P.scene_conflict), cases=P.base_case("E8_runtime"),
        seeds=P.SEEDS_ONE, methods=P.METHODS["main"], eval_every=P.EVAL_GENERAL,
        train_per_case=True, filename="runtime_breakdown.csv"),
    Experiment(
        id="E9", title="Lyapunov 参数敏感性",
        out_label="E9_lyapunov_parameter_sensitivity",
        base=_scene(P.scene_conflict),
        cases=P.safe_lyapunov_parameter_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, filename="E9_episode_metrics.csv"),
    Experiment(
        id="A1", title="HVAC 虚拟储能", out_label="A1_HVAC_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.hvac_variants(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=False, filename="A1_episode_metrics.csv"),
    Experiment(
        id="A2", title="BES 容量效率", out_label="A2_BES_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.bes_capacity_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=False, filename="A2_bes_capacity_metrics.csv"),
    Experiment(
        id="A3", title="EV 车队与渗透率", out_label="A3_EV_FLEET_s2024_300ep",
        base=lambda args: dict(P.scene_normal(), ev_mobility_profile="typed"),
        cases=P.ev_fleet_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=False, filename="A3_ev_fleet_metrics.csv"),
    Experiment(
        id="A4b", title="设计空间可行性", out_label="A4b_DESIGN_SPACE_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.design_space_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, filename="A4b_design_space_by_seed.csv"),
    Experiment(
        id="A5", title="RPCD 信号消融", out_label="A5_SIGNAL_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.signal_ablation_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, filename="A5_r_signal_by_seed.csv"),
    Experiment(
        id="A6b", title="碳配额×队列权重", out_label="A6b_QUOTA_QUEUE_s2024_300ep",
        base=_scene(P.scene_normal), cases=P.a6b_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, filename="A6b1_carbon_quota_queue_by_seed.csv"),
    Experiment(
        id="E10", title="用户行为不确定性", out_label="E10_behavior",
        base=_scene(P.scene_robustness), cases=P.behavior_cases(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_GENERAL, filename="E10_metrics.csv"),
]}

CASES = EXPERIMENTS   # main.py 旧接口


# ============================================================================
# 入口
# ============================================================================
def _save_mobility(out, exp, args, seeds):
    """记录实际输入，物理离站跨午夜计算，另列日末服务结算。"""
    rows = []
    base = _experiment_base(exp, args)
    for seed in seeds:
        for case in exp.resolve_cases(args):
            cfg, env = make_env(seed, overrides=_merge(base, case.overrides))
            for i, typ in enumerate(cfg.ev_types):
                plugged = env.ev_avail[i]
                departures = plugged & ~np.roll(plugged, -1)
                drive = env.ev_drive_by_type[i]
                if np.any(drive[plugged]):
                    raise ValueError(f"{case.label} {typ[0]} drives while plugged in")
                rows.append(dict(seed=seed, case=case.label, profile=cfg.ev_mobility_profile,
                                 vehicle=typ[0], count=typ[1], dt=cfg.dt,
                                 connected_hours=plugged.sum() * cfg.dt,
                                 departure_count=int(departures.sum()),
                                 departure_hours="|".join(str((k + 1) * cfg.dt) for k in np.flatnonzero(departures)),
                                 terminal_service=int(plugged[-1] and plugged[0]),
                                 drive_kwh=drive.sum(), initial_kwh=env.soc_ev[i]))
    write_rows_csv(out / "A3_mobility.csv", rows)


def run_case(case_id: str, args: argparse.Namespace) -> int:
    """跑一个实验：读 params → 训练/评测 → 自动写 results。"""
    exp = EXPERIMENTS[case_id]
    out_root = Path(getattr(args, "out", RESULTS) or RESULTS).expanduser()
    if getattr(args, "step_minutes", 60) == 15:
        out_root /= "intraday_15min"
    out_root.mkdir(parents=True, exist_ok=True)
    out = _subdir(out_root, exp.out_label)

    seeds = _seeds_for(args, exp.id)
    requested = getattr(args, "methods", None)
    methods = [name for name in exp.methods if not requested or name in requested]
    if not methods:
        raise ValueError(f"{case_id} 的论文方法为 {exp.methods}")
    exp = replace(exp, seeds=tuple(seeds), methods=tuple(methods))
    if args.dry_run:
        write_json(out / f"{exp.id}_design.json", dict(methods=methods, seeds=seeds,
                   base=_experiment_base(exp, args), cases=[vars(c) for c in exp.resolve_cases(args)]))
        if exp.id == "A3":
            _save_mobility(out, exp, args, seeds)
        print(f"[{exp.id}] dry-run，设计已保存: {out}")
        return 0

    n = _execute(exp, args, out, _thresholds(args))
    if exp.id == "E2":
        print(f"[E2] 逐回合收敛曲线 → {raw_dir(out) / 'train_episode_logs'}")
        return 0
    print(f"[{exp.id}] {n} 条结果 → {out}")
    return 0


def run_all(args: argparse.Namespace) -> int:
    """按顺序跑全部实验。"""
    for cid in EXPERIMENTS:
        run_case(cid, args)
    return 0


def list_cases() -> None:
    """打印全部实验清单（基准 / 扫描 / 种子 / 方法）。"""
    print(f"{'ID':5s} {'标题':22s} {'模式':10s} {'种子':4s} {'方法':4s} {'配置':4s} 输出目录")
    print("-" * 104)
    for e in EXPERIMENTS.values():
        mode = "逐配置训练" if e.train_per_case else "冻结遍历"
        print(f"{e.id:5s} {e.title:22s} {mode:10s} {len(e.seeds):>4d} {len(e.methods):>4d} "
              f"{len(e.resolve_cases(None)):>4d} {e.out_label}")
    print(f"\n共 {len(EXPERIMENTS)} 个实验。")
