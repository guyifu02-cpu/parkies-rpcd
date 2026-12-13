# -*- coding: utf-8 -*-
"""全部实验（声明式）。

设计
----
一个实验 = **基准场景 × 扫描取值 × 重复种子 × 方法 × 输出**。

* 扫描取值统一为 :class:`parkies.framework.grid.Case`
  （历史上是 6 种元组形状，靠 ``len()``/``isinstance`` 猜，已删除）。
* 执行只有一份：:func:`_execute`。
  ``train_per_case=True`` → 每个配置单独训练；``False`` → 训练一次基准再冻结遍历。
* 结果落盘风格由 ``style`` 决定（episode / sweep / train_sweep），
  少数实验的额外输出用 ``post`` 钩子。

约定
----
* 参数全部来自 :mod:`params`，本文件不重复定义参数。
* 实验清单即 :data:`EXPERIMENTS`；``main.py list`` 直接读它。

用法（由 main.py 调用）::

    from experiments import EXPERIMENTS, run_case, list_cases
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import specs as P
from parkies.framework.setup import make_env
from parkies.framework.evaluate import (compute_metrics, rollout_agent,
                                        evaluate_baseline_policy)
from parkies.framework.train import train_agent_final
from parkies.framework.io import write_rows_csv, summarize_mean_std, write_json
from parkies.metrics.schema import split_paper_fields
from specs import LEARNING_METHODS
from parkies.framework.grid import Case, Experiment
from parkies.metrics.compute import (FeasibilityThresholds, safe_rl_summary,
                                     augment_safe_rl_metrics, trace_action_correction,
                                     add_cumulative_training_columns,
                                     add_feasible_cost_gap)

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


def _method_algo(method: str) -> str:
    return LEARNING_METHODS.get(method, str(method).lower())


# ============================================================================
# 训练 / 评测
# ============================================================================
def _train_method(method: str, seed: int, episodes: int, out: Path, eval_every: int,
                  overrides: Optional[Dict[str, Any]], device: Optional[str],
                  lyapunov_enabled: Optional[bool] = None,
                  ly_safety_layer: Optional[bool] = None,
                  label: Optional[str] = None,
                  checkpoint_selection_mode: str = "validation_3seed"):
    algo = _method_algo(method)
    if lyapunov_enabled is None:
        lyapunov_enabled = bool(algo == "lyddpg")
    if ly_safety_layer is None:
        ly_safety_layer = bool(algo == "lyddpg")
    return train_agent_final(
        algo, seed, episodes, raw_dir(out),
        eval_every=eval_every,
        cfg_overrides=overrides,
        lyapunov_enabled=lyapunov_enabled,
        ly_safety_layer=ly_safety_layer,
        device=device,
        label=label or method,
        checkpoint_selection_mode=checkpoint_selection_mode,
    )


def _evaluate_learning_agent(agent: Any, method: str, seed: int,
                             overrides: Optional[Dict[str, Any]],
                             include_trace: bool = False,
                             lyapunov_enabled: Optional[bool] = None,
                             ly_safety_layer: Optional[bool] = None,
                             ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    algo = _method_algo(method)
    if lyapunov_enabled is None:
        lyapunov_enabled = bool(algo == "lyddpg")
    if ly_safety_layer is None:
        ly_safety_layer = bool(algo == "lyddpg")
    cfg, env = make_env(seed, lyapunov_enabled=lyapunov_enabled,
                        ly_safety_layer=ly_safety_layer, overrides=overrides)
    traj = rollout_agent(env, agent, include_actions=include_trace)
    metrics = compute_metrics(traj, cfg, env)
    if include_trace:
        metrics.update(trace_action_correction(traj))
    return metrics, list(traj)


def _evaluate_policy(method: str, seed: int, out: Path,
                     overrides: Optional[Dict[str, Any]],
                     include_trace: bool = False,
                     ly_safety_layer: bool = False,
                     ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    metrics, traj = evaluate_baseline_policy(method, seed, raw_dir(out),
                                            cfg_overrides=overrides,
                                            include_trace=include_trace,
                                            ly_safety_layer=ly_safety_layer)
    if include_trace:
        metrics.update(trace_action_correction(traj))
    return metrics, list(traj or [])


# ============================================================================
# 结果落盘
# ============================================================================
def _training_log_safe(rows: Sequence[Mapping[str, Any]],
                       thresholds: FeasibilityThresholds) -> List[Dict[str, Any]]:
    return add_cumulative_training_columns(
        [augment_safe_rl_metrics(r, thresholds=thresholds) for r in rows])


def _save_design(out: Path, exp: str, data: Any) -> None:
    """保存实验设计（JSON + 扁平化 CSV）。

    ``data`` 可以是 dict、dict+scenarios、或 list；CSV 逐行扁平化，
    保持与历史 results/*_design.csv 相同的列结构。
    """
    def flat(v: Any) -> Any:
        return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v

    write_json(out / f"{exp}_design.json", data)
    rows: List[Dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get("scenarios"), list):
        common = {k: flat(v) for k, v in data.items() if k != "scenarios"}
        for i, spec in enumerate(data.get("scenarios") or []):
            row = dict(common, spec_index=i)
            if isinstance(spec, dict):
                row.update({k: flat(v) for k, v in spec.items()})
            elif isinstance(spec, (list, tuple)):
                row.update({f"c{j}": flat(v) for j, v in enumerate(spec)})
            else:
                row["spec"] = flat(spec)
            rows.append(row)
    elif isinstance(data, list):
        for i, x in enumerate(data):
            if isinstance(x, dict):
                rows.append({"spec_index": i, **{k: flat(v) for k, v in x.items()}})
            elif isinstance(x, (list, tuple)):
                rows.append({"spec_index": i, **{f"c{j}": flat(v) for j, v in enumerate(x)}})
    elif isinstance(data, dict):
        rows.append({k: flat(v) for k, v in data.items()})
    if rows:
        write_rows_csv(out / f"{exp}_design.csv", rows)


def write_episode_tables(out: Path, exp: str, rows: Sequence[Mapping[str, Any]],
                         thresholds: FeasibilityThresholds,
                         group_keys: Sequence[str] = ("method",)) -> List[Dict[str, Any]]:
    """写回合级指标表 + 安全口径表 + 分组汇总。"""
    enriched = add_feasible_cost_gap(
        [augment_safe_rl_metrics(r, thresholds=thresholds) for r in rows])
    paper, diag = split_paper_fields(enriched)
    write_rows_csv(out / f"{exp}_episode_metrics.csv", paper)
    write_rows_csv(out / f"{exp}_episode_metrics_safe.csv", paper)
    write_rows_csv(out / f"{exp}_episode_metrics_diagnostics.csv", diag)
    for g in group_keys:
        write_rows_csv(out / f"{exp}_constraint_summary_by_{g}.csv",
                       safe_rl_summary(enriched, group_key=g))
    return enriched


def write_training_log(out: Path, exp: str, logs: Sequence[Mapping[str, Any]],
                       thresholds: FeasibilityThresholds, name: str = "") -> None:
    """写训练安全日志（每回合）。"""
    if logs:
        write_rows_csv(out / (name or f"{exp}_training_safety_log.csv"),
                       _training_log_safe(list(logs), thresholds))


def write_trace(out: Path, exp: str, traces: Sequence[Mapping[str, Any]],
                name: str = "") -> None:
    """写轨迹时间序列（含动作列）。"""
    if traces:
        write_rows_csv(out / (name or f"{exp}_trace_timeseries.csv"),
                       add_action_columns(list(traces)))


def write_sweep_tables(out: Path, exp: str, rows: Sequence[Mapping[str, Any]],
                       logs: Sequence[Mapping[str, Any]],
                       thresholds: FeasibilityThresholds, prefix: str = "") -> None:
    """frozen_sweep 输出：配置级指标 + 分组/方法汇总 + 训练日志 + JSON。"""
    p = prefix or exp
    write_rows_csv(out / f"{p}_metrics.csv", rows)
    write_json(out / f"{p}_metrics.json", list(rows))
    write_rows_csv(out / f"{p}_summary_by_group.csv",
                   summarize_mean_std(rows, group_key="spec_group"))
    write_rows_csv(out / f"{p}_summary_by_method.csv",
                   summarize_mean_std(rows, group_key="method"))
    if logs:
        write_rows_csv(out / f"{p}_training_log.csv", list(logs))


def write_train_sweep(out: Path, exp: str, rows: Sequence[Mapping[str, Any]],
                      logs: Sequence[Mapping[str, Any]],
                      prefix: str = "", group_key: str = "config") -> None:
    """train_sweep 输出：每配置训练一次的结果表 + 汇总 + 训练日志。"""
    p = prefix or exp
    write_rows_csv(out / f"{p}_by_seed.csv", rows)
    write_json(out / f"{p}_by_seed.json", list(rows))
    write_rows_csv(out / f"{p}_summary.csv",
                   summarize_mean_std(rows, group_key=group_key))
    if logs:
        write_rows_csv(out / f"{p}_training_log.csv", list(logs))


def _flat_value(v):
    if isinstance(v, (list, tuple)):
        return "|".join(str(x) for x in v)
    if isinstance(v, dict):
        return "|".join(f"{k}={x}" for k, x in v.items())
    return v


def add_action_columns(rows):
    out = []
    for r in rows:
        r = dict(r)
        r.setdefault("action_norm", "")
        r.setdefault("action_correction", "")
        out.append(r)
    return out


def _trace_rows(method: str, seed: int, scenario_name: str,
                rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = {k: _flat_value(v) for k, v in r.items()}
        d.update(method=method, seed=seed, scenario_name=scenario_name)
        out.append(d)
    return out


def _ev_availability_metrics(traj):
    """即使没有违约，也记录必充电量、持续时间和截止压力。"""
    if not traj or not any(row.get("mv_candidate_count", 0) for row in traj):
        return {}
    dt = traj[0]["dt_hours"]
    return dict(EV_MustCharge=sum(row["ges_ev_must_ch"] for row in traj) * dt,
                EV_MustChargeHours=sum(row["ges_ev_must_ch"] > 0 for row in traj) * dt,
                EV_MaxSoftPressure=max(row["ges_ev_soft_pressure_max"] for row in traj),
                EV_V2GAvailableHours=sum(row["ges_ev_dis_max"] > 0 for row in traj) * dt)


def _hvac_diag_from_traj(traj: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not traj:
        return {}

    def arr(key: str) -> np.ndarray:
        vals = []
        for r in traj:
            try:
                vals.append(float(r.get(key, 0.0)))
            except Exception:
                vals.append(0.0)
        return np.asarray(vals, dtype=float)

    dt = float(traj[0].get("dt_hours", 1.0))
    hvac, base, grid = arr("hvac_total"), arr("hvac_base_power"), arr("grid_buy")
    cv = arr("comfort_violation")
    vc, vd = arr("hvac_virtual_charge"), arr("hvac_virtual_discharge")
    esoc = arr("hvac_esoc_mean")
    return dict(
        HVAC_Energy=float(np.sum(hvac) * dt),
        HVAC_BaseEnergy=float(np.sum(base) * dt),
        HVAC_FlexEnergy=float(np.sum(hvac - base) * dt),
        HVAC_AbsFlexEnergy=float(np.sum(np.abs(hvac - base)) * dt),
        HVAC_VirtualCharge=float(traj[-1].get("hvac_virtual_charge_cum", np.sum(vc))),
        HVAC_VirtualDischarge=float(traj[-1].get("hvac_virtual_discharge_cum", np.sum(vd))),
        HVAC_ESOC_Mean=float(np.mean(esoc)) if len(esoc) else 0.0,
        HVAC_ESOC_Std=float(np.std(esoc)) if len(esoc) else 0.0,
        HVAC_CV_MaxStep=float(np.max(cv)) if len(cv) else 0.0,
        Grid_Peak=float(np.max(grid)) if len(grid) else 0.0,
        Grid_Std=float(np.std(grid)) if len(grid) else 0.0,
    )


# ============================================================================
# 唯一执行器
# ============================================================================
def _base_row(method: str, seed: int, case: Case,
              keep_scenario: bool = False) -> Dict[str, Any]:
    row = dict(method=method, algo=_method_algo(method), seed=seed,
               config=case.label)
    if not keep_scenario:
        row["scenario_name"] = case.label
    if case.group:
        row["spec_group"] = case.group
    if case.note:
        row["description"] = case.note
    if "stress_level" in case.flags:
        row["stress_level"] = case.flags["stress_level"]
        row["EquivalentUncertainty"] = case.flags["stress_level"]
        row["scenario_type"] = case.group
    if "parameter_name" in case.flags:
        row["parameter_name"] = case.flags["parameter_name"]
        row["parameter_value"] = case.flags["parameter_value"]
    return row


def time_overrides(step_minutes):
    """训练、冻结策略评估和实验设计共用同一个全天网格。"""
    if step_minutes not in (15, 60):
        raise ValueError("step_minutes must be 15 or 60")
    return dict(dt=step_minutes / 60, horizon=1440 // step_minutes)


def _experiment_base(exp, args):
    return _merge(exp.base(args), time_overrides(getattr(args, "step_minutes", 60)))


def _execute(exp: Experiment, args, out: Path, th: FeasibilityThresholds):
    """跑一个实验：返回 (rows, logs, traces)。"""
    episodes = int(getattr(args, "episodes", None) or P.EPISODES)
    base_ov = _experiment_base(exp, args)
    cases = exp.resolve_cases(args)
    rows: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []

    for seed in exp.seeds:
        for method in exp.methods:
            algo = _method_algo(method)
            learnable = method in LEARNING_METHODS

            if exp.train_per_case:
                for case in cases:
                    ov = _merge(base_ov, case.overrides)
                    # 机制消融用 flags 决定"用哪个算法"：关掉 Lyapunov 即纯 DDPG
                    ly_on = bool(case.flags.get("lyapunov", algo == "lyddpg"))
                    safety_on = bool(case.flags.get("safety", algo == "lyddpg"))
                    method_eff = method
                    if algo == "lyddpg" and not ly_on:
                        method_eff = "DDPG"
                    if learnable:
                        agent, _, m, log, _ = _train_method(
                            method_eff, seed, episodes, out, exp.eval_every, ov,
                            getattr(args, "device", None),
                            lyapunov_enabled=ly_on,
                            ly_safety_layer=safety_on,
                            label=case.label,
                            checkpoint_selection_mode=exp.ckpt_mode)
                        m2, tr = _evaluate_learning_agent(
                            agent, method_eff, seed, ov, include_trace=exp.include_trace,
                            lyapunov_enabled=ly_on, ly_safety_layer=safety_on)
                        m.update(m2)
                        logs.extend([dict(r, method=method_eff, seed=seed,
                                          config=case.label) for r in log]
                                    if exp.style != "train_sweep" else log)
                    else:
                        m, tr = _evaluate_policy(
                            method, seed, out, ov, include_trace=exp.include_trace,
                            ly_safety_layer=getattr(args, "policy_safety_layer", False))
                    if exp.extra_metrics is not None:
                        m.update(exp.extra_metrics(tr))
                    m.update(_base_row(method_eff, seed, case,
                                 keep_scenario=(exp.style == "train_sweep")))
                    rows.append(m)
                    traces.extend(_trace_rows(method_eff, seed, case.label, tr))
            else:
                # 冻结：先训练一次基准 agent，再遍历所有 case
                if learnable:
                    agent, _, base_m, log, _ = _train_method(
                        method, seed, episodes, out, exp.eval_every, base_ov,
                        getattr(args, "device", None),
                        lyapunov_enabled=(algo == "lyddpg"), ly_safety_layer=True)
                    logs.extend(log)
                    b = dict(base_m)
                    b.update(method=method, algo=algo, seed=seed,
                             spec_group="TRAIN", spec_name="NominalTrainFinal",
                             config="TRAIN", scenario_name="TRAIN")
                    rows.append(b)
                else:
                    agent = None
                for case in cases:
                    ov = _merge(base_ov, case.overrides)
                    if learnable:
                        cfg, env = make_env(seed, lyapunov_enabled=(algo == "lyddpg"),
                                            ly_safety_layer=bool(case.flags.get("safety", True)),
                                            overrides=ov)
                        traj = rollout_agent(env, agent,
                                             include_actions=exp.include_trace)
                        m = compute_metrics(traj, cfg, env)
                    else:
                        m, traj = _evaluate_policy(
                            method, seed, out, ov, include_trace=exp.include_trace,
                            ly_safety_layer=getattr(args, "policy_safety_layer", False))
                    if exp.extra_metrics is not None:
                        m.update(exp.extra_metrics(traj))
                    m.update(_base_row(method, seed, case,
                                 keep_scenario=(exp.style == "train_sweep")))
                    rows.append(m)
                    traces.extend(_trace_rows(method, seed, case.label, traj))
    for row in (*rows, *logs):
        row.update(StepMinutes=round(base_ov["dt"] * 60), StepsPerDay=base_ov["horizon"])
    return rows, logs, traces


def _finish(exp: Experiment, out: Path, rows, logs, traces, th: FeasibilityThresholds) -> int:
    """按实验声明的风格落盘（表格 / 训练日志 / 轨迹 / 额外产物）。"""
    if exp.style == "episode":
        write_episode_tables(out, exp.id, rows, th, exp.group_keys)
    elif exp.style == "sweep":
        write_sweep_tables(out, exp.id, rows, logs, th, prefix=exp.table_prefix)
    elif exp.style == "train_sweep":
        for r in rows:
            r.setdefault("appendix_group", exp.id)
        write_train_sweep(out, exp.id, rows, logs, prefix=exp.table_prefix,
                          group_key="config")
    if exp.log_file:
        write_training_log(out, exp.id, logs, th, exp.log_file)
    if exp.trace_file:
        write_trace(out, exp.id, traces, exp.trace_file)
    if exp.post is not None:
        exp.post(exp, out, rows, logs, traces, th)
    return len(rows)


def _post_e8(exp, out, rows, logs, traces, th) -> None:
    """E8：额外写一份运行时间分解表。"""
    write_rows_csv(out / "runtime_breakdown.csv", [
        dict(method=r.get("method"), seed=r.get("seed"),
             mean_time_ms=r.get("DecisionTime_ms"),
             p95_time_ms=r.get("DecisionTime_p95_ms"),
             full_day_time_ms=r.get("FullDayDecisionTime_ms"))
        for r in rows])


def _post_a1(exp, out, rows, logs, traces, th) -> None:
    """A1：把每个 HVAC 变体的作用按 group 汇总一份，便于直接出图4-15。"""
    write_rows_csv(out / "A1_HVAC_by_group.csv",
                   summarize_mean_std(rows, group_key="spec_group"))


# ============================================================================
# 16 个实验（每条 4 个词：基准 / 扫描 / 种子 / 方法）
# ============================================================================


#════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 结构表：16 个实验的统一形式
#
# 每个实验只读六组参数，全部来自 params.py:
#   base      基准场景    P.scene_*        cases    配置/扫描   P.*_specs()
#   seeds     种子        P.SEEDS_*        methods  方法        P.METHODS[...]
#   eval_every 评测节奏   P.EVAL_*         style    落盘形态    episode / sweep / train_sweep
#
#────────────────────────────────────────────────────────────────────────────────────────────────────────────
# ID   模式    案例来源                            种子          方法                   输出目录                         
#────────────────────────────────────────────────────────────────────────────────────────────────────────────
# E1   逐配置  P.base_case()                       P.SEEDS_FIVE  P.METHODS["main"]      E1_main_feasibility              
# E2   逐配置  P.base_case()                       P.SEEDS_FIVE  P.METHODS["learning"]  E2_training_safety               
# E3   冻结    P.safe_generalization_specs(False)  P.SEEDS_ONE   RPCD                   E3_generalization                
# E4   冻结    P.robustness_cases                  P.SEEDS_ONE   RPCD                   E4_robustness                    
# E5   冻结    P.safe_pressure_specs()             P.SEEDS_ONE   RPCD                   E5_pressure_boundary             
# E6   逐配置  P.safe_resource_ablation_specs()    P.SEEDS_ONE   RPCD                   E6_resource_ablation             
# E6b  逐配置  P.safe_mechanism_ablation_specs()   P.SEEDS_ONE   RPCD                   E6b_mechanism_ablation           
# E7   逐配置  P.base_case("E7_trace")             P.SEEDS_ONE   RPCD                   E7_queue_trace                   
# E8   逐配置  P.base_case("E8_runtime")           P.SEEDS_ONE   P.METHODS["main"]      E8_runtime                       
# E9   逐配置  P.safe_lyapunov_parameter_specs()   P.SEEDS_ONE   RPCD                   E9_lyapunov_parameter_sensitivity
# A1   冻结    P.hvac_variants()                   P.SEEDS_ONE   RPCD                   A1_HVAC_s2024_300ep              
# A2   冻结    P.bes_capacity_specs()              P.SEEDS_ONE   RPCD                   A2_BES_s2024_300ep               
# A3   冻结    P.ev_fleet_specs()                  P.SEEDS_ONE   RPCD                   A3_EV_FLEET_s2024_300ep          
# A4b  逐配置  P.design_space_cases()              P.SEEDS_ONE   RPCD                   A4b_DESIGN_SPACE_s2024_300ep     
# A5   逐配置  P.r_signal_definition_specs()       P.SEEDS_ONE   RPCD                   A5_SIGNAL_s2024_300ep            
# A6b  逐配置  P.a6b_specs()                       P.SEEDS_ONE   RPCD                   A6b_QUOTA_QUEUE_s2024_300ep      
#════════════════════════════════════════════════════════════════════════════════════════════════════════════
EXPERIMENTS: Dict[str, Experiment] = {e.id: e for e in [
    # ---------------- E 系列：主张成立 / 边界 / 机制 / 参数 ----------------
    Experiment(
        id="E1", title="主对比", out_label="E1_main_feasibility",
        base=_scene(P.scene_conflict), cases=P.base_case(),
        seeds=P.SEEDS_FIVE, methods=P.METHODS["main"],
        eval_every=P.EVAL_MAIN, train_per_case=True, group_keys=("method",),
        # 去选择偏差：检查点必须在固定的验证种子上选，不能在报告种子上遍历取最优。
        ckpt_mode="validation_3seed",
        log_file="E1_training_safety_log.csv"),
    Experiment(
        id="E2", title="训练安全曲线", out_label="E2_training_safety",
        base=_scene(P.scene_conflict), cases=P.base_case(),
        seeds=P.SEEDS_FIVE, methods=P.METHODS["learning"],
        eval_every=P.EVAL_MAIN, train_per_case=True, group_keys=("method",),
        ckpt_mode="validation_3seed",
        log_file="E2_training_safety_log.csv"),
    Experiment(
        id="E3", title="泛化性", out_label="E3_generalization",
        base=_scene(P.scene_generalization),
        cases=P.safe_generalization_specs(False),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_GENERAL,
        train_per_case=False, style="sweep", table_prefix="E3",
        group_keys=("method", "spec_group")),
    Experiment(
        id="E4", title="鲁棒性", out_label="E4_robustness",
        base=_scene(P.scene_robustness),
        cases=P.robustness_cases,
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_GENERAL,
        train_per_case=False, style="sweep", table_prefix="E4",
        group_keys=("method", "spec_group")),
    Experiment(
        id="E5", title="压力边界", out_label="E5_pressure_boundary",
        base=_scene(P.scene_pressure),
        cases=P.safe_pressure_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_GENERAL,
        train_per_case=False, style="sweep", table_prefix="E5",
        group_keys=("method", "spec_group")),
    Experiment(
        id="E6", title="资源消融", out_label="E6_resource_ablation",
        base=_scene(P.scene_conflict),
        cases=P.safe_resource_ablation_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, style="train_sweep", table_prefix="E6",
        group_keys=("config",)),
    Experiment(
        id="E6b", title="机制消融", out_label="E6b_mechanism_ablation",
        base=_scene(P.scene_conflict),
        cases=P.safe_mechanism_ablation_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, group_keys=("config", "method"),
        log_file="E6b_training_safety_log.csv"),
    Experiment(
        id="E7", title="典型日轨迹", out_label="E7_queue_trace",
        base=_scene(P.scene_conflict), cases=P.base_case("E7_trace"),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_MAIN,
        train_per_case=True, include_trace=True,
        trace_file="E7_trace_timeseries.csv", group_keys=("method",)),
    Experiment(
        id="E8", title="运行时分解", out_label="E8_runtime",
        base=_scene(P.scene_conflict), cases=P.base_case("E8_runtime"),
        seeds=P.SEEDS_ONE, methods=P.METHODS["main"], eval_every=P.EVAL_GENERAL,
        train_per_case=True, group_keys=("method",), post=_post_e8),
    Experiment(
        id="E9", title="Lyapunov 参数敏感性",
        out_label="E9_lyapunov_parameter_sensitivity",
        base=_scene(P.scene_conflict),
        cases=P.safe_lyapunov_parameter_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, group_keys=("parameter_name", "config"),
        log_file="E9_training_safety_log.csv"),
    # ---------------- A 系列：组件 / 设计空间 ----------------
    Experiment(
        id="A1", title="HVAC 虚拟储能", out_label="A1_HVAC_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.hvac_variants(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=False, group_keys=("group", "config"),
        log_file="A1_HVAC_training_log.csv", post=_post_a1,
        extra_metrics=_hvac_diag_from_traj),
    Experiment(
        id="A2", title="BES 容量效率", out_label="A2_BES_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.bes_capacity_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=False, style="sweep", table_prefix="A2_bes_capacity"),
    Experiment(
        id="A3", title="EV 车队与渗透率", out_label="A3_EV_FLEET_s2024_300ep",
        base=lambda args: dict(P.scene_normal(), ev_mobility_profile="typed"),
        cases=P.ev_fleet_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=False, style="sweep", table_prefix="A3_ev_fleet",
        extra_metrics=_ev_availability_metrics),
    Experiment(
        id="A4b", title="设计空间可行性", out_label="A4b_DESIGN_SPACE_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.design_space_cases(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, style="train_sweep", table_prefix="A4b_design_space",
        group_keys=("config",)),
    Experiment(
        id="A5", title="RPCD 信号消融", out_label="A5_SIGNAL_s2024_300ep",
        base=_scene(P.scene_normal),
        cases=P.r_signal_definition_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, style="train_sweep", table_prefix="A5_r_signal",
        group_keys=("config",)),
    Experiment(
        id="A6b", title="碳配额×队列权重", out_label="A6b_QUOTA_QUEUE_s2024_300ep",
        base=_scene(P.scene_normal), cases=P.a6b_specs(),
        seeds=P.SEEDS_ONE, methods=RPCD, eval_every=P.EVAL_ABLATION,
        train_per_case=True, style="train_sweep", table_prefix="A6b1_carbon_quota_queue",
        group_keys=("config",)),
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
    methods = list(getattr(args, "methods", None) or exp.methods)
    exp = replace(exp, seeds=tuple(seeds), methods=tuple(methods))
    # 设计表：与历史 results/*_design.csv 同样的扁平结构（每行一条基准配置）
    _save_design(out, exp.id, [dict(experiment=exp.id, seeds=seeds, episodes=getattr(args, "episodes", None) or P.EPISODES,
                                    methods=methods, **_experiment_base(exp, args))])
    if exp.id == "A3":
        _save_mobility(out, exp, args, seeds)
    if getattr(args, "dry_run", False):
        print(f"[{exp.id}] dry-run，设计已保存: {out}")
        return 0

    th = _thresholds(args)
    rows, logs, traces = _execute(exp, args, out, th)
    n = _finish(exp, out, rows, logs, traces, th)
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
