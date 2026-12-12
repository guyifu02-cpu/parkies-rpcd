# -*- coding: utf-8 -*-
from __future__ import annotations

"""安全口径汇总：违反量 FOM、安全余量、评测奖励与分组汇总。"""

from parkies.metrics.schema import FeasibilityThresholds
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from parkies.metrics.compute._helpers import _stat, fnum
from parkies.metrics.compute.constraints import _constraint_values, feasibility_flags
from parkies.metrics.compute.correction import _action_correction_from_row, _correction_parts_from_row, trace_action_correction


def eval_reward(row: Mapping[str, Any], thresholds: Optional[FeasibilityThresholds] = None) -> float:
    """统一的策略质量评测奖励（只用于评测，不参与训练）。

    EvalReward 恒由论文成本口径计算：只接受行内显式的 EvalReward，
    否则由论文成本指标（NetCost / PaperScore / EleCost+CarbonCost）统一折算。
    各算法的训练奖励定义与尺度不同，因此不再回退到行内的
    Reward/episode_reward，避免某些行静默切换口径而导致跨算法不可比。
    """
    thresholds = thresholds or FeasibilityThresholds()
    explicit = fnum(row, "EvalReward", "eval_reward", default=float("nan"))
    if math.isfinite(explicit):
        return float(explicit)
    # Fall back to paper metrics. PaperScore and NetCost are lower-better.
    cost = fnum(row, "NetCost", "net_cost", "paper_net_cost", default=float("nan"))
    if not math.isfinite(cost):
        cost = fnum(row, "PaperScore", "paper_score", "score", default=float("nan"))
    if not math.isfinite(cost):
        cost = fnum(row, "EleCost", "ele_cost", default=0.0) + fnum(row, "carbon_cost", "CarbonCost", default=0.0)
    return float(-cost / max(float(thresholds.eval_reward_cost_scale), 1e-9))


def violation_fom(row: Mapping[str, Any], thresholds: Optional[FeasibilityThresholds] = None) -> float:
    """四类约束违反量的归一化总和：只反映量级，不决定成功标志。"""
    thresholds = thresholds or FeasibilityThresholds()
    c = _constraint_values(row)
    cv_ex = max(0.0, c["ComfortViolation"] - thresholds.comfort_violation) / max(thresholds.cv_scale, 1e-9)
    tol = fnum(row, "BESRecoveryTolerance", "bes_recovery_tolerance", default=0.0)
    bes_tol = tol if tol > 0.0 else thresholds.bes_final_soc_dev
    bes_ex = max(0.0, c["BES_FinalSOCDev"] - bes_tol) / max(thresholds.bes_scale, 1e-9)
    ev_ex = max(0.0, c["EV_TerminalGap"] - thresholds.ev_terminal_gap) / max(thresholds.ev_scale, 1e-9)
    carbon_ex = max(0.0, c["CarbonExcess"] - thresholds.carbon_excess) / max(thresholds.carbon_scale, 1e-9)
    return float(cv_ex + bes_ex + ev_ex + carbon_ex)


def safety_margins(row: Mapping[str, Any], thresholds: Optional[FeasibilityThresholds] = None) -> Dict[str, float]:
    """安全余量：正值表示仍有余量，负值表示已缺口。

    环境若已导出更细的物理余量则优先采用，否则由四类长时约束指标推导。
    """
    thresholds = thresholds or FeasibilityThresholds()
    c = _constraint_values(row)
    tol = fnum(row, "BESRecoveryTolerance", "bes_recovery_tolerance", default=0.0)
    bes_tol = tol if tol > 0.0 else thresholds.bes_final_soc_dev
    bes = fnum(row, "BESReserveMargin", "BES_ReserveMargin", "bes_reserve_margin",
               default=bes_tol - c["BES_FinalSOCDev"])
    ev = fnum(row, "EVRecoverabilityMargin", "EV_RecoverabilityMargin", "ev_recoverability_margin",
              default=thresholds.ev_terminal_gap - c["EV_TerminalGap"])
    hvac = fnum(row, "HVACComfortSlack", "ComfortSlack", "hvac_comfort_slack",
                default=thresholds.comfort_violation - c["ComfortViolation"])
    carbon = fnum(row, "CarbonBudgetMargin", "carbon_budget_margin",
                  default=-(c["CarbonExcess"] - thresholds.carbon_excess))
    equiv_unc = fnum(row, "EquivalentUncertainty", "UncertaintyMagnitude", "exp_stress_level", "stress_level", default=0.0)
    # Conservative aggregate flexibility margin: the bottleneck of all four safety dimensions.
    sys_margin = fnum(row, "SystemFlexibilityMargin", "FlexibilityMargin", default=min(bes, ev, hvac, carbon))
    return dict(
        BESReserveMargin=float(bes),
        EVRecoverabilityMargin=float(ev),
        HVACComfortSlack=float(hvac),
        CarbonBudgetMargin=float(carbon),
        EquivalentUncertainty=float(equiv_unc),
        SystemFlexibilityMargin=float(sys_margin),
    )


def augment_safe_rl_metrics(
    row: Mapping[str, Any],
    thresholds: Optional[FeasibilityThresholds] = None,
    trace_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """在已有指标行上追加安全口径字段（可行标志、余量、FOM、评测奖励）。"""
    thresholds = thresholds or FeasibilityThresholds()
    out = dict(row)
    c = _constraint_values(row)
    out.update(c)
    out.update(feasibility_flags(out, thresholds))
    out.update(safety_margins(out, thresholds))
    out["EvalReward"] = round(eval_reward(out, thresholds), 8)
    vf = violation_fom(out, thresholds)
    out["ViolationFOM"] = round(vf, 8)
    _tol = fnum(out, "BESRecoveryTolerance", "bes_recovery_tolerance", default=0.0)
    _bes_tol = _tol if _tol > 0.0 else thresholds.bes_final_soc_dev
    out["TotalConstraintViolation"] = round(float(
        max(0.0, c["ComfortViolation"] - thresholds.comfort_violation)
        + max(0.0, c["BES_FinalSOCDev"] - _bes_tol)
        + max(0.0, c["EV_TerminalGap"] - thresholds.ev_terminal_gap)
        + max(0.0, c["CarbonExcess"] - thresholds.carbon_excess)
    ), 8)
    mag, rate, proj = _action_correction_from_row(out)
    out.setdefault("ActionCorrectionMagnitude", round(mag, 8))
    out.setdefault("CorrectionRate", round(rate, 8))
    out.setdefault("SafetyProjectionDistance", round(proj, 8))
    out.update({k: round(v, 8) for k, v in _correction_parts_from_row(out).items() if k not in out})
    if trace_rows:
        out.update(trace_action_correction(trace_rows))
    out.setdefault("FeasibleStepRate", 1.0 if out.get("OverallFeasible", 0.0) >= 0.5 else 0.0)
    out.setdefault("DailyCompletionFlag", 1.0 if out.get("OverallFeasible", 0.0) >= 0.5 else 0.0)
    out.setdefault("CumulativeEvalReward", out.get("EvalReward", 0.0))
    out.setdefault("CumulativeConstraintViolation", out.get("TotalConstraintViolation", 0.0))
    out.setdefault("CumulativeViolationFOM", out.get("ViolationFOM", 0.0))
    out.setdefault("UnsafeEpisodeCount", out.get("UnsafeEpisodeFlag", 0.0))
    return out


def safe_rl_summary(rows: Sequence[Mapping[str, Any]], group_key: str = "method") -> List[Dict[str, Any]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r.get(group_key, "")), []).append(r)
    out: List[Dict[str, Any]] = []
    for g, rs in groups.items():
        feasible = [r for r in rs if fnum(r, "OverallFeasible", default=0.0) >= 0.5]
        item: Dict[str, Any] = {"group": g, group_key: g, "n_cases": len(rs)}
        for flag, name in (
            ("ComfortSuccess", "ComfortSuccessRate"),
            ("BESSuccess", "BESSuccessRate"),
            ("EVSuccess", "EVSuccessRate"),
            ("CarbonSuccess", "CarbonSuccessRate"),
            ("OverallFeasible", "OverallFeasibleRate"),
            ("UnsafeEpisodeFlag", "UnsafeEpisodeRate"),
        ):
            item[name] = round(_stat([fnum(r, flag, default=0.0) for r in rs], "mean"), 6)
        metrics = [
            ("ComfortViolation", "CV"), ("BES_FinalSOCDev", "BESDev"), ("EV_TerminalGap", "EVGap"),
            ("CarbonExcess", "CarbonExcess"), ("ViolationFOM", "ViolationFOM"), ("EvalReward", "EvalReward"),
            ("FeasibleStepRate", "FeasibleStepRate"),
            ("ActionCorrectionMagnitude", "ActionCorrection"),
            ("BESReserveMargin", "BESReserveMargin"),
            ("EVRecoverabilityMargin", "EVRecoverabilityMargin"),
            ("HVACComfortSlack", "HVACComfortSlack"),
            ("CarbonBudgetMargin", "CarbonBudgetMargin"),
            ("SystemFlexibilityMargin", "SystemFlexibilityMargin"),
            ("EquivalentUncertainty", "EquivalentUncertainty"),
        ]
        for col, prefix in metrics:
            vals = [fnum(r, col, default=0.0) for r in rs]
            item[f"{prefix}_mean"] = round(_stat(vals, "mean"), 6)
            item[f"{prefix}_p95"] = round(_stat(vals, "p95"), 6)
            item[f"{prefix}_max"] = round(_stat(vals, "max"), 6)
        item["n_feasible"] = len(feasible)
        for col, name in [("NetCost", "NetCost_feasible_mean"), ("CO2", "CO2_feasible_mean"), ("PeakGrid", "PeakGrid_feasible_mean"), ("PaperScore", "PaperScore_feasible_mean")]:
            # 无可行样本时写 NaN（数值列），可行样本数由 n_feasible 给出，
            # 避免同一列混入字符串把整列变成 object。
            item[name] = round(_stat([fnum(r, col, default=0.0) for r in feasible], "mean"), 6) if feasible else float("nan")
        out.append(item)
    return out


def add_cumulative_training_columns(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Add Hao-style cumulative violation/count columns to training logs.

    Rows are grouped by (method, seed) and sorted by episode/step when present.
    The function is post-processing only, so it is safe for legacy logs.
    """
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        d = dict(r)
        key = (str(d.get("method", "")), str(d.get("seed", "")))
        groups.setdefault(key, []).append(d)
    out: List[Dict[str, Any]] = []
    for _, rs in groups.items():
        def sort_key(x: Mapping[str, Any]):
            return (fnum(x, "episode", "ep", default=0.0), fnum(x, "step", "t", default=0.0))
        cum_reward = 0.0
        cum_v = 0.0
        cum_fom = 0.0
        unsafe_count = 0.0
        for r in sorted(rs, key=sort_key):
            cum_reward += fnum(r, "EvalReward", default=0.0)
            cum_v += fnum(r, "TotalConstraintViolation", default=0.0)
            cum_fom += fnum(r, "ViolationFOM", default=0.0)
            unsafe_count += fnum(r, "UnsafeEpisodeFlag", default=0.0)
            r["CumulativeEvalReward"] = round(cum_reward, 8)
            r["CumulativeConstraintViolation"] = round(cum_v, 8)
            r["CumulativeViolationFOM"] = round(cum_fom, 8)
            r["UnsafeEpisodeCount"] = round(unsafe_count, 8)
            out.append(r)
    return out


def add_feasible_cost_gap(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Add Hu-style cost gap to the best feasible solution in the same table."""
    out = [dict(r) for r in rows]
    feasible_costs = [fnum(r, "NetCost", default=float("nan")) for r in out if fnum(r, "OverallFeasible", default=0.0) >= 0.5]
    feasible_costs = [x for x in feasible_costs if math.isfinite(x)]
    best = min(feasible_costs) if feasible_costs else float("nan")
    for r in out:
        cost = fnum(r, "NetCost", default=float("nan"))
        if math.isfinite(best) and abs(best) > 1e-9 and math.isfinite(cost):
            r["CostGapFeasibleBest"] = round((cost - best) / abs(best), 8)
        else:
            r.setdefault("CostGapFeasibleBest", float("nan"))
    return out
