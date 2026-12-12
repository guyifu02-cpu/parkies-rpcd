# -*- coding: utf-8 -*-
"""实验框架：结果落盘（CSV/JSON）与按方法分组的统计汇总。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from parkies.core.numeric import vec_str
from parkies.metrics.compute import PAPER_CORE_KEYS
from parkies.core.diagnostics import note_failure


METRIC_KEYS = list(dict.fromkeys(
    list(PAPER_CORE_KEYS) + [
        # legacy lower-case aliases used by older scripts/plotters
        "net_cost", "paper_net_cost", "ele_cost", "carbon_cost", "carbon_trade_cost", "carbon_tax_cost",
        "co2", "carbon_quota", "carbon_excess", "avg_mu_grid", "weighted_mu_grid",
        "carbon_intensity", "renewable_utilization", "curtailment_rate", "renewable_available",
        "renewable_used", "curtailment", "peak", "grid_peak", "grid_valley", "grid_mean", "grid_std",
        "grid_peak_valley", "load_fluctuation_rate", "grid_load_factor", "grid_energy",
        "cv", "comfort_violation", "comfort_violation_hours",
        "bes_ch", "bes_dis", "bes_throughput", "bes_final_soc", "bes_dev", "bes_soc_min",
        "ev_ch", "ev_dis", "ev_throughput", "ev_v2g_ratio", "ev_term", "ev_satisfaction",
        "ev_soc_completion_rate", "ev_terminal_violation", "ev_soc_end", "ev_soc_min",
        "hvac_energy", "hvac_esoc_mean", "hvac_esoc_std",
        "hvac_low_carbon_charge_kwh", "hvac_high_carbon_release_kwh",
        "hvac_low_carbon_charge_ratio", "hvac_high_carbon_release_ratio",
        "hvac_carbon_shift", "hvac_carbon_response_score",
        "hvac_raw_to_coord_correction", "hvac_raw_to_coord_correction_max",
        "hvac_correction_share",
        "MeanGSAOMCorrectionMagnitude", "MaxGSAOMCorrectionMagnitude",
        "GSAOMProjectionActiveRatio",
        "MeanGSAOMCoordFinalViolationFOM", "MaxGSAOMCoordFinalViolationFOM",
        "MeanGSAOMExecutedFinalViolationFOM", "MaxGSAOMExecutedFinalViolationFOM",
        "GSAOMInputCoordActionLast", "GSAOMOutputSafeActionLast",
        "GSAOMDeltaActionLast", "GSAOMActiveConstraintFlagsLast",
        "MeanRawViolationFOM", "MaxRawViolationFOM",
        "MeanCoordViolationFOM", "MaxCoordViolationFOM",
        "MeanExecutedViolationFOM", "MaxExecutedViolationFOM",
        "MeanRawFinalViolationFOM", "MaxRawFinalViolationFOM",
        "MeanCoordFinalViolationFOM", "MaxCoordFinalViolationFOM",
        "MeanExecutedFinalViolationFOM", "MaxExecutedFinalViolationFOM",
        "MeanRawPathViolationFOM", "MaxRawPathViolationFOM",
        "MeanCoordPathViolationFOM", "MaxCoordPathViolationFOM",
        "MeanExecutedPathViolationFOM", "MaxExecutedPathViolationFOM",
        "RawUnsafeStepRate", "CoordUnsafeStepRate", "ExecutedUnsafeStepRate",
        "RawFinalUnsafeStepRate", "CoordFinalUnsafeStepRate", "ExecutedFinalUnsafeStepRate",
        "RawPathUnsafeStepRate", "CoordPathUnsafeStepRate", "ExecutedPathUnsafeStepRate",
        "ProjectionActiveRatio",
        "GSAOMEVGuardActiveRate", "GSAOMEVGuardTriggerRate",
        "EVGuardChargeAddKWh", "EVGuardDischargeTrimKWh",
        "EVGuardRequiredChargeKWhByType", "EVGuardTriggeredByType",
        "GSAOMBESGuardActiveRate", "GSAOMBESGuardTriggerRate",
        "BESGuardChargeAddKWh", "BESGuardChargeTrimKWh",
        "BESGuardDischargeAddKWh", "BESGuardDischargeTrimKWh",
        "BESGuardRequiredChargeKWh", "BESGuardRequiredDischargeKWh",
        "GSAOMHVACGuardActiveRate", "GSAOMHVACGuardTriggerRate",
        "HVACGuardCorrectionKWh", "HVACGuardCorrectionMeanKW",
        "RawActiveConstraintFlagsLast", "CoordActiveConstraintFlagsLast", "ExecutedActiveConstraintFlagsLast",
        "RawFinalActiveConstraintFlagsLast", "CoordFinalActiveConstraintFlagsLast", "ExecutedFinalActiveConstraintFlagsLast",
        "RawPathActiveConstraintFlagsLast", "CoordPathActiveConstraintFlagsLast", "ExecutedPathActiveConstraintFlagsLast",
        "CarbonGuardPathStrictRate", "CarbonGuardModeLast",
        "q_carbon_mean", "q_carbon_max", "q_carbon_final",
        "q_bes_mean", "q_bes_max", "q_bes_final",
        "q_ev_deadline_mean", "q_ev_deadline_max", "q_ev_deadline_final",
        "q_hvac_mean", "q_hvac_max", "q_hvac_final",
        "queue_backlog_mean_total", "queue_backlog_max_total", "queue_backlog_final_total",
        "ev_low_carbon_charge_ratio", "bes_low_carbon_charge_ratio", "storage_low_carbon_charge_ratio",
        "ev_avoided_emission", "bes_avoided_emission", "ges_avoided_emission_total",
        "paper_score", "score", "decision_time_ms", "time",
        "carbon_tax", "ev_carbon", "load_factor", "ren", "ren_curtail",
        "v2g_credit", "evsat", "ev_net", "bes_net", "bes_end", "bes_min",
        "q_carbon_end", "q_bes_end", "q_peak_end", "total_queue_backlog",
    ]
))

TRACE_KEYS = [
    "t", "price", "grid_buy", "pv", "wt", "mu_grid", "cum_emission",
    "ele_cost", "carbon_cost", "carbon_tax", "r_ev_carbon", "reward",
    "hvac_total", "comfort_violation", "soc", "bes_ch", "bes_dis",
    "ev_ch", "ev_dis", "ev_terminal_violation", "ev_safety_violation",
    "q_carbon", "q_bes", "q_peak", "ev_soc_end", "ev_soc_min",
    "ren_absorb", "ren_curtail", "d_coupled",
]

def write_rows_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    if fieldnames is None:
        keys: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    else:
        # 显式传入的列名可能含重复：历史上 E1_by_seed.csv 因此出现重复表头
        # （EV_Throughput 两次），严格 CSV 读取器会直接报错。这里按原顺序去重。
        seen: set = set()
        uniq: List[str] = []
        for c in fieldnames:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        fieldnames = uniq
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def summarize_mean_std(rows: Sequence[Dict[str, Any]], group_key: str = "method") -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r.get(group_key, "")), []).append(r)
    out: List[Dict[str, Any]] = []
    for g, rs in groups.items():
        item: Dict[str, Any] = {group_key: g, "n": len(rs)}
        for k in METRIC_KEYS:
            vals = []
            for r in rs:
                try:
                    vals.append(float(r[k]))
                except Exception:
                    note_failure(None, "framework.io.summarize_mean_std")
                    pass
            if vals:
                item[f"{k}_mean"] = round(float(np.mean(vals)), 4)
                item[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        out.append(item)
    return out

def _parse_float_list(x: Any) -> List[float]:
    if x is None:
        return []
    if isinstance(x, (list, tuple, np.ndarray)):
        return [float(v) for v in x]
    try:
        return [float(v) for v in str(x).split(",") if str(v).strip() != ""]
    except Exception:
        return []

def _vec_str(values: Any, ndigits: int = 8) -> str:
    """Stable vector string for raw/action diagnostics.

    唯一实现是 core.numeric.vec_str；这里只做转发，保留名字是为了
    framework/evaluate.py 与 framework/train.py 的既有调用。
    """
    return vec_str(values, ndigits=ndigits)

def _safe_mean(vals: Sequence[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else 0.0

def _metric_value(metrics: Dict[str, Any], *keys: str, default: float = 0.0) -> float:
    """Read a metric from mixed CamelCase/lower-case dictionaries."""
    for k in keys:
        if k in metrics:
            try:
                v = float(metrics.get(k))
                if np.isfinite(v):
                    return v
            except Exception:
                note_failure(None, "framework.io._metric_value")
                pass
    return float(default)
