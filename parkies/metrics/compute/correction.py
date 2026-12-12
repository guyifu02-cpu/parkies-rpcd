# -*- coding: utf-8 -*-
from __future__ import annotations

"""动作修正量：raw -> coord -> safe 三层的 L1 距离与投影能量。"""

import math
import numpy as np
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from parkies.metrics.schema import FeasibilityThresholds
from parkies.metrics.compute._helpers import _first_available, _parse_vector, fnum


def _correction_parts_from_row(row: Mapping[str, Any]) -> Dict[str, float]:
    """Hu-style action-safety diagnostics for actor -> coordinator -> safety layers."""
    actor = _parse_vector(_first_available(row, "actor_action", "raw_action", "pre_coord_action", default=None))
    coord = _parse_vector(_first_available(row, "coord_action", "coordinator_action", "post_coord_action", default=None))
    safe = _parse_vector(_first_available(row, "safe_action", "executed_action", "action", default=None))

    raw_to_coord = fnum(row, "RawToCoordCorrection", "raw_to_coord_correction", default=float("nan"))
    coord_to_safe = fnum(row, "CoordToSafeCorrection", "coord_to_safe_correction", default=float("nan"))
    if not math.isfinite(raw_to_coord):
        raw_to_coord = float(np.sum(np.abs(np.asarray(actor) - np.asarray(coord)))) if actor and coord and len(actor) == len(coord) else 0.0
    if not math.isfinite(coord_to_safe):
        coord_to_safe = float(np.sum(np.abs(np.asarray(coord) - np.asarray(safe)))) if coord and safe and len(coord) == len(safe) else 0.0
    return dict(RawToCoordCorrection=float(raw_to_coord), CoordToSafeCorrection=float(coord_to_safe))


def _action_correction_from_row(row: Mapping[str, Any]) -> Tuple[float, float, float]:
    """Return (magnitude, rate, safety_projection_distance) for one row.

    Supported sources, in order:
    - explicit ActionCorrectionMagnitude / RawActionCorrection / SafetyProjectionDistance;
    - raw/executed action vectors if exported;
    - action_projection_energy / LongTermProjectionEnergy aliases from paper_metrics.
    """
    explicit = fnum(row, "ActionCorrectionMagnitude", "RawActionCorrection", "action_correction", default=float("nan"))
    if math.isfinite(explicit):
        mag = explicit
    else:
        raw = _parse_vector(_first_available(row, "raw_action", "actor_action", "pre_safe_action", default=None))
        exe = _parse_vector(_first_available(row, "executed_action", "safe_action", "action", default=None))
        if raw and exe and len(raw) == len(exe):
            mag = float(np.sum(np.abs(np.asarray(raw, dtype=float) - np.asarray(exe, dtype=float))))
        else:
            mag = fnum(row, "ActionProjectionEnergy", "LongTermProjectionEnergy", "ProjectedActionEnergy", default=0.0)
    proj = fnum(row, "SafetyProjectionDistance", "ActionProjectionEnergy", default=mag)
    rate = fnum(row, "CorrectionRate", "ProjectedActionRatio", default=1.0 if mag > 1e-9 else 0.0)
    return float(mag), float(rate), float(proj)


# 逐步行通常只带部分约束字段；这里按"行内实际存在的字段"分别统计可行率，
# 避免把缺失字段当成 0 违约而静默判成"整体可行"。
_STEP_COMFORT_KEYS = ("ComfortViolation", "comfort_violation", "cv")
_STEP_BES_KEYS = ("BES_FinalSOCDev", "bes_soc_dev", "bes_dev")


def _step_value(row: Mapping[str, Any], keys: Sequence[str]) -> Tuple[bool, float]:
    """取逐步行某一约束族的 (available, value)；字段缺失或非有限值视为不可得。"""
    for k in keys:
        if k not in row:
            continue
        v = fnum(row, k, default=float("nan"))
        if math.isfinite(v):
            return True, float(v)
    return False, float("nan")


def trace_action_correction(trace_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """逐步修正量与逐步可行率（按逐步行实际可得的约束字段分别统计）。

    可行率口径：
    - ComfortStepFeasibleRate：逐步行中舒适未越限的比例，阈值取
      FeasibilityThresholds().comfort_violation；无舒适字段时为 NaN。
    - BESStepFeasibleRate：逐步行中存在 BES 偏差字段时的可行比例；
      无该字段时为 NaN。
    - FeasibleStepRate：所有可得约束同时满足的逐步可行率；
      FeasibleStepRateScope 显式写出该数值覆盖了哪些约束
      （"comfort" / "comfort+bes" / "none"）。
      若逐步行完全没有舒适字段，则返回 0.0（不再静默当成"全可行"）。
    """
    th = FeasibilityThresholds()
    mags: List[float] = []
    rates: List[float] = []
    projs: List[float] = []
    raw_to_coord_vals: List[float] = []
    coord_to_safe_vals: List[float] = []
    comfort_rows = 0
    comfort_ok_rows = 0
    bes_rows = 0
    bes_ok_rows = 0
    informative_rows = 0
    feasible_steps = 0
    for r in trace_rows:
        mag, rate, proj = _action_correction_from_row(r)
        mags.append(mag)
        rates.append(rate)
        projs.append(proj)
        parts = _correction_parts_from_row(r)
        raw_to_coord_vals.append(parts["RawToCoordCorrection"])
        coord_to_safe_vals.append(parts["CoordToSafeCorrection"])
        # 逐步行往往只有部分约束字段：只按行内实际可得的字段判定。
        has_c, c_val = _step_value(r, _STEP_COMFORT_KEYS)
        has_b, b_val = _step_value(r, _STEP_BES_KEYS)
        row_ok = True
        has_any = False
        if has_c:
            has_any = True
            comfort_rows += 1
            row_ok = row_ok and (c_val <= th.comfort_violation)
            if c_val <= th.comfort_violation:
                comfort_ok_rows += 1
        if has_b:
            has_any = True
            bes_rows += 1
            row_ok = row_ok and (b_val <= th.bes_final_soc_dev)
            if b_val <= th.bes_final_soc_dev:
                bes_ok_rows += 1
        if has_any:
            informative_rows += 1
            if row_ok:
                feasible_steps += 1
    if comfort_rows == 0:
        # 没有任何舒适字段可判定：不能默认"全可行"。
        feasible_rate = 0.0
    else:
        feasible_rate = float(feasible_steps / informative_rows) if informative_rows else 0.0
    scope_parts: List[str] = []
    if comfort_rows > 0:
        scope_parts.append("comfort")
    if bes_rows > 0:
        scope_parts.append("bes")
    scope = "+".join(scope_parts) if scope_parts else "none"
    comfort_rate = float(comfort_ok_rows / comfort_rows) if comfort_rows else float("nan")
    bes_rate = float(bes_ok_rows / bes_rows) if bes_rows else float("nan")
    return dict(
        ActionCorrectionMagnitude=float(np.mean(mags)) if mags else 0.0,
        ActionCorrectionMax=float(np.max(mags)) if mags else 0.0,
        CorrectionRate=float(np.mean(rates)) if rates else 0.0,
        SafetyProjectionDistance=float(np.mean(projs)) if projs else 0.0,
        RawToCoordCorrection=float(np.mean(raw_to_coord_vals)) if raw_to_coord_vals else 0.0,
        CoordToSafeCorrection=float(np.mean(coord_to_safe_vals)) if coord_to_safe_vals else 0.0,
        FeasibleStepRate=feasible_rate,
        ComfortStepFeasibleRate=comfort_rate,
        BESStepFeasibleRate=bes_rate,
        FeasibleStepRateScope=scope,
    )
