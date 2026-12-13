"""训练曲线与检查点选型共用的归一化约束违反量。"""
from typing import Any, Mapping, Optional
from parkies.metrics.schema import FeasibilityThresholds
from parkies.core.constraint_spec import CONSTRAINTS, constraint_values


def violation_fom(row: Mapping[str, Any], thresholds: Optional[FeasibilityThresholds] = None) -> float:
    """四类约束违反量的归一化总和：只反映量级，不决定成功标志。"""
    thresholds = thresholds or FeasibilityThresholds()
    values = constraint_values(row)
    scales = dict(comfort=thresholds.cv_scale, bes_terminal=thresholds.bes_scale,
                  ev_service=thresholds.ev_scale, carbon=thresholds.carbon_scale)
    return float(sum(max(0., values[spec.name] - spec.threshold(row, thresholds)) / max(scales[spec.name], 1e-9)
                     for spec in CONSTRAINTS))
