"""用统一约束声明计算单日可行性，缺少配额时单独标识碳约束。"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from parkies.core.constraint_spec import CONSTRAINTS, constraint_values
from parkies.metrics.schema import FeasibilityThresholds


def feasibility_flags(row: Mapping[str, Any],
                      thresholds: Optional[FeasibilityThresholds] = None) -> Dict[str, float]:
    """四类长时约束的可行标志（全库唯一实现）。

    OverallFeasible 是唯一的"是否可行"口径。阈值与场景级容差都来自
    ``ConstraintSpec``，与指标层、守卫目标带同源。
    """
    th = thresholds or FeasibilityThresholds()
    values = constraint_values(row)
    flags = {spec.name: float(values[spec.name] <= spec.threshold(row, th)) for spec in CONSTRAINTS}
    carbon_applicable = float(values["CarbonQuota"] > 0.)
    overall = float(flags["comfort"] * flags["bes_terminal"] * flags["ev_service"]
                    * (flags["carbon"] if carbon_applicable > 0.0 else 1.0))
    return dict(
        ComfortSuccess=flags["comfort"],
        BESSuccess=flags["bes_terminal"],
        EVSuccess=flags["ev_service"],
        CarbonSuccess=flags["carbon"],
        CarbonApplicable=carbon_applicable,
        CarbonQuotaMissing=1.0 - carbon_applicable,
        OverallFeasible=overall,
        UnsafeEpisodeFlag=0.0 if overall >= 0.5 else 1.0,
    )
