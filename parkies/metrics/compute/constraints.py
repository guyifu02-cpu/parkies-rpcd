# -*- coding: utf-8 -*-
from __future__ import annotations

"""约束取值与可行性标志：被 paper / safety / correction 共用的原语。

四类约束的口径、阈值与列名统一定义在 ``parkies.core.constraint_spec``，
本模块只负责把它们作用到指标行上——不再各自重写一遍表达式。
"""

from typing import Any, Dict, Mapping, Optional

from parkies.core.constraint_spec import CONSTRAINTS, constraint_values, measure_carbon
from parkies.metrics.compute._helpers import fnum
from parkies.metrics.schema import FeasibilityThresholds


def _constraint_values(row: Mapping[str, Any]) -> Dict[str, float]:
    """取出四类约束量（保留历史列名别名）。"""
    vals = constraint_values(row)
    return dict(
        ComfortViolation=vals["comfort"],
        BES_FinalSOCDev=vals["bes_terminal"],
        EV_TerminalGap=vals["ev_service"],
        CO2=vals["CO2"],
        CarbonQuota=vals["CarbonQuota"],
        CarbonExcess=vals["carbon"],
    )


def feasibility_flags(row: Mapping[str, Any],
                      thresholds: Optional[FeasibilityThresholds] = None) -> Dict[str, float]:
    """四类长时约束的可行标志（全库唯一实现）。

    OverallFeasible 是唯一的"是否可行"口径。阈值与场景级容差都来自
    ``ConstraintSpec``，与指标层、守卫目标带同源。
    """
    th = thresholds or FeasibilityThresholds()
    co2 = fnum(row, "CO2", "co2", default=0.0)
    quota = fnum(row, "CarbonQuota", "carbon_quota", default=0.0)
    flags = {}
    for spec in CONSTRAINTS:
        val = spec.value(row)
        if spec.name == "carbon" and "CarbonExcess" not in row and "carbon_excess" not in row:
            val = measure_carbon(co2, quota)
        flags[spec.name] = 1.0 if val <= spec.threshold(row, th) else 0.0

    carbon_applicable = 1.0 if quota > 0.0 else 0.0
    overall = float(flags["comfort"] * flags["bes_terminal"] * flags["ev_service"]
                    * (flags["carbon"] if carbon_applicable > 0.0 else 1.0))
    return dict(
        ComfortSuccess=flags["comfort"],
        BESSuccess=flags["bes_terminal"],
        EVSuccess=flags["ev_service"],
        CarbonSuccess=flags["carbon"],
        CarbonApplicable=carbon_applicable,
        CarbonQuotaMissing=0.0 if quota > 0.0 else 1.0,
        OverallFeasible=overall,
        UnsafeEpisodeFlag=0.0 if overall >= 0.5 else 1.0,
    )
