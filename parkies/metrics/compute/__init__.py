# -*- coding: utf-8 -*-
"""指标计算：按指标族拆分，对外保持单一入口。

所有公开名字都在这里 re-export，from parkies.metrics.compute import X 不变。"""
from __future__ import annotations

from parkies.metrics.compute._helpers import (
    _as_list, _finite_mean, _traj_array_means,
    _get, _num, _last,
    _sum_traj, _finite, fnum,
    _parse_vector, _first_available, _stat,
)
from parkies.metrics.compute.constraints import (
    _constraint_values, feasibility_flags,
)
from parkies.metrics.compute.paper import (
    compute_paper_metrics, _vec_corr_components, _ev_soc_completion_from_env,
    _base_summary,
)
from parkies.metrics.compute.safety import (
    eval_reward, violation_fom, safety_margins,
    augment_safe_rl_metrics, safe_rl_summary, add_cumulative_training_columns,
    add_feasible_cost_gap,
)
from parkies.metrics.compute.correction import (
    _correction_parts_from_row, _action_correction_from_row, trace_action_correction,
)
from parkies.metrics.schema import FeasibilityThresholds, PAPER_CORE_KEYS

__all__ = [
    "_as_list",
    "_finite_mean",
    "_traj_array_means",
    "_get",
    "_num",
    "_last",
    "_sum_traj",
    "_finite",
    "fnum",
    "_parse_vector",
    "_first_available",
    "_stat",
    "_constraint_values",
    "feasibility_flags",
    "compute_paper_metrics",
    "_vec_corr_components",
    "_ev_soc_completion_from_env",
    "_base_summary",
    "eval_reward",
    "violation_fom",
    "safety_margins",
    "augment_safe_rl_metrics",
    "safe_rl_summary",
    "add_cumulative_training_columns",
    "add_feasible_cost_gap",
    "_correction_parts_from_row",
    "_action_correction_from_row",
    "trace_action_correction",
    "FeasibilityThresholds",
    "PAPER_CORE_KEYS",
]
