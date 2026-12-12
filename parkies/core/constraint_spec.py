# -*- coding: utf-8 -*-
"""四类长时约束的唯一声明。

设计原则
--------
同一个约束只在这里定义一次：口径（measure）、判定阈值（threshold）、
奖励系数（reward_weight）、队列字段（queue_field）。指标层、可行性判定、
奖励合成、队列更新与守卫目标全部从这份声明取，避免"同一物理量在多处
各算一遍"——那正是 P0-1（BES 按 init 测、机制按 ref 推）这类缺陷的根因。

对外接口
--------
* ``CONSTRAINTS``：四个 ``ConstraintSpec`` 的有序元组。
* ``constraint_values(row)``：从指标行取出四个约束量（带历史别名兼容）。
* ``feasibility_flags(row, thresholds)``：四类可行标志 + OverallFeasible。
* ``measure_bes_terminal(soc, cfg)`` 等：实时口径（阶段内部使用），
  与指标层共用同一表达式。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

from parkies.core.diagnostics import note_failure


def _num(row: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    """按顺序取第一个存在且可解析的键（历史别名兼容）。"""
    for k in keys:
        v = row.get(k)
        if v is None or v == "":
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return float(default)


@dataclass(frozen=True)
class ConstraintSpec:
    """一个长时约束的完整声明。"""

    name: str                      # 规范名
    label: str                     # 中文名（日志/文档用）
    column: str                    # 指标列名（唯一真源）
    aliases: tuple                 # 历史别名（仅兼容旧结果表）
    threshold_field: str           # FeasibilityThresholds 上的字段名
    queue_field: str               # LyapunovQueues 上的队列字段
    reward_weight: str = ""        # 可选的直接惩罚权重字段（无则仅经队列漂移进入奖励）
    scene_tolerance: tuple = ()    # 行级场景容差列（优先于全局阈值）

    def value(self, row: Mapping[str, Any]) -> float:
        return _num(row, self.column, *self.aliases, default=0.0)

    def threshold(self, row: Mapping[str, Any], thresholds: Any) -> float:
        """阈值：行级场景容差优先，否则取全局阈值。"""
        base = float(getattr(thresholds, self.threshold_field))
        for key in self.scene_tolerance:
            tol = _num(row, key, *self.scene_tolerance, default=0.0)
            if tol > 0.0:
                return tol
        return base

    def weight(self, cfg: Any) -> float:
        """直接惩罚权重；未声明则返回 0（该约束只经队列漂移进入奖励）。"""
        if not self.reward_weight:
            return 0.0
        return float(getattr(cfg, self.reward_weight, 0.0))


CONSTRAINTS: tuple[ConstraintSpec, ...] = (
    ConstraintSpec(
        name="comfort",
        label="舒适度",
        column="ComfortViolation",
        aliases=("comfort_violation", "cv"),
        threshold_field="comfort_violation",
        queue_field="comfort",
    ),
    ConstraintSpec(
        name="bes_terminal",
        label="BES 终端恢复",
        column="BES_FinalSOCDev",
        aliases=("bes_dev", "BESDev"),
        threshold_field="bes_final_soc_dev",
        queue_field="bes",
        scene_tolerance=("BESRecoveryTolerance", "bes_recovery_tolerance"),
    ),
    ConstraintSpec(
        name="ev_service",
        label="EV 离站服务",
        column="EV_TerminalGap",
        aliases=("ev_term", "EVGap", "EV_TerminalViolation"),
        threshold_field="ev_terminal_gap",
        queue_field="ev_deadline",
    ),
    ConstraintSpec(
        name="carbon",
        label="碳预算",
        column="CarbonExcess",
        aliases=("carbon_excess",),
        threshold_field="carbon_excess",
        queue_field="carbon",
    ),
)

SPEC_BY_NAME = {spec.name: spec for spec in CONSTRAINTS}


# ---------------------------------------------------------------------------
# 实时口径：阶段内部与指标层共用的唯一表达式
# ---------------------------------------------------------------------------
def measure_comfort(temp, cfg) -> float:
    """舒适违反：超出工作时段温度带的度数之和（°C）。"""
    import numpy as np

    t_min = np.maximum(np.asarray(cfg.temp_min_work, dtype=float),
                       np.asarray(cfg.temp_min_off, dtype=float))
    t_max = np.minimum(np.asarray(cfg.temp_max_work, dtype=float),
                       np.asarray(cfg.temp_max_off, dtype=float))
    t = np.asarray(temp, dtype=float)
    return float(np.sum(np.maximum(t_min - t, 0.0) + np.maximum(t - t_max, 0.0)))


def step_comfort_violation(temp, t_min, t_max) -> float:
    """单步舒适违反：温度超出 [t_min, t_max] 的度数（与指标层同一表达式）。"""
    import numpy as np

    t = np.asarray(temp, dtype=float)
    lo = np.asarray(t_min, dtype=float)
    hi = np.asarray(t_max, dtype=float)
    return np.maximum(lo - t, 0.0) + np.maximum(t - hi, 0.0)


def measure_bes_terminal(soc_end: float, cfg) -> float:
    """BES 终端偏差：相对 **参考 SOC**（不是初始 SOC）度量。"""
    return abs(float(soc_end) - float(cfg.bes_soc_ref))


def measure_ev_service(departure_gap: float) -> float:
    """EV 离站缺口：离站时未满足的服务能量（kWh）。"""
    return max(0.0, float(departure_gap))


def measure_carbon(co2: float, quota: float) -> float:
    """碳超额：排放减配额；配额缺失时返回 0（等价于不适用）。"""
    if float(quota) <= 0.0:
        return 0.0
    return float(co2) - float(quota)


def constraint_values(row: Mapping[str, Any]) -> Dict[str, float]:
    """从指标行取出四个约束量（保留历史别名）。"""
    vals = {spec.name: spec.value(row) for spec in CONSTRAINTS}
    co2 = _num(row, "CO2", "co2", default=0.0)
    quota = _num(row, "CarbonQuota", "carbon_quota", default=0.0)
    if "carbon_excess" not in row and "CarbonExcess" not in row:
        vals["carbon"] = measure_carbon(co2, quota)
    vals["CO2"] = co2
    vals["CarbonQuota"] = quota
    return vals

# ---------------------------------------------------------------------------
# 消费点索引：奖励与队列的"物理更新律"无法合并成同一个循环（四类约束的
# 更新律结构不同），但每个消费点都在代码里用 ``# [spec:<name>]`` 标注，
# 并由测试 ``test_spec_markers_cover_all_consumers`` 保证不漏不漂。
# ---------------------------------------------------------------------------
SITE_MAP = {
    "comfort": {
        "queue": "model/constraints/queues.py ④ HVAC 舒适队列",
        "reward": "model/phases.py _phase_12 的 fn = mean(cv)/comfort_scale",
        "guard": "model/constraints/safety.py project_hvac",
        "metric": "metrics/compute/constraints.py ComfortViolation",
    },
    "bes_terminal": {
        "queue": "model/constraints/queues.py ② BES 恢复队列",
        "reward": "model/phases.py _phase_12 的 obj += 2.0 * st.bes_terminal_dev",
        "guard": "model/constraints/safety.py project_bes",
        "metric": "metrics/compute/constraints.py BES_FinalSOCDev",
    },
    "ev_service": {
        "queue": "model/constraints/queues.py ③ EV 截止服务队列",
        "reward": "model/phases.py _phase_12 的 c_terminal * terminal_gap / ev_deadline_cost",
        "guard": "model/constraints/safety.py project_ev",
        "metric": "metrics/compute/constraints.py EV_TerminalGap",
    },
    "carbon": {
        "queue": "model/constraints/queues.py ① 碳预算队列",
        "reward": "model/phases.py _phase_12 的 st.carbon_obj",
        "guard": "model/constraints/safety.py project_carbon",
        "metric": "metrics/compute/constraints.py CarbonExcess",
    },
}

