"""办公园区制冷。电功率为正，温度按每个控制时段末的舒适带考核。

保留 V2 的一阶 RC + COP 结构：
    T[t+1] = a*T[t] + gain[t] - b*P[t]
    a = exp(-dt / time_constant) = thermal_a^dt
    b = (1 - a) * cop / conductance = ((1 - a^dt) / (1 - a)) * hvac_b,  a = thermal_a
    gain[t] = (1 - a) * outdoor[t] + c_int(dt) * internal[t]
    c_int(dt) = ((1 - a^dt) / (1 - a)) * internal_gain_b
其中 thermal_a、hvac_b、internal_gain_b 为论文 BuildingConfig 标定值，
conductance = cop*(1-thermal_a)/hvac_b、time_constant = -1/ln(thermal_a)，
使 V2 与论文热模型（parkies/model/resources/hvac.py::free_temperature，thermal_chi=-1）
在相同室外温度、内热源与分配功率下逐步等价。

论文参数（parkies/model/config/plant.py，按楼群 0..2）：
    thermal_a=(0.90,0.88,0.91), hvac_b=(0.032,0.030,0.034),
    hvac_p_max=(85,95,75) kW, internal_gain_b=(0.012,0.015,0.010)，
    temp_init=(25.2,25.6,24.9), 工作时段 8-18 时 internal=1.0，其余 0.25，
    舒适带 工作 (23.0,26.0)/(22.8,25.8)/(23.0,26.2)，非工作 (21.5,28.0)。
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HVACConfig:
    """三个楼群的论文标定参数，分别使用 kW、kW/°C、h 和 °C。

    capacity        = 论文 hvac_p_max（kW）
    conductance     = cop * (1 - thermal_a) / hvac_b（kW/°C，含 COP 折算）
    time_constant   = -1 / ln(thermal_a)（h）
    internal_gain   = 论文 internal_gain_b（dt=1 时每步温升系数，按步长缩放见 HVAC）
    """

    capacity: tuple = (85., 95., 75.)
    cop: float = 3.2
    time_constant: tuple = (9.491221581029905, 7.822683452596521, 10.603253052640087)
    conductance: tuple = (10.0, 12.8, 8.470588235294114)
    internal_gain: tuple = (0.012, 0.015, 0.010)
    internal_work: float = 1.0
    internal_off: float = 0.25
    occupied: tuple = ((23.0, 26.0), (22.8, 25.8), (23.0, 26.2))
    vacant: tuple = ((21.5, 28.0), (21.5, 28.0), (21.5, 28.0))
    initial: tuple = (25.2, 25.6, 24.9)


def _pairs(value):
    """舒适带统一成 (3, 2)：允许共用一对上下限或三楼群各一对。"""
    arr = np.asarray(value, dtype=float)
    if arr.shape == (2,):
        arr = np.tile(arr, (3, 1))
    if arr.shape != (3, 2):
        raise ValueError("Expected comfort band as (low, high) or three (low, high) pairs")
    return arr


class HVAC:
    """一阶热模型。假设每步室外温度预测、内热源及电功率恒定。"""

    def __init__(self, dt, outdoor, cfg=HVACConfig()):
        outdoor = np.asarray(outdoor, dtype=float)
        if dt <= 0 or outdoor.ndim != 1 or not outdoor.size or not np.isfinite(outdoor).all():
            raise ValueError("Expected a positive time step and a finite temperature series")
        self.dt = dt
        tc = np.asarray(cfg.time_constant, dtype=float)
        self.capacity = np.asarray(cfg.capacity, dtype=float)
        initial = np.asarray(cfg.initial, dtype=float)
        self.temp = (np.full(3, float(initial)) if initial.ndim == 0
                     else initial.astype(float).copy())
        self.a = np.exp(-dt / tc)
        self.b = (1 - self.a) * cfg.cop / np.asarray(cfg.conductance, dtype=float)
        hours = np.arange(outdoor.size) * dt
        work = (hours >= 8) & (hours < 18)
        # 内部得热系数按步长缩放：dt=1 时为论文 internal_gain_b，
        # dt=0.25 时为 (1 - thermal_a^dt)/(1 - thermal_a) * internal_gain_b。
        hour_a = np.exp(-1. / tc)
        internal = np.where(work, cfg.internal_work, cfg.internal_off)
        self.internal_gain = (np.asarray(cfg.internal_gain, dtype=float)
                              * ((1 - self.a) / (1 - hour_a)))
        self.gain = ((1 - self.a)[None, :] * outdoor[:, None]
                     + internal[:, None] * self.internal_gain[None, :])
        occupied, vacant = _pairs(cfg.occupied), _pairs(cfg.vacant)
        self.occupied, self.vacant = occupied, vacant
        band = np.where(work[:, None, None], occupied[None], vacant[None])
        self.lo = band[:, :, 0].copy()
        self.hi = band[:, :, 1].copy()
        # 对外诊断字段保持 (T, 2)：三个楼群舒适包的并集（最宽上下限）。
        self.band = np.column_stack([self.lo.min(axis=1), self.hi.max(axis=1)])
        # 反向求当前步末向下一步可达的温度区间。无交集时保留最近的舒适端点，
        # 物理执行不伪造温度，实际越界仍由 step 计入违约。
        for k in range(len(hours) - 1, 0, -1):
            low, high = self.lo[k - 1], self.hi[k - 1]
            self.lo[k - 1] = np.clip((self.lo[k] - self.gain[k]) / self.a, low, high)
            self.hi[k - 1] = np.clip(
                (self.hi[k] - self.gain[k] + self.b * self.capacity) / self.a, low, high)

    def _limits(self, t):
        free = self.a * self.temp + self.gain[t]
        low = np.clip((free - self.hi[t]) / self.b, 0., self.capacity)
        high = np.clip((free - self.lo[t]) / self.b, 0., self.capacity)
        center = .5 * (self.lo[t] + self.hi[t])
        neutral = np.clip((free - center) / self.b, low, high)
        return low, neutral, high

    def bounds(self, t):
        return tuple(float(p.sum()) for p in self._limits(t))

    def step(self, t, power):
        """以各楼群相对中性功率的余量为权重分配，保持总电功率不变。"""
        low, neutral, high = self._limits(t)
        if not np.isfinite(power) or not low.sum() - 1e-8 <= power <= high.sum() + 1e-8:
            raise ValueError("HVAC power outside feasible dispatch bounds")
        delta = power - neutral.sum()
        room = high - neutral if delta > 0 else neutral - low
        share = np.clip(delta / room.sum(), -1., 1.) if room.sum() else 0.
        self.temp = self.a * self.temp + self.gain[t] - self.b * (neutral + share * room)
        lower, upper = self.lo[t], self.hi[t]
        excess = np.maximum(lower - self.temp, self.temp - upper)
        return float(np.where(excess > 1e-10, excess, 0.).sum() * self.dt)

    def features(self, t):
        return tuple((self.temp - 24.5) / 5.5)

    def pressure(self, t):
        """队列跟踪距舒适带中心的相对偏离，过冷与过热均消耗余量。"""
        low, high = self.lo[t], self.hi[t]
        return float(np.mean(np.abs(2 * self.temp - low - high) / (high - low)))
