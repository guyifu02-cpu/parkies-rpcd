"""v2/models/hvac.py
三栋楼群的空调制冷模型（一阶 RC + COP），参数按论文 BuildingConfig 标定。
    T[t+1] = a*T[t] + gain[t] - b*P[t]
    a = exp(-dt/tc) = thermal_a^dt
    b = (1 - a) * COP / conductance = ((1-a^dt)/(1-a))*hvac_b
    gain[t] = (1-a)*T_out[t] + internal[t] * c_int(dt)
    c_int(dt) = ((1-a^dt)/(1-a)) * internal_gain_b
舒适带：工作 8-18 时 (23.0,26.0)/(22.8,25.8)/(23.0,26.2)，其余 (21.5,28.0)。
"""
from dataclasses import dataclass, replace

import numpy as np

TEMP_CENTER, TEMP_SCALE = 24.5, 5.5      # 温度特征归一化：中心与尺度


@dataclass(frozen=True)
class HVACConfig:
    # 论文 BuildingConfig 标定值（楼群 0..2）
    capacity: tuple = (85., 95., 75.)          # hvac_p_max (kW)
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
    # 舒适带统一成 (3, 2)：允许共用一对上下限或三楼群各一对
    arr = np.asarray(value, dtype=float)
    if arr.shape == (2,):
        arr = np.tile(arr, (3, 1))
    if arr.shape != (3, 2):
        raise ValueError("Expected comfort band as (low, high) or three (low, high) pairs")
    return arr


def build_config(band_scale: float = 1.0, band_shift: float = 0.0, base: HVACConfig = HVACConfig()):
    """按宽度比例缩放、平移舒适带，得到一个算例专用的 HVACConfig。"""
    def widen(pairs):
        out = []
        for low, high in pairs:
            center = .5 * (low + high)
            half = .5 * (high - low) * band_scale
            out.append((center - half + band_shift, center + half + band_shift))
        return tuple(out)

    return replace(base, occupied=widen(base.occupied), vacant=widen(base.vacant))


class HVAC:
    def __init__(self, dt, outdoor, cfg=HVACConfig()):
        # 1) 参数与初值
        outdoor = np.asarray(outdoor, dtype=float)
        if dt <= 0 or outdoor.ndim != 1 or not outdoor.size or not np.isfinite(outdoor).all():
            raise ValueError("Expected a positive time step and a finite temperature series")
        self.dt = dt
        tc = np.asarray(cfg.time_constant, dtype=float)
        self.capacity = np.asarray(cfg.capacity, dtype=float)
        initial = np.asarray(cfg.initial, dtype=float)
        self.temp = (np.full(3, float(initial)) if initial.ndim == 0
                     else initial.astype(float).copy())

        # 2) 热惯性系数 a 与制冷系数 b
        self.a = np.exp(-dt / tc)
        self.b = (1 - self.a) * cfg.cop / np.asarray(cfg.conductance, dtype=float)

        # 3) 逐时段得热（室外 + 内热源，均按 dt 缩放）
        hours = np.arange(outdoor.size) * dt
        work = (hours >= 8) & (hours < 18)
        hour_a = np.exp(-1. / tc)
        internal = np.where(work, cfg.internal_work, cfg.internal_off)
        self.internal_gain = (np.asarray(cfg.internal_gain, dtype=float)
                              * ((1 - self.a) / (1 - hour_a)))
        self.gain = ((1 - self.a)[None, :] * outdoor[:, None]
                     + internal[:, None] * self.internal_gain[None, :])

        # 4) 舒适带（工作/非工作），band 为三楼群并集（供诊断）
        occupied, vacant = _pairs(cfg.occupied), _pairs(cfg.vacant)
        self.occupied, self.vacant = occupied, vacant
        band = np.where(work[:, None, None], occupied[None], vacant[None])
        self.lo = band[:, :, 0].copy()
        self.hi = band[:, :, 1].copy()
        self.band = np.column_stack([self.lo.min(axis=1), self.hi.max(axis=1)])

        # 5) 反向推可达温度区间：T[k] = a*T[k-1] + gain[k] - b*P[k]
        for k in range(len(hours) - 1, 0, -1):
            low, high = self.lo[k - 1], self.hi[k - 1]
            self.lo[k - 1] = np.clip((self.lo[k] - self.gain[k]) / self.a, low, high)
            self.hi[k - 1] = np.clip(
                (self.hi[k] - self.gain[k] + self.b * self.capacity) / self.a, low, high)

    def _limits(self, t):
        # 不做制冷时的末端温度 free，再由舒适带反推每栋楼的最小/中性/最大功率
        free = self.a * self.temp + self.gain[t]
        low = np.clip((free - self.hi[t]) / self.b, 0., self.capacity)
        high = np.clip((free - self.lo[t]) / self.b, 0., self.capacity)
        center = .5 * (self.lo[t] + self.hi[t])
        neutral = np.clip((free - center) / self.b, low, high)
        return low, neutral, high

    def feasible_bounds(self, t):
        # 满足舒适带的可达区间（只是安全层/必要排放的影子参考，不是动作边界）
        return tuple(float(p.sum()) for p in self._limits(t))

    def bounds(self, t):
        # 物理运行区间：0 ~ 装机容量；mid = 维持舒适带中心的中性功率
        _, neutral, _ = self._limits(t)
        return 0., float(neutral.sum()), float(self.capacity.sum())

    def step(self, t, power):
        # 1) 校验物理总功率（不再把舒适可行性当动作边界）
        low, neutral, high = self._limits(t)
        if not np.isfinite(power) or not -1e-8 <= power <= self.capacity.sum() + 1e-8:
            raise ValueError("HVAC power outside physical bounds")

        # 2) 可行区内沿原分配；越过舒适边界时按功率缺口/余量外推，允许出现舒适违约
        low_sum, neutral_sum, high_sum = float(low.sum()), float(neutral.sum()), float(high.sum())
        if power < low_sum:
            allocated = low * (power / low_sum) if low_sum > 0 else np.zeros_like(low)
        elif power > high_sum:
            room = self.capacity - high
            allocated = (high + (power - high_sum) * room / room.sum()
                         if room.sum() > 0 else high)
        else:
            delta = power - neutral_sum
            room = high - neutral if delta > 0 else neutral - low
            share = np.clip(delta / room.sum(), -1., 1.) if room.sum() else 0.
            allocated = neutral + share * room
        self.temp = self.a * self.temp + self.gain[t] - self.b * allocated

        # 3) 舒适违约（°C·h）
        lower, upper = self.lo[t], self.hi[t]
        excess = np.maximum(lower - self.temp, self.temp - upper)
        return float(np.where(excess > 1e-10, excess, 0.).sum() * self.dt)

    def features(self, t):
        return tuple((self.temp - TEMP_CENTER) / TEMP_SCALE)

    def pressure(self, t):
        # 距舒适带中心的相对偏离（过冷、过热都计入）
        low, high = self.lo[t], self.hi[t]
        return float(np.mean(np.abs(2 * self.temp - low - high) / (high - low)))
