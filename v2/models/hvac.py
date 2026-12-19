"""办公园区制冷。电功率为正，温度按每个控制时段末的舒适带考核。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HVACConfig:
    """三个楼群的演示参数，分别使用 kW、kW/°C、h 和 °C。"""

    capacity: tuple = (90., 100., 110.)
    conductance: tuple = (11., 12., 14.)
    time_constant: tuple = (5., 7., 9.)
    cop: float = 3.2
    occupied: tuple = (23., 26.)
    vacant: tuple = (20., 30.)
    initial: float = 24.5


class HVAC:
    """一阶热模型。假设每步室外温度预测、内热源及电功率恒定。"""

    def __init__(self, dt, outdoor, cfg=HVACConfig()):
        outdoor = np.asarray(outdoor, dtype=float)
        if dt <= 0 or outdoor.ndim != 1 or not outdoor.size or not np.isfinite(outdoor).all():
            raise ValueError("Expected a positive time step and a finite temperature series")
        self.dt = dt
        self.capacity = np.asarray(cfg.capacity, dtype=float)
        self.temp = np.full(3, cfg.initial, dtype=float)
        self.a = np.exp(-dt / np.asarray(cfg.time_constant))
        self.b = (1 - self.a) * cfg.cop / np.asarray(cfg.conductance)
        hours = np.arange(outdoor.size) * dt
        work = (hours >= 8) & (hours < 18)
        # 内部得热换算为等效温升。T[t+1] = a*T[t] + gain[t] - b*P[t]。
        self.gain = (outdoor + np.where(work, 3., .5))[:, None] * (1 - self.a)
        self.band = np.where(work[:, None], cfg.occupied, cfg.vacant)
        self.lo = np.repeat(self.band[:, :1], 3, axis=1)
        self.hi = np.repeat(self.band[:, 1:], 3, axis=1)
        # 反向求当前步末向下一步可达的温度区间。无交集时保留最近的舒适端点，
        # 物理执行不伪造温度，实际越界仍由 step 计入违约。
        for k in range(len(hours) - 1, 0, -1):
            low, high = self.band[k - 1]
            self.lo[k - 1] = np.clip((self.lo[k] - self.gain[k]) / self.a, low, high)
            self.hi[k - 1] = np.clip(
                (self.hi[k] - self.gain[k] + self.b * self.capacity) / self.a, low, high)

    def _limits(self, t):
        free = self.a * self.temp + self.gain[t]
        low = np.clip((free - self.hi[t]) / self.b, 0., self.capacity)
        high = np.clip((free - self.lo[t]) / self.b, 0., self.capacity)
        neutral = np.clip((free - self.band[t].mean()) / self.b, low, high)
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
        lower, upper = self.band[t]
        excess = np.maximum(lower - self.temp, self.temp - upper)
        return float(np.where(excess > 1e-10, excess, 0.).sum() * self.dt)

    def features(self, t):
        return tuple((self.temp - 24.5) / 5.5)

    def pressure(self, t):
        """队列跟踪距舒适带中心的相对偏离，过冷与过热均消耗余量。"""
        low, high = self.band[t]
        return float(np.mean(np.abs(2 * self.temp - low - high)) / (high - low))
