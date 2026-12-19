"""按到离站时段分组的车队。每组一次接入，出行耗能已体现在到站电量中。"""
from dataclasses import dataclass

import numpy as np

from .bes import check_power, energy_change, recovery_bounds


@dataclass(frozen=True)
class Cohort:
    arrival: int      # 小时，含
    departure: int    # 小时，不含
    capacity: float   # 聚合 kWh
    rating: float     # 聚合双向 kW
    initial: float    # 到站 SOC
    target: float     # 离站最低 SOC


FLEET = (
    Cohort(7, 16, 600., 84., .45, .85),
    Cohort(8, 18, 500., 70., .60, .85),
    Cohort(11, 15, 400., 120., .35, .80),
)


class EVFleet:
    def __init__(self, dt, horizon, cohorts=FLEET, eta=.94):
        if dt <= 0 or horizon <= 0 or not 0 < eta <= 1:
            raise ValueError("Invalid EV parameters")
        self.dt, self.horizon, self.eta = dt, horizon, eta
        self.cohorts = tuple(cohorts)
        for c in self.cohorts:
            if not (0 <= c.arrival < c.departure <= dt * horizon
                    and c.capacity > 0 and c.rating > 0 and .15 <= c.initial <= .95
                    and .15 <= c.target <= .95
                    and c.arrival % dt == c.departure % dt == 0):
                raise ValueError("Invalid EV cohort or off-grid departure")
        self.energy = np.array([c.initial * c.capacity for c in self.cohorts], dtype=float)
        self.order = sorted(range(len(self.cohorts)), key=lambda i: self.cohorts[i].departure)

    def _limits(self, t):
        # 逐组计算离站前的可恢复能量。断开连接的组功率恒为零。
        limits = np.zeros((len(self.cohorts), 2))
        for i, c in enumerate(self.cohorts):
            if c.arrival <= t * self.dt < c.departure:
                limits[i] = recovery_bounds(
                    self.energy[i], self.dt, self.eta, c.rating,
                    .15 * c.capacity, .95 * c.capacity, c.target * c.capacity,
                    c.departure - (t + 1) * self.dt, exact=False)
        limits[np.abs(limits) < 1e-9] = 0.
        return limits

    @staticmethod
    def _aggregate(limits):
        low, high = limits.T
        # 存在刚性补能时禁止全车队反送，避免内部对冲掩盖吞吐量。
        must = np.maximum(low, 0.).sum()
        return float(must if must > 0. else low.sum()), float(must), float(high.sum())

    def bounds(self, t):
        return self._aggregate(self._limits(t))

    def features(self, t):
        hour = t * self.dt
        result = []
        for i, c in enumerate(self.cohorts):
            if c.arrival <= hour < c.departure:
                result.extend((1., self.energy[i] / c.capacity, (c.departure - hour) / 24))
            else:
                result.extend((0., 0., 0.))
        return tuple(result)

    def pressure(self, t):
        hour = t * self.dt
        return max((max(0., c.target * c.capacity - self.energy[i])
                    / ((c.departure - hour) * c.rating * self.eta)
                    for i, c in enumerate(self.cohorts)
                    if c.arrival <= hour < c.departure), default=0.)

    def step(self, t, power):
        limits = self._limits(t)
        lo, _, hi = self._aggregate(limits)
        power = check_power(power, lo, hi)
        # 先分配各组必充量，余量按离站时间先后充电、逆序放电。
        allocated = np.maximum(limits[:, 0], 0.)
        left = power - allocated.sum()
        for i in self.order if power >= 0 else reversed(self.order):
            extra = min(left, limits[i, 1] - allocated[i]) if power >= 0 else max(left, limits[i, 0])
            allocated[i] += extra
            left -= extra
        gap = 0.
        for i, c in enumerate(self.cohorts):
            self.energy[i] += energy_change(allocated[i], self.dt, self.eta)
            if (t + 1) * self.dt == c.departure:
                gap += max(0., c.target * c.capacity - self.energy[i])
        return gap
