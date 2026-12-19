"""按到离站时段分组的车队。每组一次接入，出行耗能已体现在到站电量中。

车型口径取自论文 specs/ev.py（BASE_TYPE_PARAMS）与 parkies/model/resources/mobility.py：
    private : 120 辆, 50 kWh, 充/放 7/5 kW,   init .70, target .80, SOC .20-.95, 窗口 9-17
    taxi    :  40 辆, 60 kWh, 充/放 30/20 kW, init .50, target .85, SOC .20-.90, 窗口 11-13
    bus     :  20 辆, 200 kWh,充/放 60/40 kW, init .80, target .90, SOC .30-.90, 窗口 10-14
    logistic:  20 辆, 80 kWh, 充/放 22/15 kW, init .60, target .50, SOC .20-.90, 窗口 18-24

V2 观测给 EV 固定 3 组特征（3 组 x 3 维，v2/baselines.py::OBS_SIZE=35 与此绑定），
因此把午间窗口互相包含的 taxi（11-13）与 bus（10-14）合并为一组：容量、充放功率、
初始/目标电量与 SOC 限值按车辆数加权求和，接入窗口取二者包络 10-14。
各车型的跨午夜窗口（private 0-7/20-24、bus 0-5/22-24、logistic 0-8）未单列，
出行耗能按 V2 约定已含在到站 SOC 中。
"""
from dataclasses import dataclass

import numpy as np

from .bes import check_power, energy_change, recovery_bounds


@dataclass(frozen=True)
class Cohort:
    arrival: int      # 小时，含
    departure: int    # 小时，不含
    capacity: float   # 聚合 kWh
    rating: float     # 聚合双向 kW（充放功率相同时使用）
    initial: float    # 到站 SOC
    target: float     # 离站最低 SOC
    charge_rating: float | None = None     # 聚合最大充电功率 kW（None 取 rating）
    discharge_rating: float | None = None  # 聚合最大放电功率 kW（None 取 rating）
    soc_min: float = .15
    soc_max: float = .95

    @property
    def charge_power(self):
        return self.rating if self.charge_rating is None else self.charge_rating

    @property
    def discharge_power(self):
        return self.rating if self.discharge_rating is None else self.discharge_rating


FLEET = (
    # private：120*50=6000 kWh，充 120*7=840 kW，放 120*5=600 kW，
    # 初始 .70（4200 kWh），目标 .80（4800 kWh），SOC .20-.95，窗口 9-17。
    Cohort(9, 17, 6000., 840., .70, .80,
           charge_rating=840., discharge_rating=600., soc_min=.20, soc_max=.95),
    # taxi + bus：2400+4000=6400 kWh，充 1200+1200=2400 kW，放 800+800=1600 kW；
    # 初始 (2400*.50+4000*.80)/6400=.6875（4400 kWh），
    # 目标 (2400*.85+4000*.90)/6400=.88125（5640 kWh）；
    # SOC 下限 (480+1200)/6400=.2625，上限 (2160+3600)/6400=.90；窗口 10-14。
    Cohort(10, 14, 6400., 2400., .6875, .88125,
           charge_rating=2400., discharge_rating=1600., soc_min=.2625, soc_max=.90),
    # logistic：20*80=1600 kWh，充 440 kW，放 300 kW，
    # 初始 .60（960 kWh），目标 .50（800 kWh），SOC .20-.90，窗口 18-24。
    Cohort(18, 24, 1600., 440., .60, .50,
           charge_rating=440., discharge_rating=300., soc_min=.20, soc_max=.90),
)


class EVFleet:
    """论文 ev_eta_ch = ev_eta_dis = 0.92。"""

    def __init__(self, dt, horizon, cohorts=FLEET, eta=.92):
        if dt <= 0 or horizon <= 0 or not 0 < eta <= 1:
            raise ValueError("Invalid EV parameters")
        self.dt, self.horizon, self.eta = dt, horizon, eta
        self.cohorts = tuple(cohorts)
        for c in self.cohorts:
            if not (0 <= c.arrival < c.departure <= dt * horizon
                    and c.capacity > 0 and c.charge_power > 0 and c.discharge_power > 0
                    and 0 <= c.soc_min < c.soc_max <= 1
                    and c.soc_min <= c.initial <= c.soc_max
                    and c.soc_min <= c.target <= c.soc_max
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
                    c.soc_min * c.capacity, c.soc_max * c.capacity,
                    c.target * c.capacity, c.departure - (t + 1) * self.dt,
                    exact=False, charge_rating=c.charge_power,
                    discharge_rating=c.discharge_power)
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
                    / ((c.departure - hour) * c.charge_power * self.eta)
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
