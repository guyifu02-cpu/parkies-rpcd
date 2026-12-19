"""电池能量用 kWh，网侧功率用 kW，正充负放。"""
from dataclasses import dataclass, field
from math import isfinite


def energy_change(power, dt, eta):
    return dt * (power * eta if power >= 0 else power / eta)


def recovery_bounds(energy, dt, eta, rating, minimum, maximum, target, hours_left, *, exact,
                    charge_rating=None, discharge_rating=None):
    """执行当前步后，仍能在剩余小时内达到目标。EV 只设目标下限。

    rating 为对称额定功率；EV 充放功率不同时用 charge_rating / discharge_rating
    分别覆盖（论文 ev p_ch / p_dis 口径）。
    """
    p_ch = rating if charge_rating is None else charge_rating
    p_dis = rating if discharge_rating is None else discharge_rating
    low = max(minimum, target - hours_left * p_ch * eta)
    high = min(maximum, target + hours_left * p_dis / eta) if exact else maximum

    def power_for(end):
        delta = end - energy
        power = (delta / eta if delta >= 0 else delta * eta) / dt
        return max(-p_dis, min(p_ch, power))

    # 目标已不可达时退至最接近目标的物理极限，事件发生时据实记录缺口。
    return power_for(low), power_for(high)


def check_power(power, lower, upper):
    if not isfinite(power) or not lower - 1e-7 <= power <= upper + 1e-7:
        raise ValueError(f"Power {power} outside [{lower}, {upper}] kW")
    return min(upper, max(lower, power))


@dataclass
class BES:
    """论文 BESConfig 标定：容量 1000 kWh、功率 300 kW、效率 0.95/0.95，
    SOC 下限/上限/初值/参考 150/850/500/500 kWh（bes_soc_min/max/init/ref）。"""

    dt: float
    horizon: int
    capacity: float = 1000.
    rating: float = 300.
    eta: float = .95
    energy_min: float = 150.
    energy_max: float = 850.
    initial: float = 500.
    target: float = 500.
    energy: float = field(init=False)

    def __post_init__(self):
        if not (self.dt > 0 and self.horizon > 0 and self.capacity > 0 and
                self.rating > 0 and 0 < self.eta <= 1):
            raise ValueError("Invalid storage parameters")
        if not (0 <= self.energy_min < self.energy_max <= self.capacity and
                self.energy_min <= self.initial <= self.energy_max and
                self.energy_min <= self.target <= self.energy_max):
            raise ValueError("Invalid storage energy limits")
        self.energy = self.initial

    def bounds(self, t):
        remaining = (self.horizon - t - 1) * self.dt
        lo, hi = recovery_bounds(self.energy, self.dt, self.eta, self.rating,
                                 self.energy_min, self.energy_max,
                                 self.target, remaining, exact=True)
        return lo, min(hi, max(lo, 0.)), hi

    def features(self, t):
        return (self.energy / self.capacity,)

    def pressure(self, t):
        hours = max(1, self.horizon - t) * self.dt
        delta = self.target - self.energy
        rate = self.rating * (self.eta if delta > 0 else 1 / self.eta)
        return abs(delta) / (hours * rate)

    def step(self, t, power):
        lo, _, hi = self.bounds(t)
        self.energy += energy_change(check_power(power, lo, hi), self.dt, self.eta)
        return abs(self.energy - self.target) if t == self.horizon - 1 else 0.
