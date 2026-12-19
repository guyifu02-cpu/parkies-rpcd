"""电池能量用 kWh，网侧功率用 kW，正充负放。"""
from dataclasses import dataclass, field
from math import isfinite


def energy_change(power, dt, eta):
    return dt * (power * eta if power >= 0 else power / eta)


def recovery_bounds(energy, dt, eta, rating, minimum, maximum, target, hours_left, *, exact):
    """执行当前步后，仍能在剩余小时内达到目标。EV 只设目标下限。"""
    low = max(minimum, target - hours_left * rating * eta)
    high = min(maximum, target + hours_left * rating / eta) if exact else maximum

    def power_for(end):
        delta = end - energy
        power = (delta / eta if delta >= 0 else delta * eta) / dt
        return max(-rating, min(rating, power))

    # 目标已不可达时退至最接近目标的物理极限，事件发生时据实记录缺口。
    return power_for(low), power_for(high)


def check_power(power, lower, upper):
    if not isfinite(power) or not lower - 1e-7 <= power <= upper + 1e-7:
        raise ValueError(f"Power {power} outside [{lower}, {upper}] kW")
    return min(upper, max(lower, power))


@dataclass
class BES:
    dt: float
    horizon: int
    capacity: float = 800.
    rating: float = 200.
    eta: float = .95
    energy: float = field(init=False)

    def __post_init__(self):
        if not (self.dt > 0 and self.horizon > 0 and self.capacity > 0 and
                self.rating > 0 and 0 < self.eta <= 1):
            raise ValueError("Invalid storage parameters")
        self.energy = self.target = .5 * self.capacity

    def bounds(self, t):
        remaining = (self.horizon - t - 1) * self.dt
        lo, hi = recovery_bounds(self.energy, self.dt, self.eta, self.rating,
                                 .1 * self.capacity, .9 * self.capacity,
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
