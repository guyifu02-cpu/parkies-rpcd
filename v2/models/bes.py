"""v2/models/bes.py
电池储能（BES）：容量 1000 kWh，额定功率 300 kW，效率 0.95，SOC 150~850 kWh。
符号：P > 0 充电，P < 0 放电；E 为储电量（kWh）。
    ΔE = dt * P * eta      (P >= 0)
    ΔE = dt * P / eta      (P < 0)
"""
from dataclasses import dataclass, field
from math import isfinite


def energy_change(power, dt, eta):
    return dt * (power * eta if power >= 0 else power / eta)


def recovery_bounds(energy, dt, eta, rating, minimum, maximum, target, hours_left, *, exact,
                    charge_rating=None, discharge_rating=None):
    """当前步的可行功率区间 [p_low, p_high]：
    执行后仍能在剩余 hours_left 小时内回到 target（EV 只设目标下限）。"""
    p_ch = rating if charge_rating is None else charge_rating
    p_dis = rating if discharge_rating is None else discharge_rating

    # 本步结束时的电量下/上限
    low = max(minimum, target - hours_left * p_ch * eta)
    high = min(maximum, target + hours_left * p_dis / eta) if exact else maximum

    def power_for(end):
        # 一步把电量推到 end 所需功率，再按充放额定功率裁剪
        delta = end - energy
        power = (delta / eta if delta >= 0 else delta * eta) / dt
        return max(-p_dis, min(p_ch, power))

    # 目标不可达时退至物理极限，缺口在事件发生步记录
    return power_for(low), power_for(high)


def check_power(power, lower, upper):
    if not isfinite(power) or not lower - 1e-7 <= power <= upper + 1e-7:
        raise ValueError(f"Power {power} outside [{lower}, {upper}] kW")
    return min(upper, max(lower, power))


@dataclass
class BES:
    # 论文 BESConfig 标定值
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

    def feasible_bounds(self, t):
        # low / high：本步仍可回收的功率区间；mid = 不主动调节（clamp(0)）
        remaining = (self.horizon - t - 1) * self.dt
        lo, hi = recovery_bounds(self.energy, self.dt, self.eta, self.rating,
                                 self.energy_min, self.energy_max,
                                 self.target, remaining, exact=True)
        return lo, min(hi, max(lo, 0.)), hi

    def bounds(self, t):
        # 物理运行区间：只受额定功率与 SOC 上下限约束；mid = 不充不放
        charge = min(self.rating, max(0., (self.energy_max - self.energy)
                                      / (self.dt * self.eta)))
        discharge = min(self.rating, max(0., (self.energy - self.energy_min)
                                         * self.eta / self.dt))
        return -discharge, 0., charge

    def features(self, t):
        return (self.energy / self.capacity,)

    def pressure(self, t):
        # 距日末目标的缺口 / 剩余时间内的最大可恢复量
        hours = max(1, self.horizon - t) * self.dt
        delta = self.target - self.energy
        rate = self.rating * (self.eta if delta > 0 else 1 / self.eta)
        return abs(delta) / (hours * rate)

    def step(self, t, power):
        lo, _, hi = self.bounds(t)
        self.energy += energy_change(check_power(power, lo, hi), self.dt, self.eta)
        # 日末缺口（kWh）
        return abs(self.energy - self.target) if t == self.horizon - 1 else 0.
