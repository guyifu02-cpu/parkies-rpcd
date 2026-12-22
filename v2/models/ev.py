"""v2/models/ev.py
EV 车队模型：按车型参数化 + 用户行为随机化，观测固定 3 组 × 3 维。
每组一次接入；出行耗能含在到站 SOC 中，跨午夜窗口未单列。

关键公式：
    E_avail = soc * E_cap                     聚合电量（kWh）
    P_ch = n * p_ch,  P_dis = n * p_dis       聚合充 / 放电功率（kW）
    合并组：容量与功率求和，SOC 按容量加权，接入窗口取并集
    行为随机化：窗口平移 ±0.5 h，SOC 乘性扰动 ±5%·scale，行驶能耗因子 0.85~1.15

参数来源：论文 specs/ev.py 的四车型基准（私家车 / 出租车 / 公交车 / 物流车）。
"""
from dataclasses import dataclass

import numpy as np

from .bes import check_power, energy_change, recovery_bounds


# %% 1. 数据结构


@dataclass(frozen=True)
class Cohort:
    arrival: int      # 接入时刻（小时，含）
    departure: int    # 离站时刻（小时，不含）
    capacity: float   # 聚合容量 kWh
    rating: float     # 聚合双向功率 kW（充放相同时使用）
    initial: float    # 到站 SOC
    target: float     # 离站最低 SOC
    charge_rating: float | None = None     # 聚合充电功率 kW
    discharge_rating: float | None = None  # 聚合放电功率 kW
    soc_min: float = .15
    soc_max: float = .95

    @property
    def charge_power(self):
        return self.rating if self.charge_rating is None else self.charge_rating

    @property
    def discharge_power(self):
        return self.rating if self.discharge_rating is None else self.discharge_rating


# %% 2. EV 车队模型


class EVFleet:
    """EV 车队；充放电效率 eta = 0.92。"""

    def __init__(self, dt, horizon, cohorts=None, eta=.92):
        if dt <= 0 or horizon <= 0 or not 0 < eta <= 1:
            raise ValueError("Invalid EV parameters")
        self.dt, self.horizon, self.eta = dt, horizon, eta
        self.cohorts = tuple(FLEET if cohorts is None else cohorts)

        # 校验每组参数
        for c in self.cohorts:
            if not (0 <= c.arrival < c.departure <= dt * horizon
                    and c.capacity > 0 and c.charge_power > 0 and c.discharge_power > 0
                    and 0 <= c.soc_min < c.soc_max <= 1
                    and c.soc_min <= c.initial <= c.soc_max
                    and c.soc_min <= c.target <= c.soc_max
                    and c.arrival % dt == c.departure % dt == 0):
                raise ValueError("Invalid EV cohort or off-grid departure")

        self.energy = np.array([c.initial * c.capacity for c in self.cohorts], dtype=float)
        # 充电按离站时间先后，放电逆序
        self.order = sorted(range(len(self.cohorts)), key=lambda i: self.cohorts[i].departure)

    def _limits(self, t):
        # 各组离站前的可行功率区间 [low, high]；未接入的组为 0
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

    def _physical_limits(self, t):
        # 各组只受额定功率与 SOC 上下限约束的物理区间；未接入的组为 0
        limits = np.zeros((len(self.cohorts), 2))
        hour = t * self.dt
        for i, c in enumerate(self.cohorts):
            if c.arrival <= hour < c.departure:
                charge = min(c.charge_power,
                             max(0., (c.soc_max * c.capacity - self.energy[i])
                                  / (self.dt * self.eta)))
                discharge = min(c.discharge_power,
                                max(0., (self.energy[i] - c.soc_min * c.capacity)
                                     * self.eta / self.dt))
                limits[i] = -discharge, charge
        limits[np.abs(limits) < 1e-9] = 0.
        return limits

    @staticmethod
    def _aggregate(limits):
        low, high = limits.T
        # 存在刚性补能时禁止全车队反送，避免组间对冲
        must = np.maximum(low, 0.).sum()
        return float(must if must > 0. else low.sum()), float(must), float(high.sum())

    def feasible_bounds(self, t):
        return self._aggregate(self._limits(t))

    def bounds(self, t):
        # 物理运行区间：只受各车型充放电功率与 SOC 限制，mid = 不主动调节
        limits = self._physical_limits(t)
        return float(limits[:, 0].sum()), 0., float(limits[:, 1].sum())

    def features(self, t):
        # 3 组 × (是否接入, SOC, 剩余时间/24)
        hour = t * self.dt
        result = []
        for i, c in enumerate(self.cohorts):
            if c.arrival <= hour < c.departure:
                result.extend((1., self.energy[i] / c.capacity, (c.departure - hour) / 24))
            else:
                result.extend((0., 0., 0.))
        return tuple(result)

    def pressure(self, t):
        # 各组离站压力取最大：距目标缺口 / 剩余时间内的最大可充电量
        hour = t * self.dt
        return max((max(0., c.target * c.capacity - self.energy[i])
                    / ((c.departure - hour) * c.charge_power * self.eta)
                    for i, c in enumerate(self.cohorts)
                    if c.arrival <= hour < c.departure), default=0.)

    def step(self, t, power):
        physical = self._physical_limits(t)
        power = check_power(power, physical[:, 0].sum(), physical[:, 1].sum())
        feasible = self._limits(t)

        # 1) 服务可行区间内沿用原分配：先给必充量，再按离站顺序充、逆序放
        allocated = np.maximum(feasible[:, 0], 0.)
        left = power - allocated.sum()
        if left >= 0:
            for i in self.order:
                extra = min(left, max(0., feasible[i, 1] - allocated[i]))
                allocated[i] += extra
                left -= extra
            # 2) 越过可恢复上界后，继续充到物理上限（允许离站缺口）
            if left > 1e-12:
                for i in self.order:
                    extra = min(left, max(0., physical[i, 1] - allocated[i]))
                    allocated[i] += extra
                    left -= extra
        else:
            for i in reversed(self.order):
                extra = min(-left, max(0., allocated[i] - feasible[i, 0]))
                allocated[i] -= extra
                left += extra
            # 3) 越过可恢复下界后，继续放到物理下限（允许离站缺口）
            if left < -1e-12:
                for i in reversed(self.order):
                    extra = min(-left, max(0., allocated[i] - physical[i, 0]))
                    allocated[i] -= extra
                    left += extra

        # 4) 推进电量，记录离站时缺口（kWh）
        gap = 0.
        for i, c in enumerate(self.cohorts):
            self.energy[i] += energy_change(allocated[i], self.dt, self.eta)
            if (t + 1) * self.dt == c.departure:
                gap += max(0., c.target * c.capacity - self.energy[i])
        return gap


# %% 3. 车型基准参数

# 论文 specs/ev.py 基准四车型：私家车 / 出租车 / 公交车 / 物流车
# 每项：电池容量 kWh、P_ch、P_dis、初始 SOC、目标 SOC、SOC 下限、SOC 上限、接入 h、离开 h
_TYPE_SPEC = (
    (50., 7., 5., .70, .80, .20, .95, 9., 17.),     # 私家车
    (60., 30., 20., .50, .85, .20, .90, 11., 13.),   # 出租车
    (200., 60., 40., .80, .90, .30, .90, 10., 14.),  # 公交车
    (80., 22., 15., .60, .50, .20, .90, 18., 24.),   # 物流车
)

# 观测固定 3 组：私家车 / 出租车+公交车 / 物流车
_GROUP_TYPES = ((0,), (1, 2), (3,))
_GROUP_NAMES = ("私家车", "出租车+公交车", "物流车")

# 仿真日长（h）与窗口平移候选量（0.25 h 网格，保证 dt=0.25 时接入/离开时刻合法）
_DAY_HOURS = 24.
_SHIFT_CAND = (-.5, -.25, .25, .5)


def _hour(t):
    # 整点时刻取整，保持与基准 FLEET 同型
    return int(t) if float(t).is_integer() else float(t)


# %% 4. 车队构造


def build_cohorts(counts=(120, 40, 20, 20), target_delta=(0., 0., 0., 0.),
                  v2g_scale=1.0, behavior_seed=None, behavior_scale=0.0):
    """按车型数量生成 3 组车队（私家车 / 出租车+公交车合并 / 物流车）。"""
    # 1. 入参校验：车辆数、目标 SOC 偏移、随机化强度、V2G 比例
    counts = tuple(counts)
    target_delta = tuple(target_delta)
    if len(counts) != 4 or len(target_delta) != 4:
        raise ValueError("counts 与 target_delta 必须是 4 元组"
                         "（私家车 / 出租车 / 公交车 / 物流车）")
    if any(float(n) != int(n) or float(n) < 0 for n in counts):
        raise ValueError("counts 必须为非负整数车辆数")
    if not 0. <= behavior_scale <= 1.:
        raise ValueError("behavior_scale 必须在 [0, 1] 之间")
    if v2g_scale <= 0:
        raise ValueError("v2g_scale 必须为正（放电功率比例）")

    # 2. 逐车型聚合：容量与功率按车数相乘，目标 SOC 叠加偏移后裁剪到本车型 SOC 上下限
    specs = []
    for i, n in enumerate(int(c) for c in counts):
        cap, p_ch, p_dis, s0, st, lo, hi, arr, dep = _TYPE_SPEC[i]
        st = min(hi, max(lo, st + float(target_delta[i])))
        specs.append((n * cap, n * p_ch, n * p_dis, s0, st, lo, hi, arr, dep))

    # 3. 合并为 3 组：容量与功率求和，SOC 按容量加权，窗口取并集
    groups = []
    for name, idx in zip(_GROUP_NAMES, _GROUP_TYPES):
        total = sum(specs[i][0] for i in idx)
        if total <= 0:
            raise ValueError(f"{name} 组车辆数为 0（容量为 0），无法构成车队组")
        w = [specs[i][0] / total for i in idx]
        arr = min(specs[i][7] for i in idx)
        dep = max(specs[i][8] for i in idx)
        p_ch = sum(specs[i][1] for i in idx)
        p_dis = sum(specs[i][2] for i in idx)
        s0 = round(sum(wi * specs[i][3] for wi, i in zip(w, idx)), 12)
        st = round(sum(wi * specs[i][4] for wi, i in zip(w, idx)), 12)
        lo = round(sum(wi * specs[i][5] for wi, i in zip(w, idx)), 12)
        hi = round(sum(wi * specs[i][6] for wi, i in zip(w, idx)), 12)
        groups.append([arr, dep, total, p_ch, p_dis, s0, st, lo, hi])

    # 4. V2G 意愿：各组放电功率整体缩放
    for g in groups:
        g[4] = float(g[4] * v2g_scale)

    # 5. 用户行为随机化：seed=None 或 scale=0 时完全确定
    if behavior_seed is not None and behavior_scale > 0:
        rng = np.random.default_rng(behavior_seed)
        for g in groups:
            # 5.1 接入/离开时刻整体平移 ±0.5 h（0.25 h 网格，落在日界内）
            cand = [x for x in _SHIFT_CAND if g[0] + x >= 0 and g[1] + x <= _DAY_HOURS]
            if cand:
                dx = float(cand[int(rng.integers(len(cand)))])
                g[0] += dx
                g[1] += dx
            # 5.2 初始 SOC：±5%·scale 乘性扰动，再乘行驶能耗因子 0.85~1.15
            s0 = g[5] * (1. + behavior_scale * rng.uniform(-.05, .05))
            f = 1. + behavior_scale * (rng.uniform(.85, 1.15) - 1.)
            g[5] = float(min(g[8], max(g[7], round(s0 * f, 12))))
            # 5.3 目标 SOC：±5%·scale 乘性扰动
            st = g[6] * (1. + behavior_scale * rng.uniform(-.05, .05))
            g[6] = float(min(g[8], max(g[7], round(st, 12))))

    # 6. 打包为 Cohort（rating 取充电功率，与基准 FLEET 一致）
    return tuple(Cohort(_hour(g[0]), _hour(g[1]), g[2], g[3], g[5], g[6],
                        charge_rating=g[3], discharge_rating=g[4],
                        soc_min=g[7], soc_max=g[8])
                 for g in groups)


# %% 5. 基准车队
# 由论文四车型参数计算；默认参数逐位复现标定 FLEET
FLEET = build_cohorts()
