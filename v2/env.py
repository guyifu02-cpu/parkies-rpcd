"""v2/env.py
RPCD-LyDDPG 日调度环境（15 分钟一步，每天 96 步）。
功率向量顺序固定为 [HVAC, BES, EV]（kW）。

一步流程：
    动作 → 解码 →（协调）→（安全投影）→ 电网结算 → 设备推进 → 队列 → 奖励
算例开关 Case 控制设备参数、队列权重、协调器与安全层是否启用。
观测 35 维，布局见下方 OBS_* 常量（唯一真源）。
"""
import numpy as np

from .config import Case, Config
from .control.coordination import coordinate, decode
from .control.lyapunov import update
from .control.rpcd import signals
from .control.safety import project
from .data import scenario
from .models.bes import BES
from .models.carbon import necessary_emissions
from .models.ev import EVFleet, build_cohorts
from .models.grid import settle
from .models.hvac import HVAC, build_config

# %% 观测向量布局（35 维）
OBS_TIME, OBS_NET, OBS_OUTDOOR, OBS_CARBON, OBS_CAP = 0, 1, 2, 3, 4
OBS_RPCD = 5                      # 4 维：可再生富余、电价、碳强度、离站压力
OBS_QUEUE = OBS_RPCD + 4          # 4 维：HVAC、BES、EV、碳预算队列
OBS_HVAC = OBS_QUEUE + 4          # 3 维：三栋楼群温度偏差
OBS_BES = OBS_HVAC + 3            # 1 维：电池荷电比例
OBS_EV = OBS_BES + 1              # 9 维：三组车队（接入、荷电、剩余时间）
OBS_BOUNDS = OBS_EV + 9           # 9 维：三设备 (low, mid, high)
OBS_SIZE = OBS_BOUNDS + 9

# 各设备特征长度，reset 时与实际值核对，防止观测布局错位
_FEATURE_SIZES = (3, 1, 9)


def _make_bes(dt, horizon, case):
    # BES 的 SOC 上下限/初值/目标按容量同比例缩放（1000 kWh 基准为 150/850/500）
    scale = case.bes_capacity / 1000.
    return BES(dt, horizon, capacity=case.bes_capacity, rating=case.bes_rating,
               eta=case.bes_eta, energy_min=150. * scale, energy_max=850. * scale,
               initial=500. * scale, target=500. * scale)


class CampusEnv:
    def __init__(self, cfg=Config(), case=None):
        self.cfg = cfg
        self.case = case or Case()

    # ---------------------------------------------------------------------
    # 1. 重置：生成一天数据、按算例构造设备与初始观测
    # ---------------------------------------------------------------------
    def reset(self, seed=42, *, day=None):
        c, case = self.cfg, self.case
        self.day = d = scenario(seed, c.dt) if day is None else day
        d.validate(c.horizon)
        self.net = d.load - d.pv - d.wind       # 净负荷（kW）

        self.t, self.emitted, self.q = 0, 0., np.zeros(4)

        # 1) 按算例参数构造设备（EV 固定三组，保证 3x3 特征）
        self.hvac_cfg = build_config(case.hvac_band_scale, case.hvac_band_shift)
        self.cohorts = build_cohorts(counts=case.ev_counts, target_delta=case.ev_target_delta,
                                     v2g_scale=case.ev_v2g_scale, behavior_seed=case.behavior_seed,
                                     behavior_scale=case.behavior_scale)
        self.hvac = HVAC(c.dt, d.outdoor, self.hvac_cfg)
        self.bes = _make_bes(c.dt, c.horizon, case)
        self.ev = EVFleet(c.dt, c.horizon, cohorts=self.cohorts)
        self.devices = (self.hvac, self.bes, self.ev)

        # 2) 核对观测布局
        sizes = tuple(len(dev.features(0)) for dev in self.devices)
        if sizes != _FEATURE_SIZES:
            raise ValueError(f"观测布局常量与设备特征长度不一致：{sizes} != {_FEATURE_SIZES}")

        obs = self._observe()
        # 日初必要排放剖面，作为碳队列配额分摊的固定参考
        self.necessary_plan = self.necessary.copy()
        self.necessary_total = float(self.necessary_plan.sum())
        self.obs_size = len(obs)
        return obs

    # ---------------------------------------------------------------------
    # 2. 未来必要排放：影子设备沿最小必要功率推进
    # ---------------------------------------------------------------------
    def _necessary(self, start):
        c, case = self.cfg, self.case
        hvac = HVAC(c.dt, self.day.outdoor, self.hvac_cfg)
        hvac.temp = self.hvac.temp.copy()
        bes = _make_bes(c.dt, c.horizon, case)
        bes.energy = self.bes.energy
        ev = EVFleet(c.dt, c.horizon, cohorts=self.cohorts)
        ev.energy = self.ev.energy.copy()
        return necessary_emissions(self.day, c.dt, c.horizon, (hvac, bes, ev), start)

    # ---------------------------------------------------------------------
    # 3. 观测：设备区间、RPCD、碳预算边界、35 维状态
    # ---------------------------------------------------------------------
    def _observe(self):
        t, c, d = self.t, self.cfg, self.day

        # 1) 设备物理区间（每行 low, mid, high）；安全层另存舒适/终端可行区间
        self.bounds = np.array([dev.bounds(t) for dev in self.devices])
        self.feasible_bounds = np.array([dev.feasible_bounds(t) for dev in self.devices])

        # 2) RPCD 四信号
        self.rpcd = signals(self.net[t], d.price[t], d.mu[t], self.ev.pressure(t))

        # 3) 碳预算上限：剩余配额先预留未来必要排放
        self.necessary = self._necessary(t)
        future = float(self.necessary[t + 1:].sum())
        left = max(0., c.quota - self.emitted)
        available = max(0., left - future)
        carbon_limit = available / (d.mu[t] * c.dt) if d.mu[t] > 0 else np.inf
        self.cap = min(c.grid_limit, carbon_limit) - self.net[t]

        # 4) 观测向量（按命名下标填充）
        state = np.zeros(OBS_SIZE, dtype=np.float32)
        state[OBS_TIME] = t / c.horizon
        state[OBS_NET] = self.net[t] / 1000
        state[OBS_OUTDOOR] = d.outdoor[t] / 40
        state[OBS_CARBON] = left / max(c.quota, 1.)
        state[OBS_CAP] = self.cap / 1000
        state[OBS_RPCD:OBS_RPCD + 4] = self.rpcd
        state[OBS_QUEUE:OBS_QUEUE + 4] = self.q
        state[OBS_HVAC:OBS_BES] = self.hvac.features(t)
        state[OBS_BES:OBS_EV] = self.bes.features(t)
        state[OBS_EV:OBS_BOUNDS] = self.ev.features(t)
        shown = self.feasible_bounds if self.case.use_safety else self.bounds
        state[OBS_BOUNDS:] = shown.ravel() / 300.
        return state

    # ---------------------------------------------------------------------
    # 4. 单步：动作 → 解码 →（协调）→（投影）→ 结算 → 设备 → 队列 → 奖励
    # ---------------------------------------------------------------------
    def step(self, action):
        t, c, d = self.t, self.cfg, self.day
        case = self.case
        if t >= c.horizon:
            raise RuntimeError("Episode finished, call reset()")

        # 1) 解码：安全层开启时按可行区解码，否则只按设备物理区间解码
        active = self.feasible_bounds if case.use_safety else self.bounds
        if case.use_coordination:
            _, coord = coordinate(action, active, self.rpcd, self.q, self.cap)
        else:
            coord = decode(action, active)

        # 2) 安全投影：启用时约束设备区间、共享进线与碳预算上限
        if case.use_safety:
            power, _ = project(coord, self.feasible_bounds, self.cap, net=self.net[t])
        else:
            power = np.clip(coord, self.bounds[:, 0], self.bounds[:, 2])

        # 3) 电网结算（成本、排放、弃电）
        info = settle(c, self.net[t], power, d.price[t], d.mu[t], self.emitted, d.pv[t] + d.wind[t])
        self.emitted += info["emission"]

        # 4) 设备推进，返回三类约束缺口
        comfort, bes_gap, ev_gap = [dev.step(t, p) for dev, p in zip(self.devices, power)]
        self.t += 1
        done = self.t == c.horizon

        # 5) 更新四类 Lyapunov 队列（压力：HVAC、BES、EV、碳）
        share = (self.necessary_plan[t] / self.necessary_total
                 if self.necessary_total > 0 else 1 / c.horizon)
        pressure = [self.hvac.pressure(t), self.bes.pressure(self.t),
                    self.ev.pressure(self.t) + ev_gap / (100 * c.dt),
                    (info["emission"] - share * c.quota) / (max(c.quota / c.horizon, 1.) * c.dt)]
        self.q, drift = update(self.q, pressure, c.dt, weights=case.queue_weights)

        # 6) 奖励 = -(归一化成本 + 队列漂移 + 动作修正代价)
        correction = float(np.sum(((power - coord) / 300.) ** 2))
        reward = -(info["cost"] / c.cost_scale + c.drift_weight * drift
                   + c.correction_weight * correction * c.dt)

        info.update(comfort=comfort, bes_gap=bes_gap, ev_gap=ev_gap, power=power)

        obs = np.zeros(self.obs_size, np.float32) if done else self._observe()
        return obs, float(reward), done, info
