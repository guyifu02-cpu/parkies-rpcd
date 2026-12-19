"""RPCD-LyDDPG 日调度环境，功率向量顺序固定为 HVAC、BES、EV。"""
import numpy as np

from .config import Config
from .control.coordination import coordinate
from .control.lyapunov import update
from .control.rpcd import signals
from .control.safety import project
from .data import scenario
from .models.bes import BES
from .models.carbon import necessary_emissions
from .models.ev import EVFleet
from .models.grid import settle
from .models.hvac import HVAC

# 观测向量布局（唯一真源）。基线与指标层从这里引用，不再各自硬编码下标。
OBS_TIME, OBS_NET, OBS_OUTDOOR, OBS_CARBON, OBS_CAP = 0, 1, 2, 3, 4
OBS_RPCD = 5                      # 可再生富余、电价、碳强度、离站压力
OBS_QUEUE = OBS_RPCD + 4          # HVAC、BES、EV、碳预算四个队列
OBS_HVAC = OBS_QUEUE + 4          # 三栋楼群温度偏差
OBS_BES = OBS_HVAC + 3            # 电池荷电比例
OBS_EV = OBS_BES + 1              # 三组车队的接入、荷电与剩余时间
OBS_BOUNDS = OBS_EV + 9           # 三设备各三行最小、中性、最大功率
OBS_SIZE = OBS_BOUNDS + 9
#: 各设备特征长度，reset 时与实际值核对，防止改模型后布局静默错位
_FEATURE_SIZES = (3, 1, 9)


class CampusEnv:
    def __init__(self, cfg=Config()):
        self.cfg = cfg

    def reset(self, seed=42, *, day=None):
        c = self.cfg
        self.day = d = scenario(seed, c.dt) if day is None else day
        d.validate(c.horizon)
        self.net = d.load - d.pv - d.wind
        self.t, self.emitted, self.q = 0, 0., np.zeros(4)
        self.hvac = HVAC(c.dt, d.outdoor)
        self.bes, self.ev = BES(c.dt, c.horizon), EVFleet(c.dt, c.horizon)
        self.devices = (self.hvac, self.bes, self.ev)
        sizes = tuple(len(dev.features(0)) for dev in self.devices)
        if sizes != _FEATURE_SIZES:
            raise ValueError(f"观测布局常量与设备特征长度不一致：{sizes} != {_FEATURE_SIZES}")
        obs = self._observe()
        # 日初的必要排放剖面，作为碳队列配额分摊的固定参考。
        self.necessary_plan = self.necessary.copy()
        self.obs_size = len(obs)
        return obs

    def _necessary(self, start):
        """按当前设备状态估算逐时段必要排放（kg CO2）。

        影子设备复制实际设备状态后沿最小必要功率推进，不影响真实设备。
        """
        c = self.cfg
        hvac = HVAC(c.dt, self.day.outdoor)
        hvac.temp = self.hvac.temp.copy()
        bes = BES(c.dt, c.horizon)
        bes.energy = self.bes.energy
        ev = EVFleet(c.dt, c.horizon)
        ev.energy = self.ev.energy.copy()
        return necessary_emissions(self.day, c.dt, c.horizon, (hvac, bes, ev), start)

    def _observe(self):
        t, c, d = self.t, self.cfg, self.day
        self.bounds = np.array([dev.bounds(t) for dev in self.devices])
        self.rpcd = signals(self.net[t], d.price[t], d.mu[t], self.ev.pressure(t))
        self.necessary = self._necessary(t)
        # 碳预算边界：剩余配额先预留未来刚性需求的必要排放，再限制本时段购电功率。
        future = float(self.necessary[t + 1:].sum())
        left = max(0., c.quota - self.emitted)
        available = max(0., left - future)
        carbon_limit = available / (d.mu[t] * c.dt) if d.mu[t] > 0 else np.inf
        self.cap = min(c.grid_limit, carbon_limit) - self.net[t]
        # 按命名下标填充，布局常量即真实布局：改顺序而不改常量会立刻报错。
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
        state[OBS_BOUNDS:] = self.bounds.ravel() / 300.
        return state

    def step(self, action):
        t, c, d = self.t, self.cfg, self.day
        if t >= c.horizon:
            raise RuntimeError("Episode finished, call reset()")
        request, coord = coordinate(action, self.bounds, self.rpcd, self.q, self.cap)
        power, shortfall = project(coord, self.bounds, self.cap, net=self.net[t])
        info = settle(c, self.net[t], power, d.price[t], d.mu[t], self.emitted, d.pv[t] + d.wind[t])
        self.emitted += info["emission"]
        comfort, bes_gap, ev_gap = [dev.step(t, p) for dev, p in zip(self.devices, power)]
        self.t += 1
        done = self.t == c.horizon
        # 用实际物理状态更新队列。离站和日末的未满足量在事件发生时计入。
        # 碳配额按必要排放剖面分摊，归一化用 horizon 而不是一天 24 小时。
        total = float(self.necessary_plan.sum())
        share = self.necessary_plan[t] / total if total > 0 else 1 / c.horizon
        pressure = [self.hvac.pressure(t), self.bes.pressure(self.t),
                    self.ev.pressure(self.t) + ev_gap / (100 * c.dt),
                    (info["emission"] - share * c.quota) / (max(c.quota / c.horizon, 1.) * c.dt)]
        self.q, drift = update(self.q, pressure, c.dt)
        correction = float(np.sum(((power - coord) / 300.) ** 2))
        reward = -(info["cost"] / c.cost_scale + c.drift_weight * drift
                   + c.correction_weight * correction * c.dt)
        info.update(comfort=comfort, bes_gap=bes_gap, ev_gap=ev_gap, cap_shortfall=shortfall,
                    request=request, coordinated=coord, power=power, drift=drift, correction=correction)
        obs = np.zeros(self.obs_size, np.float32) if done else self._observe()
        return obs, float(reward), done, info
