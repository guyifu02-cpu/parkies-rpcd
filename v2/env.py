"""RPCD-LyDDPG 日调度环境，功率向量顺序固定为 HVAC、BES、EV。"""
import numpy as np

from .config import Config
from .control.coordination import coordinate
from .control.lyapunov import update
from .control.rpcd import signals
from .control.safety import project
from .data import scenario
from .models.bes import BES
from .models.ev import EVFleet
from .models.grid import settle
from .models.hvac import HVAC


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
        # 参照中性运行的逐步排放分配日预算。后续实际支出会改变余量。
        self.plan = self._carbon_plan()
        self.remaining = np.cumsum(self.plan[::-1])[::-1]
        obs = self._observe()
        self.obs_size = len(obs)
        return obs

    def _carbon_plan(self):
        c = self.cfg
        hvac, ev = HVAC(c.dt, self.day.outdoor), EVFleet(c.dt, c.horizon)
        grid = self.net.copy()
        for t in range(c.horizon):
            for device in (hvac, ev):
                neutral = device.bounds(t)[1]
                grid[t] += neutral
                device.step(t, neutral)
        return np.maximum(grid, 0.) * self.day.mu * c.dt

    def _observe(self):
        t, c, d = self.t, self.cfg, self.day
        self.bounds = np.array([dev.bounds(t) for dev in self.devices])
        self.rpcd = signals(self.net[t], d.price[t], d.mu[t], self.ev.pressure(t))
        left = max(0., c.quota - self.emitted)
        # 当前使用中性计划的份额，剩余预算随实际排放滚动更新。
        fraction = self.plan[t] / self.remaining[t] if self.remaining[t] else 1.
        budget = left * fraction
        carbon_limit = budget / (d.mu[t] * c.dt) if d.mu[t] > 0 else np.inf
        self.cap = min(c.grid_limit, carbon_limit) - self.net[t]
        state = [t / c.horizon, self.net[t] / 1000, d.outdoor[t] / 40,
                 left / max(c.quota, 1.), self.cap / 1000, *self.rpcd, *self.q]
        for dev in self.devices:
            state.extend(dev.features(t))
        state.extend(self.bounds.ravel() / 300.)
        return np.asarray(state, dtype=np.float32)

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
        share = self.plan[t] / self.remaining[0] if self.remaining[0] else 1 / c.horizon
        pressure = [self.hvac.pressure(t), self.bes.pressure(self.t),
                    self.ev.pressure(self.t) + ev_gap / (100 * c.dt),
                    (info["emission"] - share * c.quota) / (max(c.quota / 24, 1.) * c.dt)]
        self.q, drift = update(self.q, pressure, c.dt)
        correction = float(np.sum(((power - coord) / 300.) ** 2))
        reward = -(info["cost"] / c.cost_scale + c.drift_weight * drift
                   + c.correction_weight * correction * c.dt)
        info.update(comfort=comfort, bes_gap=bes_gap, ev_gap=ev_gap, cap_shortfall=shortfall,
                    request=request, coordinated=coord, power=power, drift=drift, correction=correction)
        obs = np.zeros(self.obs_size, np.float32) if done else self._observe()
        return obs, float(reward), done, info
