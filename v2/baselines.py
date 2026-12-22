"""v2/baselines.py
两类无训练基线（与学习型智能体同接口 act(obs, explore) -> 3 维动作，取值 [-1, 1]）：
    Rule      价格驱动规则：谷电充、峰电放；
    MPC       滚动时域启发式：比较当前价/碳强度与当日窗口。
动作顺序固定为 [HVAC, BES, EV]；基线只读观测，不访问场景数据。
"""
import numpy as np

from .control.rpcd import MU_BASE, MU_SCALE, PRICE_BASE, PRICE_SCALE
from .env import OBS_RPCD as RPCD, OBS_SIZE, OBS_TIME as TIME

# 分时电价在 RPCD 价格坐标上的位置：谷 .34、平 .68、峰 1.12
# 对应信号 .044、.422、.911，阈值取相邻档之间
LOW_PRICE, HIGH_PRICE = .25, .65

# %% 公共部分：观测校验、动作校验、跨天自动重置
class _Baseline:
    def __init__(self):
        self._time = -1.

    def _reset_day(self):
        pass

    def _decide(self, obs):
        raise NotImplementedError("Baselines must implement _decide")

    def act(self, obs, explore=False):
        obs = np.asarray(obs, dtype=np.float64)
        if obs.shape != (OBS_SIZE,) or not np.isfinite(obs).all():
            raise ValueError(f"Expected a finite observation of length {OBS_SIZE}")
        # 观测首项是日内时间比例，回退即视为新的一天
        if obs[TIME] <= self._time:
            self._reset_day()
        self._time = obs[TIME]
        action = np.asarray(self._decide(obs), dtype=np.float64)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Baseline produced an invalid action")
        return np.clip(action, -1., 1.)


# %% 1. Rule：只按电价信号三档动作
class Rule(_Baseline):
    VALLEY = (.2, .8, .8)     # 谷：HVAC 蓄冷、BES 充电、EV 充电
    FLAT = (0., .3, .3)       # 平：小幅度充电
    PEAK = (-.3, -.8, -.2)    # 峰：HVAC 降功率、BES 放电、EV 小幅放电

    def _decide(self, obs):
        price = obs[RPCD + 1]
        if price < LOW_PRICE:
            return self.VALLEY
        if price < HIGH_PRICE:
            return self.FLAT
        return self.PEAK


# %% 2. MPC：当前价/碳强度对比滚动窗口
class MPC(_Baseline):
    WINDOW = 8             # 最近 8 步（15 min 步长下 2 h）
    PRICE_WEIGHT = .75
    CARBON_WEIGHT = .25
    HVAC_GAIN = .5
    EV_GAIN = .8

    def __init__(self):
        super().__init__()
        self._reset_day()

    def _reset_day(self):
        self._prices = []
        self._mus = []

    def _decide(self, obs):
        # 1) 反归一化价格、碳强度，并入当日窗口
        price = PRICE_BASE + PRICE_SCALE * obs[RPCD + 1]
        mu = MU_BASE + MU_SCALE * obs[RPCD + 2]
        self._prices.append(price)
        self._mus.append(mu)
        window_price = float(np.mean(self._prices[-self.WINDOW:]))
        window_mu = float(np.mean(self._mus[-self.WINDOW:]))
        price_span = max(max(self._prices) - min(self._prices), 1e-6)
        mu_span = max(max(self._mus) - min(self._mus), 1e-6)

        # 2) 位置项（谷正峰负）+ 偏离项（低于窗口均值为正）
        level = float(np.clip((.5 - (price - min(self._prices)) / price_span) * 2, -1., 1.))
        deviation = float(np.clip((window_price - price) / price_span * 2, -1., 1.))
        margin = .5 * level + .5 * deviation

        # 3) 碳强度项：低于窗口均价为正
        carbon = float(np.clip((window_mu - mu) / mu_span, -1., 1.))
        score = float(np.clip(self.PRICE_WEIGHT * margin + self.CARBON_WEIGHT * carbon, -1., 1.))
        return score * np.array([self.HVAC_GAIN, 1., self.EV_GAIN])
