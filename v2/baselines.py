"""规则、滚动时域与 Lyapunov 队列三类无训练基线。

动作与学习型智能体一致：三维净预算，顺序固定为 HVAC、BES、EV，取值 [-1, 1]，
正值表示充或蓄的方向，负值表示放或释的方向。基线只读取观测，不访问场景数据，
因此与学习型方法在同一批验证日与测试日上可以直接对比。
"""
import numpy as np

from .env import (OBS_BOUNDS as BOUNDS, OBS_BES as BES_FEATURE, OBS_CAP as CAP,
                  OBS_CARBON as CARBON_LEFT, OBS_EV as EV_FEATURE,
                  OBS_HVAC as HVAC_FEATURE, OBS_NET as NET, OBS_OUTDOOR as OUTDOOR,
                  OBS_QUEUE as QUEUE, OBS_RPCD as RPCD, OBS_SIZE, OBS_TIME as TIME)

# 观测布局的唯一真源是 v2/env.py，这里只做别名转发，
# 避免 env 改版后基线按硬编码下标静默错位。

# RPCD 归一化常数，取自 v2/control/rpcd.py 的 signals()。
PRICE_BASE, PRICE_SCALE = .3, .9
MU_BASE, MU_SCALE = .3, .6

# 分时电价在 RPCD 价格坐标上的位置：谷 .34、平 .68、峰 1.12 元/kWh，
# 对应信号 .044、.422、.911，阈值取在相邻档之间。
LOW_PRICE, HIGH_PRICE = .25, .65

# HVAC 温度特征的反归一化常数，取自 v2/models/hvac.py。
TEMP_OFFSET, TEMP_SCALE = 24.5, 5.5


class _Baseline:
    """基线公共部分：校验观测与动作，并把日内统计限制在同一天内。

    观测首项是日内时间比例，回退即视为新的一天，于是逐日评估不会互相污染。
    """

    def __init__(self):
        self._time = -1.

    def _reset_day(self):
        """子类覆盖：清空当日累计量。"""

    def _decide(self, obs):
        """子类覆盖：返回三维净预算。"""
        raise NotImplementedError("Baselines must implement _decide")

    def act(self, obs, explore=False):
        """基线是确定性策略，explore 参数只为与学习型智能体保持同一接口。"""
        obs = np.asarray(obs, dtype=np.float64)
        if obs.shape != (OBS_SIZE,) or not np.isfinite(obs).all():
            raise ValueError(f"Expected a finite observation of length {OBS_SIZE}")
        if obs[TIME] <= self._time:
            self._reset_day()
        self._time = obs[TIME]
        action = np.asarray(self._decide(obs), dtype=np.float64)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Baseline produced an invalid action")
        return np.clip(action, -1., 1.)


class Rule(_Baseline):
    """价格驱动规则：谷电充电蓄冷、峰电放电，不读取碳与队列信号。

    规则只看 RPCD 的电价信号，按谷、平、峰三档给出固定的净预算幅值。
    设备可行区间与共享容量由环境的投影层处理，规则本身不感知缺口。
    """

    VALLEY = (.2, .8, .8)    # HVAC 蓄冷、BES 充电、EV 充电
    FLAT = (0., .3, .3)      # 平段维持小幅度充电
    PEAK = (-.3, -.8, -.2)   # 峰段 HVAC 降功率、BES 放电、EV 小幅放电

    def _decide(self, obs):
        price = obs[RPCD + 1]
        if price < LOW_PRICE:
            return self.VALLEY
        if price < HIGH_PRICE:
            return self.FLAT
        return self.PEAK


class MPC(_Baseline):
    """滚动时域启发式：比较当前价与窗口均价、碳强度后决定方向与幅度。

    窗口取当日最近若干步，窗口均价代表当前时段的参考水平；当日已观测的
    价差与碳差用于归一化，谷段用位置项补足窗口均价在日初无法区分的问题。
    """

    WINDOW = 8            # 滚动窗口步数，15 分钟步长下为 2 h
    PRICE_WEIGHT = .75    # 价格项权重
    CARBON_WEIGHT = .25   # 碳强度项权重
    HVAC_GAIN = .5        # HVAC 对同一信号的响应比例
    EV_GAIN = .8          # EV 对同一信号的响应比例

    def __init__(self):
        super().__init__()
        self._reset_day()

    def _reset_day(self):
        self._prices = []
        self._mus = []

    def _decide(self, obs):
        price = PRICE_BASE + PRICE_SCALE * obs[RPCD + 1]
        mu = MU_BASE + MU_SCALE * obs[RPCD + 2]
        self._prices.append(price)
        self._mus.append(mu)
        window_price = float(np.mean(self._prices[-self.WINDOW:]))
        window_mu = float(np.mean(self._mus[-self.WINDOW:]))
        price_span = max(max(self._prices) - min(self._prices), 1e-6)
        mu_span = max(max(self._mus) - min(self._mus), 1e-6)
        # 位置项：当前价在当日已观测区间中的相对高度，谷为正、峰为负。
        level = float(np.clip((.5 - (price - min(self._prices)) / price_span) * 2, -1., 1.))
        # 偏离项：当前价相对窗口均价的差距，按当日价差归一。
        deviation = float(np.clip((window_price - price) / price_span * 2, -1., 1.))
        margin = .5 * level + .5 * deviation
        # 碳强度项：当前碳强度低于窗口均价时充电更划算。
        carbon = float(np.clip((window_mu - mu) / mu_span, -1., 1.))
        score = float(np.clip(self.PRICE_WEIGHT * margin + self.CARBON_WEIGHT * carbon, -1., 1.))
        return score * np.array([self.HVAC_GAIN, 1., self.EV_GAIN])


class PureLyap(_Baseline):
    """只看 Lyapunov 队列压力的策略，不读取电价与碳强度信号。

    队列给出压力大小，方向由设备自身状态确定：HVAC 用温度相对舒适带
    中心的偏差，BES 用荷电相对日末目标的偏差，EV 的队列本身只表示
    离站进度落后，因此只在落后时充电。碳预算队列不参与方向判断，
    只压制充电幅度，避免高碳时段继续从电网取电。
    """

    OCCUPIED = (8., 18.)   # 办公时段，对应舒适带 (23, 26)
    BAND_CENTER = 24.5
    BAND_HALF = 1.5
    VACANT_CENTER = 25.    # 非办公时段，对应舒适带 (20, 30)
    VACANT_HALF = 5.
    BES_TARGET = .5        # 电池日末目标荷电比例
    HVAC_GAIN = 1.
    BES_GAIN = 1.
    EV_GAIN = 1.
    CARBON_GAIN = .1       # 碳队列对充电幅度的压制强度

    def _decide(self, obs):
        queue = obs[QUEUE:QUEUE + 4]
        occupied = self.OCCUPIED[0] <= obs[TIME] * 24 < self.OCCUPIED[1]
        center = self.BAND_CENTER if occupied else self.VACANT_CENTER
        half = self.BAND_HALF if occupied else self.VACANT_HALF
        temps = obs[HVAC_FEATURE:HVAC_FEATURE + 3] * TEMP_SCALE + TEMP_OFFSET
        error = float(np.mean(temps) - center)
        hvac = float(np.clip(self.HVAC_GAIN * error / half, -1., 1.))
        delta = self.BES_TARGET - obs[BES_FEATURE]
        bes = float(np.clip(self.BES_GAIN * queue[1] * np.sign(delta), -1., 1.))
        ev = float(np.clip(self.EV_GAIN * queue[2], 0., 1.))
        throttle = 1. / (1. + self.CARBON_GAIN * max(queue[3], 0.))
        return np.array([hvac, bes * throttle, ev])


BASELINES = {"Rule": Rule, "MPC": MPC, "PureLyap": PureLyap}

# 允许按后缀名引用，避免调用方在类名与用途名之间反复猜测。
RulePolicy, MPCPolicy, PureLyapPolicy = Rule, MPC, PureLyap
