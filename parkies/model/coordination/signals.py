"""协调器的信号层：RPCD 电-碳-服务信号 + 协调上下文。

论文 §4.3.2 只定义四个信号：

    R = 可再生能源富余度
    P = 电价归一化
    C = 碳排放压力
    D = EV 截止服务压力

本文件把它们与协调器需要的其余上下文（功率平衡、队列影子价）放在一起，
因为它们是**同一次计算、同一个消费者**，拆开只会让人来回跳。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from parkies.core.numeric import profiles, quantile

import numpy as np


def _mu_norm(mu: float, lo: float, hi: float) -> float:
    """碳因子归一化到 [0, 1.5]：RPCD 的 C 分量，全库唯一实现。"""
    return float(np.clip((float(mu) - float(lo)) / max(float(hi) - float(lo), 1e-6), 0.0, 1.5))


# ======================================================================
# RPCD 电-碳-服务耦合信号
# ======================================================================
@dataclass(frozen=True)
class RPCDSignals:
    """四维耦合信号 R/P/C/D 及其派生量（字段与原 CarbonLoadSignal 完全一致）。"""
    price: float
    mu: float
    price_low: float
    price_high: float
    mu_low: float
    mu_high: float
    renewable_available: float
    renewable_surplus: float
    renewable_net_margin: float
    renewable_deficit: float
    renewable_ratio: float
    renewable_low: float
    renewable_high: float
    renewable_score: float
    grid_pressure: float
    q_carbon: float
    ec_price: float
    low_price: bool
    high_price: bool
    low_carbon: bool
    high_carbon: bool
    low_renewable: bool
    high_renewable: bool
    charge_score: float
    discharge_score: float
    shift_to_low_carbon_score: float
    mode: str

    # ---- 四个规范分量 ----
    @property
    def R(self) -> float:
        """可再生能源富余度。"""
        return float(self.renewable_score)

    @property
    def P(self) -> float:
        """电价归一化（高电价 → 更倾向放电）。"""
        width = self.price_high - self.price_low
        if width <= 1e-9:
            return 0.5
        return float(np.clip((self.price - self.price_low) / width, 0.0, 1.0))

    @property
    def mu_norm(self) -> float:
        """碳因子归一化（C 的规范形式）。"""
        return _mu_norm(self.mu, self.mu_low, self.mu_high)

    @property
    def C(self) -> float:
        """归一化碳因子。碳预算压力由队列 qC 提供。"""
        return self.mu_norm

    @property
    def lowcarbon(self) -> float:
        return max(0.0, 1.0 - float(self.mu_norm))

    @property
    def highcarbon(self) -> float:
        return max(0.0, float(self.mu_norm))


def build_rpcd(env, t: int, *, price: float, mu: float, base_load: float,
               hvac_load: float, renewable: float, grid_buy=None,
               ev_must_charge: float = 0.0) -> RPCDSignals:
    """构造 RPCD 电-碳-服务耦合信号（逐字自 CarbonLoadController.signal 迁出）。"""
    cfg = env.cfg
    d = getattr(env, "data", {})
    prices = d.get("price", np.array([price])) if isinstance(d, dict) else np.array([price])
    stop = cfg.experiment.forecast_stop(t)
    prices = prices[:stop]
    price_low = float(getattr(cfg, "carbon_price_low", quantile(prices, 0.35, price)))
    price_high = float(getattr(cfg, "carbon_price_high", quantile(prices, 0.70, price)))

    # Dynamic carbon thresholds relative to current day/profile.
    mu_low_cfg = cfg.carbon_mu_low
    mu_high_cfg = cfg.carbon_mu_high
    try:
        _pv, _wt, _base_sum = profiles(env)
        _mu_prof = np.asarray([
            env._grid_mu(k, float(_pv[k]), float(_wt[k]), float(_base_sum[k]) + 1.0)
            for k in range(min(stop, len(_pv)))
        ], dtype=float)
        mu_low_dyn = quantile(_mu_prof, 0.35, mu)
        mu_high_dyn = quantile(_mu_prof, 0.70, mu)
    except Exception:
        mu_low_dyn, mu_high_dyn = 0.48, 0.58
    mu_low = float(mu_low_dyn if mu_low_cfg is None else mu_low_cfg)
    mu_high = float(mu_high_dyn if mu_high_cfg is None else mu_high_cfg)

    # Renewable adequacy score.  R in RPCD should mean whether
    # PV/WT is sufficient after the inflexible base load, neutral HVAC
    # requirement and EV must-charge pressure, not merely that PV/WT is high.
    # This avoids creating artificial grid peaks by charging EV/BES at hours
    # with high PV but even higher load.
    _ev_must = max(float(ev_must_charge), 0.0) if cfg.omit_signal != "D" and cfg.ev_must_charge_in_renewable_signal else 0.0
    _hvac_for_r = max(float(hvac_load), 0.0) if bool(cfg.hvac_base_in_renewable_signal) else 0.0
    if bool(cfg.rpcd_net_renewable_enabled):
        flex_load = max(float(base_load) + _hvac_for_r + _ev_must, 1e-6)
    else:
        flex_load = max(float(base_load) + float(hvac_load), 1e-6)
    renewable_available = max(float(renewable), 0.0)
    renewable_net_margin = renewable_available - flex_load
    renewable_surplus = max(renewable_net_margin, 0.0)
    renewable_deficit = max(-renewable_net_margin, 0.0)
    renewable_ratio = renewable_available / flex_load
    try:
        _pv, _wt, _base_sum = profiles(env)
        _ren_ratio_prof = (_pv[:stop] + _wt[:stop]) / np.maximum(_base_sum[:stop], 1e-6)
        renewable_low = quantile(_ren_ratio_prof, float(cfg.renewable_low_quantile), renewable_ratio)
        renewable_high = quantile(_ren_ratio_prof, float(cfg.renewable_high_quantile), renewable_ratio)
    except Exception:
        renewable_low, renewable_high = 0.6, 1.1
    low_renewable = renewable_ratio <= renewable_low or renewable_net_margin < -float(cfg.renewable_net_margin_tol) * flex_load
    # High renewable requires actual/near net adequacy, not just a high raw PV/WT profile.
    _near_surplus = renewable_net_margin >= -float(cfg.renewable_net_margin_tol) * flex_load
    high_renewable = renewable_surplus > 1e-6 or (renewable_ratio >= renewable_high and _near_surplus)
    renewable_score = float(np.clip((renewable_ratio - renewable_low) / max(renewable_high - renewable_low, 1e-6), 0.0, 1.0))
    if renewable_net_margin < 0:
        renewable_score *= float(np.clip(1.0 + renewable_net_margin / max(flex_load, 1.0), 0.0, 1.0))
    if renewable_surplus > 1e-6:
        renewable_score = max(renewable_score, float(np.clip(renewable_surplus / max(flex_load, 1.0), 0.0, 1.0)))

    if grid_buy is None:
        grid_pressure = max(flex_load - renewable_available, 0.0)
    else:
        grid_pressure = max(float(grid_buy), 0.0)
    carbon_price = float(cfg.carbon_market_price)
    ec_price = float(price) + float(cfg.ec_price_carbon_weight) * carbon_price * float(mu) / 1000.0
    low_price = price <= price_low
    high_price = price >= price_high
    low_carbon = mu <= mu_low
    high_carbon = mu >= mu_high

    # A5 仅屏蔽相应的调度信息。计费、排放和安全层继续读取真实物理量。
    omit = cfg.omit_signal
    if omit == "R":
        renewable_score = renewable_ratio = 0.
        high_renewable = low_renewable = False
    elif omit == "P":
        price = 0.
        ec_price = float(cfg.ec_price_carbon_weight) * carbon_price * float(mu) / 1000.
        high_price = low_price = False
    elif omit == "C":
        mu = 0.
        ec_price = float(price)
        high_carbon = low_carbon = False

    # Scores are guidance signals for teacher/state only.
    charge_score = 0.0
    discharge_score = 0.0
    if low_price:
        charge_score += 0.28
    if low_carbon:
        charge_score += 0.32
    charge_score += float(cfg.renewable_charge_weight) * renewable_score
    if high_price:
        discharge_score += 0.32
    if high_carbon:
        discharge_score += 0.34
    if low_renewable:
        discharge_score += float(cfg.renewable_discharge_weight)
    if grid_pressure > 0 and omit != "R":
        discharge_score += min(0.16, grid_pressure / max(float(cfg.grid_scale), 1.0))
    charge_score = float(np.clip(charge_score, 0.0, 1.0))
    discharge_score = float(np.clip(discharge_score, 0.0, 1.0))
    shift_score = float(np.clip(discharge_score - charge_score, -1.0, 1.0))

    if high_renewable and (low_price or low_carbon):
        mode = "renewable_absorb"
    elif high_price and high_carbon and low_renewable:
        mode = "high_price_high_carbon_release"
    elif high_renewable:
        mode = "renewable_surplus_absorb"
    elif low_carbon:
        mode = "low_carbon_absorb"
    elif high_carbon:
        mode = "high_carbon_release"
    else:
        mode = "neutral"
    return RPCDSignals(
        price=float(price), mu=float(mu), price_low=price_low, price_high=price_high,
        mu_low=mu_low, mu_high=mu_high,
        renewable_available=float(renewable_available), renewable_surplus=float(renewable_surplus),
        renewable_net_margin=float(renewable_net_margin), renewable_deficit=float(renewable_deficit),
        renewable_ratio=float(renewable_ratio), renewable_low=float(renewable_low), renewable_high=float(renewable_high),
        renewable_score=float(renewable_score), grid_pressure=float(grid_pressure),
        q_carbon=0. if omit == "C" else float(env.queues.carbon), ec_price=float(ec_price),
        low_price=bool(low_price), high_price=bool(high_price),
        low_carbon=bool(low_carbon), high_carbon=bool(high_carbon),
        low_renewable=bool(low_renewable), high_renewable=bool(high_renewable),
        charge_score=charge_score, discharge_score=discharge_score,
        shift_to_low_carbon_score=shift_score, mode=mode)


@dataclass(frozen=True)
class RPCD4:
    """RPCD 四个规范分量（轻量视图）。"""

    R: float
    P: float
    C: float
    D: float

    @property
    def lowcarbon(self) -> float:
        return max(0.0, 1.0 - float(self.C))

    @property
    def highcarbon(self) -> float:
        return max(0.0, float(self.C))


def components(signal_obj, qE: float = 0.0) -> RPCD4:
    """从已构造的 RPCD 信号中取出四个规范分量（不改数值）。"""
    if signal_obj is None:
        return RPCD4(R=0.0, P=0.0, C=0.5, D=float(min(max(qE, 0.0), 3.0)) / 3.0)
    R, P, C = signal_obj.R, signal_obj.P, signal_obj.C
    D = float(min(max(qE, 0.0), 3.0)) / 3.0
    return RPCD4(R=R, P=P, C=C, D=D)


def normalize(signal_obj) -> dict:
    """兼容需要字典形式的调用方，分量定义统一取自 components。"""

    def g(name, default=0.0):
        return float(getattr(signal_obj, name, default)) if signal_obj is not None else float(default)

    def b(name):
        return bool(getattr(signal_obj, name, False)) if signal_obj is not None else False

    rpcd = components(signal_obj, 0.0)
    return {
        "charge_score": g("charge_score"),
        "discharge_score": g("discharge_score"),
        "renewable_score": rpcd.R,
        "price_norm": rpcd.P,
        "mu_norm": rpcd.C,
        "lowcarbon": rpcd.lowcarbon,
        "highcarbon": rpcd.highcarbon,
        "high_ren": b("high_renewable"),
        "low_carbon": b("low_carbon"),
        "high_carbon": b("high_carbon"),
        "high_price": b("high_price"),
        "low_ren": b("low_renewable"),
    }


# ======================================================================
# 协调上下文：RPCD + 功率平衡 + 队列影子价
# ======================================================================

@dataclass(frozen=True)
class CoordSignals:
    # ---- RPCD 电-碳-服务 ----
    charge: float          # 充电有利度
    discharge: float       # 放电有利度
    renewable: float       # 可再生富余度
    price: float           # 电价归一化
    mu_norm: float         # 碳因子归一化
    lowcarbon: float       # 低碳时段指示（连续）
    highcarbon: float      # 高碳时段指示（连续）

    # ---- 功率平衡 ----
    p_net0: float          # 本步净购电（含 EV 必须充电）
    surplus: float         # 富余度 [0,1]
    scarcity: float        # 缺电度 [0,1]

    # ---- 队列影子价 ----
    d: float               # RPCD 的 D:EV 截止服务压力

    # ---- 队列影子价 ----
    qC: float              # 碳预算队列
    qT: float              # HVAC 舒适队列（全局均值）
    qB: float              # BES 恢复队列
    qE: float              # EV 截止队列（全局均值）
    qT_arr: np.ndarray = field(default_factory=lambda: np.zeros(1))
    qE_arr: np.ndarray = field(default_factory=lambda: np.zeros(1))


def build_signals(env, signal, *, bs: float, hp, pv: float, wt: float, envlp) -> CoordSignals:
    """从队列影子价、RPCD 信号与功率平衡构造一组共享信号。"""
    cfg = env.cfg

    qp = env._queue_shadow_prices()
    qT_arr = np.asarray(env.queues.comfort, dtype=float).reshape(-1)
    qE_arr = np.asarray(
        env.queues.ev_deadline, dtype=float).reshape(-1)

    if cfg.omit_signal == "D":
        qp = dict(qp, qE=0.)
        qE_arr = np.zeros_like(qE_arr)
    elif cfg.omit_signal == "C":
        qp = dict(qp, qC=0.)
    rpcd = components(signal, float(qp["qE"]))

    p_net0 = float(bs + np.sum(hp) + float(envlp.ev_must_ch_total) - pv - wt)
    cap_scale = max(float(cfg.grid_contract_cap), 1.0)

    return CoordSignals(
        charge=float(signal.charge_score) if signal else 0.0,
        discharge=float(signal.discharge_score) if signal else 0.0,
        renewable=rpcd.R,
        price=0. if cfg.omit_signal == "P" else rpcd.P,
        mu_norm=0. if cfg.omit_signal == "C" else rpcd.C,
        lowcarbon=0. if cfg.omit_signal == "C" else rpcd.lowcarbon,
        highcarbon=0. if cfg.omit_signal == "C" else rpcd.highcarbon,
        p_net0=p_net0,
        surplus=0. if cfg.omit_signal == "R" else float(np.clip(-p_net0 / cap_scale, 0.0, 1.0)),
        scarcity=0. if cfg.omit_signal == "R" else float(np.clip(p_net0 / cap_scale, 0.0, 1.0)),
        d=rpcd.D,
        qC=float(qp["qC"]),
        qT=float(qp["qT"]),
        qB=float(qp["qB"]),
        qE=float(qp["qE"]),
        qT_arr=qT_arr,
        qE_arr=qE_arr,
    )
