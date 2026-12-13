"""V2G 机会、未来补能价格和车队可用预算。仅依赖本步输入。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from parkies.model.config import CampusConfig
from .signals import CoordSignals


def _lookahead(t: int, horizon: int, width: float) -> slice:
    # 保留原终点约定：最后一步仍以本步为价格参照。
    return slice(min(t + 1, horizon - 1), min(t + 1 + max(1, int(width)), horizon))


def future_opportunity(cfg, t, prices, emissions):
    """价格与碳强度的联合前瞻，是否启用由使用该信号的策略决定。"""
    if not prices.size:
        return 0.0
    stop = cfg.experiment.forecast_stop(t)
    prices = prices[:stop]
    window = _lookahead(t, stop, cfg.ev_v2g_lookahead_window / cfg.dt)
    pl = float(np.quantile(prices, 0.35))
    ph = float(np.quantile(prices, 0.75))
    pscore = np.clip((prices[window] - pl) / max(ph - pl, 1e-6), 0.0, 1.0)
    if emissions is None:
        mscore = np.zeros_like(pscore)
    else:
        ml, mh = float(cfg.external_mu_min), float(cfg.external_mu_max)
        mscore = np.clip((emissions[window] - ml) / max(mh - ml, 1e-6), 0.0, 1.0)
        if mscore.size != pscore.size and mscore.size != 1:
            return 0.0
    return float(np.clip(np.max(0.55 * pscore + 0.45 * mscore), 0.0, 1.0))


@dataclass(frozen=True)
class Market:
    """生命周期仅为本次协调。相同的车队净收益在第一次需要时计算一次。"""

    cfg: CampusConfig
    t: int
    prices: np.ndarray
    emissions: np.ndarray | None
    fallback_price: float
    fallback_mu: float
    scarcity: float
    round_trip_factor: float

    def effective_price(self, idx: int, peak: float = 0.0) -> float:
        cfg = self.cfg
        price = float(self.prices[min(idx, self.prices.size - 1)]) if self.prices.size else self.fallback_price
        mu = (
            float(self.emissions[min(idx, self.emissions.size - 1)])
            if self.emissions is not None and self.emissions.size
            else self.fallback_mu
        )
        carbon = (float(cfg.carbon_market_price) * mu) / 1000.0
        return float(price + float(cfg.ec_price_carbon_weight) * carbon + peak)

    @cached_property
    def recovery_price(self) -> float:
        cfg = self.cfg
        if not cfg.conservative_profit_v2g_enabled:
            return 0.0
        window = _lookahead(self.t, cfg.experiment.forecast_stop(self.t), cfg.v2g_profit_lookahead_window / cfg.dt)
        values = [self.effective_price(j) for j in range(window.start, window.stop)]
        q = float(cfg.v2g_profit_future_quantile)
        if not values or not 0 <= q <= 1:
            return self.effective_price(self.t)
        return float(np.quantile(np.asarray(values, dtype=float), q))

    @cached_property
    def net(self) -> float:
        cfg = self.cfg
        now = self.effective_price(self.t, float(cfg.v2g_peak_value_max) * self.scarcity)
        deg = float(cfg.ev_deg_cost_dis) + float(cfg.ev_deg_cost_ch) * self.round_trip_factor
        return now - self.recovery_price * self.round_trip_factor - deg


@dataclass(frozen=True, slots=True)
class Forecast:
    future_opportunity: float
    debt: np.ndarray
    market: Market
    high_value: bool


def forecast(cfg, t, prices, emissions, debt, n, eta_ch, eta_dis, signal, sig: CoordSignals, diag):
    prices = np.asarray(prices, dtype=float)
    emissions = None if emissions is None else np.asarray(emissions, dtype=float)
    opportunity = future_opportunity(cfg, t, prices, emissions) if cfg.ev_v2g_trade_reserve_enabled else 0.0
    debt = np.asarray(debt, dtype=float).reshape(-1)
    if debt.size < n:
        debt = np.resize(debt, n)
    diag["EV_V2GFutureOpp"] = opportunity
    diag["EV_V2GRecoveryDebtKWh"] = float(np.sum(debt)) if debt.size else 0.0
    factor = 1.0 / max(float(eta_ch) * float(eta_dis), 1e-6) if n else 1.0
    market = Market(
        cfg,
        t,
        prices,
        emissions,
        float(getattr(signal, "price", 0.70)),
        float(getattr(signal, "mu", cfg.external_mu_base)),
        sig.scarcity,
        factor,
    )
    diag["EV_V2GProfitFutureEff"] = market.recovery_price
    high_value = (
        (float(sig.price) >= float(cfg.v2g_price_threshold))
        or (float(sig.highcarbon) >= float(cfg.v2g_carbon_threshold))
        or (float(sig.scarcity) >= float(cfg.v2g_grid_pressure_threshold))
    )
    if not bool(cfg.v2g_requires_high_value_window):
        high_value = True
    diag["EV_V2GHighValueWindow"] = 1.0 if high_value else 0.0
    return Forecast(opportunity, debt, market, high_value)


def opportunity_score(cfg, sig: CoordSignals, envlp) -> float:
    ev_soft_mean = float(getattr(envlp, "ev_soft_pressure_mean", 0.0))
    v2g_opp = (
        float(cfg.ev_v2g_opp_price_w) * sig.price
        + float(cfg.ev_v2g_opp_carbon_w) * sig.highcarbon
        + float(cfg.ev_v2g_opp_scarcity_w) * sig.scarcity
        + float(cfg.ev_v2g_opp_flex_w) * float(envlp.ev_flexibility_mean)
        - float(cfg.ev_v2g_opp_q_penalty_w) * sig.qE
        - float(cfg.ev_v2g_opp_pressure_penalty_w) * ev_soft_mean
    )
    v2g_opp = float(np.clip(v2g_opp, 0.0, 1.0))
    return v2g_opp


def discharge_budget(cfg, sig, envlp, outlook: Forecast, budget, score, diag):
    """顺序固定为机会下限、队列折减、保守收益下限。实验开关在资源层统一应用。"""
    if bool(cfg.ev_v2g_opportunity_floor_enabled) and envlp.ev_dis_max > 1e-9:
        thr = float(cfg.ev_v2g_opp_threshold)
        if score > thr and sig.qE < float(cfg.ev_v2g_global_q_hard):
            floor_kw = float(cfg.ev_v2g_budget_floor_frac) * score * float(envlp.ev_dis_max)
            if floor_kw > budget:
                diag["EV_V2GOpportunityFloorKW"] = float(floor_kw - budget)
                budget = floor_kw
    q_soft = float(cfg.ev_v2g_global_q_soft)
    q_hard = float(cfg.ev_v2g_global_q_hard)
    if sig.qE >= q_hard:
        budget = 0.0
        diag["EV_GlobalV2GBlockedByQ"] = 1
        diag["EV_V2GGlobalBudgetScale"] = 0.0
    elif sig.qE > q_soft:
        scale = float(np.clip((q_hard - sig.qE) / max(q_hard - q_soft, 1e-6), 0.0, 1.0))
        budget *= scale
        diag["EV_V2GGlobalBudgetScale"] = scale
    if bool(cfg.conservative_profit_v2g_enabled) and bool(cfg.v2g_profit_budget_enabled) and envlp.ev_dis_max > 1e-9:
        base_net = outlook.market.net
        margin = float(cfg.v2g_profit_margin)
        diag["EV_V2GProfitFleetNet"] = float(base_net)
        if outlook.high_value and base_net > margin and sig.qE < q_hard:
            lev = float(np.clip((base_net - margin) / max(float(cfg.v2g_profit_score_scale), 1e-6), 0.0, 1.0))
            p_floor = float(cfg.v2g_profit_budget_frac) * lev * float(envlp.ev_dis_max)
            p_floor = min(p_floor, float(cfg.v2g_profit_budget_cap_frac) * float(envlp.ev_dis_max))
            if p_floor > budget:
                diag["EV_V2GProfitBudgetKW"] = float(p_floor - budget)
                budget = p_floor
    return budget
