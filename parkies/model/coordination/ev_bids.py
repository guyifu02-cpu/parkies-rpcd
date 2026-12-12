"""按车型生成充放电候选。保留车型顺序和同一车型先充后放的插入顺序。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .signals import CoordSignals
from .v2g import Forecast


@dataclass(frozen=True, slots=True)
class VehicleSignals:
    fullness: float
    soft: float
    recovery: float
    pressure: float
    queue: float
    reserve: float
    debt: float


def _power_limit(cfg, sig, envlp, i, must, psoft, prec, ev_v2g_budget, diag):
    ev_dis_pmax = float(envlp.ev_dis_max_by_type[i]) if i < len(envlp.ev_dis_max_by_type) else 0.0
    if i < len(must) and must[i] > 1e-9:
        ev_dis_pmax = 0.0
        diag["EV_TypeV2GBlockedByMust"] += 1
    pressure_i = max(psoft, prec)
    p_hard = float(cfg.ev_v2g_pressure_hard)
    p_soft = float(cfg.ev_v2g_pressure_soft)
    qei = float(sig.qE_arr[i]) / max(float(cfg.coord_qev_norm), 1.0) if i < len(sig.qE_arr) else sig.qE
    qei = float(np.clip(qei, 0.0, 3.0))
    if pressure_i >= p_hard:
        ev_dis_pmax = 0.0
        diag["EV_TypeV2GBlockedByPressure"] += 1
    elif ev_dis_pmax > 0.0:
        press_gate = 1.0
        if pressure_i > p_soft:
            press_gate = float(np.clip((p_hard - pressure_i) / max(p_hard - p_soft, 1e-6), 0.0, 1.0))
        q_gate = float(
            np.clip((float(cfg.ev_v2g_global_q_hard) - qei) / max(float(cfg.ev_v2g_global_q_hard), 1e-6), 0.0, 1.0)
        )
        ev_dis_pmax *= float(np.clip((press_gate * q_gate) ** float(cfg.ev_v2g_soft_scale_power), 0.0, 1.0))
    ev_dis_pmax = min(ev_dis_pmax, ev_v2g_budget)
    return ev_dis_pmax, pressure_i, qei


def _reserve_and_debt(cfg, i, capacity, margin_by, outlook: Forecast):
    future_v2g_opp = outlook.future_opportunity
    ev_recovery_debt = outlook.debt
    reserve_signal = 0.0
    if bool(cfg.ev_v2g_trade_reserve_enabled):
        reserve_frac = float(cfg.ev_v2g_trade_reserve_frac)
        reserve_target = reserve_frac * capacity * future_v2g_opp
        margin_kwh = max(0.0, float(margin_by[i]) if i < len(margin_by) else 0.0)
        reserve_gap = max(0.0, reserve_target - margin_kwh)
        reserve_signal = (
            float(np.clip(reserve_gap / max(reserve_frac * capacity, 1e-6), 0.0, 1.0)) if reserve_frac > 1e-9 else 0.0
        )
    debt_signal = 0.0
    if bool(cfg.ev_v2g_recovery_debt_enabled) and i < len(ev_recovery_debt):
        debt_signal = float(
            np.clip(ev_recovery_debt[i] / max(capacity * float(cfg.ev_v2g_recovery_debt_cap_frac), 1.0), 0.0, 1.0)
        )
    return reserve_signal, debt_signal


def charge_value(cfg, sig: CoordSignals, intent, v: VehicleSignals, future_opportunity):
    """两条策略保留各自的加法次序，复用相同的前两项和后五项。"""
    value = float(cfg.mv_lowcarbon_w) * sig.lowcarbon + float(cfg.mv_renewable_w) * sig.renewable
    if cfg.ev_flex_clean_value_enabled:
        value = (
            value
            + float(cfg.mv_energy_balance_gain) * sig.surplus
            + float(cfg.ev_flex_service_q_w_clean) * v.queue
            + float(cfg.ev_flex_service_pressure_w_clean) * v.soft
            + float(cfg.ev_flex_recoverability_w_clean) * v.recovery
        )
    else:
        value = (
            value
            + float(cfg.mv_ev_q_ch_w) * v.queue
            + float(cfg.mv_ev_soft_pressure_w) * v.soft
            + 0.70 * v.recovery
            + float(cfg.mv_energy_balance_gain) * sig.surplus
        )
    return (
        value
        + float(cfg.mv_ev_trade_reserve_w) * future_opportunity * v.reserve
        + float(cfg.mv_ev_recovery_debt_w) * v.debt
        - float(cfg.mv_qc_w) * sig.qC * sig.mu_norm
        - float(cfg.mv_sat_w) * v.fullness
        + float(cfg.mv_action_bias) * float(intent.get("ev_flex", 0.0))
    )


def discharge_value(cfg, sig: CoordSignals, intent, v: VehicleSignals, potential, carbon, opportunity):
    return (
        float(cfg.mv_highcarbon_w) * sig.highcarbon
        + float(cfg.mv_price_w) * sig.price
        + float(cfg.mv_qc_w) * sig.qC
        + float(cfg.mv_ev_carbon_w) * carbon
        + float(cfg.mv_ev_v2g_potential_w) * potential
        + float(cfg.mv_ev_v2g_opp_w) * opportunity
        + float(cfg.mv_energy_balance_gain) * sig.scarcity
        - float(cfg.mv_ev_q_dis_w) * v.queue
        - float(cfg.mv_ev_pressure_dis_w) * v.pressure
        - float(cfg.mv_ev_deg_dis_w) * float(cfg.ev_deg_cost_dis)
        + float(cfg.mv_action_bias) * float(intent.get("ev_v2g", 0.0))
    )


def profit_value(cfg, intent, v: VehicleSignals, potential, market):
    service = float(cfg.v2g_service_risk_cost_w) * float(v.pressure) + float(cfg.v2g_queue_risk_cost_w) * float(v.queue)
    net = market.net - service
    score = (net - float(cfg.v2g_profit_margin)) / max(float(cfg.v2g_profit_score_scale), 1e-6)
    value = float(score) + 0.08 * potential + float(cfg.mv_action_bias) * float(intent.get("ev_v2g", 0.0))
    return value, float(net)


def _submit(cand, cfg, i, charge, discharge, ch_max, dis_max):
    if cfg.conservative_profit_v2g_enabled:
        if cfg.v2g_independent_candidate_enabled:
            cand.add("ev", i, "ch", charge, ch_max, "ev_flex")
            cand.add("ev", i, "dis", discharge, dis_max, "ev_v2g")
            return
        use_discharge = discharge > charge + float(cfg.v2g_profit_candidate_margin)
    else:
        use_discharge = not (charge >= discharge)
    if use_discharge:
        cand.add("ev", i, "dis", discharge, dis_max, "ev_v2g")
    else:
        cand.add("ev", i, "ch", charge, ch_max, "ev_flex")


def add_candidates(cand, cfg, sig, envlp, intent, budgets, ev_states, must, outlook: Forecast, opportunity, diag):
    profit_nets = []
    soft = np.asarray(getattr(envlp, "ev_soft_pressure_by_type", np.zeros(len(ev_states))), dtype=float)
    recp = np.asarray(envlp.ev_recoverability_pressure_by_type, dtype=float)
    cval = np.asarray(envlp.ev_carbon_value_by_type, dtype=float)
    pot = np.asarray(envlp.ev_v2g_potential_by_type, dtype=float)
    soc_by = np.asarray(envlp.ev_soc_by_type, dtype=float)
    cap_by = np.maximum(np.asarray(envlp.ev_capacity_by_type, dtype=float), 1.0)
    margins = np.asarray(envlp.ev_v2g_margin_by_type, dtype=float)
    for i, st in enumerate(ev_states):
        if i >= len(envlp.ev_flex_ch_max_by_type) or not st.available:
            continue
        soc_full = float(np.clip(soc_by[i] / cap_by[i], 0.0, 1.0))
        psoft = float(soft[i]) if i < len(soft) else 0.0
        prec = float(recp[i]) if i < len(recp) else 0.0
        ev_ch_pmax = min(float(envlp.ev_flex_ch_max_by_type[i]), budgets["ev_flex"])
        dis_max, pressure, queue = _power_limit(cfg, sig, envlp, i, must, psoft, prec, budgets["ev_v2g"], diag)
        reserve, debt = _reserve_and_debt(cfg, i, cap_by[i], margins, outlook)
        v = VehicleSignals(soc_full, psoft, prec, pressure, queue, reserve, debt)
        charge = charge_value(cfg, sig, intent, v, outlook.future_opportunity)
        potential = float(pot[i]) if i < len(pot) else 0.0
        if cfg.conservative_profit_v2g_enabled:
            discharge, net = profit_value(cfg, intent, v, potential, outlook.market)
            profit_nets.append(net)
            if not outlook.high_value or not (net > float(cfg.v2g_profit_margin)):
                dis_max = 0.0
        else:
            carbon = float(cval[i]) if i < len(cval) else 0.0
            discharge = discharge_value(cfg, sig, intent, v, potential, carbon, opportunity)
        _submit(cand, cfg, i, charge, discharge, ev_ch_pmax, dis_max)
    if profit_nets:
        nets = np.asarray(profit_nets, dtype=float)
        diag["EV_V2GProfitNetMean"] = float(np.mean(nets))
        diag["EV_V2GProfitNetMax"] = float(np.max(nets))
