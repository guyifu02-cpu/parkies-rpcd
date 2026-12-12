"""边际协调器与物理动作适配器。两者由 phases 按配置互斥选择。"""
from __future__ import annotations


from typing import Any, Dict, List, Optional

import numpy as np

from parkies.core.diagnostics import note_failure
from parkies.model.resources import bes as _bes_res
from parkies.model.resources import ev as _ev_res
from parkies.model.resources import hvac as _hvac_res
from parkies.model.coordination.signals import build_signals as _build_signals


class CandidateCollector:
    """收集三类资源给出的候选动作，并施加统一的"正边际价值"门槛。"""

    def __init__(self, cfg: Any):
        self.items: List[Dict[str, Any]] = []
        self.threshold = float(cfg.mv_low_positive_threshold)

    def add(self, kind: str, idx: int, direction: str, mv: float, pmax: float,
            group: Optional[str] = None) -> None:
        if pmax > 1e-9 and float(mv) > self.threshold:
            self.items.append({"kind": kind, "idx": idx, "dir": direction,
                               "mv": float(mv), "pmax": float(pmax), "group": group})

    def __len__(self) -> int:
        return len(self.items)


# ======================================================================
# 动作 → 功率换算（原 model/coordinator.py，已并入协调层）
# ======================================================================
def _estimate_ev_step_power_by_type(env, t: int, ev_actions, price: float, mu: float, subsidy: float = 0.0):
    """Estimate EV charge/discharge kW before EVFleet.step().

    Phase2A uses this estimate only for the carbon remaining-budget guard
    and diagnostics. The actual EV transition is still computed by
    EVFleet.step().
    """
    drive = env.ev_drive_by_type[:, t] if hasattr(env, "ev_drive_by_type") else env.ev_drive[t]
    return env.ev.preview(ev_actions, subsidy, price, drive, env.cfg.dt, mu, env.soc_ev)[3:]


def allocate(candidates, *, env, cfg, envlp, ev_states, t, signal,
             hp, bc, bd, ev_actions, ch, dis, must, p_net, group_left, diag,
             renewable_score, qC_norm):
    """按边际价值从高到低分配预算。

    输入输出都通过参数显式传递，避免隐式访问 env 的可变状态。
    返回 (hp, bc, bd, ev_actions, p_net, group_left, diag)。
    """
    candidates = sorted(candidates, key=lambda c: c["mv"], reverse=True)
    diag["mv_candidate_count"] = len(candidates)

    # Helper for cluster-specific HVAC potential.
    def hvac_cluster_potential(ci, direction):
        potv = np.zeros_like(hp, dtype=float)
        mask = (env.cl == ci)
        base = envlp.hvac_ch_max_by_building if direction == "ch" else envlp.hvac_dis_max_by_building
        potv[mask] = np.asarray(base, dtype=float)[mask]
        return potv

    for c in candidates:
        g = c.get("group")
        if g and group_left.get(g, 0.0) <= 1e-9:
            continue
        amount = min(float(c["pmax"]), float(group_left.get(g, c["pmax"])))
        if amount <= 1e-9:
            continue
        if c["kind"] == "hvac":
            potv = hvac_cluster_potential(int(c["idx"]), c["dir"])
            hp, used = _hvac_res._apply_hvac_weighted_delta(env, hp, potv, amount, "charge" if c["dir"] == "ch" else "discharge", t, signal)
            if used <= 1e-9: continue
            if c["dir"] == "ch":
                diag["coord_surplus_absorb_kw"] += float(used); diag["mv_charge_kw"] += float(used); p_net += float(used)
            else:
                diag["coord_hvac_release_kw"] += float(used); diag["mv_discharge_kw"] += float(used); p_net -= float(used)
            group_left[g] = max(0.0, group_left.get(g, 0.0) - used)
        elif c["kind"] == "bes":
            used = amount
            if c["dir"] == "ch":
                bc += used; bd = 0.0; diag["coord_surplus_absorb_kw"] += float(used); diag["mv_charge_kw"] += float(used); p_net += float(used)
            else:
                bd += used; bc = 0.0; diag["coord_bes_support_kw"] += float(used); diag["mv_discharge_kw"] += float(used); p_net -= float(used)
            group_left[g] = max(0.0, group_left.get(g, 0.0) - used)
        elif c["kind"] == "ev":
            i = int(c["idx"])
            if i >= len(ev_states) or not ev_states[i].available: continue
            st = ev_states[i]
            used = amount
            if c["dir"] == "ch":
                # Never charge and V2G-discharge the same EV
                # type within one time step; candidates may both exist but
                # the first selected by global MV wins.
                if dis[i] > 1e-9:
                    continue
                new_ch = ch[i] + used
                ev_actions[i] = max(ev_actions[i], min(1.0, new_ch / max(st.p_ch, 1e-6)))
                ch[i] = new_ch
                diag["coord_ev_charge_kw"] += float(used); diag["coord_surplus_absorb_kw"] += float(used)
                diag["EV_FlexBudgetUsed"] += float(used); diag["mv_charge_kw"] += float(used); p_net += float(used)
            else:
                if must[i] > 1e-9: continue
                if ch[i] > 1e-9:
                    continue
                new_dis = dis[i] + used
                ev_actions[i] = -min(1.0, new_dis / max(st.p_dis, 1e-6))
                dis[i] = new_dis
                diag["coord_ev_v2g_kw"] += float(used); diag["EV_V2GBudgetUsed"] += float(used)
                diag["mv_discharge_kw"] += float(used); p_net -= float(used)
            group_left[g] = max(0.0, group_left.get(g, 0.0) - used)
        if abs(p_net) <= float(cfg.mv_balance_tolerance_kw) and renewable_score < 0.20 and qC_norm < 0.1:
            # Near balance with no meaningful low-carbon signal: avoid extra cycling.
            break

    return hp, bc, bd, ev_actions, p_net, group_left, diag


# ============================================================================
def direct_budgets(env, t, hp, envelope, intent, *, enabled, comfort, hvac_min):
    """M1 关闭经济协调时，按各资源自身包络独立解码六维预算。"""
    cfg = env.cfg
    hvac = intent["hvac_ch"] - intent["hvac_dis"]
    limits = (envelope.hvac_ch_max_by_building if hvac >= 0
              else envelope.hvac_dis_max_by_building)
    ratio = (hp + hvac * limits) / np.maximum(cfg.hvac_p_max, 1e-6)
    hp = _hvac_res._project_hvac_physical_ratio(
        env, t, ratio, enabled, comfort, hvac_min) * cfg.hvac_p_max
    bes = intent["bes_ch"] - intent["bes_dis"]
    bc = max(0., bes) * envelope.bes_ch_max
    bd = max(0., -bes) * envelope.bes_dis_max
    ev = intent["ev_flex"] - intent["ev_v2g"]
    actions = []
    for i, state in enumerate(env.ev_ctrl.all_states(env, t)):
        if not state.available:
            actions.append(0.)
        elif ev >= 0:
            kw = envelope.ev_must_ch_by_type[i] + ev * envelope.ev_flex_ch_max_by_type[i]
            actions.append(min(kw / state.p_ch, 1.))
        else:
            actions.append(max(ev * envelope.ev_dis_max_by_type[i] / state.p_dis, -1.))
    return hp, bc, bd, actions


def marginal_algorithm(env, t: int, bs: float, hp, pv: float, wt: float,
                                   bc: float, bd: float, ev_actions: list[float],
                                   bes_required_now: float = 0.0, signal=None,
                                   hvac_enabled: bool = True, comfort_on: bool = True,
                                   hvac_min: float = 0.0, *, intent=None, envelope=None):
    """P1.2 marginal-value generalized-storage coordinator.

    Resource-level actor actions are interpreted as *budgets* and marginal
    biases.  Subresources (HVAC clusters, BES, EV types) are then sorted by
    marginal value.  EV must-charge is handled before sorting and V2G has
    redundant service-safety gates.

    """
    # ==== 1. 输入准备：配置 / EV 状态 / 广义储能包络 ====
    cfg = env.cfg
    hp = np.asarray(hp, dtype=float).copy()
    ev_actions = [0.0 for _ in range(env.ev.n_types)]
    ev_states = env.ev_ctrl.all_states(env, t)
    if intent is None:
        intent = getattr(env, "_aggregate_resource_intent", {}) or {}
    envlp = envelope if envelope is not None else env.ges_env.compute(
        env, t, hp, signal=signal, hvac_enabled=hvac_enabled, comfort_on=comfort_on, hvac_min=hvac_min)

    diag = {
        "coord_trim_kw": 0.0, "coord_hvac_release_kw": 0.0, "coord_surplus_absorb_kw": 0.0,
        "coord_bes_support_kw": 0.0, "coord_ev_v2g_kw": 0.0, "coord_ev_charge_kw": 0.0,
        "coord_queue_release_kw": 0.0, "ges_hvac_ch_max": float(np.sum(envlp.hvac_ch_max_by_building)),
        "ges_hvac_dis_max": float(np.sum(envlp.hvac_dis_max_by_building)),
        "ges_bes_ch_max": float(envlp.bes_ch_max), "ges_bes_dis_max": float(envlp.bes_dis_max),
        "ges_bes_carbon_value": float(envlp.bes_carbon_value),
        "ges_ev_must_ch": float(envlp.ev_must_ch_total), "ges_ev_flex_ch_max": float(envlp.ev_flex_ch_max),
        "ges_ev_dis_max": float(envlp.ev_dis_max), "ges_ev_deadline_pressure": float(envlp.ev_deadline_pressure_mean),
        "ges_ev_recoverability_pressure": float(envlp.ev_recoverability_pressure_mean),
        "ges_ev_soft_pressure": float(getattr(envlp, "ev_soft_pressure_mean", 0.0)),
        "ges_ev_soft_pressure_max": float(getattr(envlp, "ev_soft_pressure_max", 0.0)),
        "ges_ev_laxity_min": float(envlp.ev_laxity_min), "ges_ev_laxity_mean": float(envlp.ev_laxity_mean),
        "ges_ev_carbon_value": float(envlp.ev_carbon_value_mean), "ges_ev_flexibility": float(envlp.ev_flexibility_mean),
        "mv_candidate_count": 0, "mv_charge_kw": 0.0, "mv_discharge_kw": 0.0,
        "EV_GlobalV2GBlockedByQ": 0, "EV_TypeV2GBlockedByMust": 0,
        "EV_TypeV2GBlockedByPressure": 0, "EV_FlexBudgetUsed": 0.0, "EV_V2GBudgetUsed": 0.0,
        "EV_ActionFlexIntent": float(intent.get("ev_flex", 0.0)), "EV_ActionV2GIntent": float(intent.get("ev_v2g", 0.0)),
        "EV_V2GOppScore": 0.0, "EV_V2GFutureOpp": 0.0, "EV_V2GOpportunityFloorKW": 0.0,
        "EV_V2GGlobalBudgetScale": 1.0, "EV_V2GRecoveryDebtKWh": 0.0,
        "EV_V2GProfitNetMean": 0.0, "EV_V2GProfitNetMax": 0.0,
        "EV_V2GProfitBudgetKW": 0.0, "EV_V2GProfitFutureEff": 0.0,
    }

    # ==== 2. 队列与信号归一化（实现见 coordination/signals.py）====
    sig = _build_signals(env, signal, bs=bs, hp=hp, pv=pv, wt=wt, envlp=envlp)
    qC_norm, qT_norm_global, qB_norm, qE_norm = sig.qC, sig.qT, sig.qB, sig.qE
    qT_arr, qE_arr = sig.qT_arr, sig.qE_arr
    charge_score, discharge_score = sig.charge, sig.discharge
    renewable_score, price_norm = sig.renewable, sig.price
    mu_norm, lowcarbon, highcarbon = sig.mu_norm, sig.lowcarbon, sig.highcarbon
    p_net0 = sig.p_net0
    surplus_signal, scarcity_signal = sig.surplus, sig.scarcity

    # Short lookahead for V2G inventory preparation.  This uses only public
    # exogenous profiles (price and external carbon factor) and therefore does
    # not peek at future actions.  It answers: is there a valuable discharge
    # window soon, so should EVs store a small tradable reserve now?
    # ==== 3. V2G 未来机会前瞻 ====
    def _future_v2g_opportunity() -> float:
        if not bool(cfg.ev_v2g_trade_reserve_enabled):
            return 0.0
        try:
            w = max(1, int(cfg.ev_v2g_lookahead_window))
            j0 = min(int(t) + 1, int(cfg.horizon) - 1)
            j1 = min(int(t) + 1 + w, int(cfg.horizon))
            if j1 <= j0:
                return 0.0
            price_arr = np.asarray(env.data.get("price", []), dtype=float)
            if price_arr.size <= 0:
                return 0.0
            pl = float(np.quantile(price_arr, 0.35))
            ph = float(np.quantile(price_arr, 0.75))
            pscore = np.clip((price_arr[j0:j1] - pl) / max(ph - pl, 1e-6), 0.0, 1.0)
            if hasattr(env, "mu_grid_profile"):
                mu_arr = np.asarray(env.mu_grid_profile, dtype=float)
                ml = float(cfg.external_mu_min)
                mh = float(cfg.external_mu_max)
                mscore = np.clip((mu_arr[j0:j1] - ml) / max(mh - ml, 1e-6), 0.0, 1.0)
            else:
                mscore = np.zeros_like(pscore)
            return float(np.clip(np.max(0.55 * pscore + 0.45 * mscore), 0.0, 1.0))
        except Exception:
            return 0.0

    future_v2g_opp = _future_v2g_opportunity()
    ev_recovery_debt = np.asarray(getattr(env, "ev_v2g_recovery_debt", np.zeros(len(ev_states))), dtype=float).reshape(-1)
    if ev_recovery_debt.size < len(ev_states):
        ev_recovery_debt = np.resize(ev_recovery_debt, len(ev_states))
    diag["EV_V2GFutureOpp"] = float(future_v2g_opp)
    diag["EV_V2GRecoveryDebtKWh"] = float(np.sum(ev_recovery_debt)) if ev_recovery_debt.size else 0.0

    # Conservative-ProfitV2G: unify EV V2G benefit/cost in RMB/kWh.
    # This avoids double-counting price/carbon/scarcity benefits and also
    # avoids double-counting queue/pressure/recovery penalties.  The value
    # below is used only by the proposed marginal coordinator; raw baselines
    # still use direct actor mapping plus hard safety.
    # ==== 4. 价格换算工具 ====
    def _carbon_value_per_kwh(mu_val: float) -> float:
        # mu is t/MWh, carbon_market_price is RMB/t -> RMB/kWh.
        return (float(cfg.carbon_market_price) * float(mu_val)) / 1000.0

    def _mu_at(idx: int) -> float:
        try:
            if hasattr(env, "mu_grid_profile"):
                arr = np.asarray(env.mu_grid_profile, dtype=float)
                if arr.size:
                    return float(arr[int(np.clip(idx, 0, arr.size - 1))])
        except Exception:
            note_failure(env, "model.coordination.marginal.marginal_algorithm")
            pass
        return float(getattr(signal, "mu", cfg.external_mu_base)) if signal is not None else float(cfg.external_mu_base)

    def _effective_price_at(idx: int, peak_value: float = 0.0) -> float:
        try:
            price_arr = np.asarray(env.data.get("price", []), dtype=float)
            price_v = float(price_arr[int(np.clip(idx, 0, price_arr.size - 1))]) if price_arr.size else float(getattr(signal, "price", 0.70))
        except Exception:
            price_v = float(getattr(signal, "price", 0.70)) if signal is not None else 0.70
        return float(price_v + float(cfg.ec_price_carbon_weight) * _carbon_value_per_kwh(_mu_at(idx)) + peak_value)

    def _future_recover_eff_price() -> float:
        try:
            w = max(1, int(cfg.v2g_profit_lookahead_window))
            q = float(cfg.v2g_profit_future_quantile)
            j0 = min(int(t) + 1, int(cfg.horizon) - 1)
            j1 = min(int(t) + 1 + w, int(cfg.horizon))
            vals = [_effective_price_at(j, 0.0) for j in range(j0, j1)]
            if not vals:
                return _effective_price_at(t, 0.0)
            return float(np.quantile(np.asarray(vals, dtype=float), q))
        except Exception:
            return _effective_price_at(t, 0.0)

    _rt = 1.0 / max(float(getattr(env.ev, "eta_ch", 0.95)) * float(getattr(env.ev, "eta_dis", 0.95)), 1e-6) if env.ev.n_types else 1.0
    _future_eff_global = _future_recover_eff_price() if bool(cfg.conservative_profit_v2g_enabled) else 0.0
    diag["EV_V2GProfitFutureEff"] = float(_future_eff_global)

    # A narrow high-value V2G window.  This keeps
    # V2G as a profitable supplemental resource instead of an all-day EV
    # cycling incentive.  Thresholds are on normalized signals already used
    # by the coordinator, while the actual V2G value is still RMB/kWh below.
    _v2g_high_value_window = (
        (float(price_norm) >= float(cfg.v2g_price_threshold))
        or (float(highcarbon) >= float(cfg.v2g_carbon_threshold))
        or (float(scarcity_signal) >= float(cfg.v2g_grid_pressure_threshold))
    )
    if not bool(cfg.v2g_requires_high_value_window):
        _v2g_high_value_window = True
    diag["EV_V2GHighValueWindow"] = 1.0 if _v2g_high_value_window else 0.0

    # EV service-first must-charge.  This is not an optimization candidate.
    # ==== 5. 必须充电量与净负荷基线 ====
    must = np.asarray(envlp.ev_must_ch_by_type, dtype=float).copy()
    ch = np.zeros(len(ev_states), dtype=float)
    dis = np.zeros(len(ev_states), dtype=float)
    for i, st in enumerate(ev_states):
        if i < len(must) and st.available and must[i] > 1e-9:
            ch[i] = min(float(must[i]), st.p_ch)
            ev_actions[i] = max(0.0, min(1.0, ch[i] / max(st.p_ch, 1e-6)))
    p_net = p_net0  # build_signals already includes mandatory EV charging.

    # ==== 6. 动作预算解析 ====
    hvac_ch_budget = float(np.clip(intent.get("hvac_ch", 0.0), 0.0, 1.0)) * float(np.sum(envlp.hvac_ch_max_by_building))
    hvac_dis_budget = float(np.clip(intent.get("hvac_dis", 0.0), 0.0, 1.0)) * float(np.sum(envlp.hvac_dis_max_by_building))
    bes_ch_budget = float(np.clip(intent.get("bes_ch", 0.0), 0.0, 1.0)) * float(envlp.bes_ch_max)
    bes_dis_budget = float(np.clip(intent.get("bes_dis", 0.0), 0.0, 1.0)) * float(envlp.bes_dis_max)
    ev_flex_budget = float(np.clip(intent.get("ev_flex", 0.0), 0.0, 1.0)) * float(envlp.ev_flex_ch_max)
    ev_v2g_budget = float(np.clip(intent.get("ev_v2g", 0.0), 0.0, 1.0)) * float(envlp.ev_dis_max)

    # Opportunistic V2G budget floor.  This protects the old
    # Coordinator from the bad-seed failure mode where the actor gives
    # almost zero EV_v2g budget even in high-price/high-carbon/scarce periods.
    # ==== 7. V2G 机会分数与门限 ====
    ev_soft_mean = float(getattr(envlp, "ev_soft_pressure_mean", 0.0))
    v2g_opp = (float(cfg.ev_v2g_opp_price_w) * price_norm
               + float(cfg.ev_v2g_opp_carbon_w) * highcarbon
               + float(cfg.ev_v2g_opp_scarcity_w) * scarcity_signal
               + float(cfg.ev_v2g_opp_flex_w) * float(envlp.ev_flexibility_mean)
               - float(cfg.ev_v2g_opp_q_penalty_w) * qE_norm
               - float(cfg.ev_v2g_opp_pressure_penalty_w) * ev_soft_mean)
    v2g_opp = float(np.clip(v2g_opp, 0.0, 1.0))
    diag["EV_V2GOppScore"] = float(v2g_opp)
    if bool(cfg.ev_v2g_opportunity_floor_enabled) and envlp.ev_dis_max > 1e-9:
        thr = float(cfg.ev_v2g_opp_threshold)
        if v2g_opp > thr and qE_norm < float(cfg.ev_v2g_global_q_hard):
            floor_kw = float(cfg.ev_v2g_budget_floor_frac) * v2g_opp * float(envlp.ev_dis_max)
            if floor_kw > ev_v2g_budget:
                diag["EV_V2GOpportunityFloorKW"] = float(floor_kw - ev_v2g_budget)
                ev_v2g_budget = floor_kw

    # Global EV queue is now a soft fleet budget scaler, not a one-bit fleet
    # shutdown.  Hard blocking is kept only when the fleet-level deadline
    # queue is very high; per-type gates below remain the main safety layer.
    q_soft = float(cfg.ev_v2g_global_q_soft)
    q_hard = float(cfg.ev_v2g_global_q_hard)
    if qE_norm >= q_hard:
        ev_v2g_budget = 0.0
        diag["EV_GlobalV2GBlockedByQ"] = 1
        diag["EV_V2GGlobalBudgetScale"] = 0.0
    elif qE_norm > q_soft:
        scale = float(np.clip((q_hard - qE_norm) / max(q_hard - q_soft, 1e-6), 0.0, 1.0))
        ev_v2g_budget *= scale
        diag["EV_V2GGlobalBudgetScale"] = scale

    if bool(cfg.conservative_profit_v2g_enabled) and bool(cfg.v2g_profit_budget_enabled) and envlp.ev_dis_max > 1e-9:
        peak_val = float(cfg.v2g_peak_value_max) * scarcity_signal
        now_eff = _effective_price_at(t, peak_val)
        deg = float(cfg.ev_deg_cost_dis) + float(cfg.ev_deg_cost_ch) * _rt
        base_net = now_eff - _future_eff_global * _rt - deg
        margin = float(cfg.v2g_profit_margin)
        diag["EV_V2GProfitFleetNet"] = float(base_net)
        if _v2g_high_value_window and base_net > margin and qE_norm < q_hard:
            lev = float(np.clip((base_net - margin) / max(float(cfg.v2g_profit_score_scale), 1e-6), 0.0, 1.0))
            p_floor = float(cfg.v2g_profit_budget_frac) * lev * float(envlp.ev_dis_max)
            p_floor = min(p_floor, float(cfg.v2g_profit_budget_cap_frac) * float(envlp.ev_dis_max))
            if p_floor > ev_v2g_budget:
                diag["EV_V2GProfitBudgetKW"] = float(p_floor - ev_v2g_budget)
                ev_v2g_budget = p_floor

    # Neither a profit floor nor an opportunity floor may undo an ablation.
    if not cfg.exp_ev_flexible or not cfg.exp_v2g_enabled:
        ev_v2g_budget = 0.0
    if not cfg.exp_ev_flexible:
        ev_flex_budget = 0.0

    # ==== 8. 构造候选动作（各资源的边际价值见 resources/*.py） ====
    cand = CandidateCollector(cfg)
    _hvac_res.add_candidates(cand, cfg, sig, envlp, intent, hvac_ch_budget, hvac_dis_budget)
    _bes_res.add_candidates(cand, cfg, env.soc, sig, envlp, intent, bes_ch_budget, bes_dis_budget)

    # EV type candidates with per-type state, carbon value and deadline gates.
    soft = np.asarray(getattr(envlp, "ev_soft_pressure_by_type", np.zeros(len(ev_states))), dtype=float)
    recp = np.asarray(envlp.ev_recoverability_pressure_by_type, dtype=float)
    cval = np.asarray(envlp.ev_carbon_value_by_type, dtype=float)
    pot = np.asarray(envlp.ev_v2g_potential_by_type, dtype=float)
    soc_by = np.asarray(envlp.ev_soc_by_type, dtype=float)
    cap_by = np.maximum(np.asarray(envlp.ev_capacity_by_type, dtype=float), 1.0)
    for i, st in enumerate(ev_states):
        if i >= len(envlp.ev_flex_ch_max_by_type) or not st.available:
            continue
        soc_full = float(np.clip(soc_by[i] / cap_by[i], 0.0, 1.0))
        psoft = float(soft[i]) if i < len(soft) else 0.0
        prec = float(recp[i]) if i < len(recp) else 0.0
        ev_ch_pmax = min(float(envlp.ev_flex_ch_max_by_type[i]), ev_flex_budget)
        # V2G safety is per-type: must-charge and recoverability pressure can
        # block one EV class without shutting down all other flexible classes.
        ev_dis_pmax = float(envlp.ev_dis_max_by_type[i]) if i < len(envlp.ev_dis_max_by_type) else 0.0
        if i < len(must) and must[i] > 1e-9:
            ev_dis_pmax = 0.0; diag["EV_TypeV2GBlockedByMust"] += 1
        pressure_i = max(psoft, prec)
        p_hard = float(cfg.ev_v2g_pressure_hard)
        p_soft = float(cfg.ev_v2g_pressure_soft)
        qei = float(qE_arr[i]) / max(float(cfg.coord_qev_norm), 1.0) if i < len(qE_arr) else qE_norm
        qei = float(np.clip(qei, 0.0, 3.0))
        if pressure_i >= p_hard:
            ev_dis_pmax = 0.0; diag["EV_TypeV2GBlockedByPressure"] += 1
        elif ev_dis_pmax > 0.0:
            press_gate = 1.0
            if pressure_i > p_soft:
                press_gate = float(np.clip((p_hard - pressure_i) / max(p_hard - p_soft, 1e-6), 0.0, 1.0))
            q_gate = float(np.clip((float(cfg.ev_v2g_global_q_hard) - qei) /
                                   max(float(cfg.ev_v2g_global_q_hard), 1e-6), 0.0, 1.0))
            ev_dis_pmax *= float(np.clip((press_gate * q_gate) ** float(cfg.ev_v2g_soft_scale_power), 0.0, 1.0))
        ev_dis_pmax = min(ev_dis_pmax, ev_v2g_budget)

        # Small tradable-reserve target: when future high-value V2G exists,
        # give low-carbon charging extra MV until SOC exceeds service target
        # by a modest reserve.
        reserve_signal = 0.0
        if bool(cfg.ev_v2g_trade_reserve_enabled):
            reserve_frac = float(cfg.ev_v2g_trade_reserve_frac)
            reserve_target = reserve_frac * cap_by[i] * future_v2g_opp
            # Reserve should be based on actual tradable V2G margin
            # (kWh above service/safety floor), not on a composite potential
            # score.  Otherwise the reserve signal can disappear before EVs
            # have physically prepared enough inventory for later V2G.
            margin_by = np.asarray(getattr(envlp, "ev_v2g_margin_by_type", np.zeros(len(ev_states))), dtype=float)
            margin_kwh = max(0.0, float(margin_by[i]) if i < len(margin_by) else 0.0)
            reserve_gap = max(0.0, reserve_target - margin_kwh)
            reserve_signal = float(np.clip(reserve_gap / max(reserve_frac * cap_by[i], 1e-6), 0.0, 1.0)) if reserve_frac > 1e-9 else 0.0
        debt_signal = 0.0
        if bool(cfg.ev_v2g_recovery_debt_enabled) and i < len(ev_recovery_debt):
            debt_signal = float(np.clip(ev_recovery_debt[i] / max(cap_by[i] * float(cfg.ev_v2g_recovery_debt_cap_frac), 1.0), 0.0, 1.0))

        if bool(cfg.ev_flex_clean_value_enabled):
            # EV flexible charging is an economic/nonurgent candidate; urgent
            # service charging has already been executed through must-charge.
            # Therefore service pressure enters only weakly here to avoid
            # structurally blocking profitable V2G with a large EV_ch score.
            ev_mv_ch = (float(cfg.mv_lowcarbon_w)*lowcarbon
                        + float(cfg.mv_renewable_w)*renewable_score
                        + float(cfg.mv_energy_balance_gain)*surplus_signal
                        + float(cfg.ev_flex_service_q_w_clean)*qei
                        + float(cfg.ev_flex_service_pressure_w_clean)*psoft
                        + float(cfg.ev_flex_recoverability_w_clean)*prec
                        + float(cfg.mv_ev_trade_reserve_w)*future_v2g_opp*reserve_signal
                        + float(cfg.mv_ev_recovery_debt_w)*debt_signal
                        - float(cfg.mv_qc_w)*qC_norm*mu_norm
                        - float(cfg.mv_sat_w)*soc_full
                        + float(cfg.mv_action_bias)*float(intent.get("ev_flex", 0.0)))
        else:
            ev_mv_ch = (float(cfg.mv_lowcarbon_w)*lowcarbon + float(cfg.mv_renewable_w)*renewable_score
                        + float(cfg.mv_ev_q_ch_w)*qei + float(cfg.mv_ev_soft_pressure_w)*psoft
                        + 0.70*prec + float(cfg.mv_energy_balance_gain)*surplus_signal
                        + float(cfg.mv_ev_trade_reserve_w)*future_v2g_opp*reserve_signal
                        + float(cfg.mv_ev_recovery_debt_w)*debt_signal
                        - float(cfg.mv_qc_w)*qC_norm*mu_norm - float(cfg.mv_sat_w)*soc_full
                        + float(cfg.mv_action_bias)*float(intent.get("ev_flex", 0.0)))

        if bool(cfg.conservative_profit_v2g_enabled):
            peak_val_i = float(cfg.v2g_peak_value_max) * scarcity_signal
            now_eff_i = _effective_price_at(t, peak_val_i)
            deg_i = float(cfg.ev_deg_cost_dis) + float(cfg.ev_deg_cost_ch) * _rt
            service_i = (float(cfg.v2g_service_risk_cost_w) * float(pressure_i)
                         + float(cfg.v2g_queue_risk_cost_w) * float(qei))
            v2g_net_i = now_eff_i - _future_eff_global * _rt - deg_i - service_i
            margin_i = float(cfg.v2g_profit_margin)
            # Convert RMB/kWh net profit to the same dimensionless MV scale
            # used by the sorter.  This is the only EV-discharge economic
            # score; price/carbon/scarcity/queue terms are not added again.
            v2g_score_i = (v2g_net_i - margin_i) / max(float(cfg.v2g_profit_score_scale), 1e-6)
            ev_mv_dis = (float(v2g_score_i)
                         + 0.08 * (float(pot[i]) if i < len(pot) else 0.0)
                         + float(cfg.mv_action_bias)*float(intent.get("ev_v2g", 0.0)))
            try:
                if "_profit_nets" not in locals():
                    _profit_nets = []
                _profit_nets.append(float(v2g_net_i))
            except Exception:
                note_failure(env, "v2g_profit_diag")
            if (not _v2g_high_value_window) or not (v2g_net_i > margin_i):
                ev_dis_pmax = 0.0

            if bool(cfg.v2g_independent_candidate_enabled):
                # Add both candidates when individually positive; execution
                # below enforces per-type charge/discharge mutual exclusion.
                cand.add("ev", i, "ch", ev_mv_ch, ev_ch_pmax, "ev_flex")
                cand.add("ev", i, "dis", ev_mv_dis, ev_dis_pmax, "ev_v2g")
            else:
                if ev_mv_dis > ev_mv_ch + float(cfg.v2g_profit_candidate_margin):
                    cand.add("ev", i, "dis", ev_mv_dis, ev_dis_pmax, "ev_v2g")
                else:
                    cand.add("ev", i, "ch", ev_mv_ch, ev_ch_pmax, "ev_flex")
        else:
            ev_mv_dis = (float(cfg.mv_highcarbon_w)*highcarbon + float(cfg.mv_price_w)*price_norm
                         + float(cfg.mv_qc_w)*qC_norm + float(cfg.mv_ev_carbon_w)*(float(cval[i]) if i < len(cval) else 0.0)
                         + float(cfg.mv_ev_v2g_potential_w)*(float(pot[i]) if i < len(pot) else 0.0)
                         + float(cfg.mv_ev_v2g_opp_w)*v2g_opp
                         + float(cfg.mv_energy_balance_gain)*scarcity_signal
                         - float(cfg.mv_ev_q_dis_w)*qei - float(cfg.mv_ev_pressure_dis_w)*pressure_i
                         - float(cfg.mv_ev_deg_dis_w)*float(cfg.ev_deg_cost_dis)
                         + float(cfg.mv_action_bias)*float(intent.get("ev_v2g", 0.0)))
            if ev_mv_ch >= ev_mv_dis:
                cand.add("ev", i, "ch", ev_mv_ch, ev_ch_pmax, "ev_flex")
            else:
                cand.add("ev", i, "dis", ev_mv_dis, ev_dis_pmax, "ev_v2g")

    try:
        if "_profit_nets" in locals() and len(_profit_nets):
            diag["EV_V2GProfitNetMean"] = float(np.mean(np.asarray(_profit_nets, dtype=float)))
            diag["EV_V2GProfitNetMax"] = float(np.max(np.asarray(_profit_nets, dtype=float)))
    except Exception:
        note_failure(env, "model.coordination.marginal.marginal_algorithm")
        pass

    # ==== 9. 按边际价值分配预算（实现见 coordination/marginal.py）====
    group_left = {"hvac_ch": hvac_ch_budget, "hvac_dis": hvac_dis_budget,
                  "bes_ch": bes_ch_budget, "bes_dis": bes_dis_budget,
                  "ev_flex": ev_flex_budget, "ev_v2g": ev_v2g_budget}
    hp, bc, bd, ev_actions, p_net, group_left, diag = allocate(
        cand.items, env=env, cfg=cfg, envlp=envlp, ev_states=ev_states,
        t=t, signal=signal, hp=hp, bc=bc, bd=bd, ev_actions=ev_actions,
        ch=ch, dis=dis, must=must, p_net=p_net, group_left=group_left,
        diag=diag, renewable_score=renewable_score, qC_norm=qC_norm)

    hp = np.maximum(hp, 0.0)
    hp = _hvac_res._project_hvac_physical_ratio(env, t, hp / np.maximum(cfg.hvac_p_max, 1e-6), hvac_enabled, comfort_on, hvac_min) * cfg.hvac_p_max
    # ==== 10. 收尾投影并返回 ====
    return hp, float(max(bc, 0.0)), float(max(bd, 0.0)), ev_actions, diag


# ============================================================================
# 第一代：服务优先的动作分配（基线 ddpg/td3/sac 与 E6b 的 M0/M1 使用）
# ============================================================================
def physical_adapter(env, t: int, bs: float, hp_sum: float, pv: float, wt: float,
                                  bc: float, bd: float, ev_actions: list[float],
                                  bes_required_now: float = 0.0, *, price, mu, subsidy):
    """v7.2 service-first, grid-aware action allocation.

    Actor outputs are treated as intent.  The allocation layer protects EV
    service energy, BES terminal recovery and the grid import envelope by
    trimming only non-urgent charging and by using BES for peak support when
    it is recoverable.

    """
    cfg = env.cfg
    ev_actions = [float(x) for x in ev_actions]
    ev_states = env.ev_ctrl.all_states(env, t)

    # 1) Service-first EV must charge.
    must_p = _ev_res._ev_must_charge_power_by_type(env, t) if bool(cfg.ev_service_flex_split) else np.zeros(len(ev_actions))
    if bool(cfg.ev_must_charge_priority):
        ev_actions = _ev_res._protect_must_charge(env, ev_actions, ev_states, must_p)

    if bool(cfg.grid_import_envelope_enabled):
        cap = env._grid_import_cap(t)
        ch, dis = _estimate_ev_step_power_by_type(env, t, ev_actions, price, mu, subsidy)
        pred_grid = max(float(bs + hp_sum + bc + ch.sum() - pv - wt - bd - dis.sum()), 0.0)
        excess = max(0.0, pred_grid - cap - float(cfg.grid_envelope_reserve))
        if excess > 1e-6 and bool(cfg.nonurgent_charge_budget_enabled):
            # Trim non-urgent EV flexible charging first, largest flexible loads first.
            order = sorted(range(len(ev_actions)), key=lambda i: max(ch[i] - must_p[i], 0.0), reverse=True)
            for i in order:
                if excess <= 1e-6:
                    break
                flex = max(ch[i] - must_p[i], 0.0)
                if flex <= 1e-9:
                    continue
                red = min(flex, excess)
                ch[i] -= red; excess -= red
                ev_actions[i] = max(0.0, ch[i] / max(ev_states[i].p_ch, 1e-6))
            # Then trim non-urgent BES charge, but preserve terminal recovery charge.
            if excess > 1e-6 and bc > max(bes_required_now, 0.0):
                red = min(bc - max(bes_required_now, 0.0), excess)
                bc -= red; excess -= red
            # Use BES as peak support if it can still recover.
            if excess > 1e-6 and cfg.exp_bes_flexible and cfg.bes_peak_support_enabled:
                floor, _, _ = _bes_res._bes_recoverability_limits(env, t)
                margin = float(cfg.bes_peak_support_margin)
                avail = max(0.0, (env.soc - floor - margin) * cfg.eta_dis / max(cfg.dt, 1e-6))
                add_bd = min(excess, cfg.bes_p_max - bd, avail)
                if add_bd > 1e-6:
                    bc = 0.0
                    bd += add_bd
                    excess -= add_bd
    # ---- 返回结果 ----
    return float(max(bc, 0.0)), float(max(bd, 0.0)), ev_actions


