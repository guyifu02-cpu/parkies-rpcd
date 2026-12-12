"""边际协调器与物理动作适配器。由 dispatch 按配置互斥选择。"""

from __future__ import annotations


from typing import Any, Dict, List, Optional

import numpy as np

from parkies.model.coordination import ev_bids, v2g
from parkies.model.resources import bes as _bes_res
from parkies.model.resources import ev as _ev_res
from parkies.model.resources import hvac as _hvac_res
from parkies.model.coordination.signals import build_signals as _build_signals


class CandidateCollector:
    """收集三类资源给出的候选动作，并施加统一的"正边际价值"门槛。"""

    def __init__(self, cfg: Any):
        self.items: List[Dict[str, Any]] = []
        self.threshold = float(cfg.mv_low_positive_threshold)

    def add(self, kind: str, idx: int, direction: str, mv: float, pmax: float, group: Optional[str] = None) -> None:
        if pmax > 1e-9 and float(mv) > self.threshold:
            self.items.append(
                {"kind": kind, "idx": idx, "dir": direction, "mv": float(mv), "pmax": float(pmax), "group": group}
            )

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


def _allocate_ev(i, charge, used, states, actions, ch, dis, must, diag):
    """强制充电优先。同车型先入选的方向排斥相反方向。"""
    if i >= len(states) or not states[i].available:
        return False
    st = states[i]
    if charge:
        if dis[i] > 1e-9:
            return False
        ch[i] += used
        actions[i] = max(actions[i], min(1.0, ch[i] / max(st.p_ch, 1e-6)))
        diag["coord_ev_charge_kw"] += float(used)
        diag["EV_FlexBudgetUsed"] += float(used)
    else:
        if must[i] > 1e-9 or ch[i] > 1e-9:
            return False
        dis[i] += used
        actions[i] = -min(1.0, dis[i] / max(st.p_dis, 1e-6))
        diag["coord_ev_v2g_kw"] += float(used)
        diag["EV_V2GBudgetUsed"] += float(used)
    return True


def _allocate_hvac(env, t, signal, envlp, hp, cluster, charge, amount):
    limits = envlp.hvac_ch_max_by_building if charge else envlp.hvac_dis_max_by_building
    potential = np.where(env.cl == cluster, np.asarray(limits, dtype=float), 0.0)
    mode = "charge" if charge else "discharge"
    return _hvac_res._apply_hvac_weighted_delta(env, hp, potential, amount, mode, t, signal)


def allocate(
    candidates,
    *,
    env,
    cfg,
    envlp,
    ev_states,
    t,
    signal,
    hp,
    bc,
    bd,
    ev_actions,
    ch,
    dis,
    must,
    p_net,
    group_left,
    diag,
    renewable_score,
    qC_norm,
):
    """稳定降序分配。只对实际分得的功率扣减预算并检查提前停止条件。"""
    diag["mv_candidate_count"] = len(candidates)
    for c in sorted(candidates, key=lambda item: item["mv"], reverse=True):
        group = c.get("group")
        if group and group_left.get(group, 0.0) <= 1e-9:
            continue
        used = min(float(c["pmax"]), float(group_left.get(group, c["pmax"])))
        if used <= 1e-9:
            continue
        charge = c["dir"] == "ch"
        kind = c["kind"]
        if kind == "hvac":
            hp, used = _allocate_hvac(env, t, signal, envlp, hp, int(c["idx"]), charge, used)
            if used <= 1e-9:
                continue
            if not charge:
                diag["coord_hvac_release_kw"] += float(used)
        elif kind == "bes":
            if charge:
                bc, bd = bc + used, 0.0
            else:
                bd, bc = bd + used, 0.0
                diag["coord_bes_support_kw"] += float(used)
        elif kind == "ev":
            if not _allocate_ev(int(c["idx"]), charge, used, ev_states, ev_actions, ch, dis, must, diag):
                continue
        else:
            raise ValueError(f"Unknown resource {kind!r}")

        if charge:
            diag["coord_surplus_absorb_kw"] += float(used)
            diag["mv_charge_kw"] += float(used)
            p_net += float(used)
        else:
            diag["mv_discharge_kw"] += float(used)
            p_net -= float(used)
        group_left[group] = max(0.0, group_left.get(group, 0.0) - used)
        if abs(p_net) <= float(cfg.mv_balance_tolerance_kw) and renewable_score < 0.20 and qC_norm < 0.1:
            break
    return hp, bc, bd, ev_actions, p_net, group_left, diag


def direct_budgets(env, t, hp, envelope, intent, *, enabled, comfort, hvac_min, ev_states=None):
    """M1 关闭经济协调时，按各资源自身包络独立解码六维预算。"""
    cfg = env.cfg
    hvac = intent["hvac_ch"] - intent["hvac_dis"]
    limits = envelope.hvac_ch_max_by_building if hvac >= 0 else envelope.hvac_dis_max_by_building
    ratio = (hp + hvac * limits) / np.maximum(cfg.hvac_p_max, 1e-6)
    hp = _hvac_res._project_hvac_physical_ratio(env, t, ratio, enabled, comfort, hvac_min) * cfg.hvac_p_max
    bes = intent["bes_ch"] - intent["bes_dis"]
    bc = max(0.0, bes) * envelope.bes_ch_max
    bd = max(0.0, -bes) * envelope.bes_dis_max
    ev = intent["ev_flex"] - intent["ev_v2g"]
    actions = []
    ev_states = env.ev_ctrl.all_states(env, t) if ev_states is None else ev_states
    for i, state in enumerate(ev_states):
        if not state.available:
            actions.append(0.0)
        elif ev >= 0:
            kw = envelope.ev_must_ch_by_type[i] + ev * envelope.ev_flex_ch_max_by_type[i]
            actions.append(min(kw / state.p_ch, 1.0))
        else:
            actions.append(max(ev * envelope.ev_dis_max_by_type[i] / state.p_dis, -1.0))
    return hp, bc, bd, actions


def _initial_diagnostics(envlp, intent):
    return {
        "coord_trim_kw": 0.0,
        "coord_hvac_release_kw": 0.0,
        "coord_surplus_absorb_kw": 0.0,
        "coord_bes_support_kw": 0.0,
        "coord_ev_v2g_kw": 0.0,
        "coord_ev_charge_kw": 0.0,
        "coord_queue_release_kw": 0.0,
        "ges_hvac_ch_max": float(np.sum(envlp.hvac_ch_max_by_building)),
        "ges_hvac_dis_max": float(np.sum(envlp.hvac_dis_max_by_building)),
        "ges_bes_ch_max": float(envlp.bes_ch_max),
        "ges_bes_dis_max": float(envlp.bes_dis_max),
        "ges_bes_carbon_value": float(envlp.bes_carbon_value),
        "ges_ev_must_ch": float(envlp.ev_must_ch_total),
        "ges_ev_flex_ch_max": float(envlp.ev_flex_ch_max),
        "ges_ev_dis_max": float(envlp.ev_dis_max),
        "ges_ev_deadline_pressure": float(envlp.ev_deadline_pressure_mean),
        "ges_ev_recoverability_pressure": float(envlp.ev_recoverability_pressure_mean),
        "ges_ev_soft_pressure": float(getattr(envlp, "ev_soft_pressure_mean", 0.0)),
        "ges_ev_soft_pressure_max": float(getattr(envlp, "ev_soft_pressure_max", 0.0)),
        "ges_ev_laxity_min": float(envlp.ev_laxity_min),
        "ges_ev_laxity_mean": float(envlp.ev_laxity_mean),
        "ges_ev_carbon_value": float(envlp.ev_carbon_value_mean),
        "ges_ev_flexibility": float(envlp.ev_flexibility_mean),
        "mv_candidate_count": 0,
        "mv_charge_kw": 0.0,
        "mv_discharge_kw": 0.0,
        "EV_GlobalV2GBlockedByQ": 0,
        "EV_TypeV2GBlockedByMust": 0,
        "EV_TypeV2GBlockedByPressure": 0,
        "EV_FlexBudgetUsed": 0.0,
        "EV_V2GBudgetUsed": 0.0,
        "EV_ActionFlexIntent": float(intent.get("ev_flex", 0.0)),
        "EV_ActionV2GIntent": float(intent.get("ev_v2g", 0.0)),
        "EV_V2GOppScore": 0.0,
        "EV_V2GFutureOpp": 0.0,
        "EV_V2GOpportunityFloorKW": 0.0,
        "EV_V2GGlobalBudgetScale": 1.0,
        "EV_V2GRecoveryDebtKWh": 0.0,
        "EV_V2GProfitNetMean": 0.0,
        "EV_V2GProfitNetMax": 0.0,
        "EV_V2GProfitBudgetKW": 0.0,
        "EV_V2GProfitFutureEff": 0.0,
    }


def _mandatory_charging(envlp, ev_states):
    ev_actions = [0.0] * len(ev_states)
    must = np.asarray(envlp.ev_must_ch_by_type, dtype=float).copy()
    ch = np.zeros(len(ev_states), dtype=float)
    dis = np.zeros(len(ev_states), dtype=float)
    for i, st in enumerate(ev_states):
        if i < len(must) and st.available and must[i] > 1e-9:
            ch[i] = min(float(must[i]), st.p_ch)
            ev_actions[i] = max(0.0, min(1.0, ch[i] / max(st.p_ch, 1e-6)))
    return must, ch, dis, ev_actions


def resource_capacities(envlp):
    """按策略的六维动作顺序给出调度功率上限。"""
    return {
        "hvac_ch": np.sum(envlp.hvac_ch_max_by_building),
        "hvac_dis": np.sum(envlp.hvac_dis_max_by_building),
        "bes_ch": envlp.bes_ch_max,
        "bes_dis": envlp.bes_dis_max,
        "ev_flex": envlp.ev_flex_ch_max,
        "ev_v2g": envlp.ev_dis_max,
    }


def resource_budgets(cfg, intent, envlp, sig, outlook, diag):
    """对六个动作分别限幅，按物理包络解码功率，再调整 EV 预算。"""
    capacities = resource_capacities(envlp)
    budgets = {name: float(np.clip(intent.get(name, 0.0), 0.0, 1.0)) * float(cap) for name, cap in capacities.items()}
    score = v2g.opportunity_score(cfg, sig, envlp)
    diag["EV_V2GOppScore"] = score
    budgets["ev_v2g"] = v2g.discharge_budget(cfg, sig, envlp, outlook, budgets["ev_v2g"], score, diag)
    if not cfg.exp_ev_flexible or not cfg.exp_v2g_enabled:
        budgets["ev_v2g"] = 0.0
    if not cfg.exp_ev_flexible:
        budgets["ev_flex"] = 0.0
    return budgets, score


def _build_candidates(cfg, soc, sig, envlp, intent, budgets, ev_states, must, outlook, score, diag):
    # 同分时由插入顺序决定优先级，先 HVAC、再 BES、最后 EV。
    cand = CandidateCollector(cfg)
    _hvac_res.add_candidates(cand, cfg, sig, envlp, intent, budgets["hvac_ch"], budgets["hvac_dis"])
    _bes_res.add_candidates(cand, cfg, soc, sig, envlp, intent, budgets["bes_ch"], budgets["bes_dis"])
    ev_bids.add_candidates(cand, cfg, sig, envlp, intent, budgets, ev_states, must, outlook, score, diag)
    return cand.items


def _dispatch_result(env, t, hp, bc, bd, ev_actions, diag, hvac_enabled, comfort_on, hvac_min):
    cfg = env.cfg
    hp = np.maximum(hp, 0.0)
    hp = (
        _hvac_res._project_hvac_physical_ratio(
            env, t, hp / np.maximum(cfg.hvac_p_max, 1e-6), hvac_enabled, comfort_on, hvac_min
        )
        * cfg.hvac_p_max
    )
    return hp, float(max(bc, 0.0)), float(max(bd, 0.0)), ev_actions, diag


def marginal_algorithm(
    env,
    t: int,
    bs: float,
    hp,
    pv: float,
    wt: float,
    bc: float,
    bd: float,
    ev_actions: list[float],
    bes_required_now: float = 0.0,
    signal=None,
    hvac_enabled: bool = True,
    comfort_on: bool = True,
    hvac_min: float = 0.0,
    *,
    intent=None,
    envelope=None,
    ev_states=None,
):
    """先满足强制充电，再按统一边际价值排序、分配并投影到可行域。"""
    cfg = env.cfg
    hp = np.asarray(hp, dtype=float).copy()
    ev_states = env.ev_ctrl.all_states(env, t) if ev_states is None else ev_states
    if intent is None:
        intent = getattr(env, "_aggregate_resource_intent", {}) or {}
    envlp = (
        envelope
        if envelope is not None
        else env.ges_env.compute(
            env,
            t,
            hp,
            signal=signal,
            hvac_enabled=hvac_enabled,
            comfort_on=comfort_on,
            hvac_min=hvac_min,
            ev_states=ev_states,
        )
    )
    diag = _initial_diagnostics(envlp, intent)
    sig = _build_signals(env, signal, bs=bs, hp=hp, pv=pv, wt=wt, envlp=envlp)
    outlook = v2g.forecast(
        cfg,
        t,
        env.data["price"],
        getattr(env, "mu_grid_profile", None),
        getattr(env, "ev_v2g_recovery_debt", ()),
        len(ev_states),
        env.ev.eta_ch,
        env.ev.eta_dis,
        signal,
        sig,
        diag,
    )
    must, ch, dis, ev_actions = _mandatory_charging(envlp, ev_states)
    budgets, score = resource_budgets(cfg, intent, envlp, sig, outlook, diag)
    candidates = _build_candidates(cfg, env.soc, sig, envlp, intent, budgets, ev_states, must, outlook, score, diag)
    # 初始净负荷 sig.p_net0 已含强制充电量。
    hp, bc, bd, ev_actions, _, _, diag = allocate(
        candidates,
        env=env,
        cfg=cfg,
        envlp=envlp,
        ev_states=ev_states,
        t=t,
        signal=signal,
        hp=hp,
        bc=bc,
        bd=bd,
        ev_actions=ev_actions,
        ch=ch,
        dis=dis,
        must=must,
        p_net=sig.p_net0,
        group_left=budgets,
        diag=diag,
        renewable_score=sig.renewable,
        qC_norm=sig.qC,
    )
    return _dispatch_result(env, t, hp, bc, bd, ev_actions, diag, hvac_enabled, comfort_on, hvac_min)


def physical_adapter(
    env,
    t: int,
    bs: float,
    hp_sum: float,
    pv: float,
    wt: float,
    bc: float,
    bd: float,
    ev_actions: list[float],
    bes_required_now: float = 0.0,
    *,
    price,
    mu,
    subsidy,
    ev_states=None,
):
    """v7.2 service-first, grid-aware action allocation.

    Actor outputs are treated as intent.  The allocation layer protects EV
    service energy, BES terminal recovery and the grid import envelope by
    trimming only non-urgent charging and by using BES for peak support when
    it is recoverable.

    """
    cfg = env.cfg
    ev_actions = [float(x) for x in ev_actions]
    ev_states = env.ev_ctrl.all_states(env, t) if ev_states is None else ev_states

    # 1) Service-first EV must charge.
    must_p = (
        _ev_res._ev_must_charge_power_by_type(env, t, ev_states)
        if bool(cfg.ev_service_flex_split)
        else np.zeros(len(ev_actions))
    )
    if bool(cfg.ev_must_charge_priority):
        ev_actions = _ev_res._protect_must_charge(ev_actions, ev_states, must_p)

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
                ch[i] -= red
                excess -= red
                ev_actions[i] = max(0.0, ch[i] / max(ev_states[i].p_ch, 1e-6))
            # Then trim non-urgent BES charge, but preserve terminal recovery charge.
            if excess > 1e-6 and bc > max(bes_required_now, 0.0):
                red = min(bc - max(bes_required_now, 0.0), excess)
                bc -= red
                excess -= red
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
