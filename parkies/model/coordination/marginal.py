"""边际协调器与物理动作适配器。由 dispatch 按配置互斥选择。

职责契约：Actor 给出六维功率预算（方向 + 幅度），包络给出物理可行域；
协调器只在预算内按“紧迫度 × 剩余预算份额”排序并执行物理投影，不再用
价格/碳/收益门槛改变方向或清零预算。可行性裁剪（共享电网容量、强制充电
保护、BES 终端恢复）保留在 physical_adapter，属于约束而非经济决策。
"""

from __future__ import annotations


from typing import Any, Dict, List, Optional

import numpy as np

from parkies.model.coordination import ev_bids
from parkies.model.physics import feasible as _feasible
from parkies.model.resources import bes as _bes_res
from parkies.model.resources import ev as _ev_res
from parkies.model.resources import hvac as _hvac_res
from parkies.model.coordination.signals import build_signals as _build_signals


class CandidateCollector:
    """候选池：只保留有物理功率余量的请求，按“紧迫度 × 预算份额”排序。

    没有经济门槛：紧迫度为 0 的候选也会保留，预算按序用满。这样协调器不会
    因为价格/碳/收益判断丢弃 Actor 的请求，方向与幅度都归 Actor。
    """

    def __init__(self, cfg: Any = None):
        self.items: List[Dict[str, Any]] = []

    def add(self, kind: str, idx: int, direction: str, priority: float,
            pmax: float, group: Optional[str] = None) -> None:
        # 唯一过滤条件是可执行功率；priority 只决定顺序，不决定是否执行。
        if float(pmax) > 1e-9:
            self.items.append(
                {"kind": kind, "idx": idx, "dir": direction, "priority": float(priority),
                 "pmax": float(pmax), "group": group}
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


def _allocate_hvac(env, t, envlp, hp, cluster, charge, amount):
    """簇内按 ESOC 一致性权重分摊；这里只做物理分配，不读任何经济信号。"""
    limits = envlp.hvac_ch_max_by_building if charge else envlp.hvac_dis_max_by_building
    potential = np.where(env.cl == cluster, np.asarray(limits, dtype=float), 0.0)
    mode = "charge" if charge else "discharge"
    return _hvac_res._apply_hvac_weighted_delta(env, hp, potential, amount, mode, t)


def allocate(
    candidates,
    *,
    env,
    cfg=None,
    envlp,
    ev_states,
    t,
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
):
    """按 priority 稳定降序分配。只受预算、物理互斥与净负荷可行性约束。"""
    diag["mv_candidate_count"] = len(candidates)
    storage_discharging = bd > 0
    for c in sorted(candidates, key=lambda item: item["priority"], reverse=True):
        group = c.get("group")
        if group and group_left.get(group, 0.0) <= 1e-9:
            continue
        used = min(float(c["pmax"]), float(group_left.get(group, c["pmax"])))
        charge = c["dir"] == "ch"
        kind = c["kind"]
        # 无售电收益。放电只抵消剩余净需求，后续充电仍可继续分配。
        if not charge and (kind != "hvac" or storage_discharging):
            used = min(used, max(0., p_net))
        if used <= 1e-9:
            continue
        if kind == "hvac":
            hp, used = _allocate_hvac(env, t, envlp, hp, int(c["idx"]), charge, used)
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
            storage_discharging |= kind != "hvac"
            diag["mv_discharge_kw"] += float(used)
            p_net -= float(used)
        group_left[group] = max(0.0, group_left.get(group, 0.0) - used)
    return hp, bc, bd, ev_actions, p_net, group_left, diag


def direct_budgets(env, t, hp, envelope, intent, *, enabled, comfort, hvac_min, ev_states=None):
    """M1 关闭经济协调时，按各资源自身包络独立解码六维预算。"""
    cfg = env.cfg
    hvac = intent["hvac_ch"] - intent["hvac_dis"]
    limits = envelope.hvac_ch_max_by_building if hvac >= 0 else envelope.hvac_dis_max_by_building
    ratio = (hp + hvac * limits) / np.maximum(cfg.hvac_p_max, 1e-6)
    # 包络已带出物理比例带时直接复用；输入落在投影像内时投影恒等，直接
    # 乘回功率（与旧实现的 `P(ratio)*pmax` 逐位一致），只有真正越界时才裁剪。
    band = getattr(envelope, "hvac_band", None)
    if _feasible.hvac_projection_is_identity(env, t, ratio, enabled, comfort, hvac_min, band=band):
        hp = ratio * cfg.hvac_p_max
    else:
        hp = _feasible.project_hvac_ratio(
            env, t, ratio, enabled, comfort, hvac_min, band=band,
        ) * cfg.hvac_p_max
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
        "EV_FlexBudgetUsed": 0.0,
        "EV_V2GBudgetUsed": 0.0,
        "EV_ActionFlexIntent": float(intent.get("ev_flex", 0.0)),
        "EV_ActionV2GIntent": float(intent.get("ev_v2g", 0.0)),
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


def resource_budgets(cfg, intent, envlp):
    """对六个动作分别限幅，按物理包络解码功率，再应用资源消融开关。"""
    capacities = resource_capacities(envlp)
    budgets = {name: float(np.clip(intent.get(name, 0.0), 0.0, 1.0)) * float(cap) for name, cap in capacities.items()}
    if not cfg.exp_ev_flexible or not cfg.exp_v2g_enabled:
        budgets["ev_v2g"] = 0.0
    if not cfg.exp_ev_flexible:
        budgets["ev_flex"] = 0.0
    return budgets


def _build_candidates(cfg, soc, envlp, budgets, ev_states, must):
    """六个动作维度各自成组；同分时按插入顺序 HVAC → BES → EV 稳定排序。"""
    cand = CandidateCollector(cfg)
    _hvac_res.add_candidates(cand, envlp, budgets["hvac_ch"], budgets["hvac_dis"])
    _bes_res.add_candidates(cand, cfg, soc, envlp, budgets["bes_ch"], budgets["bes_dis"])
    ev_bids.add_candidates(cand, envlp, budgets, ev_states, must)
    return cand.items


def _dispatch_result(env, t, hp, bc, bd, ev_actions, diag, hvac_enabled, comfort_on, hvac_min,
                     *, guard_hvac: bool = True):
    """收尾协调结果。

    ``guard_hvac=False``：GSAOM HVAC 守卫已启用时，最终物理投影由安全层
    ``project_hvac`` 统一承担（它接收包络带出的同一物理带并吸收协调器的比例
    归一），协调器不再重复裁剪；``_dispatch_result`` 只保留非负保护。
    单独调用协调器或安全层关闭的消融路径仍保持 ``guard_hvac=True``。
    """
    cfg = env.cfg
    hp = np.maximum(hp, 0.0)
    if guard_hvac:
        hp = (
            _feasible.project_hvac_ratio(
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
    guard_hvac: bool = True,
):
    """先满足强制充电，再按紧迫度排序分配预算，最后投影到可行域。

    ``guard_hvac=False`` 表示最终 HVAC 物理投影由安全层接管（见
    ``_dispatch_result``）；单独调用本函数时默认 ``True``，保持原有有界性。
    """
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
    must, ch, dis, ev_actions = _mandatory_charging(envlp, ev_states)
    budgets = resource_budgets(cfg, intent, envlp)
    # 阶段 2 已安排 BES 的刚性恢复量，策略指定的是总充电功率。
    if bc > 0:
        budgets["bes_ch"] = max(0., budgets["bes_ch"] - bc)
        budgets["bes_dis"] = 0.
    # V2G 是否划算由 Actor 通过状态与奖励学习；协调器不设收益门槛。
    candidates = _build_candidates(cfg, env.soc, envlp, budgets, ev_states, must)
    # 只从信号层取净负荷物理平衡 p_net0（已含强制充电量），R/P/C/D 不参与决策。
    hp, bc, bd, ev_actions, _, _, diag = allocate(
        candidates,
        env=env,
        envlp=envlp,
        ev_states=ev_states,
        t=t,
        hp=hp,
        bc=bc,
        bd=bd,
        ev_actions=ev_actions,
        ch=ch,
        dis=dis,
        must=must,
        p_net=sig.p_net0 + bc - bd,
        group_left=budgets,
        diag=diag,
    )
    return _dispatch_result(env, t, hp, bc, bd, ev_actions, diag, hvac_enabled, comfort_on, hvac_min,
                            guard_hvac=guard_hvac)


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
    bes_floor: float | None = None,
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
                floor = (float(bes_floor) if bes_floor is not None
                         else _feasible.bes_recoverable_floor(env, t))
                margin = float(cfg.bes_peak_support_margin)
                avail = max(0.0, (env.soc - floor - margin) * cfg.eta_dis / max(cfg.dt, 1e-6))
                add_bd = min(excess, cfg.bes_p_max - bd, avail)
                if add_bd > 1e-6:
                    bc = 0.0
                    bd += add_bd
                    excess -= add_bd
    # ---- 返回结果 ----
    return float(max(bc, 0.0)), float(max(bd, 0.0)), ev_actions
