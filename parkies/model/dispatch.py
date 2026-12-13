"""把策略意图转为资源功率，依次完成经济协调、安全投影、执行和能量记账。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from parkies.core.diagnostics import note_failure
from parkies.model.coordination import marginal as _coord
from parkies.model.constraints.safety import guard_step
from parkies.model.resources import ev as _ev
from parkies.model.phases_state import StepContext, ActionState, ResourceState, CarbonState, RewardState, AuditState


@dataclass(frozen=True, slots=True)
class _Request:
    hvac: float
    charge: float
    discharge: float
    ev_actions: np.ndarray


def _prepare_actions(ctx: StepContext, intent: ActionState, res: ResourceState):
    if bool(ctx.cfg.aggregate_resource_action):
        intent.ev_flex_int = max(float(ctx.action[4]), 0.0) if ctx.env.ev.n_types else 0.0
        intent.ev_v2g_int = max(float(ctx.action[5]), 0.0) if ctx.env.ev.n_types else 0.0
        ev_actions = [0.0] * ctx.env.ev.n_types
    else:
        ev_start = ctx.n_clusters + 1
        ev_actions = ctx.action[ev_start : ev_start + ctx.env.ev.n_types]
        ev_actions, _ = ctx.env.ev_ctrl.project_actions(
            ctx.env, ctx.t, ev_actions, mode=intent.safe_mode, states=res.ev_states_pre
        )
    if intent.safe_mode == "full":
        _inflex_now = max(float(res.bs + res.hp.sum() - res.pv - res.wt), 0.0)
        if _inflex_now > ctx.cfg.grid_peak_ref * 0.8:
            _ch_max = max(1.0 - (_inflex_now - ctx.cfg.grid_peak_ref * 0.8) / (ctx.cfg.grid_peak_ref * 0.8), 0.0)
            ev_actions = [min(act, _ch_max) if act > 0 else act for act in ev_actions]

    if ctx.cfg.aggregate_resource_action or not ctx.cfg.include_subsidy_action or not ctx.env.ev.n_types:
        intent.subsidy_level = 0.0
    else:
        intent.subsidy_level = max(0.0, ctx.action[-1]) * ctx.cfg.subsidy_max
    return ev_actions


def _power_vector(res: ResourceState, baseline: float, ev_charge, ev_discharge) -> np.ndarray:
    """六维功率统一使用同一 HVAC 参考值，分别记录协调前、协调后和实际功率。"""
    hvac = float(np.sum(res.hp))
    return np.asarray(
        [
            max(hvac - baseline, 0.0),
            max(baseline - hvac, 0.0),
            max(float(res.bc), 0.0),
            max(float(res.bd), 0.0),
            max(float(ev_charge), 0.0),
            max(float(ev_discharge), 0.0),
        ],
        dtype=float,
    )


def _decode_budgets(ctx: StepContext, intent: ActionState, res: ResourceState, baseline, request):
    charge, discharge = _ev.action_power(request.ev_actions, res.ev_states_pre)
    intent.phase1_legacy_pre_coord_dispatch_kw = _power_vector(res, baseline, charge, discharge)
    budgets = {}
    if ctx.cfg.aggregate_resource_action:
        budgets = {
            "hvac_ch": intent.hvac_ch_int,
            "hvac_dis": intent.hvac_dis_int,
            "bes_ch": intent.bes_ch_int,
            "bes_dis": intent.bes_dis_int,
            "ev_flex": intent.ev_flex_int,
            "ev_v2g": intent.ev_v2g_int,
        }
        capacities = _coord.resource_capacities(intent.pre_bes_envlp)
        actor_kw = [budgets[name] * limit for name, limit in capacities.items()]
        intent.phase1_decoded_actor_dispatch_kw = np.maximum(actor_kw, 0.0)
    else:
        intent.phase1_decoded_actor_dispatch_kw = intent.phase1_legacy_pre_coord_dispatch_kw.copy()
    return budgets


def _coordinate(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    audit: AuditState,
    budgets,
    ev_actions,
):
    if bool(ctx.cfg.unified_ges_coord_enabled) and bool(ctx.cfg.marginal_ges_coord_enabled):
        res.hp, res.bc, res.bd, ev_actions, audit.coord_diag = _coord.marginal_algorithm(
            ctx.env,
            ctx.t,
            float(res.bs),
            res.hp,
            float(res.pv),
            float(res.wt),
            float(res.bc),
            float(res.bd),
            ev_actions,
            bes_required_now=float(res.bes_required_now),
            signal=carbon.carbon_sig,
            intent=budgets,
            envelope=intent.pre_bes_envlp,
            ev_states=res.ev_states_pre,
            hvac_enabled=bool(res.hvac_enabled),
            comfort_on=bool(res.comfort_on),
            hvac_min=float(res.hvac_min),
        )
    else:
        audit.coord_diag = {
            "coord_trim_kw": 0.0,
            "coord_hvac_release_kw": 0.0,
            "coord_surplus_absorb_kw": 0.0,
            "coord_bes_support_kw": 0.0,
        }
        if ctx.cfg.aggregate_resource_action:
            res.hp, res.bc, res.bd, ev_actions = _coord.direct_budgets(
                ctx.env,
                ctx.t,
                res.hp,
                intent.pre_bes_envlp,
                budgets,
                ev_states=res.ev_states_pre,
                enabled=res.hvac_enabled,
                comfort=res.comfort_on,
                hvac_min=res.hvac_min,
            )
        res.bc, res.bd, ev_actions = _coord.physical_adapter(
            ctx.env,
            ctx.t,
            float(res.bs),
            float(res.hp.sum()),
            float(res.pv),
            float(res.wt),
            float(res.bc),
            float(res.bd),
            ev_actions,
            bes_required_now=float(res.bes_required_now),
            ev_states=res.ev_states_pre,
            price=ctx.price,
            mu=carbon.mu,
            subsidy=intent.subsidy_level,
        )
    charge, discharge = _coord._estimate_ev_step_power_by_type(
        ctx.env, ctx.t, ev_actions, ctx.price, carbon.mu, intent.subsidy_level
    )
    return ev_actions, np.sum(charge), np.sum(discharge)


def _project_safely(
    ctx: StepContext, intent: ActionState, res: ResourceState, carbon: CarbonState, audit: AuditState, ev_actions
):
    """按 EV、BES、HVAC、碳预算顺序投影。任一投影失败都禁止推进物理状态。"""
    with guard_step(ctx.env, "ev"):
        ev_actions, audit.gsaom_ev_diag = ctx.env.gsaom.project_ev(
            ctx.t, ev_actions, price=ctx.price, mu=carbon.mu, states=res.ev_states_pre
        )
        if np.shape(ev_actions) != (ctx.env.ev.n_types,) or not np.isfinite(ev_actions).all():
            raise ValueError("invalid EV projection")
        audit.coord_diag.update(audit.gsaom_ev_diag)
    with guard_step(ctx.env, "bes"):
        res.bc, res.bd, audit.gsaom_bes_diag = ctx.env.gsaom.project_bes(ctx.t, res.bc, res.bd)
        if not np.isfinite([res.bc, res.bd]).all():
            raise ValueError("invalid BES projection")
        audit.coord_diag.update(audit.gsaom_bes_diag)
        res.bes_required_now = max(res.bes_required_now, ctx.env._gsaom_bes_required_charge_kw)
    with guard_step(ctx.env, "hvac"):
        res.hp, audit.gsaom_hvac_diag = ctx.env.gsaom.project_hvac(
            ctx.t, res.hp, hvac_enabled=res.hvac_enabled, comfort_on=res.comfort_on, hvac_min=res.hvac_min
        )
        if np.shape(res.hp) != (ctx.n_buildings,) or not np.isfinite(res.hp).all():
            raise ValueError("invalid HVAC projection")
        audit.coord_diag.update(audit.gsaom_hvac_diag)
    with guard_step(ctx.env, "carbon"):
        res.hp, res.bc, res.bd, ev_actions, audit.gsaom_diag = ctx.env.gsaom.project_carbon(
            ctx.t,
            res.bs,
            res.hp,
            res.pv,
            res.wt,
            res.bc,
            res.bd,
            ev_actions,
            bes_required_now=res.bes_required_now,
            price=ctx.price,
            mu=carbon.mu,
            subsidy=intent.subsidy_level,
            states=res.ev_states_pre,
        )
        audit.coord_diag.update(audit.gsaom_diag)
        if (
            np.shape(res.hp) != (ctx.n_buildings,)
            or np.shape(ev_actions) != (ctx.env.ev.n_types,)
            or not np.isfinite(np.r_[res.hp, res.bc, res.bd, ev_actions]).all()
        ):
            raise ValueError("invalid final dispatch")
    return ev_actions


def _execute(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    costs: RewardState,
    ev_actions,
    request,
):
    res.p_ren_surplus = max(0.0, float(res.pv + res.wt - res.bs - float(np.sum(res.hp))))
    res.hvac_ges_metrics = ctx.env.ges.compute_hvac_metrics(
        ctx.env,
        ctx.t,
        res.hp,
        mu_grid=carbon.mu,
        renewable_score=float(getattr(carbon.carbon_sig, "renewable_score", 0.0)),
    )
    ctx.env.hvac_virtual_charge_cum += res.hvac_ges_metrics.virtual_charge_energy
    ctx.env.hvac_virtual_discharge_cum += res.hvac_ges_metrics.virtual_discharge_energy
    ctx.env.hvac_carbon_shift_cum += res.hvac_ges_metrics.carbon_shift

    costs.coord_trim_pen = (
        float(ctx.cfg.coord_trim_penalty_w) * ctx.cfg.dt
        * (
            (
                abs(float(np.sum(res.hp)) - request.hvac)
                + abs(float(res.bc) - request.charge)
                + abs(float(res.bd) - request.discharge)
                + float(np.sum(np.abs(np.asarray(ev_actions, dtype=float) - request.ev_actions))) * 100.0
            )
            / max(float(ctx.cfg.grid_scale), 1.0)
        )
        ** 2
    )
    drive = ctx.env.ev_drive_by_type[:, ctx.t]
    res.soc_new, res.ec, res.ed, res.ec_pt, res.ed_pt = ctx.env.ev.step(
        ev_actions, intent.subsidy_level, ctx.price, drive, ctx.cfg.dt, carbon.mu
    )


def _record_corrections(ctx: StepContext, intent: ActionState, res: ResourceState, audit: AuditState, baseline):
    intent.phase1_executed_dispatch_kw = _power_vector(res, baseline, res.ec, res.ed)
    audit.phase1_raw_to_coord = ctx.env._diag_l1(
        intent.phase1_decoded_actor_dispatch_kw, intent.phase2_coord_dispatch_kw
    )
    audit.phase1_coord_to_safe = ctx.env._diag_l1(intent.phase2_coord_dispatch_kw, intent.phase1_executed_dispatch_kw)
    audit.phase1_action_correction = ctx.env._diag_l1(
        intent.phase1_decoded_actor_dispatch_kw, intent.phase1_executed_dispatch_kw
    )
    audit.phase1_correction_rate = 1.0 if audit.phase1_action_correction > 1e-6 else 0.0


def _account_charging(ctx: StepContext, res: ResourceState, carbon: CarbonState):
    _total_storage_ch_e = max(float(res.bc + res.ec), 0.0) * float(ctx.cfg.dt)
    if _total_storage_ch_e > 1e-9:
        _ren_mu = float(ctx.cfg.renewable_carbon_intensity)
        _ren_ch_e = min(max(float(res.p_ren_surplus), 0.0) * float(ctx.cfg.dt), _total_storage_ch_e)
        _grid_ch_mu = ctx.env.carbon_ledger.source_intensity(
            carbon.mu, renewable_surplus=0.0, renewable_score=float(getattr(carbon.carbon_sig, "renewable_score", 0.0))
        )
        carbon.charge_mu = (_ren_mu * _ren_ch_e + _grid_ch_mu * (_total_storage_ch_e - _ren_ch_e)) / _total_storage_ch_e
    carbon.ev_avoided_emission = 0.0
    carbon.ev_charge_mus = []
    carbon.ev_charge_energies = []
    for ev_index in range(ctx.env.ev.n_types):
        _e_old = max(float(ctx.env.soc_ev[ev_index]), 0.0)
        _e_ch = max(float(res.ec_pt[ev_index]), 0.0) * ctx.cfg.dt * ctx.env.ev.eta_ch
        _e_dis = max(float(res.ed_pt[ev_index]), 0.0) * ctx.cfg.dt
        carbon.ev_avoided_emission += ctx.env.carbon_ledger.avoided_emission(
            carbon.mu, ctx.env.ev_mu_bank[ev_index], _e_dis
        )
        if _e_ch > 1e-9:
            ctx.env.ev_mu_bank[ev_index] = ctx.env.carbon_ledger.update_storage_intensity(
                ctx.env.ev_mu_bank[ev_index], _e_old, _e_ch, carbon.charge_mu
            )
        carbon.ev_charge_mus.append(carbon.charge_mu if _e_ch > 1e-9 else np.inf)
        carbon.ev_charge_energies.append(_e_ch)
    try:
        _mu_low_now = float(getattr(carbon.carbon_sig, "mu_low", 0.5))
        _mu_high_now = float(getattr(carbon.carbon_sig, "mu_high", 0.6))
        _ev_low_ch_now = sum(
            float(e)
            for e, m in zip(carbon.ev_charge_energies, carbon.ev_charge_mus)
            if np.isfinite(m) and float(m) <= _mu_low_now
        )
        _ev_ch_now = sum(float(e) for e in carbon.ev_charge_energies)
        _ev_dis_now = float(np.sum(res.ed_pt) * ctx.cfg.dt)
        _ev_high_dis_now = _ev_dis_now if float(carbon.mu) >= _mu_high_now else 0.0
    except Exception:
        _ev_low_ch_now = _ev_ch_now = _ev_high_dis_now = _ev_dis_now = 0.0
    ctx.env.ev_low_carbon_charge_cum += float(_ev_low_ch_now)
    ctx.env.ev_charge_energy_cum_for_ratio += float(_ev_ch_now)
    ctx.env.ev_high_carbon_discharge_cum += float(_ev_high_dis_now)
    ctx.env.ev_discharge_energy_cum_for_ratio += float(_ev_dis_now)
    ctx.env.ev_avoided_emission_cum += float(carbon.ev_avoided_emission)


def _update_recovery_debt(ctx: StepContext, res: ResourceState):
    if bool(ctx.cfg.ev_v2g_recovery_debt_enabled):
        try:
            if not hasattr(ctx.env, "ev_v2g_recovery_debt") or len(ctx.env.ev_v2g_recovery_debt) != ctx.env.ev.n_types:
                ctx.env.ev_v2g_recovery_debt = [0.0] * ctx.env.ev.n_types
            decay = float(ctx.cfg.ev_v2g_recovery_debt_decay) ** ctx.cfg.dt
            cap_frac = float(ctx.cfg.ev_v2g_recovery_debt_cap_frac)
            for ev_index in range(ctx.env.ev.n_types):
                _cap = ctx.env.ev.cap_by_type[ev_index]
                _debt_cap = max(cap_frac * _cap, 1.0)
                _dis_e = max(float(res.ed_pt[ev_index]), 0.0) * float(ctx.cfg.dt) / max(float(ctx.env.ev.eta_dis), 1e-6)
                _ch_e = max(float(res.ec_pt[ev_index]), 0.0) * float(ctx.cfg.dt) * float(ctx.env.ev.eta_ch)
                ctx.env.ev_v2g_recovery_debt[ev_index] = float(
                    np.clip(decay * float(ctx.env.ev_v2g_recovery_debt[ev_index]) + _dis_e - _ch_e, 0.0, _debt_cap)
                )
        except Exception:
            note_failure(ctx.env, "ev_v2g_debt")


def execute_dispatch(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    costs: RewardState,
    audit: AuditState,
) -> None:
    ev_actions = _prepare_actions(ctx, intent, res)
    request = _Request(float(np.sum(res.hp)), float(res.bc), float(res.bd), np.asarray(ev_actions, dtype=float).copy())
    baseline = float(np.sum(res.hr_b * ctx.cfg.hvac_p_max))
    budgets = _decode_budgets(ctx, intent, res, baseline, request)
    ev_actions, charge, discharge = _coordinate(ctx, intent, res, carbon, audit, budgets, ev_actions)
    intent.phase2_coord_dispatch_kw = _power_vector(res, baseline, charge, discharge)
    ev_actions = _project_safely(ctx, intent, res, carbon, audit, ev_actions)
    _execute(ctx, intent, res, carbon, costs, ev_actions, request)
    _record_corrections(ctx, intent, res, audit, baseline)
    _account_charging(ctx, res, carbon)
    _update_recovery_debt(ctx, res)
