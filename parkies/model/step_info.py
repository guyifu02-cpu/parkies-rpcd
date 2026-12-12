"""按输出表的列顺序组装单步诊断。只读取已执行的结果，不推进环境。"""

from __future__ import annotations

import numpy as np

from parkies.model.phases_state import (
    StepContext,
    ActionState,
    ResourceState,
    CarbonState,
    QueueState,
    RewardState,
    AuditState,
)


def _rounded(source, digits, *names):
    return {name: round(float(source.get(name, 0.0)), digits) for name in names}


def _flags(source, *names):
    return {name: int(source.get(name, 0)) for name in names}


def _labels(source, *names):
    return {name: str(source.get(name, "")) for name in names}


def _operating_point(
    info, ctx: StepContext, res: ResourceState, carbon: CarbonState, queues: QueueState, costs: RewardState
):
    try:
        _temp_by_cluster = ctx.env.ges.cluster_mean(ctx.env, ctx.env.temp)
        _esoc_by_cluster = res.hvac_ges_metrics.esoc_by_cluster
        _base_by_cluster = []
        for _ci in range(queues.nq):
            _mask = ctx.env.cl == _ci
            _base_by_cluster.append(
                float(np.asarray(res.hvac_ges_metrics.baseline_power)[_mask].sum()) if np.sum(_mask) > 0 else 0.0
            )
    except Exception:
        _temp_by_cluster = np.asarray([], dtype=float)
        _esoc_by_cluster = np.asarray([], dtype=float)
        _base_by_cluster = []
    ev_departure_gap_current = float(res.terminal_gap)
    info.update(
        t=ctx.t,
        mode="lyddpg" if ctx.env.cfg.lyapunov_enabled else "ddpg",
        price=ctx.price,
        pv=res.pv,
        wt=res.wt,
        tout=ctx.data["tout"][ctx.t],
        temp_mean=round(float(np.mean(ctx.env.temp)), 4),
        temp_min=round(float(np.min(ctx.env.temp)), 4),
        temp_max=round(float(np.max(ctx.env.temp)), 4),
        temp_by_cluster=",".join([f"{x:.3f}" for x in _temp_by_cluster]),
        grid_buy=res.gb,
        base_load=float(res.bs),
        hvac_total=float(res.hp.sum()),
        hvac_base_power=round(float(np.sum(res.hvac_ges_metrics.baseline_power)), 4),
        hvac_base_power_by_cluster=",".join([f"{x:.3f}" for x in _base_by_cluster]),
        bes_ch=float(res.bc),
        bes_dis=float(res.bd),
        ev_ch=float(res.ec),
        ev_dis=float(res.ed),
        ev_ch_by_type=",".join([f"{x:.1f}" for x in res.ec_pt]),
        ev_dis_by_type=",".join([f"{x:.1f}" for x in res.ed_pt]),
        EV_DepartureGapByTypeStep=ctx.env._diag_vec_str(res.ev_departure_gap_by_type_step),
        EV_DepartureGapByTypeCum=ctx.env._diag_vec_str(
            np.asarray(getattr(ctx.env, "ev_departure_gap_by_type", np.zeros(ctx.env.ev.n_types)), dtype=float)
        ),
        ev_recover_deficit=round(costs.recover_deficit_sum, 1),
        ev_departure_gap_current=round(ev_departure_gap_current, 1),
        ev_ref_gap_snapshot=round(res.ev_ref_gap_snapshot, 1),
        ev_deadline_cost=round(costs.ev_deadline_cost, 3),
        ev_service_cost=round(costs.ev_service_cost, 1),
        soc=float(ctx.env.soc),
        soc_ev=np.array(ctx.env.soc_ev, dtype=float, copy=True),
        soc_error=res.be,
        soc_ev_error=res.ee,
        ele_cost=costs.ecost,
        carbon_cost=carbon.cc,
        peak_grid=float(ctx.env.peak_grid),
        reward=costs.reward,
        comfort_violation=float(res.cv.sum()),
    )

    return _esoc_by_cluster


def _queue_costs(info, ctx: StepContext, res: ResourceState, queues: QueueState, costs: RewardState):
    info.update(
        q_soc=float(ctx.env.queues.bes),
        q_hvac=np.array(ctx.env.queues.comfort, dtype=float, copy=True),
        q_ev_demand=list(ctx.env.queues.ev_demand),
        q_ev_deadline=list(ctx.env.queues.ev_deadline),
        q_subsidy=float(ctx.env.queues.subsidy),
        q_carbon=float(ctx.env.queues.carbon),
        q_peak=float(ctx.env.queues.peak),
        q_grid=float(ctx.env.queues.grid),
        bes_dynamic_floor=round(float(res.bes_dynamic_floor), 3),
        bes_future_recover=round(float(res.bes_future_recover), 3),
        bes_required_charge_now=round(float(res.bes_required_now), 3),
        grid_peak_soft=round(float(costs.grid_peak_soft), 6),
        grid_ramp_soft=round(float(costs.grid_ramp_soft), 6),
        hvac_soc_drift_cost=round(float(costs.hvac_soc_drift_cost), 6),
        coord_trim_pen=round(float(costs.coord_trim_pen), 6),
    )


def _coordination(info, audit: AuditState):
    diag = audit.coord_diag
    info.update(
        _rounded(
            diag,
            3,
            "coord_trim_kw",
            "coord_hvac_release_kw",
            "coord_surplus_absorb_kw",
            "coord_bes_support_kw",
            "coord_queue_release_kw",
            "ges_hvac_ch_max",
            "ges_hvac_dis_max",
            "ges_bes_ch_max",
            "ges_bes_dis_max",
        )
    )
    info.update(_rounded(diag, 5, "ges_bes_carbon_value"))
    info.update(_rounded(diag, 3, "ges_ev_must_ch", "ges_ev_flex_ch_max", "ges_ev_dis_max"))
    info.update(_rounded(diag, 5, "ges_ev_deadline_pressure"))
    info.update(_rounded(diag, 6, "ges_ev_recoverability_pressure"))
    info.update(_rounded(diag, 3, "ges_ev_laxity_min", "ges_ev_laxity_mean"))
    info.update(_rounded(diag, 5, "ges_ev_carbon_value", "ges_ev_flexibility"))
    info.update(_rounded(diag, 6, "ges_ev_soft_pressure", "ges_ev_soft_pressure_max"))
    info.update(_flags(diag, "EV_GlobalV2GBlockedByQ", "EV_TypeV2GBlockedByMust", "EV_TypeV2GBlockedByPressure"))
    info.update(_rounded(diag, 3, "EV_FlexBudgetUsed", "EV_V2GBudgetUsed"))
    info.update(_rounded(diag, 5, "EV_ActionFlexIntent", "EV_ActionV2GIntent", "EV_V2GOppScore", "EV_V2GFutureOpp"))
    info.update(_rounded(diag, 3, "EV_V2GOpportunityFloorKW"))
    info.update(EV_V2GGlobalBudgetScale=round(float(diag.get("EV_V2GGlobalBudgetScale", 1.0)), 5))
    info.update(_rounded(diag, 3, "EV_V2GRecoveryDebtKWh"))


def _actions(info, ctx: StepContext, intent: ActionState, res: ResourceState, audit: AuditState):
    coord = ctx.env._diag_vec_str(intent.phase2_coord_dispatch_kw)
    executed = ctx.env._diag_vec_str(intent.phase1_executed_dispatch_kw)
    info.update(
        RawPhysicalOnly=int(
            audit.coord_diag.get("RawPhysicalOnly", int(not bool(ctx.cfg.long_term_service_projector)))
        ),
        LongTermProjectorActive=int(
            audit.coord_diag.get("LongTermProjectorActive", int(bool(ctx.cfg.long_term_service_projector)))
        ),
        EVDeadlineGuardActive=int(
            audit.coord_diag.get("EVDeadlineGuardActive", int(bool(ctx.cfg.ev_deadline_recoverability_guard)))
        ),
        BESRecoverabilityGuardActive=int(
            audit.coord_diag.get("BESRecoverabilityGuardActive", int(bool(ctx.cfg.bes_recoverability_guard)))
        ),
        HVACInteriorGuardActive=int(bool(ctx.cfg.hvac_esoc_interior_guard)),
        HVACNeutralBaselineStart=int(bool(res.hvac_neutral_start_used)),
        HVACComfortProjectionDisabled=int(
            bool(ctx.cfg.baseline_disable_comfort_projection) and bool(ctx.cfg.baseline_strict_physical_only)
        ),
        DirectPhysicalHVACAction=int(
            bool(ctx.cfg.baseline_direct_physical_hvac_action) and bool(ctx.cfg.baseline_strict_physical_only)
        ),
        raw_action=ctx.env._diag_vec_str(ctx.action[: ctx.cfg.action_dim]),
        decoded_actor_action=ctx.env._diag_vec_str(intent.phase1_decoded_actor_dispatch_kw),
        legacy_pre_coord_action=ctx.env._diag_vec_str(intent.phase1_legacy_pre_coord_dispatch_kw),
        coord_action=coord,
        executed_action=executed,
        GSAOMInputCoordAction=str(audit.gsaom_report_diag.get("GSAOM_CoordAction", coord)),
        GSAOMOutputSafeAction=str(audit.gsaom_report_diag.get("GSAOM_SafeAction", executed)),
        GSAOMDeltaAction=str(audit.gsaom_report_diag.get("GSAOM_DeltaAction", "")),
        GSAOMActorCapacityVector=ctx.env._diag_vec_str(
            np.asarray(
                [
                    float(audit.coord_diag.get("ges_hvac_ch_max", 0.0)),
                    float(audit.coord_diag.get("ges_hvac_dis_max", 0.0)),
                    float(audit.coord_diag.get("ges_bes_ch_max", 0.0)),
                    float(audit.coord_diag.get("ges_bes_dis_max", 0.0)),
                    float(audit.coord_diag.get("ges_ev_flex_ch_max", 0.0)),
                    float(audit.coord_diag.get("ges_ev_dis_max", 0.0)),
                ],
                dtype=float,
            )
        ),
        GSAOMCorrectionMagnitude=round(
            float(audit.gsaom_report_diag.get("GSAOM_CorrectionMagnitude", audit.phase1_coord_to_safe)), 6
        ),
        GSAOMCoordFinalViolationFOM=round(float(audit.gsaom_violation_diag.get("CoordFinalViolationFOM", 0.0)), 8),
        GSAOMExecutedFinalViolationFOM=round(
            float(audit.gsaom_violation_diag.get("ExecutedFinalViolationFOM", 0.0)), 8
        ),
        GSAOMCoordPathViolationFOM=round(float(audit.gsaom_violation_diag.get("CoordPathViolationFOM", 0.0)), 8),
        GSAOMExecutedPathViolationFOM=round(float(audit.gsaom_violation_diag.get("ExecutedPathViolationFOM", 0.0)), 8),
        GSAOMCoordFinalActiveConstraintFlags=str(
            audit.gsaom_violation_diag.get("CoordFinalActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")
        ),
        GSAOMExecutedFinalActiveConstraintFlags=str(
            audit.gsaom_violation_diag.get("ExecutedFinalActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")
        ),
        GSAOMActiveConstraintFlags=str(
            audit.gsaom_report_diag.get("GSAOM_ActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")
        ),
        RawToCoordCorrection=round(float(audit.phase1_raw_to_coord), 6),
        CoordToSafeCorrection=round(float(audit.phase1_coord_to_safe), 6),
        ActionCorrectionMagnitude=round(float(audit.phase1_action_correction), 6),
        SafetyProjectionDistance=round(float(audit.phase1_coord_to_safe), 6),
        CorrectionRate=round(float(audit.phase1_correction_rate), 6),
    )


def _guard_details(info, audit: AuditState):
    diag = audit.coord_diag
    info.update(_flags(diag, "GSAOMActive", "GSAOMCarbonGuardActive", "GSAOMCarbonGuardTriggered"))
    info.update(
        _rounded(
            diag,
            6,
            "CarbonGuardAllowedEmission",
            "CarbonGuardPredEmissionBefore",
            "CarbonGuardPredEmissionAfter",
            "CarbonGuardEmissionReduction",
            "CarbonGuardGridReductionKW",
            "CarbonGuardEVFlexTrimKW",
            "CarbonGuardBESChargeTrimKW",
            "CarbonGuardResidualExcessKW",
        )
    )
    info.update(CarbonGuardMode=str(diag.get("CarbonGuardMode", "inactive")))
    info.update(_flags(diag, "CarbonGuardPathStrict", "GSAOMEVGuardActive", "GSAOMEVGuardTriggered"))
    info.update(_rounded(diag, 6, "EVGuardChargeAddKW", "EVGuardDischargeTrimKW"))
    info.update(
        _labels(
            diag,
            "EVGuardRequiredChargeKWByType",
            "EVGuardRecoverMarginKWhByType",
            "EVGuardTriggeredByType",
            "EVGuardDepartureSlotByType",
            "EVGuardActionBeforeByType",
            "EVGuardActionAfterByType",
        )
    )
    info.update(_flags(diag, "GSAOMBESGuardActive", "GSAOMBESGuardTriggered"))
    info.update(
        _rounded(
            diag,
            6,
            "BESGuardSocBefore",
            "BESGuardSocAfterBefore",
            "BESGuardSocAfterAfter",
            "BESGuardRecoverableLower",
            "BESGuardRecoverableUpper",
            "BESGuardFutureChargeKWh",
            "BESGuardFutureDischargeKWh",
            "BESGuardRequiredChargeKW",
            "BESGuardRequiredDischargeKW",
            "BESGuardChargeAddKW",
            "BESGuardChargeTrimKW",
            "BESGuardDischargeAddKW",
            "BESGuardDischargeTrimKW",
        )
    )
    info.update(_flags(diag, "GSAOMHVACGuardActive", "GSAOMHVACGuardTriggered"))
    info.update(
        _rounded(
            diag,
            6,
            "HVACGuardCorrectionKW",
            "HVACGuardPowerBeforeKW",
            "HVACGuardPowerAfterKW",
            "HVACGuardESOCMin",
            "HVACGuardESOCMax",
            "HVACGuardESOCMean",
        )
    )


def _baseline(info, ctx: StepContext, costs: RewardState, audit: AuditState):
    info.update(
        BaselineInstantReward=int(bool(costs.instant_baseline_reward)),
        BaselineRewardMode=str(ctx.cfg.baseline_reward_mode),
        EVUserServiceCost=round(float(costs.baseline_ev_user_service), 6),
        EVUserServiceActive=int(abs(float(costs.baseline_ev_user_service)) > 1e-12),
        EVV2GServiceCredit=round(float(costs.baseline_ev_v2g_service_credit), 6),
        EVV2GServiceActive=int(abs(float(costs.baseline_ev_v2g_service_credit)) > 1e-12),
        EVActionTrackingCost=round(float(costs.baseline_ev_action_tracking), 6),
        EVCarbonActionBias=round(float(costs.baseline_ev_carbon_action_bias), 6),
        EVTerminalPenaltyActive=int((not bool(costs.instant_baseline_reward)) and float(costs.c_terminal) > 1e-12),
        EVSafetyRewardActive=int(abs(float(costs.ev_safety_every_step)) > 1e-12),
        BESTerminalPenaltyActive=int((not bool(costs.instant_baseline_reward)) and ctx.t == ctx.cfg.horizon - 1),
        EVAsymPenaltyActive=int(abs(float(costs.ev_asym_pen)) > 1e-12),
        LongTermProjectionEnergy=round(float(audit.coord_diag.get("LongTermProjectionEnergy", 0.0)), 3),
        ActionProjectionEnergy=round(float(audit.coord_diag.get("ActionProjectionEnergy", 0.0)), 3),
    )


def _marginal_values(
    info,
    ctx: StepContext,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
    audit: AuditState,
):
    diag = audit.coord_diag
    info.update(_flags(diag, "mv_candidate_count"))
    info.update(_rounded(diag, 3, "mv_charge_kw", "mv_discharge_kw"))
    for name, digits in (
        ("need", 1),
        ("future_recover", 1),
        ("deadline_recover", 1),
        ("laxity", 1),
        ("laxity_norm", 5),
        ("recoverability_pressure", 6),
        ("deadline_deficit", 1),
    ):
        info[f"ev_{name}_by_type"] = ",".join(f"{getattr(st, name):.{digits}f}" for st in res.ev_states_post)
    info.update(_rounded(diag, 3, "coord_ev_v2g_kw", "coord_ev_charge_kw"))
    info.update(
        hvac_coord_delta_kw=round(float(audit.hvac_coord_diag.get("hvac_coord_delta_kw", 0.0)), 3),
        hvac_esoc_target_mean=round(float(audit.hvac_coord_diag.get("hvac_esoc_target_mean", 0.0)), 4),
        hvac_esoc_queue_pressure=",".join([f"{x:.4f}" for x in queues.hvac_queue_pressure]),
        bes_queue_pressure=round(float(queues.bes_pressure), 6),
        cum_emission=ctx.env.cum_emission,
        mu_grid=carbon.mu,
        carbon_tax=carbon.cc_tax,
        d_coupled=queues.d_coupled,
        d_components=np.array(
            [queues.dcomfort, queues.dbes, queues.dev, queues.dca, queues.dg, queues.dpeak], dtype=np.float32
        ),  # first four are main Lyapunov queues
        r_ev_carbon=carbon.r_ev_carbon,
        dissat_cost=costs.dissat,
    )


def _storage(info, ctx: StepContext, res: ResourceState):
    bes_init = ctx.env.bes_soc_init
    bes_end = ctx.env.soc
    bes_min = ctx.env.bes_soc_min_reached
    bes_deviation = res.bes_terminal_dev
    bes_soc_violation = max(0, ctx.cfg.bes_soc_min - bes_min) + max(0, bes_end - ctx.cfg.bes_soc_max)

    ev_terminal_violation = float(ctx.env.ev_departure_gap)
    ev_safety_violation = res.safety_gap
    ev_soc_end_str = ",".join([str(round(float(x), 1)) for x in ctx.env.soc_ev])
    ev_soc_min_str = ",".join([str(round(float(x), 1)) for x in ctx.env.ev_soc_min_reached])
    info.update(
        bes_init=bes_init,
        bes_end=bes_end,
        bes_min=bes_min,
        bes_deviation=bes_deviation,
        bes_soc_violation=bes_soc_violation,
        bes_charge_total=float(res.bc),
        bes_discharge_total=float(res.bd),
        ev_terminal_violation=ev_terminal_violation,
        ev_safety_violation=ev_safety_violation,
        ev_soc_end=ev_soc_end_str,
        ev_soc_min=ev_soc_min_str,
        ev_green_bank=",".join([f"{x:.1f}" for x in ctx.env.ev_green_bank]),
    )


def _renewables_and_hvac(info, _esoc_by_cluster, ctx: StepContext, res: ResourceState, costs: RewardState):
    info.update(
        ren_absorb=res.ren_absorb,
        p_ren_surplus=res.p_ren_surplus,
        ren_available=round(res.ren_available, 1),
        ren_used_total=round(res.ren_used_total, 1),
        ren_curtail=round(res.ren_curtail, 1),
        ren_absorb_flex=round(res.ren_absorb_flex, 1),
        renewable_utilization=round(float(res.renewable_utilization), 4),
        curtail_cost=round(float(costs.curtail_cost_raw), 4),
        curtail_obj=round(float(costs.curtail_obj), 4),
        hvac_esoc_mean=round(float(res.hvac_ges_metrics.esoc_mean), 4),
        hvac_esoc_std=round(float(res.hvac_ges_metrics.esoc_std), 4),
        hvac_esoc_by_cluster=",".join([f"{x:.3f}" for x in _esoc_by_cluster]),
        hvac_virtual_charge=round(float(res.hvac_ges_metrics.virtual_charge_energy), 4),
        hvac_virtual_discharge=round(float(res.hvac_ges_metrics.virtual_discharge_energy), 4),
        hvac_virtual_charge_cum=round(float(ctx.env.hvac_virtual_charge_cum), 4),
        hvac_virtual_discharge_cum=round(float(ctx.env.hvac_virtual_discharge_cum), 4),
        hvac_carbon_shift=round(float(res.hvac_ges_metrics.carbon_shift), 4),
        hvac_carbon_shift_cum=round(float(ctx.env.hvac_carbon_shift_cum), 4),
    )


def _carbon_ledger(info, ctx: StepContext, carbon: CarbonState):
    info.update(
        bes_mu_bank=round(ctx.env.bes_mu_bank, 3),
        ev_mu_bank=",".join([f"{x:.3f}" for x in ctx.env.ev_mu_bank]),
        bes_carbon_saving=round(carbon.bes_carbon_saving, 4),
        bes_avoided_emission_cum=round(float(ctx.env.bes_avoided_emission_cum), 4),
        ev_avoided_emission=round(float(carbon.ev_avoided_emission), 4),
        ev_avoided_emission_cum=round(float(ctx.env.ev_avoided_emission_cum), 4),
        ev_carbon_aware_charge_ratio=round(
            float(
                ctx.env.carbon_ledger.carbon_aware_charge_ratio(
                    carbon.ev_charge_energies, carbon.ev_charge_mus, getattr(carbon.carbon_sig, "mu_low", 0.5)
                )
            ),
            4,
        ),
        ev_low_carbon_charge_ratio=round(
            float(ctx.env.ev_low_carbon_charge_cum / max(ctx.env.ev_charge_energy_cum_for_ratio, 1e-9)), 4
        ),
        ev_high_carbon_discharge_ratio=round(
            float(ctx.env.ev_high_carbon_discharge_cum / max(ctx.env.ev_discharge_energy_cum_for_ratio, 1e-9)), 4
        ),
        ev_low_carbon_charge_cum=round(float(ctx.env.ev_low_carbon_charge_cum), 4),
        ev_high_carbon_discharge_cum=round(float(ctx.env.ev_high_carbon_discharge_cum), 4),
        ec_price=round(float(getattr(carbon.carbon_sig, "ec_price", ctx.price)), 4),
        carbon_tax_detail=carbon.cc_tax,
        carbon_trade=carbon.cc,
        carbon_queue_quota_step=round(float(carbon.carbon_queue_quota_t), 4),
        v2g_credit=carbon.r_ev_carbon,
    )
    info.update(
        ctx.env.carbon_load.info_dict(
            carbon.carbon_sig, carbon.carbon_quota_t, carbon.em, carbon.cc, carbon.cc_tax, carbon.carbon_obj
        )
    )
    info["cum_carbon_quota"] = float(ctx.env.cum_carbon_quota)


def build_info(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
    audit: AuditState,
) -> dict:
    info = {}
    esoc_by_cluster = _operating_point(info, ctx, res, carbon, queues, costs)
    _queue_costs(info, ctx, res, queues, costs)
    _coordination(info, audit)
    _actions(info, ctx, intent, res, audit)
    _guard_details(info, audit)
    _baseline(info, ctx, costs, audit)
    _marginal_values(info, ctx, res, carbon, queues, costs, audit)
    _storage(info, ctx, res)
    _renewables_and_hvac(info, esoc_by_cluster, ctx, res, costs)
    _carbon_ledger(info, ctx, carbon)
    return info
