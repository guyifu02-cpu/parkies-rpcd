"""单步诊断输出：只组装结果表与契约测试实际读取的字段。

原文件每步产出 254 个键，其中约 160 个在 metrics/framework/experiments/plotting
里没有任何引用（只写不读）。本轮把诊断机制收缩后，只保留：
- 结果表与绘图消费的指标输入（``compute_paper_metrics``/``COLUMNS``）；
- 安全投影、协调器分配、队列漂移、奖励分组四类契约测试读取的诊断；
- 训练与复现性需要的动作三层轨迹（raw/decoded→coord→executed）与 d_components。
"""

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


def _operating_point(info, ctx: StepContext, res: ResourceState, carbon: CarbonState, costs: RewardState):
    info.update(
        t=ctx.t,
        mode="lyddpg" if ctx.env.cfg.lyapunov_enabled else "ddpg",
        price=ctx.price,
        pv=res.pv,
        wt=res.wt,
        tout=ctx.data["tout"][ctx.t],
        temp_mean=round(float(np.mean(ctx.env.temp)), 4),
        grid_buy=res.gb,
        base_load=float(res.bs),
        hvac_total=float(res.hp.sum()),
        bes_ch=float(res.bc),
        bes_dis=float(res.bd),
        ev_ch=float(res.ec),
        ev_dis=float(res.ed),
        ev_ch_by_type=",".join([f"{x:.1f}" for x in res.ec_pt]),
        ev_dis_by_type=",".join([f"{x:.1f}" for x in res.ed_pt]),
        soc=float(ctx.env.soc),
        soc_ev=np.array(ctx.env.soc_ev, dtype=float, copy=True),
        soc_error=res.be,
        ele_cost=costs.ecost,
        carbon_cost=carbon.cc,
        reward=costs.reward,
        comfort_violation=float(res.cv.sum()),
    )


def _queue_costs(info, ctx: StepContext, costs: RewardState):
    info.update(
        q_soc=float(ctx.env.queues.bes),
        q_hvac=np.array(ctx.env.queues.comfort, dtype=float, copy=True),
        q_ev_demand=list(ctx.env.queues.ev_demand),
        q_ev_deadline=list(ctx.env.queues.ev_deadline),
        q_carbon=float(ctx.env.queues.carbon),
        q_peak=float(ctx.env.queues.peak),
        q_grid=float(ctx.env.queues.grid),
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
        )
    )
    info.update(_rounded(diag, 3, "EV_FlexBudgetUsed", "EV_V2GBudgetUsed"))


def _actions(info, ctx: StepContext, intent: ActionState, audit: AuditState):
    info.update(
        decoded_actor_action=ctx.env._diag_vec_str(intent.phase1_decoded_actor_dispatch_kw),
        coord_action=ctx.env._diag_vec_str(intent.phase2_coord_dispatch_kw),
        executed_action=ctx.env._diag_vec_str(intent.phase1_executed_dispatch_kw),
        ActionCorrectionMagnitude=round(float(audit.phase1_action_correction), 6),
        coord_ev_v2g_kw=round(float(audit.coord_diag.get("coord_ev_v2g_kw", 0.0)), 3),
        coord_ev_charge_kw=round(float(audit.coord_diag.get("coord_ev_charge_kw", 0.0)), 3),
    )


def _guard_details(info, audit: AuditState):
    diag = audit.coord_diag
    info.update(_flags(diag, "GSAOMCarbonGuardActive", "GSAOMCarbonGuardTriggered"))
    info.update(
        _rounded(
            diag,
            6,
            "CarbonGuardPredEmissionBefore",
            "CarbonGuardPredEmissionAfter",
            "CarbonGuardEmissionReduction",
            "CarbonGuardEVFlexTrimKW",
        )
    )
    info.update(_flags(diag, "GSAOMEVGuardActive"))
    info.update(_flags(diag, "GSAOMBESGuardActive", "GSAOMBESGuardTriggered"))
    info.update(_rounded(diag, 6, "BESGuardRecoverableLower", "BESGuardRecoverableUpper", "BESGuardChargeAddKW"))
    info.update(_flags(diag, "GSAOMHVACGuardActive", "GSAOMHVACGuardTriggered"))
    info.update(
        _rounded(diag, 6, "HVACGuardCorrectionKW", "HVACGuardPowerBeforeKW", "HVACGuardPowerAfterKW")
    )
    # 逐车型必需充电功率（安全层 EV 守卫诊断，GSAOM project_ev 写出）。
    info.update({"EVGuardRequiredChargeKWByType": str(diag.get("EVGuardRequiredChargeKWByType", ""))})


def _baseline(info, costs: RewardState):
    info.update(BaselineInstantReward=int(bool(costs.instant_baseline_reward)))


def _marginal_values(info, ctx: StepContext, carbon: CarbonState, queues: QueueState, audit: AuditState):
    diag = audit.coord_diag
    info.update(_flags(diag, "mv_candidate_count"))
    info.update(_rounded(diag, 3, "mv_charge_kw", "mv_discharge_kw"))
    info.update(
        cum_emission=ctx.env.cum_emission,
        mu_grid=carbon.mu,
        carbon_tax=carbon.cc_tax,
        carbon_objective=float(carbon.carbon_obj),
        carbon_queue_quota_step=round(float(carbon.carbon_queue_quota_t), 4),
        d_coupled=queues.d_coupled,
        d_components=np.array([queues.dcomfort, queues.dbes, queues.dev, queues.dca], dtype=np.float32),
        r_ev_carbon=carbon.r_ev_carbon,
    )


def _storage(info, ctx: StepContext, res: ResourceState):
    info.update(
        bes_end=ctx.env.soc,
        bes_deviation=res.bes_terminal_dev,
        ev_terminal_violation=float(ctx.env.ev_departure_gap),
    )


def _renewables_and_hvac(info, ctx: StepContext, res: ResourceState, costs: RewardState):
    info.update(
        ren_available=round(res.ren_available, 1),
        ren_used_total=round(res.ren_used_total, 1),
        ren_curtail=round(res.ren_curtail, 1),
        renewable_utilization=round(float(res.renewable_utilization), 4),
        curtail_cost=round(float(costs.curtail_cost_raw), 4),
        curtail_obj=round(float(costs.curtail_obj), 4),
        hvac_virtual_charge=round(float(res.hvac_ges_metrics.virtual_charge_energy), 4),
        hvac_virtual_discharge=round(float(res.hvac_ges_metrics.virtual_discharge_energy), 4),
    )


def _carbon_ledger(info, ctx: StepContext, carbon: CarbonState):
    info.update(
        cum_carbon_quota=float(ctx.env.cum_carbon_quota),
    )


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
    _operating_point(info, ctx, res, carbon, costs)
    _queue_costs(info, ctx, costs)
    _coordination(info, audit)
    _actions(info, ctx, intent, audit)
    _guard_details(info, audit)
    _baseline(info, costs)
    _marginal_values(info, ctx, carbon, queues, audit)
    _storage(info, ctx, res)
    _renewables_and_hvac(info, ctx, res, costs)
    _carbon_ledger(info, ctx, carbon)
    return info
