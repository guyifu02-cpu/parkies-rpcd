"""调度顺序和各阶段写入的状态。运行 tools/check_phase_flow.py --fix 可更新下表。

    阶段数据流（由 AST 提取，反映每个阶段写入的分组状态字段）：

    阶段 1  HVAC 调度（写入 16 个）
        audit.hvac_coord_diag, carbon.carbon_sig, carbon.charge_mu, carbon.mu,
        intent.pre_bes_envlp, queues.q_prev, res.bs, res.comfort_on, res.hp, res.hr_b,
        res.hvac_enabled, res.hvac_min, res.hvac_neutral_start_used, res.p_ren_surplus,
        res.pv, res.wt
    阶段 2  BES 动作与安全（写入 11 个）
        intent.bes_ch_int, intent.bes_dis_int, intent.br, intent.hvac_ch_int,
        intent.hvac_dis_int, intent.safe_mode, res.bc, res.bd, res.bes_dynamic_floor,
        res.bes_future_recover, res.bes_required_now
    阶段 3  EV 动作与协调（写入 51 个）
        audit.coord_diag, audit.ev_audit_action_coord_by,
        audit.ev_audit_action_pre_coord_by, audit.ev_audit_action_safe_by,
        audit.ev_audit_available_by, audit.ev_audit_deadline_def_pre_by,
        audit.ev_audit_deadline_recover_pre_by, audit.ev_audit_future_recover_pre_by,
        audit.ev_audit_laxity_pre_by, audit.ev_audit_must_charge_pre_by,
        audit.ev_audit_names, audit.ev_audit_need_pre_by, audit.ev_audit_ref_pre_by,
        audit.ev_audit_soc_pre_by, audit.ev_audit_target_pre_by,
        audit.ev_audit_urgent_def_pre_by, audit.ev_ch_coord_by, audit.ev_ch_safe_est_by,
        audit.ev_dis_coord_by, audit.ev_dis_safe_est_by, audit.gsaom_bes_diag,
        audit.gsaom_diag, audit.gsaom_ev_diag, audit.gsaom_hvac_diag,
        audit.phase1_action_correction, audit.phase1_coord_to_safe,
        audit.phase1_correction_rate, audit.phase1_raw_to_coord, carbon.charge_mu,
        carbon.ev_avoided_emission, carbon.ev_charge_energies, carbon.ev_charge_mus,
        costs.coord_trim_pen, intent.ev_flex_int, intent.ev_v2g_int,
        intent.phase1_decoded_actor_dispatch_kw, intent.phase1_executed_dispatch_kw,
        intent.phase1_legacy_pre_coord_dispatch_kw, intent.phase2_coord_dispatch_kw,
        intent.subsidy_level, res.bc, res.bd, res.bes_required_now, res.ec, res.ec_pt,
        res.ed, res.ed_pt, res.hp, res.hvac_ges_metrics, res.p_ren_surplus, res.soc_new
    阶段 4  功率平衡与排放（写入 3 个）
        carbon.cum_emission_before, carbon.em, res.gb
    阶段 5  温度动态（写入 4 个）
        res.Tmax0, res.Tmin0, res.cv, res.gta_phase
    阶段 6  储能 SOC 更新（写入 5 个）
        audit.bes_soc_pre_for_violation_audit, carbon.bes_carbon_saving, res.be,
        res.bes_terminal_dev, res.ee
    阶段 7  碳成本（写入 7 个）
        carbon.carbon_obj, carbon.carbon_quota_t, carbon.carbon_synergy, carbon.cc,
        carbon.cc_tax, carbon.cum_quota_after, carbon.r_ev_carbon
    阶段 8  Lyapunov 虚拟队列更新（实现见 queues.py）（写入 14 个）
        carbon.carbon_queue_quota_t, carbon.em_norm, costs.dissat, queues.bes_eps_eff,
        queues.bes_pressure, queues.ev_deadline_norm_mean, queues.hvac_queue_arrival,
        queues.hvac_queue_pressure, queues.nq, res.ev_departure_flag_by_type,
        res.ev_departure_gap_by_type_step, res.ev_departure_gap_now, res.ev_states_post,
        res.inflex_gb
    阶段 9  可再生能源吸收与弃电（写入 8 个）
        costs.curtail_cost_raw, costs.curtail_obj, res.ren_absorb, res.ren_absorb_flex,
        res.ren_available, res.ren_curtail, res.ren_used_total, res.renewable_utilization
    阶段 10  EV 用户满意度（写入 11 个）
        audit.gsaom_report_diag, audit.gsaom_violation_diag, costs.c_safe,
        costs.c_terminal, res.ev_ref_gap_by_type_snapshot, res.ev_ref_gap_snapshot,
        res.ev_safety_gap_by_type_snapshot, res.ev_target_gap_by_type_snapshot,
        res.ev_target_post_by_type, res.safety_gap, res.terminal_gap
    阶段 11  Lyapunov 一步漂移（实现见 queues.py）（写入 8 个）
        queues.d_coupled, queues.dbes, queues.dca, queues.dcomfort, queues.dev, queues.dg,
        queues.dpeak, queues.drift_scale
    阶段 12  奖励计算（写入 16 个）
        costs.baseline_ev_action_tracking, costs.baseline_ev_carbon_action_bias,
        costs.baseline_ev_user_service, costs.baseline_ev_v2g_service_credit, costs.dissat,
        costs.ecost, costs.ev_asym_pen, costs.ev_deadline_cost, costs.ev_safety_every_step,
        costs.ev_service_cost, costs.grid_peak_soft, costs.grid_ramp_soft,
        costs.hvac_soc_drift_cost, costs.instant_baseline_reward,
        costs.recover_deficit_sum, costs.reward
    阶段 13  汇总诊断和返回值（写入 0 个）
"""
from __future__ import annotations

import numpy as np

from parkies.core.constraint_spec import (measure_bes_terminal, step_comfort_violation)
from parkies.core.diagnostics import note_failure
from parkies.model.coordination import marginal as _coord
from parkies.model.constraints.safety import guard_step

from parkies.model.resources import bes as _bes
from parkies.model.resources import ev as _ev
from parkies.model.resources import hvac as _hvac
from parkies.model.phases_state import (
    StepContext, ActionState, ResourceState, CarbonState, QueueState, RewardState, AuditState,
)


def _phase_1(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    audit: AuditState,
) -> None:
    """阶段 1：HVAC 调度。解析舒适区间/工作时段，计算 HVAC 虚拟储能的充电与释放基线，并落到各楼栋功率比例。

    """

    # === 1. HVAC schedule ===
    # ---- 1. 解析 HVAC 分段计划 ----
    _seg = None
    if hasattr(ctx.cfg, "hvac_schedule"):
        for _s in ctx.cfg.hvac_schedule:
            if _s[0] <= ctx.t < _s[1]: _seg = _s; break
    res.hvac_enabled = _seg[2] if _seg else True
    res.comfort_on = _seg[3] if _seg else True
    _hvac_min_sched = _seg[4] if _seg else ctx.cfg.hvac_min_ratio_work

    # HVAC actor action is a generalized-storage call, not a raw power
    # ratio.  Positive action charges virtual thermal storage around the
    # neutral comfort baseline; negative action releases it.
    # ---- 2. 工作时段与舒适温度上下限 ----
    is_work_t = ctx.data["work"][ctx.t]
    res.hvac_min = (_hvac_min_sched if _seg and hasattr(ctx.cfg, "hvac_schedule")
                else ctx.cfg.hvac_min_ratio_work + ctx.cfg.hvac_min_work_extra * is_work_t)
    _tmin = ctx.cfg.temp_min_work if is_work_t > 0.5 else ctx.cfg.temp_min_off
    _tmax = ctx.cfg.temp_max_work if is_work_t > 0.5 else ctx.cfg.temp_max_off
    if res.comfort_on:
        if ctx.cfg.thermal_chi < 0 and ctx.data["tout"][ctx.t] < _tmin[0] - ctx.cfg.hvac_free_cooling_margin:
            res.hvac_min = 0.0
        elif ctx.cfg.thermal_chi > 0 and ctx.data["tout"][ctx.t] > _tmax[0] + ctx.cfg.hvac_free_cooling_margin:
            res.hvac_min = 0.0
    res.hvac_neutral_start_used = False
    # ---- 3. 聚合资源动作：中性基线与虚拟储能充放 ----
    if bool(ctx.cfg.aggregate_resource_action):
        try:
            p_base0 = ctx.env.ges.comfort_neutral_baseline_power(ctx.env, ctx.t, np.asarray(_tmin), np.asarray(_tmax))
            res.hr_b = p_base0 / np.maximum(ctx.cfg.hvac_p_max, 1e-6)
            res.hr_b = _hvac._project_hvac_physical_ratio(
                ctx.env, ctx.t, res.hr_b, bool(res.hvac_enabled), bool(res.comfort_on), float(res.hvac_min))
            res.hvac_neutral_start_used = True
        except Exception:
            res.hr_b = _hvac._project_hvac_physical_ratio(
                ctx.env, ctx.t, np.zeros(ctx.n_buildings) + float(res.hvac_min), bool(res.hvac_enabled), bool(res.comfort_on), float(res.hvac_min))
    else:
        res.hr_b = _hvac._hvac_actor_intent_to_ratio(
            ctx.env, ctx.t, ctx.action[:ctx.n_clusters], hvac_enabled=bool(res.hvac_enabled), comfort_on=bool(res.comfort_on),
            hvac_min=float(res.hvac_min), signal=None)
    # Keep HVAC virtual storage inside a comfort interior band.
    # This preserves the GES behavior without using the whole comfort boundary.
    if bool(ctx.cfg.hvac_esoc_interior_guard) and res.hvac_enabled:
        res.hr_b, _ = _hvac.interior_ratio(
            ctx.env, ctx.t, res.hr_b, res.hvac_min, ctx.cfg.hvac_interior_guard_gain, clip_esoc=False)
    res.hp = res.hr_b * ctx.cfg.hvac_p_max
    res.bs = ctx.data["base"][:,ctx.t].sum()
    res.pv = ctx.data["pv"][ctx.t]
    res.wt = ctx.env.wt_power[ctx.t]
    carbon.mu = ctx.env._grid_mu(ctx.t, res.pv, res.wt, res.bs + 1)
    carbon.carbon_sig = ctx.env.carbon_load.signal(
        ctx.env, ctx.t, price=ctx.price, mu=carbon.mu, base_load=float(res.bs), hvac_load=float(res.hp.sum()),
        renewable=float(res.pv + res.wt), grid_buy=None,
        ev_must_charge=(_ev._ev_must_charge_power(ctx.env, ctx.t) if bool(ctx.cfg.ev_must_charge_in_renewable_signal) else 0.0))

    # Active HVAC-as-storage control.  The actor output is treated as
    # intent; this bounded soft layer makes HVAC respond to RPCD and ESOC queue
    # before comfort violation appears.
    audit.hvac_coord_diag = {"hvac_coord_delta_kw": 0.0, "hvac_esoc_target_mean": 0.0, "hvac_esoc_mean": 0.0}
    if bool(ctx.cfg.unified_ges_coord_enabled) and not bool(ctx.cfg.aggregate_resource_action):
        res.hr_b, audit.hvac_coord_diag = _hvac._apply_hvac_active_storage(
            ctx.env, ctx.t, res.hr_b, bs=float(res.bs), pv=float(res.pv), wt=float(res.wt), price=float(ctx.price), mu=float(carbon.mu),
            signal=carbon.carbon_sig, hvac_enabled=bool(res.hvac_enabled), comfort_on=bool(res.comfort_on),
            hvac_min=float(res.hvac_min))
        res.hp = res.hr_b * ctx.cfg.hvac_p_max
        carbon.carbon_sig = ctx.env.carbon_load.signal(
            ctx.env, ctx.t, price=ctx.price, mu=carbon.mu, base_load=float(res.bs), hvac_load=float(res.hp.sum()),
            renewable=float(res.pv + res.wt), grid_buy=None,
            ev_must_charge=(_ev._ev_must_charge_power(ctx.env, ctx.t) if bool(ctx.cfg.ev_must_charge_in_renewable_signal) else 0.0))

    # Save Q_t before queue updates.  Drift-plus-penalty should use current
    # queues Q_t multiplied by current violations g_t, not the already-updated
    # Q_{t+1}.
    queues.q_prev = ctx.env.queues.snapshot()
    res.p_ren_surplus = max(0.0, float(res.pv + res.wt - res.bs - float(res.hp.sum())))
    # GES carbon attribution: when flexible storage absorbs otherwise-curtailed
    # PV/WT, the charged energy obtains a low carbon intensity.  This is used
    # for explainable device-level carbon metrics, not as duplicated reward.
    carbon.charge_mu = ctx.env.carbon_ledger.source_intensity(carbon.mu, renewable_surplus=res.p_ren_surplus,
                                                    renewable_score=float(getattr(carbon.carbon_sig, "renewable_score", 0.0)))
    intent.pre_bes_envlp = ctx.env.ges_env.compute(ctx.env, ctx.t, res.hp, signal=carbon.carbon_sig,
                                          hvac_enabled=bool(res.hvac_enabled), comfort_on=bool(res.comfort_on),
                                          hvac_min=float(res.hvac_min))

def _phase_2(ctx: StepContext, intent: ActionState, res: ResourceState, carbon: CarbonState) -> None:
    """阶段 2：BES 动作与安全。把动作映射为充放电功率，按 SOC/功率上下限与可恢复性约束裁剪。

    """

    # === 2. BES action with configurable safety ===
    # safe_mode="full": keep the old dynamic recovery floor.
    # safe_mode="lite": enforce only physical SOC bounds; terminal recovery is handled
    #                   by Q_BES / terminal penalty, leaving arbitrage flexibility.
    intent.safe_mode = str(ctx.cfg.safe_mode).lower()
    if bool(ctx.cfg.aggregate_resource_action):
        # Resource-level aggregate actions in [0,1].  Actual dispatch is done
        # by marginal-value sorting; these are budgets/biases, not final power.
        intent.hvac_ch_int = max(float(ctx.action[0]), 0.0)
        intent.hvac_dis_int = max(float(ctx.action[1]), 0.0)
        intent.bes_ch_int = max(float(ctx.action[2]), 0.0)
        intent.bes_dis_int = max(float(ctx.action[3]), 0.0)
        intent.br = intent.bes_ch_int - intent.bes_dis_int
        res.bc = 0.0
        res.bd = 0.0
    else:
        intent.br = ctx.action[ctx.n_clusters]
        # BES action is also a generalized-storage call ratio.  The envelope
        # converts the dimensionless actor intent into physically recoverable kW.
        if intent.br >= 0:
            res.bc = min(abs(float(intent.br)) * float(intent.pre_bes_envlp.bes_ch_max), float(intent.pre_bes_envlp.bes_ch_max), float(ctx.cfg.bes_p_max))
            res.bd = 0.0
        else:
            res.bd = min(abs(float(intent.br)) * float(intent.pre_bes_envlp.bes_dis_max), float(intent.pre_bes_envlp.bes_dis_max), float(ctx.cfg.bes_p_max))
            res.bc = 0.0
    # P0 electric-carbon coupling at the action layer: the BES is encouraged
    # to charge in low-carbon/renewable hours and to release previously stored
    # low-carbon electricity in high-carbon hours.  This is a soft gate; the
    # actor can still learn economic arbitrage, but high-carbon charging and
    # low-carbon-value discharging are damped.
    if bool(ctx.cfg.bes_carbon_aware_dispatch):
        try:
            _cv = max(0.0, float(carbon.mu) - float(ctx.env.bes_mu_bank))
            _span = max(float(getattr(carbon.carbon_sig, "mu_high", 0.58)) - float(getattr(carbon.carbon_sig, "mu_low", 0.48)), 1e-6)
            _carbon_gate = float(np.clip(_cv / _span, 0.0, 1.0))
            _dis_signal = float(getattr(carbon.carbon_sig, "discharge_score", 0.0))
            _ch_signal = float(getattr(carbon.carbon_sig, "charge_score", 0.0))
            if res.bd > 1e-9:
                _floor = float(ctx.cfg.bes_carbon_discharge_floor)
                _gate = _floor + (1.0 - _floor) * float(np.clip(0.55 * _carbon_gate + 0.45 * _dis_signal, 0.0, 1.0))
                res.bd *= _gate
            if res.bc > 1e-9 and bool(getattr(carbon.carbon_sig, "high_carbon", False)) and _ch_signal < _dis_signal:
                res.bc *= float(ctx.cfg.bes_high_carbon_charge_floor)
        except Exception:
            note_failure(ctx.env, "model.phases.run_step")
            pass

    res.bes_dynamic_floor = ctx.cfg.bes_soc_min
    res.bes_future_recover = 0.0
    res.bes_required_now = 0.0
    if intent.safe_mode == "full":
        res.bes_dynamic_floor, res.bes_future_recover, res.bes_required_now = _bes._bes_recoverability_limits(ctx.env, ctx.t)
        if res.bes_required_now > 0:
            res.bd = 0.0
            res.bc = max(res.bc, min(ctx.cfg.bes_p_max, res.bes_required_now))
    elif bool(ctx.cfg.bes_recoverability_lite):
        # Terminal recoverability guard for Safe-Lite: do not force the
        # battery to track SOC_ref during the day, but block actions that
        # make end-of-day recovery physically impossible.
        res.bes_dynamic_floor, res.bes_future_recover, res.bes_required_now = _bes._bes_recoverability_limits(ctx.env, ctx.t)
        if intent.br < 0.0:
            _max_bd_recover = max(0.0, (ctx.env.soc - res.bes_dynamic_floor) * ctx.cfg.eta_dis / max(ctx.cfg.dt, 1e-6))
            res.bd = min(res.bd, _max_bd_recover)
        if res.bes_required_now > 1e-9:
            res.bd = 0.0
            res.bc = max(res.bc, min(ctx.cfg.bes_p_max, res.bes_required_now))

def _phase_3(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    costs: RewardState,
    audit: AuditState,
) -> None:
    """阶段 3：EV 动作与协调。EV 可用窗口/必须充电/截止时间约束，随后进入 GES 协调与统一安全投影（raw→coord→safe 三层）。

    """

    # === 3. EV actions with safety gates ===
    # ---- 1. 聚合动作模式下取预算动作 ----
    if bool(ctx.cfg.aggregate_resource_action):
        intent.ev_flex_int = max(float(ctx.action[4]), 0.0) if ctx.env.ev.n_types else 0.0
        intent.ev_v2g_int = max(float(ctx.action[5]), 0.0) if ctx.env.ev.n_types else 0.0
        ev_actions = [0.0] * ctx.env.ev.n_types
    else:
        ev_start = ctx.n_clusters + 1
        ev_actions = ctx.action[ev_start:ev_start + ctx.env.ev.n_types]
    # Availability mask
    # ---- 2. EV 可用性掩码 ----
    _avail_t = (ctx.env.ev_avail[:, ctx.t]
                if hasattr(ctx.env, "ev_avail") and ctx.t < ctx.env.ev_avail.shape[1]
                else np.ones(ctx.env.ev.n_types))
    ev_actions = [act if _avail_t[index] else 0.0 for index, act in enumerate(ev_actions)]

    # Explicit EV safety projection.  In Safe-Lite mode this only enforces
    # availability, physical reserve, and final-window mild service protection.
    # It does NOT replace the economic/low-carbon scheduling policy.
    # ---- 3. 安全模式解析与原始动作分支 ----
    if not bool(ctx.cfg.aggregate_resource_action):
        ev_actions, _ev_states_pre = ctx.env.ev_ctrl.project_actions(ctx.env, ctx.t, ev_actions, mode=intent.safe_mode)
    else:
        _ev_states_pre = ctx.env.ev_ctrl.all_states(ctx.env, ctx.t)

    # EV audit: snapshot the EV hard-service quantities before
    # the GES coordinator and carbon GSAOM modify the resource actions.
    audit.ev_audit_names = [str(getattr(st, "name", f"ev{index}")) for index, st in enumerate(_ev_states_pre)]
    audit.ev_audit_available_by = np.asarray([1.0 if bool(getattr(st, "available", False)) else 0.0 for st in _ev_states_pre], dtype=float)
    audit.ev_audit_soc_pre_by = np.asarray([float(getattr(st, "soc", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_target_pre_by = np.asarray([float(getattr(st, "target", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_ref_pre_by = np.asarray([float(getattr(st, "soc_ref", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_need_pre_by = np.asarray([float(getattr(st, "need", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_deadline_def_pre_by = np.asarray([float(getattr(st, "deadline_deficit", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_urgent_def_pre_by = np.asarray([float(getattr(st, "urgent_deficit", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_future_recover_pre_by = np.asarray([float(getattr(st, "future_recover", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_deadline_recover_pre_by = np.asarray([float(getattr(st, "deadline_recover", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_laxity_pre_by = np.asarray([float(getattr(st, "laxity", 0.0)) for st in _ev_states_pre], dtype=float)
    audit.ev_audit_must_charge_pre_by = np.asarray(_ev._ev_must_charge_power_by_type(ctx.env, ctx.t), dtype=float)
    audit.ev_audit_action_pre_coord_by = np.asarray(ev_actions, dtype=float).copy()

    # Grid peak cap is a policy preference, not hard safety. Keep it only in full mode.
    if intent.safe_mode == "full":
        _inflex_now = max(float(ctx.data["base"][:,ctx.t].sum() + res.hp.sum() - ctx.data["pv"][ctx.t] - ctx.env.wt_power[ctx.t]), 0.0)
        if _inflex_now > ctx.cfg.grid_peak_ref * 0.8:
            _ch_max = max(1.0 - (_inflex_now - ctx.cfg.grid_peak_ref * 0.8) / (ctx.cfg.grid_peak_ref * 0.8), 0.0)
            ev_actions = [min(act, _ch_max) if act > 0 else act for act in ev_actions]

    if ctx.cfg.aggregate_resource_action or not ctx.cfg.include_subsidy_action or not ctx.env.ev.n_types:
        intent.subsidy_level = 0.0
    else:
        intent.subsidy_level = max(0., ctx.action[-1]) * ctx.cfg.subsidy_max

    # Direct actions have already passed EVController.project_actions.
    # Budget actions are decoded by the coordinator below.
    # Unified GES coordinator: HVAC/BES/EV share one soft allocation
    # layer.  This is the main architectural change from BES+EV-only trimming.
    # ---- 5. 协调诊断初始化 ----
    audit.coord_diag = {"coord_trim_kw": 0.0, "coord_hvac_release_kw": 0.0, "coord_surplus_absorb_kw": 0.0, "coord_bes_support_kw": 0.0}
    _intent_hp_sum = float(np.sum(res.hp)); _intent_bc = float(res.bc); _intent_bd = float(res.bd)
    _intent_ev = np.asarray(ev_actions, dtype=float).copy()
    # Diagnostics: preserve the legacy pre-coordinator physical
    # dispatch vector, but do not use it as the actor-decoded action.  In
    # aggregate-resource mode, actor outputs are dimensionless budgets; the
    # actual physical kW intent must be decoded using the current GES envelope.
    _intent_ev_ch_kw, _intent_ev_dis_kw = _ev._diag_ev_action_kw(ctx.env, _intent_ev, _ev_states_pre)
    intent.phase1_legacy_pre_coord_dispatch_kw = np.asarray([
        max(_intent_hp_sum - float(np.sum(res.hr_b * ctx.cfg.hvac_p_max)), 0.0),
        max(float(np.sum(res.hr_b * ctx.cfg.hvac_p_max)) - _intent_hp_sum, 0.0),
        max(_intent_bc, 0.0), max(_intent_bd, 0.0),
        max(_intent_ev_ch_kw, 0.0), max(_intent_ev_dis_kw, 0.0),
    ], dtype=float)
    budgets = {}
    if ctx.cfg.aggregate_resource_action:
        budgets = {
            "hvac_ch": intent.hvac_ch_int, "hvac_dis": intent.hvac_dis_int,
            "bes_ch": intent.bes_ch_int, "bes_dis": intent.bes_dis_int,
            "ev_flex": intent.ev_flex_int, "ev_v2g": intent.ev_v2g_int,
        }
        limits = intent.pre_bes_envlp
        maxima = [np.sum(limits.hvac_ch_max_by_building), np.sum(limits.hvac_dis_max_by_building),
                  limits.bes_ch_max, limits.bes_dis_max, limits.ev_flex_ch_max, limits.ev_dis_max]
        intent.phase1_decoded_actor_dispatch_kw = np.maximum(np.array(list(budgets.values())) * maxima, 0.)
    else:
        intent.phase1_decoded_actor_dispatch_kw = intent.phase1_legacy_pre_coord_dispatch_kw.copy()
    # 只有一个协调器：边际价值协调器（论文方法）。
    # 未启用协调时走 physical_adapter（基线直通，仅做物理限幅，不做资源间分配）。
    if bool(ctx.cfg.unified_ges_coord_enabled) and bool(ctx.cfg.marginal_ges_coord_enabled):
        res.hp, res.bc, res.bd, ev_actions, audit.coord_diag = _coord.marginal_algorithm(ctx.env,
            ctx.t, float(res.bs), res.hp, float(res.pv), float(res.wt), float(res.bc), float(res.bd),
            ev_actions, bes_required_now=float(res.bes_required_now), signal=carbon.carbon_sig,
            intent=budgets, envelope=intent.pre_bes_envlp,
            hvac_enabled=bool(res.hvac_enabled), comfort_on=bool(res.comfort_on), hvac_min=float(res.hvac_min))
    else:
        if ctx.cfg.aggregate_resource_action:
            res.hp, res.bc, res.bd, ev_actions = _coord.direct_budgets(
                ctx.env, ctx.t, res.hp, intent.pre_bes_envlp, budgets,
                enabled=res.hvac_enabled, comfort=res.comfort_on, hvac_min=res.hvac_min)
        res.bc, res.bd, ev_actions = _coord.physical_adapter(ctx.env,
            ctx.t, float(res.bs), float(res.hp.sum()), float(res.pv), float(res.wt), float(res.bc), float(res.bd),
            ev_actions, bes_required_now=float(res.bes_required_now),
            price=ctx.price, mu=carbon.mu, subsidy=intent.subsidy_level)

    # GSAOM entry point: keep the current marginal coordinator as
    # the economic allocator, then apply a minimal carbon remaining-budget
    # safety filter.  HVAC/BES/EV device guards are not rewritten here.
    audit.ev_audit_action_coord_by = np.asarray(ev_actions, dtype=float).copy()
    audit.ev_ch_coord_by, audit.ev_dis_coord_by = _coord._estimate_ev_step_power_by_type(ctx.env, ctx.t, ev_actions, ctx.price, carbon.mu, intent.subsidy_level)
    intent.phase2_coord_dispatch_kw = np.asarray([
        max(float(np.sum(res.hp)) - float(np.sum(res.hr_b * ctx.cfg.hvac_p_max)), 0.0),
        max(float(np.sum(res.hr_b * ctx.cfg.hvac_p_max)) - float(np.sum(res.hp)), 0.0),
        max(float(res.bc), 0.0), max(float(res.bd), 0.0),
        max(float(np.sum(audit.ev_ch_coord_by)), 0.0), max(float(np.sum(audit.ev_dis_coord_by)), 0.0),
    ], dtype=float)

    # Fail closed. Zero power alone cannot guarantee departure or comfort.
    with guard_step(ctx.env, "ev"):
        ev_actions, audit.gsaom_ev_diag = ctx.env.gsaom.project_ev(
            ctx.t, ev_actions, price=ctx.price, mu=carbon.mu)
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
            ctx.t, res.hp, hvac_enabled=res.hvac_enabled, comfort_on=res.comfort_on, hvac_min=res.hvac_min)
        if np.shape(res.hp) != (ctx.n_buildings,) or not np.isfinite(res.hp).all():
            raise ValueError("invalid HVAC projection")
        audit.coord_diag.update(audit.gsaom_hvac_diag)
    with guard_step(ctx.env, "carbon"):
        res.hp, res.bc, res.bd, ev_actions, audit.gsaom_diag = ctx.env.gsaom.project_carbon(
            ctx.t, res.bs, res.hp, res.pv, res.wt, res.bc, res.bd, ev_actions,
            bes_required_now=res.bes_required_now, price=ctx.price, mu=carbon.mu,
            subsidy=intent.subsidy_level)
        audit.coord_diag.update(audit.gsaom_diag)
        if (np.shape(res.hp) != (ctx.n_buildings,) or np.shape(ev_actions) != (ctx.env.ev.n_types,)
                or not np.isfinite(np.r_[res.hp, res.bc, res.bd, ev_actions]).all()):
            raise ValueError("invalid final dispatch")
    audit.ev_audit_action_safe_by = np.asarray(ev_actions, dtype=float).copy()
    audit.ev_ch_safe_est_by, audit.ev_dis_safe_est_by = _coord._estimate_ev_step_power_by_type(ctx.env, ctx.t, ev_actions, ctx.price, carbon.mu, intent.subsidy_level)

    # Final HVAC GES metrics after coordinator/GSAOM changes hp.
    res.p_ren_surplus = max(0.0, float(res.pv + res.wt - res.bs - float(np.sum(res.hp))))
    res.hvac_ges_metrics = ctx.env.ges.compute_hvac_metrics(
        ctx.env, ctx.t, res.hp, mu_grid=carbon.mu, renewable_score=float(getattr(carbon.carbon_sig, "renewable_score", 0.0)))
    ctx.env.hvac_virtual_charge_cum += res.hvac_ges_metrics.virtual_charge_energy
    ctx.env.hvac_virtual_discharge_cum += res.hvac_ges_metrics.virtual_discharge_energy
    ctx.env.hvac_carbon_shift_cum += res.hvac_ges_metrics.carbon_shift

    costs.coord_trim_pen = float(ctx.cfg.coord_trim_penalty_w) * (
        (abs(float(np.sum(res.hp)) - _intent_hp_sum) + abs(float(res.bc) - _intent_bc)
         + abs(float(res.bd) - _intent_bd)
         + float(np.sum(np.abs(np.asarray(ev_actions, dtype=float) - _intent_ev))) * 100.0)
        / max(float(ctx.cfg.grid_scale), 1.0)) ** 2

    _drive_step = (ctx.env.ev_drive_by_type[:, min(ctx.t, ctx.cfg.horizon-1)]
                   if hasattr(ctx.env, "ev_drive_by_type") else ctx.env.ev_drive[min(ctx.t, ctx.cfg.horizon-1)])
    res.soc_new, res.ec, res.ed, res.ec_pt, res.ed_pt = ctx.env.ev.step(
        ev_actions, intent.subsidy_level, ctx.price,
        _drive_step, ctx.cfg.dt, carbon.mu)

    # Unified-GSAOM diagnostic vectors. coord_action is the output of the
    # GES marginal coordinator; executed_action is the final safe action after
    # EV/BES/HVAC/carbon GSAOM projections and the EV plant step.
    intent.phase1_executed_dispatch_kw = np.asarray([
        max(float(np.sum(res.hp)) - float(np.sum(res.hr_b * ctx.cfg.hvac_p_max)), 0.0),
        max(float(np.sum(res.hr_b * ctx.cfg.hvac_p_max)) - float(np.sum(res.hp)), 0.0),
        max(float(res.bc), 0.0), max(float(res.bd), 0.0),
        max(float(res.ec), 0.0), max(float(res.ed), 0.0),
    ], dtype=float)
    audit.phase1_raw_to_coord = ctx.env._diag_l1(intent.phase1_decoded_actor_dispatch_kw, intent.phase2_coord_dispatch_kw)
    audit.phase1_coord_to_safe = ctx.env._diag_l1(intent.phase2_coord_dispatch_kw, intent.phase1_executed_dispatch_kw)
    audit.phase1_action_correction = ctx.env._diag_l1(intent.phase1_decoded_actor_dispatch_kw, intent.phase1_executed_dispatch_kw)
    audit.phase1_correction_rate = 1.0 if audit.phase1_action_correction > 1e-6 else 0.0

    # Recompute storage charging carbon intensity after BES/EV charge power is
    # known.  If renewable surplus only covers part of the charge energy, only
    # that part receives renewable carbon intensity; the rest inherits the
    # current/blended grid intensity.
    _total_storage_ch_e = max(float(res.bc + res.ec), 0.0) * float(ctx.cfg.dt)
    if _total_storage_ch_e > 1e-9:
        _ren_mu = float(ctx.cfg.renewable_carbon_intensity)
        _ren_ch_e = min(max(float(res.p_ren_surplus), 0.0) * float(ctx.cfg.dt), _total_storage_ch_e)
        _grid_ch_mu = ctx.env.carbon_ledger.source_intensity(
            carbon.mu, renewable_surplus=0.0,
            renewable_score=float(getattr(carbon.carbon_sig, "renewable_score", 0.0)))
        carbon.charge_mu = (_ren_mu * _ren_ch_e + _grid_ch_mu * (_total_storage_ch_e - _ren_ch_e)) / _total_storage_ch_e

    # Device-level carbon ledger for EV mobile storage.  V2G avoided emission
    # compares the current grid carbon factor with the carbon intensity of
    # electricity previously stored in the EV batteries.
    carbon.ev_avoided_emission = 0.0
    carbon.ev_charge_mus = []
    carbon.ev_charge_energies = []
    for ev_index in range(ctx.env.ev.n_types):
        _cap = ctx.env.ev.cap_by_type[ev_index]
        _e_old = max(float(ctx.env.soc_ev[ev_index]), 0.0)
        _e_ch = max(float(res.ec_pt[ev_index]), 0.0) * ctx.cfg.dt * ctx.env.ev.eta_ch
        _e_dis = max(float(res.ed_pt[ev_index]), 0.0) * ctx.cfg.dt
        carbon.ev_avoided_emission += ctx.env.carbon_ledger.avoided_emission(carbon.mu, ctx.env.ev_mu_bank[ev_index], _e_dis)
        if _e_ch > 1e-9:
            ctx.env.ev_mu_bank[ev_index] = ctx.env.carbon_ledger.update_storage_intensity(
                ctx.env.ev_mu_bank[ev_index], _e_old, _e_ch, carbon.charge_mu)
        carbon.ev_charge_mus.append(carbon.charge_mu if _e_ch > 1e-9 else np.inf)
        carbon.ev_charge_energies.append(_e_ch)
    try:
        _mu_low_now = float(getattr(carbon.carbon_sig, "mu_low", 0.5))
        _mu_high_now = float(getattr(carbon.carbon_sig, "mu_high", 0.6))
        _ev_low_ch_now = sum(float(e) for e, m in zip(carbon.ev_charge_energies, carbon.ev_charge_mus) if np.isfinite(m) and float(m) <= _mu_low_now)
        _ev_ch_now = sum(float(e) for e in carbon.ev_charge_energies)
        _ev_high_dis_now = float(np.sum(res.ed_pt) * ctx.cfg.dt) if float(carbon.mu) >= _mu_high_now else 0.0
        _ev_dis_now = float(np.sum(res.ed_pt) * ctx.cfg.dt)
    except Exception:
        _ev_low_ch_now = _ev_ch_now = _ev_high_dis_now = _ev_dis_now = 0.0
    ctx.env.ev_low_carbon_charge_cum += float(_ev_low_ch_now)
    ctx.env.ev_charge_energy_cum_for_ratio += float(_ev_ch_now)
    ctx.env.ev_high_carbon_discharge_cum += float(_ev_high_dis_now)
    ctx.env.ev_discharge_energy_cum_for_ratio += float(_ev_dis_now)
    ctx.env.ev_avoided_emission_cum += float(carbon.ev_avoided_emission)

    # Recovery debt.  V2G discharge creates a soft debt;
    # subsequent charging repays it.  The cap prevents debt from dominating
    # service/deadline queues.
    if bool(ctx.cfg.ev_v2g_recovery_debt_enabled):
        try:
            if not hasattr(ctx.env, "ev_v2g_recovery_debt") or len(ctx.env.ev_v2g_recovery_debt) != ctx.env.ev.n_types:
                ctx.env.ev_v2g_recovery_debt = [0.0] * ctx.env.ev.n_types
            decay = float(ctx.cfg.ev_v2g_recovery_debt_decay)
            cap_frac = float(ctx.cfg.ev_v2g_recovery_debt_cap_frac)
            for ev_index in range(ctx.env.ev.n_types):
                _cap = ctx.env.ev.cap_by_type[ev_index]
                _debt_cap = max(cap_frac * _cap, 1.0)
                # EV SOC energy lost by V2G is grid-side discharge
                # divided by eta_dis, not the delivered grid energy.
                _dis_e = max(float(res.ed_pt[ev_index]), 0.0) * float(ctx.cfg.dt) / max(float(ctx.env.ev.eta_dis), 1e-6)
                _ch_e = max(float(res.ec_pt[ev_index]), 0.0) * float(ctx.cfg.dt) * float(ctx.env.ev.eta_ch)
                ctx.env.ev_v2g_recovery_debt[ev_index] = float(np.clip(
                    decay * float(ctx.env.ev_v2g_recovery_debt[ev_index]) + _dis_e - _ch_e,
                    0.0, _debt_cap))
        except Exception:
            note_failure(ctx.env, "ev_v2g_debt")

def _phase_4(ctx: StepContext, res: ResourceState, carbon: CarbonState) -> None:
    """阶段 4：功率平衡与排放。按调度结果计算电网购电、机组出力与当步碳排放。"""

    # === 4. Power balance and emissions ===
    nl = float(res.bs + res.hp.sum() + res.bc + res.ec - res.pv - res.wt - res.bd - res.ed)
    res.gb = max(nl, 0)
    carbon.em = carbon.mu * res.gb * ctx.cfg.dt
    carbon.cum_emission_before = ctx.env.cum_emission
    ctx.env.cum_emission += max(carbon.em, 0)
    ctx.env.cum_ev_ch += res.ec * ctx.cfg.dt
    ctx.env.cum_ev_dis += res.ed * ctx.cfg.dt

def _phase_5(ctx: StepContext, res: ResourceState) -> None:
    """阶段 5：温度动态。按热平衡模型更新室内温度，并计算舒适度偏差。

    """

    # === 5. Temperature dynamics ===
    chi = ctx.cfg.thermal_chi
    ctx.env.temp = (ctx.cfg.thermal_a * ctx.env.temp
                 + (1-ctx.cfg.thermal_a)*ctx.data["tout"][ctx.t]
                 + ctx.cfg.internal_gain_b*ctx.data["internal"][:,ctx.t]
                 + chi*ctx.cfg.hvac_b*res.hp)
    is_work = ctx.data["work"][ctx.t] > 0.5
    # The lower HVAC projection already enforces physical comfort safety.
    # Use the current comfort band for violation accounting.
    if is_work:
        res.Tmin0, res.Tmax0 = ctx.cfg.temp_min_work.copy(), ctx.cfg.temp_max_work.copy()
    else:
        res.Tmin0, res.Tmax0 = ctx.cfg.temp_min_off.copy(), ctx.cfg.temp_max_off.copy()

    # GTA phase
    res.gta_phase = "normal"
    if ctx.price < 0.45:
        res.gta_phase = "precool"
    elif ctx.price > 0.95:
        res.gta_phase = "release"
    if chi < 0:
        if res.gta_phase == "precool":
            Tmin = res.Tmin0 - ctx.cfg.gta_precool_temp; Tmax = res.Tmax0
        elif res.gta_phase == "release":
            Tmin = res.Tmin0; Tmax = res.Tmax0 + ctx.cfg.gta_release_temp
        else:
            Tmin = res.Tmin0; Tmax = res.Tmax0
    else:
        if res.gta_phase == "precool":
            Tmax = res.Tmax0 + ctx.cfg.gta_precool_temp; Tmin = res.Tmin0
        elif res.gta_phase == "release":
            Tmax = res.Tmax0; Tmin = res.Tmin0 - ctx.cfg.gta_release_temp
        else:
            Tmin = res.Tmin0; Tmax = res.Tmax0
    res.cv = step_comfort_violation(ctx.env.temp, Tmin, Tmax)
    if not res.comfort_on:
        res.cv = res.cv * 0.0

def _phase_6(ctx: StepContext, res: ResourceState, carbon: CarbonState, audit: AuditState) -> None:
    """阶段 6：储能 SOC 更新。更新 BES 与 EV 的荷电状态，并做物理边界裁剪。"""

    # === 6. SOC updates ===
    # BES 的资源演化已迁到 resources/bes.py
    audit.bes_soc_pre_for_violation_audit, res.be, carbon.bes_carbon_saving = _bes.step(
        ctx.env, res.bc, res.bd, carbon.charge_mu, carbon.mu)
    # BES 终端偏差（相对终端参考 bes_soc_ref）在此一次性算出，
    # 供阶段 12 的奖励惩罚与阶段 13 的指标共用同一个值、同一基准。
    # 此前两处各写一遍表达式，正是 P0-1「指标按 init、奖励按 ref」错配的根因。
    res.bes_terminal_dev = measure_bes_terminal(ctx.env.soc, ctx.cfg)
    ctx.env.soc_ev = list(res.soc_new)
    res.ee = sum(abs(ctx.env.soc_ev[index] - ctx.env.ev.soc_ref[index]) for index in range(ctx.env.ev.n_types)) / max(ctx.env.ev.n_types, 1)

    # Track EV SOC extremes per type
    for ev_index in range(ctx.env.ev.n_types):
        ctx.env.ev_soc_end[ev_index] = ctx.env.soc_ev[ev_index]
        ctx.env.ev_soc_min_reached[ev_index] = min(ctx.env.ev_soc_min_reached[ev_index], ctx.env.soc_ev[ev_index])

def _phase_7(ctx: StepContext, res: ResourceState, carbon: CarbonState) -> None:
    """阶段 7：碳成本。计算碳交易成本、碳税与碳守卫带来的避免排放收益。

    """

    # === 7. Carbon costs ===
    # Use incremental carbon trading cost.  The previous version used the
    # cumulative carbon bill at every time step and then summed it in metrics,
    # which over-weighted late-day carbon cost and distorted the RL target.
    # Carbon settlement layer: the main path uses incremental ladder trading
    # cost exactly once.  Carbon tax/synergy/green-credit are disabled unless
    # explicitly requested as extension experiments.
    if ctx.cfg.carbon_load_core:
        carbon.carbon_quota_t = ctx.env.carbon_load.quota_step(
            ctx.env, ctx.t, base_load=float(res.bs), hvac_load=float(res.hp.sum()),
            grid_buy=float(res.gb), emission=float(carbon.em))
    else:
        carbon.carbon_quota_t = ctx.cfg.carbon_queue_eps * ctx.cfg.carbon_em_norm
    _cum_quota_before = float(ctx.env.cum_carbon_quota)
    carbon.cum_quota_after = _cum_quota_before + float(carbon.carbon_quota_t)
    carbon.cc = ctx.env.carbon_load.incremental_trade_cost(
        ctx.env.carbon, carbon.cum_emission_before, ctx.env.cum_emission, ctx.cfg.n_buildings,
        _cum_quota_before if ctx.cfg.carbon_load_core else None,
        carbon.cum_quota_after if ctx.cfg.carbon_load_core else None)
    carbon.cc_tax = ctx.env.carbon_load.carbon_tax_cost(ctx.env.carbon, carbon.em)
    carbon.carbon_synergy = 0.0
    if (not ctx.cfg.carbon_load_core):
        carbon.cc_tax = ctx.env.carbon.tax_rate * carbon.em / 1.0
        carbon.carbon_synergy = ctx.cfg.carbon_synergy_w * carbon.cc_tax * carbon.cc / max(abs(carbon.cc) + abs(carbon.cc_tax), 0.01)
    carbon.carbon_obj = ctx.env.carbon_load.objective_carbon_cost(carbon.cc, carbon.cc_tax)

    # V2G carbon credit via green bank
    # Charge adds low-carbon electrons to green bank
    mu_ref = 0.5
    total_green_withdraw = 0.0
    # ---- ① 遍历 range(self.ev.n_types) ----
    for index in range(ctx.env.ev.n_types):
        low_carbon_score = max(0.0, min(1.0, (mu_ref - carbon.mu) / (mu_ref - 0.2 + 1e-6)))
        ctx.env.ev_green_bank[index] += res.ec_pt[index] * ctx.cfg.dt * low_carbon_score

        # Only discharge above ref SOC can count for carbon credit
        cap_i = ctx.env.ev.cap_by_type[index]
        ref_i = ctx.env.ev.ref_kwh_by_type[index]
        excess_soc = max(0.0, ctx.env.soc_ev[index] - ref_i - 0.05 * cap_i)
        max_credit_dis = min(res.ed_pt[index] * ctx.cfg.dt, excess_soc)

        # Withdraw from green bank: only green electrons
        green_withdraw = min(max_credit_dis, ctx.env.ev_green_bank[index])
        ctx.env.ev_green_bank[index] -= green_withdraw
        total_green_withdraw += green_withdraw

    carbon.r_ev_carbon = total_green_withdraw * ctx.cfg.ev_carbon_quota_rate * carbon.mu * 500.0 / 1000.0
    carbon.r_ev_carbon = min(carbon.r_ev_carbon, 0.40 * res.ed * ctx.cfg.dt)
    if ctx.cfg.carbon_load_core:
        # In the main algorithm, V2G is rewarded economically through reduced
        # grid purchase and carbon-trading settlement, not through an extra
        # duplicated green-bank credit.
        carbon.r_ev_carbon = 0.0

def _phase_8(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
) -> None:
    """阶段 8：Lyapunov 虚拟队列更新（实现见 queues.py）。"""

    _qu = ctx.env.queues.update(
        ctx.env, ctx.t, cv=res.cv, be=res.be, em=carbon.em, carbon_sig=carbon.carbon_sig,
        subsidy_level=intent.subsidy_level, ed=res.ed, bs=res.bs, hp=res.hp, pv=res.pv, wt=res.wt, gb=res.gb,
        ec_pt=res.ec_pt, ed_pt=res.ed_pt, cum_quota_after=carbon.cum_quota_after,
        carbon_quota_t=carbon.carbon_quota_t)
    queues.hvac_queue_arrival = _qu["hvac_arrival"]
    queues.hvac_queue_pressure = _qu["hvac_pressure"]
    queues.bes_pressure = _qu["bes_pressure"]
    queues.bes_eps_eff = _qu["bes_eps_eff"]
    queues.ev_deadline_norm_mean = _qu["ev_deadline_norm_mean"]
    res.ev_states_post = _qu["ev_states_post"]
    res.ev_departure_flag_by_type = _qu["ev_departure_flag_by_type"]
    res.ev_departure_gap_by_type_step = _qu["ev_departure_gap_by_type_step"]
    res.ev_departure_gap_now = _qu["ev_departure_gap_now"]
    carbon.carbon_queue_quota_t = _qu["carbon_queue_quota"]
    carbon.em_norm = _qu["em_norm"]
    costs.dissat = _qu["dissat"]
    res.inflex_gb = _qu["inflex_gb"]
    queues.nq = max(len(queues.hvac_queue_arrival), 1)

def _phase_9(ctx: StepContext, res: ResourceState, costs: RewardState) -> None:
    """阶段 9：可再生能源吸收与弃电。统计风光实际消纳、弃电量与弃电成本。"""

    # === 9. Renewable absorption / curtailment ===
    # Original code already tracked PV/WT absorption.  In RPCD-LyDDPG we keep
    # renewable control in three places: state signal, teacher guidance, and a
    # single curtailment cost term.  We do NOT introduce a fifth Lyapunov queue.
    res.ren_available = float(res.pv + res.wt)
    # Load that can be directly supplied by renewables. BES/EV discharge is a
    # supply source and therefore should not increase renewable demand.
    ren_demand_total = float(res.bs + res.hp.sum() + res.bc + res.ec)
    res.ren_used_total = min(res.ren_available, ren_demand_total)
    res.ren_curtail = max(0.0, res.ren_available - ren_demand_total)
    ren_surplus_after_load = max(0.0, res.ren_available - res.bs - res.hp.sum())
    res.ren_absorb_flex = min(ren_surplus_after_load, res.bc + res.ec)
    res.ren_absorb = max(0.0, min(res.ec + res.bc, res.p_ren_surplus)) if res.p_ren_surplus > 0 else 0.0
    res.renewable_utilization = res.ren_used_total / max(res.ren_available, 1e-6)
    costs.curtail_cost_raw = float(ctx.cfg.renewable_curtail_penalty) * res.ren_curtail
    costs.curtail_obj = costs.curtail_cost_raw / max(float(ctx.cfg.renewable_curtail_scale), 1.0)

def _phase_10(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    costs: RewardState,
    audit: AuditState,
) -> None:
    """阶段 10：EV 用户满意度。计算终端 SOC 缺口、离站截止服务违章与对应的惩罚项。

    """

    # === 10. EV user satisfaction (terminal & safety) ===
    # Safety is checked every step, but service is deadline/departure based.
    # `terminal_gap` here means the current departure gap, while cumulative
    # service violation is tracked in self.ev_departure_gap.
    # ---- 1. 终端缺口与安全缺口初值 ----
    res.terminal_gap = float(res.ev_departure_gap_now)
    res.safety_gap = 0.0
    res.ev_ref_gap_snapshot = 0.0
    res.ev_ref_gap_by_type_snapshot = np.zeros(ctx.env.ev.n_types, dtype=float)
    res.ev_target_gap_by_type_snapshot = np.zeros(ctx.env.ev.n_types, dtype=float)
    res.ev_safety_gap_by_type_snapshot = np.zeros(ctx.env.ev.n_types, dtype=float)
    res.ev_target_post_by_type = np.zeros(ctx.env.ev.n_types, dtype=float)
    # ---- 2. 逐 EV 类型统计缺口/目标/参考 ----
    # ---- ① 遍历 range(self.ev.n_types) ----
    for index in range(ctx.env.ev.n_types):
        _ref_kwh = ctx.env.ev.ref_kwh_by_type[index]
        _min_kwh = ctx.env.ev.min_kwh_by_type[index]
        _target_kwh = float(getattr(res.ev_states_post[index], "target", _ref_kwh)) if index < len(res.ev_states_post) else _ref_kwh
        res.ev_target_post_by_type[index] = _target_kwh
        res.ev_ref_gap_by_type_snapshot[index] = max(0.0, _ref_kwh - ctx.env.soc_ev[index])
        res.ev_target_gap_by_type_snapshot[index] = max(0.0, _target_kwh - ctx.env.soc_ev[index])
        res.ev_safety_gap_by_type_snapshot[index] = max(0.0, _min_kwh - ctx.env.soc_ev[index])
        res.ev_ref_gap_snapshot += res.ev_ref_gap_by_type_snapshot[index]
        res.safety_gap += res.ev_safety_gap_by_type_snapshot[index]


    # Canonical Unified-GSAOM report used by the paper-facing interface.
    # Input:  coordinated action a_t^coord, state/queue/resource summaries.
    # Output: safe action a_t^safe, violation report xi_t and correction Delta a_t.
    try:
        _gsaom_report = ctx.env.gsaom.build_report(
            intent.phase2_coord_dispatch_kw,
            intent.phase1_executed_dispatch_kw,
            coord_violation_report={},
            executed_violation_report={},
            module_reports={
                "ev": audit.gsaom_ev_diag,
                "bes": audit.gsaom_bes_diag,
                "hvac": audit.gsaom_hvac_diag,
                "carbon": audit.gsaom_diag,
            },
        )
        audit.gsaom_report_diag = _gsaom_report.as_diag()
        audit.gsaom_violation_diag = dict(getattr(_gsaom_report, "violation_report", {}))
    except Exception:
        audit.gsaom_report_diag = {}
        audit.gsaom_violation_diag = {}
    costs.c_terminal = ctx.cfg.c_terminal
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_strict_physical_only)
            and bool(ctx.cfg.baseline_disable_ev_terminal_penalty)):
        costs.c_terminal = 0.0
    costs.c_safe = ctx.cfg.c_safe

def _phase_11(ctx: StepContext, res: ResourceState, carbon: CarbonState, queues: QueueState) -> None:
    """阶段 11：Lyapunov 一步漂移（实现见 queues.py）。"""

    _d = ctx.env.queues.drift(
        queues.q_prev, cfg=ctx.cfg, n_ev_types=ctx.env.ev.n_types,
        ev_deadline_norm_mean=queues.ev_deadline_norm_mean,
        hvac_arrival=queues.hvac_queue_arrival,
        bes_pressure=queues.bes_pressure, bes_eps_eff=queues.bes_eps_eff,
        em=carbon.em, carbon_queue_quota=carbon.carbon_queue_quota_t,
        inflex_gb=res.inflex_gb, bs=res.bs, carbon_load=ctx.env.carbon_load)
    queues.dcomfort, queues.dbes, queues.dev, queues.dca = _d["dcomfort"], _d["dbes"], _d["dev"], _d["dca"]
    queues.dg, queues.dpeak = _d["dg"], _d["dpeak"]
    queues.drift_scale = _d["drift_scale"]
    queues.d_coupled = _d["d_coupled"]

def _phase_12(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
) -> None:
    """阶段 12：奖励计算。汇总电费、碳、弃电、EV 服务、舒适、队列漂移与安全修正等各项，得到当步奖励。

    """

    # === 12. Reward computation ===
    # ---- 1. 电费与规模归一化 ----
    costs.ecost = ctx.price * res.gb * ctx.cfg.dt
    cn = costs.ecost / ctx.cfg.cost_scale
    # ---- 2. 舒适违规与动作平滑惩罚 ----
    ev_price_signal = 0.0  # removed to avoid conflicting incentives
    # [spec:comfort] 舒适违反经 fn 进入目标；res.cv 由 step_comfort_violation 生成，
    # 与指标列 ComfortViolation 同源。
    fn = float(np.mean(res.cv)) / ctx.cfg.comfort_scale
    sp = ctx.cfg.action_smooth_w * float(np.mean((ctx.action - ctx.env.prev_action)**2))
    # Additional very mild BES switching regularization to reduce low-price
    # charge/discharge chattering without suppressing useful arbitrage.
    previous = ctx.env.prev_action
    previous_bes = (max(previous[2], 0.) - max(previous[3], 0.)
                    if ctx.cfg.aggregate_resource_action else previous[ctx.n_clusters])
    sp += float(ctx.cfg.bes_switch_w) * abs(intent.br - previous_bes)

    # EV asymmetric penalty
    # ---- 3. EV 非对称惩罚（充放电价格差） ----
    costs.ev_asym_pen = 0.0
    ev_price_w_pen = max(0.5, ctx.data["price"][min(ctx.t, ctx.cfg.horizon-1)] / ctx.cfg.ev_price_reference)
    # ---- ① 遍历 range(self.ev.n_types) ----
    for index in range(ctx.env.ev.n_types):
        cap_i = ctx.env.ev.cap_by_type[index]
        soc_r_i = ctx.env.soc_ev[index] / cap_i
        soc_ref_i = ctx.env.ev.types[index][6]
        soc_d_i = max(0, soc_ref_i - soc_r_i)
        if soc_r_i < ctx.cfg.ev_pen_critical_thr:
            costs.ev_asym_pen += ev_price_w_pen * (ctx.cfg.ev_pen_critical * (ctx.cfg.ev_pen_critical_thr - soc_r_i)**2 + ctx.cfg.ev_pen_low * soc_d_i)
        elif soc_r_i < ctx.cfg.ev_pen_low_thr:
            costs.ev_asym_pen += ev_price_w_pen * (ctx.cfg.ev_pen_low * (ctx.cfg.ev_pen_low_thr - soc_r_i) + 3.0 * soc_d_i)
        elif soc_r_i < ctx.cfg.ev_pen_mid_thr:
            costs.ev_asym_pen += ev_price_w_pen * ctx.cfg.ev_pen_mid * soc_d_i
        else:
            costs.ev_asym_pen += ev_price_w_pen * ctx.cfg.ev_pen_high * soc_d_i

    costs.ev_asym_pen *= getattr(ctx.cfg, "ev_asym_pen_w", 1.0)
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_strict_physical_only)
            and bool(ctx.cfg.baseline_disable_ev_asym_pen)):
        # [spec:ev_service] EV 低 SOC 分段惩罚（状态侧服务压力，非离站缺口）。
        costs.ev_asym_pen = 0.0

    # Forward-looking EV opportunity cost is active only after EV is enabled.
    # ---- 4. EV 机会成本与退化成本 ----
    opp_cost = 0.0
    if _ev._ev_enabled(ctx.env):
        remain = ctx.cfg.horizon - ctx.t
        future_i = min(ctx.t+1, ctx.cfg.horizon-1)
        future_p = np.mean(ctx.data["price"][future_i:]) if remain > 1 else ctx.data["price"][ctx.t]
        fwd_coeff = ctx.cfg.fwd_coeff_base * (1.0 + 1.0 * min(carbon.mu / 0.8, 1.0))
        soc_gap = max(0, ctx.env.ev.soc_ref[0] - ctx.env.soc_ev[0]) / max(ctx.env.ev.types[0][1]*ctx.env.ev.types[0][2], 1)
        fwd_base = fwd_coeff * (ctx.data["price"][ctx.t] - future_p)
        if ctx.data["price"][ctx.t] < future_p and res.ec > 0:
            opp_cost = fwd_base * res.ec * max(soc_gap, ctx.cfg.fwd_soc_gap_floor)
        elif ctx.data["price"][ctx.t] < future_p and res.ed > 0:
            opp_cost = fwd_base * (-res.ed) * 1.0
        elif ctx.data["price"][ctx.t] >= future_p and res.ed > 0:
            opp_cost = fwd_base * (-res.ed) * 1.0
        else:
            opp_cost = fwd_base * res.ec * 1.0
        opp_cost += 0.1 * max(0, 0.5 - ctx.data["price"][ctx.t]) * max(res.ed - res.ec, 0)
        opp_cost *= ctx.cfg.ev_opp_cost_w

    # GTA bonus
    # ---- 5. 全局温度预冷奖励（GTA） ----
    gta_bonus = 0.0
    if res.gta_phase == "precool":
        gta_bonus += np.maximum(res.Tmin0 - ctx.env.temp, 0).sum() * ctx.cfg.gta_precool_bonus_w * ctx.cfg.hvac_p_max.sum() / 10.0
    elif res.gta_phase == "release":
        gta_bonus += np.maximum(ctx.env.temp - res.Tmax0, 0).sum() * ctx.cfg.gta_release_credit_w * ctx.cfg.hvac_p_max.sum() / 10.0

    # EV degradation cost.  Keep this in the same normalized objective
    # scale as electricity/carbon costs; otherwise EV V2G is over-penalized
    # relative to grid energy costs.
    deg_cost_raw = (float(ctx.cfg.ev_deg_cost_dis) * res.ed * ctx.cfg.dt
                    + float(ctx.cfg.ev_deg_cost_ch) * res.ec * ctx.cfg.dt)
    deg_cost = (float(ctx.cfg.ev_deg_cost_w) * deg_cost_raw
                / max(float(ctx.cfg.cost_scale), 1.0))

    # Final objective with EV safety (every step) + recover deficit (every step) + terminal (final only).
    # For isolated ordinary baselines, EV has no additional SOC "safety
    # target" in the reward.  The only EV safety floor is the hard physical
    # SOC/action clipping enforced by the plant.  EV departure target remains
    # a post-hoc long-term constraint metric.
    # ---- 6. 基线即时奖励模式判定 ----
    _baseline_reward_mode = str(ctx.cfg.baseline_reward_mode).lower()
    costs.instant_baseline_reward = (
        (not bool(ctx.cfg.lyapunov_enabled))
        and bool(ctx.cfg.baseline_strict_physical_only)
        and _baseline_reward_mode in (
            "instant_control_only", "instant", "short_horizon",
            "instant_control_with_ev_user_service", "instant_ev_service"
        )
    )
    # ---- 7. EV 安全惩罚 ----
    costs.ev_safety_every_step = costs.c_safe * res.safety_gap
    if costs.instant_baseline_reward and bool(ctx.cfg.baseline_disable_ev_safety_reward):
        costs.ev_safety_every_step = 0.0
    costs.recover_deficit_sum = 0.0
    for _st in res.ev_states_post:
        costs.recover_deficit_sum += max(0.0, _st.target - _st.soc - _st.future_recover)
    ev_recover_cost = ctx.cfg.ev_recover_cost_w * costs.recover_deficit_sum
    # [spec:ev_service] EV 截止队列压力项。
    costs.ev_deadline_cost = ctx.cfg.ev_deadline_cost_w * sum(ctx.env.queues.ev_deadline) / max(ctx.env.ev.n_types, 1)
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_disable_reward_shaping)):
        # Strict ordinary-DRL baseline: do not train DDPG/TD3/SAC with
        # proposed queue/recoverability/deadline service shaping.  The
        # physical plant and post-hoc safety metrics are unchanged.
        ev_recover_cost = 0.0
        costs.ev_deadline_cost = 0.0
        costs.dissat = 0.0
    if ctx.cfg.ev_core_objective:
        # In EV-Core, the deadline queue is the service signal.  Disable
        # duplicate per-step service/recover shaping unless explicitly enabled.
        costs.ev_asym_pen *= getattr(ctx.cfg, "ev_core_asym_keep", 0.0)
        opp_cost *= getattr(ctx.cfg, "ev_core_opp_keep", 0.0)
        costs.dissat *= getattr(ctx.cfg, "ev_core_dissat_keep", 0.0)
        ev_recover_cost *= getattr(ctx.cfg, "ev_core_recover_keep", 0.0)

    # Light grid-interaction regularization ().  This discourages local
    # import spikes/ramp swings without turning the method into a strict
    # peak-shaving controller.  It is intentionally small compared with the
    # energy-cost and Lyapunov terms.
    _grid_scale = max(float(ctx.cfg.grid_scale), 1.0)
    costs.grid_peak_soft = float(ctx.cfg.grid_peak_core_w) * (max(res.gb - float(ctx.cfg.grid_peak_soft_ref), 0.0) / _grid_scale) ** 2
    costs.grid_ramp_soft = float(ctx.cfg.grid_ramp_core_w) * ((res.gb - float(getattr(ctx.env, "prev_grid_buy", 0.0))) / _grid_scale) ** 2
    costs.hvac_soc_drift_cost = float(ctx.cfg.hvac_soc_drift_w) * float(np.mean(np.square(queues.hvac_queue_pressure)))

    if costs.instant_baseline_reward:
        # Ordinary baselines are not goal-free: they optimize an immediate
        # HVAC-BES-EV operating objective under hard physical limits.  What
        # they do NOT receive are long-horizon target/deadline penalties,
        # terminal recovery rewards, or Lyapunov queue drifts.
        #
        # Included here:
        #   - instantaneous electricity cost;
        #   - nonnegative instantaneous carbon cost (no daily-quota credit);
        #   - current comfort-band deviation;
        #   - BES degradation/throughput cost only;
        #   - curtailment, action smoothness, and light grid regularization.
        # Excluded here:
        #   - EV deadline/terminal-gap reward;
        #   - EV SOC target/safety reward beyond physical SOC lower bound;
        #   - BES terminal SOC penalty;
        #   - carbon-quota excess penalty/credit;
        #   - Q_T/Q_BES/Q_EV/Q_C drift terms and RPCD coordinator terms.
        _carbon_price = float(ctx.cfg.carbon_market_price)
        _carbon_scale = max(float(ctx.cfg.carbon_cost_scale), 1.0)
        baseline_instant_carbon = (float(ctx.cfg.baseline_instant_carbon_w)
                                   * _carbon_price * max(float(carbon.em), 0.0) / 1000.0 / _carbon_scale)
        baseline_instant_comfort = (float(ctx.cfg.baseline_instant_comfort_w)
                                    * float(fn) ** 2)
        # Do not give ordinary DRL baselines a BES mid-SOC regularizer.
        # Mid-SOC tracking is an implicit long-horizon prior that can hide
        # BES terminal deviation.  Baselines only keep physical SOC bounds
        # and degradation/throughput cost; BES_FinalSOCDev is evaluated
        # post hoc.
        baseline_bes_running = 0.0

        # Conventional EV-DRL user-service objective for ordinary baselines.
        # This is deliberately a fixed, instantaneous reward term rather than
        # a Lyapunov queue/recoverability/deadline projector.  It gives DDPG,
        # TD3 and SAC a meaningful EV charging-control target: when an EV
        # fleet is plugged in and its current SOC is below the user target,
        # the baseline is penalized for remaining below that target and for
        # failing to use available charging power.  It does NOT use Q_EV,
        # future recoverability, current-window deadline deficit, or terminal
        # EV_TerminalGap.  There is also no separate EV SOC safety reward; the
        # physical SOC lower bound remains the only safety floor.
        costs.baseline_ev_user_service = 0.0
        costs.baseline_ev_v2g_service_credit = 0.0
        costs.baseline_ev_action_tracking = 0.0
        costs.baseline_ev_carbon_action_bias = 0.0
        if _baseline_reward_mode in ("instant_control_with_ev_user_service", "instant_ev_service") and _ev._ev_enabled(ctx.env):
            _svc_quad_w = float(ctx.cfg.baseline_ev_user_service_w)
            _svc_lin_w = float(ctx.cfg.baseline_ev_user_service_linear_w)
            _p_w = float(ctx.cfg.baseline_ev_user_service_power_w)
            _track_w = float(ctx.cfg.baseline_ev_action_tracking_w)
            _v2g_w = float(ctx.cfg.baseline_ev_v2g_service_w)
            _v2g_track_w = float(ctx.cfg.baseline_ev_v2g_action_tracking_w)
            _v2g_margin_frac = float(ctx.cfg.baseline_ev_v2g_surplus_margin_frac)

            # The ordinary EV-DRL baseline rule is intentionally simple and
            # current-state based:
            #   SOC < user target  -> encourage charging;
            #   SOC > user target  -> encourage V2G discharge.
            # V2G service is not gated by carbon price, carbon queue, or
            # future recoverability.  Instantaneous carbon cost is already
            # present in the global objective, so no separate EV-carbon
            # action bias is needed here.

            for ev_index in range(ctx.env.ev.n_types):
                _available = bool(getattr(ctx.env, "ev_avail", np.ones((ctx.env.ev.n_types, ctx.cfg.horizon), dtype=bool))[ev_index, ctx.t])
                if not _available:
                    continue
                _typ = ctx.env.ev.types[ev_index]
                _cap = ctx.env.ev.cap_by_type[ev_index]
                _target = ctx.env.ev.ref_kwh_by_type[ev_index]
                _p_ch_max = max(float(_typ[3]) * float(_typ[1]), 1.0)
                _p_dis_max = max(float(_typ[4]) * float(_typ[1]), 1.0)
                _actual_ch_norm = min(1.0, max(float(res.ec_pt[ev_index]), 0.0) / _p_ch_max)
                _actual_dis_norm = min(1.0, max(float(res.ed_pt[ev_index]), 0.0) / _p_dis_max)

                # Rule-equivalent instantaneous EV control target for
                # conventional DDPG/TD3/SAC baselines:
                #   SOC < user target  -> encourage charging;
                #   SOC > user target  -> encourage V2G discharging.
                # This is a fixed current-slot target, not deadline-aware
                # recoverability, not a terminal EVGap penalty, and not
                # carbon-price-gated V2G.
                _def = max(0.0, _target - float(ctx.env.soc_ev[ev_index]))
                if _def > 1e-9:
                    _def_norm = min(1.0, _def / _cap)
                    _desired_ch = min(1.0, _def / max(float(getattr(ctx.env.ev, "eta_ch", 1.0)) * float(ctx.cfg.dt) * _p_ch_max, 1e-6))
                    # Do not gate EV charging-service reward by carbon or
                    # price.  Below-target EVs are a user-service demand; the
                    # global electricity/carbon costs create the trade-off.
                    _shortfall_norm = max(0.0, _desired_ch - _actual_ch_norm)
                    costs.baseline_ev_user_service += (_svc_lin_w * _def_norm
                                                 + _svc_quad_w * (_def_norm ** 2)
                                                 + _p_w * (_shortfall_norm ** 2))
                    costs.baseline_ev_action_tracking += _track_w * (_shortfall_norm ** 2)

                _surplus = max(0.0, float(ctx.env.soc_ev[ev_index]) - _target - _v2g_margin_frac * _cap)
                if _surplus > 1e-9:
                    _surplus_norm = min(1.0, _surplus / max(0.10 * _cap, 1.0))
                    _desired_dis = min(1.0, _surplus_norm)
                    _dis_shortfall = max(0.0, _desired_dis - _actual_dis_norm)
                    costs.baseline_ev_v2g_service_credit += _v2g_w * _surplus_norm * _actual_dis_norm
                    costs.baseline_ev_action_tracking += _v2g_track_w * (_dis_shortfall ** 2)

        # [spec:carbon][spec:comfort] 碳项 carbon.carbon_obj 与舒适项分别经
        # measure_carbon / step_comfort_violation 的口径进入本式其余分项。
        obj = (ctx.cfg.V_medium * cn
               + costs.curtail_obj
               + baseline_instant_carbon
               + baseline_instant_comfort
               + baseline_bes_running
               + costs.baseline_ev_user_service
               + costs.baseline_ev_action_tracking
               + costs.baseline_ev_carbon_action_bias
               - costs.baseline_ev_v2g_service_credit
               + sp
               + deg_cost
               + costs.grid_peak_soft + costs.grid_ramp_soft)
    else:
        obj = (ctx.cfg.V_medium * cn
               + costs.curtail_obj
               + (queues.d_coupled if ctx.env.cfg.lyapunov_enabled else 0.0) / queues.drift_scale
               + ev_price_signal * getattr(ctx.cfg, 'ev_price_signal_mult', 1.0)
               + ctx.cfg.soc_instant_w * (res.be / max(ctx.cfg.soc_scale, 1))**2
               + sp + costs.ev_asym_pen + opp_cost
               + (carbon.carbon_obj if ctx.cfg.carbon_load_core else (carbon.cc_tax - carbon.r_ev_carbon + carbon.carbon_synergy))
               + costs.dissat + gta_bonus
               + deg_cost
               + costs.ev_safety_every_step
               + ev_recover_cost
               + costs.ev_deadline_cost
               + costs.grid_peak_soft + costs.grid_ramp_soft
               + costs.hvac_soc_drift_cost
               + float(costs.coord_trim_pen))

    # EV service cost: urgency-weighted every-step deficit signal
    costs.ev_service_cost = 0.0
    for ev_index in range(ctx.env.ev.n_types):
        _cap = ctx.env.ev.cap_by_type[ev_index]
        _ref_kwh = ctx.env.ev.ref_kwh_by_type[ev_index]
        _deficit = max(0.0, _ref_kwh - ctx.env.soc_ev[ev_index])
        if _deficit > 0:
            _remaining_avail = max(1.0, float(np.sum(ctx.env.ev_avail[ev_index, ctx.t:])))
            _urgency = 1.0 / _remaining_avail
            # When available, penalize deficit weighted by urgency
            # When unavailable, use recover_deficit (includes future drive)
            if ctx.env.ev_avail[ev_index, ctx.t]:
                costs.ev_service_cost += _deficit * _urgency * 1.0
            else:
                # Use resource-aware recover deficit from EVController.
                _st = res.ev_states_post[ev_index]
                _rec_def = max(0.0, _st.target - _st.soc - _st.future_recover)
                costs.ev_service_cost += _rec_def * 1.0
    costs.ev_service_cost *= ctx.cfg.ev_service_cost_w
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_disable_reward_shaping)):
        costs.ev_service_cost = 0.0
    if ctx.cfg.ev_core_objective:
        costs.ev_service_cost *= getattr(ctx.cfg, "ev_core_service_keep", 0.0)
    obj += costs.ev_service_cost

    # EV departure and BES terminal recovery are long-horizon service
    # conditions.  RPCD-LyDDPG handles them with Q_EV/Q_BES.  Ordinary
    # instant-control baselines do not train on these terminal penalties;
    # they are evaluated post-hoc through EV_TerminalGap/BES_FinalSOCDev.
    # [spec:ev_service] 离站缺口终端惩罚：res.terminal_gap = measure_ev_service(...)
    # [spec:bes_terminal] 终端恢复惩罚：res.bes_terminal_dev = measure_bes_terminal(...)
    if not costs.instant_baseline_reward:
        obj += costs.c_terminal * res.terminal_gap
        if ctx.t == ctx.cfg.horizon - 1:
            # BES 终端恢复惩罚：直接复用阶段 6 算好的 bes_terminal_dev，
            # 与阶段 13 的 BES_FinalSOCDev 同值同基准（单一真源）。
            obj += 2.0 * res.bes_terminal_dev

    # ---- 8. 输出当步奖励 ----
    costs.reward = -float(obj)

def _phase_13(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
    audit: AuditState,
) -> tuple:
    """阶段 13：记录。把本步所有中间量、动作三层（raw/coord/executed）、安全审计与队列状态写成 info 字段返回。

    """
    # === 13. Record info ===
    # ==== 1. 状态推进：动作/购电/步数 ====
    ctx.env.prev_action = ctx.action.copy()
    ctx.env.prev_grid_buy = float(res.gb)
    ctx.env.t += 1

    # BES metrics
    # ==== 2. BES 终端偏差与 SOC 违规统计 ====
    bes_init = ctx.env.bes_soc_init
    bes_end = ctx.env.soc
    bes_min = ctx.env.bes_soc_min_reached
    # BES_FinalSOCDev 直接取阶段 6 的 bes_terminal_dev（相对 bes_soc_ref 度量），
    # 与奖励侧终端惩罚同值同基准：此前指标按 bes_init、惩罚按 bes_soc_ref 各算一遍，
    # 造成 P0-1 的口径错配。
    bes_deviation = res.bes_terminal_dev
    bes_soc_violation = max(0, ctx.cfg.bes_soc_min - bes_min) + max(0, bes_end - ctx.cfg.bes_soc_max)

    # EV metrics
    # ==== 3. EV 终端缺口与安全审计 ====
    ev_terminal_violation = float(ctx.env.ev_departure_gap)
    ev_departure_gap_current = float(res.terminal_gap)
    ev_safety_violation = res.safety_gap
    ev_soc_end_str = ",".join([str(round(float(x),1)) for x in ctx.env.soc_ev])
    ev_soc_min_str = ",".join([str(round(float(x),1)) for x in ctx.env.ev_soc_min_reached])

    # Extra trajectory diagnostics for paper-ready daily traces.  These do
    # not affect control or reward.
    try:
        _temp_by_cluster = ctx.env.ges.cluster_mean(ctx.env, ctx.env.temp)
        _esoc_by_cluster = res.hvac_ges_metrics.esoc_by_cluster
        _base_by_cluster = []
        for _ci in range(queues.nq):
            _mask = (ctx.env.cl == _ci)
            _base_by_cluster.append(float(np.asarray(res.hvac_ges_metrics.baseline_power)[_mask].sum()) if np.sum(_mask) > 0 else 0.0)
    except Exception:
        _temp_by_cluster = np.asarray([], dtype=float)
        _esoc_by_cluster = np.asarray([], dtype=float)
        _base_by_cluster = []

    # ==== 4. info 字段组装 ====
    info = dict(
        t=ctx.t, mode="lyddpg" if ctx.env.cfg.lyapunov_enabled else "ddpg",
        price=ctx.price, pv=res.pv, wt=res.wt, tout=ctx.data["tout"][ctx.t],
        temp_mean=round(float(np.mean(ctx.env.temp)), 4),
        temp_min=round(float(np.min(ctx.env.temp)), 4),
        temp_max=round(float(np.max(ctx.env.temp)), 4),
        temp_by_cluster=','.join([f'{x:.3f}' for x in _temp_by_cluster]),
        grid_buy=res.gb, base_load=float(res.bs), hvac_total=float(res.hp.sum()),
        hvac_base_power=round(float(np.sum(res.hvac_ges_metrics.baseline_power)), 4),
        hvac_base_power_by_cluster=','.join([f'{x:.3f}' for x in _base_by_cluster]),
        bes_ch=float(res.bc), bes_dis=float(res.bd),
        ev_ch=float(res.ec), ev_dis=float(res.ed),
        ev_ch_by_type=','.join([f'{x:.1f}' for x in res.ec_pt]),
        ev_dis_by_type=','.join([f'{x:.1f}' for x in res.ed_pt]),
        # EV audit diagnostics.  These identify whether a fixed
        # terminal gap comes from actor EV_flex collapse, must-charge underestimation,
        # V2G after recoverability, or carbon-GSAOM trimming.
        EV_DepartureGapByTypeStep=ctx.env._diag_vec_str(res.ev_departure_gap_by_type_step),
        EV_DepartureGapByTypeCum=ctx.env._diag_vec_str(np.asarray(getattr(ctx.env, "ev_departure_gap_by_type", np.zeros(ctx.env.ev.n_types)), dtype=float)),
        ev_recover_deficit=round(costs.recover_deficit_sum, 1),
        ev_departure_gap_current=round(ev_departure_gap_current, 1),
        ev_ref_gap_snapshot=round(res.ev_ref_gap_snapshot, 1),
        ev_deadline_cost=round(costs.ev_deadline_cost, 3),
        ev_service_cost=round(costs.ev_service_cost, 1),
        soc=float(ctx.env.soc), soc_ev=np.array(ctx.env.soc_ev, dtype=float, copy=True),
        soc_error=res.be, soc_ev_error=res.ee,
        ele_cost=costs.ecost, carbon_cost=carbon.cc, peak_grid=float(ctx.env.peak_grid),
        reward=costs.reward, comfort_violation=float(res.cv.sum()),
        q_soc=float(ctx.env.queues.bes), q_hvac=np.array(ctx.env.queues.comfort, dtype=float, copy=True),
        q_ev_demand=list(ctx.env.queues.ev_demand), q_ev_deadline=list(ctx.env.queues.ev_deadline), q_subsidy=float(ctx.env.queues.subsidy),
        q_carbon=float(ctx.env.queues.carbon), q_peak=float(ctx.env.queues.peak), q_grid=float(ctx.env.queues.grid),
        bes_dynamic_floor=round(float(res.bes_dynamic_floor), 3),
        bes_future_recover=round(float(res.bes_future_recover), 3),
        bes_required_charge_now=round(float(res.bes_required_now), 3),
        grid_peak_soft=round(float(costs.grid_peak_soft), 6),
        grid_ramp_soft=round(float(costs.grid_ramp_soft), 6),
        hvac_soc_drift_cost=round(float(costs.hvac_soc_drift_cost), 6),
        coord_trim_pen=round(float(costs.coord_trim_pen), 6),
        coord_trim_kw=round(float(audit.coord_diag.get("coord_trim_kw", 0.0)), 3),
        coord_hvac_release_kw=round(float(audit.coord_diag.get("coord_hvac_release_kw", 0.0)), 3),
        coord_surplus_absorb_kw=round(float(audit.coord_diag.get("coord_surplus_absorb_kw", 0.0)), 3),
        coord_bes_support_kw=round(float(audit.coord_diag.get("coord_bes_support_kw", 0.0)), 3),
        coord_queue_release_kw=round(float(audit.coord_diag.get("coord_queue_release_kw", 0.0)), 3),
        ges_hvac_ch_max=round(float(audit.coord_diag.get("ges_hvac_ch_max", 0.0)), 3),
        ges_hvac_dis_max=round(float(audit.coord_diag.get("ges_hvac_dis_max", 0.0)), 3),
        ges_bes_ch_max=round(float(audit.coord_diag.get("ges_bes_ch_max", 0.0)), 3),
        ges_bes_dis_max=round(float(audit.coord_diag.get("ges_bes_dis_max", 0.0)), 3),
        ges_bes_carbon_value=round(float(audit.coord_diag.get("ges_bes_carbon_value", 0.0)), 5),
        ges_ev_must_ch=round(float(audit.coord_diag.get("ges_ev_must_ch", 0.0)), 3),
        ges_ev_flex_ch_max=round(float(audit.coord_diag.get("ges_ev_flex_ch_max", 0.0)), 3),
        ges_ev_dis_max=round(float(audit.coord_diag.get("ges_ev_dis_max", 0.0)), 3),
        ges_ev_deadline_pressure=round(float(audit.coord_diag.get("ges_ev_deadline_pressure", 0.0)), 5),
        ges_ev_recoverability_pressure=round(float(audit.coord_diag.get("ges_ev_recoverability_pressure", 0.0)), 6),
        ges_ev_laxity_min=round(float(audit.coord_diag.get("ges_ev_laxity_min", 0.0)), 3),
        ges_ev_laxity_mean=round(float(audit.coord_diag.get("ges_ev_laxity_mean", 0.0)), 3),
        ges_ev_carbon_value=round(float(audit.coord_diag.get("ges_ev_carbon_value", 0.0)), 5),
        ges_ev_flexibility=round(float(audit.coord_diag.get("ges_ev_flexibility", 0.0)), 5),
        ges_ev_soft_pressure=round(float(audit.coord_diag.get("ges_ev_soft_pressure", 0.0)), 6),
        ges_ev_soft_pressure_max=round(float(audit.coord_diag.get("ges_ev_soft_pressure_max", 0.0)), 6),
        EV_GlobalV2GBlockedByQ=int(audit.coord_diag.get("EV_GlobalV2GBlockedByQ", 0)),
        EV_TypeV2GBlockedByMust=int(audit.coord_diag.get("EV_TypeV2GBlockedByMust", 0)),
        EV_TypeV2GBlockedByPressure=int(audit.coord_diag.get("EV_TypeV2GBlockedByPressure", 0)),
        EV_FlexBudgetUsed=round(float(audit.coord_diag.get("EV_FlexBudgetUsed", 0.0)), 3),
        EV_V2GBudgetUsed=round(float(audit.coord_diag.get("EV_V2GBudgetUsed", 0.0)), 3),
        EV_ActionFlexIntent=round(float(audit.coord_diag.get("EV_ActionFlexIntent", 0.0)), 5),
        EV_ActionV2GIntent=round(float(audit.coord_diag.get("EV_ActionV2GIntent", 0.0)), 5),
        EV_V2GOppScore=round(float(audit.coord_diag.get("EV_V2GOppScore", 0.0)), 5),
        EV_V2GFutureOpp=round(float(audit.coord_diag.get("EV_V2GFutureOpp", 0.0)), 5),
        EV_V2GOpportunityFloorKW=round(float(audit.coord_diag.get("EV_V2GOpportunityFloorKW", 0.0)), 3),
        EV_V2GGlobalBudgetScale=round(float(audit.coord_diag.get("EV_V2GGlobalBudgetScale", 1.0)), 5),
        EV_V2GRecoveryDebtKWh=round(float(audit.coord_diag.get("EV_V2GRecoveryDebtKWh", 0.0)), 3),
        RawPhysicalOnly=int(audit.coord_diag.get("RawPhysicalOnly", int(not bool(ctx.cfg.long_term_service_projector)))),
        LongTermProjectorActive=int(audit.coord_diag.get("LongTermProjectorActive", int(bool(ctx.cfg.long_term_service_projector)))),
        EVDeadlineGuardActive=int(audit.coord_diag.get("EVDeadlineGuardActive", int(bool(ctx.cfg.ev_deadline_recoverability_guard)))),
        BESRecoverabilityGuardActive=int(audit.coord_diag.get("BESRecoverabilityGuardActive", int(bool(ctx.cfg.bes_recoverability_guard)))),
        HVACInteriorGuardActive=int(bool(ctx.cfg.hvac_esoc_interior_guard)),
        HVACNeutralBaselineStart=int(bool(res.hvac_neutral_start_used)),
        HVACComfortProjectionDisabled=int(bool(ctx.cfg.baseline_disable_comfort_projection) and bool(ctx.cfg.baseline_strict_physical_only)),
        DirectPhysicalHVACAction=int(bool(ctx.cfg.baseline_direct_physical_hvac_action) and bool(ctx.cfg.baseline_strict_physical_only)),
        # Safety-diagnostic instrumentation.  RawToCoordCorrection
        # captures actor -> GES coordinator changes, while CoordToSafeCorrection
        # captures GES coordinator -> GSAOM carbon-guard changes.
        raw_action=ctx.env._diag_vec_str(ctx.action[:ctx.cfg.action_dim]),
        decoded_actor_action=ctx.env._diag_vec_str(intent.phase1_decoded_actor_dispatch_kw),
        legacy_pre_coord_action=ctx.env._diag_vec_str(intent.phase1_legacy_pre_coord_dispatch_kw),
        coord_action=ctx.env._diag_vec_str(intent.phase2_coord_dispatch_kw),
        executed_action=ctx.env._diag_vec_str(intent.phase1_executed_dispatch_kw),
        # Canonical Unified-GSAOM input/output contract for paper-facing logs.
        GSAOMInputCoordAction=str(audit.gsaom_report_diag.get("GSAOM_CoordAction", ctx.env._diag_vec_str(intent.phase2_coord_dispatch_kw))),
        GSAOMOutputSafeAction=str(audit.gsaom_report_diag.get("GSAOM_SafeAction", ctx.env._diag_vec_str(intent.phase1_executed_dispatch_kw))),
        GSAOMDeltaAction=str(audit.gsaom_report_diag.get("GSAOM_DeltaAction", "")),
        # Inverse map support: capacities used to convert physical
        # GSAOM actions back to actor-space budget targets.
        GSAOMActorCapacityVector=ctx.env._diag_vec_str(np.asarray([
            float(audit.coord_diag.get("ges_hvac_ch_max", 0.0)),
            float(audit.coord_diag.get("ges_hvac_dis_max", 0.0)),
            float(audit.coord_diag.get("ges_bes_ch_max", 0.0)),
            float(audit.coord_diag.get("ges_bes_dis_max", 0.0)),
            float(audit.coord_diag.get("ges_ev_flex_ch_max", 0.0)),
            float(audit.coord_diag.get("ges_ev_dis_max", 0.0)),
        ], dtype=float)),
        GSAOMCorrectionMagnitude=round(float(audit.gsaom_report_diag.get("GSAOM_CorrectionMagnitude", audit.phase1_coord_to_safe)), 6),
        GSAOMCoordFinalViolationFOM=round(float(audit.gsaom_violation_diag.get("CoordFinalViolationFOM", 0.0)), 8),
        GSAOMExecutedFinalViolationFOM=round(float(audit.gsaom_violation_diag.get("ExecutedFinalViolationFOM", 0.0)), 8),
        GSAOMCoordPathViolationFOM=round(float(audit.gsaom_violation_diag.get("CoordPathViolationFOM", 0.0)), 8),
        GSAOMExecutedPathViolationFOM=round(float(audit.gsaom_violation_diag.get("ExecutedPathViolationFOM", 0.0)), 8),
        GSAOMCoordFinalActiveConstraintFlags=str(audit.gsaom_violation_diag.get("CoordFinalActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")),
        GSAOMExecutedFinalActiveConstraintFlags=str(audit.gsaom_violation_diag.get("ExecutedFinalActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")),
        GSAOMActiveConstraintFlags=str(audit.gsaom_report_diag.get("GSAOM_ActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")),
        RawToCoordCorrection=round(float(audit.phase1_raw_to_coord), 6),
        CoordToSafeCorrection=round(float(audit.phase1_coord_to_safe), 6),
        ActionCorrectionMagnitude=round(float(audit.phase1_action_correction), 6),
        SafetyProjectionDistance=round(float(audit.phase1_coord_to_safe), 6),
        CorrectionRate=round(float(audit.phase1_correction_rate), 6),
        GSAOMActive=int(audit.coord_diag.get("GSAOMActive", 0)),
        GSAOMCarbonGuardActive=int(audit.coord_diag.get("GSAOMCarbonGuardActive", 0)),
        GSAOMCarbonGuardTriggered=int(audit.coord_diag.get("GSAOMCarbonGuardTriggered", 0)),
        CarbonGuardAllowedEmission=round(float(audit.coord_diag.get("CarbonGuardAllowedEmission", 0.0)), 6),
        CarbonGuardPredEmissionBefore=round(float(audit.coord_diag.get("CarbonGuardPredEmissionBefore", 0.0)), 6),
        CarbonGuardPredEmissionAfter=round(float(audit.coord_diag.get("CarbonGuardPredEmissionAfter", 0.0)), 6),
        CarbonGuardEmissionReduction=round(float(audit.coord_diag.get("CarbonGuardEmissionReduction", 0.0)), 6),
        CarbonGuardGridReductionKW=round(float(audit.coord_diag.get("CarbonGuardGridReductionKW", 0.0)), 6),
        CarbonGuardEVFlexTrimKW=round(float(audit.coord_diag.get("CarbonGuardEVFlexTrimKW", 0.0)), 6),
        CarbonGuardBESChargeTrimKW=round(float(audit.coord_diag.get("CarbonGuardBESChargeTrimKW", 0.0)), 6),
        CarbonGuardResidualExcessKW=round(float(audit.coord_diag.get("CarbonGuardResidualExcessKW", 0.0)), 6),
        CarbonGuardMode=str(audit.coord_diag.get("CarbonGuardMode", "inactive")),
        CarbonGuardPathStrict=int(audit.coord_diag.get("CarbonGuardPathStrict", 0)),
        # EV next-departure GSAOM diagnostics.
        GSAOMEVGuardActive=int(audit.coord_diag.get("GSAOMEVGuardActive", 0)),
        GSAOMEVGuardTriggered=int(audit.coord_diag.get("GSAOMEVGuardTriggered", 0)),
        EVGuardChargeAddKW=round(float(audit.coord_diag.get("EVGuardChargeAddKW", 0.0)), 6),
        EVGuardDischargeTrimKW=round(float(audit.coord_diag.get("EVGuardDischargeTrimKW", 0.0)), 6),
        EVGuardRequiredChargeKWByType=str(audit.coord_diag.get("EVGuardRequiredChargeKWByType", "")),
        EVGuardRecoverMarginKWhByType=str(audit.coord_diag.get("EVGuardRecoverMarginKWhByType", "")),
        EVGuardTriggeredByType=str(audit.coord_diag.get("EVGuardTriggeredByType", "")),
        EVGuardDepartureSlotByType=str(audit.coord_diag.get("EVGuardDepartureSlotByType", "")),
        EVGuardActionBeforeByType=str(audit.coord_diag.get("EVGuardActionBeforeByType", "")),
        EVGuardActionAfterByType=str(audit.coord_diag.get("EVGuardActionAfterByType", "")),
        # Unified device-side GSAOM diagnostics: BES + HVAC.
        GSAOMBESGuardActive=int(audit.coord_diag.get("GSAOMBESGuardActive", 0)),
        GSAOMBESGuardTriggered=int(audit.coord_diag.get("GSAOMBESGuardTriggered", 0)),
        BESGuardSocBefore=round(float(audit.coord_diag.get("BESGuardSocBefore", 0.0)), 6),
        BESGuardSocAfterBefore=round(float(audit.coord_diag.get("BESGuardSocAfterBefore", 0.0)), 6),
        BESGuardSocAfterAfter=round(float(audit.coord_diag.get("BESGuardSocAfterAfter", 0.0)), 6),
        BESGuardRecoverableLower=round(float(audit.coord_diag.get("BESGuardRecoverableLower", 0.0)), 6),
        BESGuardRecoverableUpper=round(float(audit.coord_diag.get("BESGuardRecoverableUpper", 0.0)), 6),
        BESGuardFutureChargeKWh=round(float(audit.coord_diag.get("BESGuardFutureChargeKWh", 0.0)), 6),
        BESGuardFutureDischargeKWh=round(float(audit.coord_diag.get("BESGuardFutureDischargeKWh", 0.0)), 6),
        BESGuardRequiredChargeKW=round(float(audit.coord_diag.get("BESGuardRequiredChargeKW", 0.0)), 6),
        BESGuardRequiredDischargeKW=round(float(audit.coord_diag.get("BESGuardRequiredDischargeKW", 0.0)), 6),
        BESGuardChargeAddKW=round(float(audit.coord_diag.get("BESGuardChargeAddKW", 0.0)), 6),
        BESGuardChargeTrimKW=round(float(audit.coord_diag.get("BESGuardChargeTrimKW", 0.0)), 6),
        BESGuardDischargeAddKW=round(float(audit.coord_diag.get("BESGuardDischargeAddKW", 0.0)), 6),
        BESGuardDischargeTrimKW=round(float(audit.coord_diag.get("BESGuardDischargeTrimKW", 0.0)), 6),
        GSAOMHVACGuardActive=int(audit.coord_diag.get("GSAOMHVACGuardActive", 0)),
        GSAOMHVACGuardTriggered=int(audit.coord_diag.get("GSAOMHVACGuardTriggered", 0)),
        HVACGuardCorrectionKW=round(float(audit.coord_diag.get("HVACGuardCorrectionKW", 0.0)), 6),
        HVACGuardPowerBeforeKW=round(float(audit.coord_diag.get("HVACGuardPowerBeforeKW", 0.0)), 6),
        HVACGuardPowerAfterKW=round(float(audit.coord_diag.get("HVACGuardPowerAfterKW", 0.0)), 6),
        HVACGuardESOCMin=round(float(audit.coord_diag.get("HVACGuardESOCMin", 0.0)), 6),
        HVACGuardESOCMax=round(float(audit.coord_diag.get("HVACGuardESOCMax", 0.0)), 6),
        HVACGuardESOCMean=round(float(audit.coord_diag.get("HVACGuardESOCMean", 0.0)), 6),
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
        mv_candidate_count=int(audit.coord_diag.get("mv_candidate_count", 0)),
        mv_charge_kw=round(float(audit.coord_diag.get("mv_charge_kw", 0.0)), 3),
        mv_discharge_kw=round(float(audit.coord_diag.get("mv_discharge_kw", 0.0)), 3),
        ev_need_by_type=','.join([f'{getattr(st, "need", st.service_deficit):.1f}' for st in res.ev_states_post]),
        ev_future_recover_by_type=','.join([f'{getattr(st, "future_recover", 0.0):.1f}' for st in res.ev_states_post]),
        ev_deadline_recover_by_type=','.join([f'{getattr(st, "deadline_recover", getattr(st, "future_recover", 0.0)):.1f}' for st in res.ev_states_post]),
        ev_laxity_by_type=','.join([f'{getattr(st, "laxity", 0.0):.1f}' for st in res.ev_states_post]),
        ev_laxity_norm_by_type=','.join([f'{getattr(st, "laxity_norm", 0.0):.5f}' for st in res.ev_states_post]),
        ev_recoverability_pressure_by_type=','.join([f'{getattr(st, "recoverability_pressure", 0.0):.6f}' for st in res.ev_states_post]),
        ev_deadline_deficit_by_type=','.join([f'{getattr(st, "deadline_deficit", 0.0):.1f}' for st in res.ev_states_post]),
        coord_ev_v2g_kw=round(float(audit.coord_diag.get("coord_ev_v2g_kw", 0.0)), 3),
        coord_ev_charge_kw=round(float(audit.coord_diag.get("coord_ev_charge_kw", 0.0)), 3),
        hvac_coord_delta_kw=round(float(audit.hvac_coord_diag.get("hvac_coord_delta_kw", 0.0)), 3),
        hvac_esoc_target_mean=round(float(audit.hvac_coord_diag.get("hvac_esoc_target_mean", 0.0)), 4),
        hvac_esoc_queue_pressure=','.join([f'{x:.4f}' for x in queues.hvac_queue_pressure]),
        bes_queue_pressure=round(float(queues.bes_pressure), 6),
        cum_emission=ctx.env.cum_emission, mu_grid=carbon.mu,
        carbon_tax=carbon.cc_tax,
        d_coupled=queues.d_coupled,
        d_components=np.array([queues.dcomfort,queues.dbes,queues.dev,queues.dca,queues.dg,queues.dpeak],dtype=np.float32),  # first four are main Lyapunov queues
        r_ev_carbon=carbon.r_ev_carbon, dissat_cost=costs.dissat,
        # BES metrics
        bes_init=bes_init, bes_end=bes_end, bes_min=bes_min,
        bes_deviation=bes_deviation, bes_soc_violation=bes_soc_violation,
        bes_charge_total=float(res.bc), bes_discharge_total=float(res.bd),
        # EV metrics
        ev_terminal_violation=ev_terminal_violation,
        ev_safety_violation=ev_safety_violation,
        ev_soc_end=ev_soc_end_str,
        ev_soc_min=ev_soc_min_str,
        ev_green_bank=",".join([f"{x:.1f}" for x in ctx.env.ev_green_bank]),
        # Renewable
        ren_absorb=res.ren_absorb,
        p_ren_surplus=res.p_ren_surplus,
        ren_available=round(res.ren_available, 1),
        ren_used_total=round(res.ren_used_total, 1),
        ren_curtail=round(res.ren_curtail, 1),
        ren_absorb_flex=round(res.ren_absorb_flex, 1),
        renewable_utilization=round(float(res.renewable_utilization), 4),
        curtail_cost=round(float(costs.curtail_cost_raw), 4),
        curtail_obj=round(float(costs.curtail_obj), 4),
        # GES/HVAC virtual-storage metrics
        hvac_esoc_mean=round(float(res.hvac_ges_metrics.esoc_mean), 4),
        hvac_esoc_std=round(float(res.hvac_ges_metrics.esoc_std), 4),
        hvac_esoc_by_cluster=','.join([f'{x:.3f}' for x in _esoc_by_cluster]),
        hvac_virtual_charge=round(float(res.hvac_ges_metrics.virtual_charge_energy), 4),
        hvac_virtual_discharge=round(float(res.hvac_ges_metrics.virtual_discharge_energy), 4),
        hvac_virtual_charge_cum=round(float(ctx.env.hvac_virtual_charge_cum), 4),
        hvac_virtual_discharge_cum=round(float(ctx.env.hvac_virtual_discharge_cum), 4),
        hvac_carbon_shift=round(float(res.hvac_ges_metrics.carbon_shift), 4),
        hvac_carbon_shift_cum=round(float(ctx.env.hvac_carbon_shift_cum), 4),
        # Storage carbon ledger metrics
        bes_mu_bank=round(ctx.env.bes_mu_bank, 3),
        ev_mu_bank=','.join([f"{x:.3f}" for x in ctx.env.ev_mu_bank]),
        bes_carbon_saving=round(carbon.bes_carbon_saving, 4),
        bes_avoided_emission_cum=round(float(ctx.env.bes_avoided_emission_cum), 4),
        ev_avoided_emission=round(float(carbon.ev_avoided_emission), 4),
        ev_avoided_emission_cum=round(float(ctx.env.ev_avoided_emission_cum), 4),
        ev_carbon_aware_charge_ratio=round(float(ctx.env.carbon_ledger.carbon_aware_charge_ratio(
            carbon.ev_charge_energies, carbon.ev_charge_mus, getattr(carbon.carbon_sig, "mu_low", 0.5))), 4),
        ev_low_carbon_charge_ratio=round(float(ctx.env.ev_low_carbon_charge_cum / max(ctx.env.ev_charge_energy_cum_for_ratio, 1e-9)), 4),
        ev_high_carbon_discharge_ratio=round(float(ctx.env.ev_high_carbon_discharge_cum / max(ctx.env.ev_discharge_energy_cum_for_ratio, 1e-9)), 4),
        ev_low_carbon_charge_cum=round(float(ctx.env.ev_low_carbon_charge_cum), 4),
        ev_high_carbon_discharge_cum=round(float(ctx.env.ev_high_carbon_discharge_cum), 4),
        ec_price=round(float(getattr(carbon.carbon_sig, "ec_price", ctx.price)), 4),
        # Carbon detail
        carbon_tax_detail=carbon.cc_tax,
        carbon_trade=carbon.cc,
        carbon_queue_quota_step=round(float(carbon.carbon_queue_quota_t), 4),
        v2g_credit=carbon.r_ev_carbon,
    )
    # ==== 5. 追加碳负荷字段并返回 ====
    info.update(ctx.env.carbon_load.info_dict(
        carbon.carbon_sig, carbon.carbon_quota_t, carbon.em, carbon.cc, carbon.cc_tax, carbon.carbon_obj))
    info["cum_carbon_quota"] = float(ctx.env.cum_carbon_quota)
    return ctx.env._state(), costs.reward, ctx.t == ctx.cfg.horizon - 1, info



def run_step(self, action):
    """顺序执行 13 个阶段并返回 (obs, reward, done, info)。"""
    _action = np.asarray(action, dtype=float)
    if _action.shape != (self.cfg.action_dim,) or not np.isfinite(_action).all():
        raise ValueError(f"expected {self.cfg.action_dim} finite action values, got {_action.shape}")
    _action = np.clip(_action, -1., 1.)
    _cfg = self.cfg
    _t = self.t
    _data = self.data
    ctx = StepContext(
        env=self,
        action=_action,
        cfg=_cfg,
        t=_t,
        data=_data,
        price=float(_data["price"][_t]),
        n_buildings=_cfg.n_buildings,
        n_clusters=_cfg.n_clusters if self.use_clusters else _cfg.n_buildings,
    )
    intent = ActionState()
    res = ResourceState()
    carbon = CarbonState()
    queues = QueueState()
    costs = RewardState()
    audit = AuditState()
    _phase_1(ctx, intent, res, carbon, queues, audit)
    _phase_2(ctx, intent, res, carbon)
    _phase_3(ctx, intent, res, carbon, costs, audit)
    _phase_4(ctx, res, carbon)
    _phase_5(ctx, res)
    _phase_6(ctx, res, carbon, audit)
    _phase_7(ctx, res, carbon)
    _phase_8(ctx, intent, res, carbon, queues, costs)
    _phase_9(ctx, res, costs)
    _phase_10(ctx, intent, res, costs, audit)
    _phase_11(ctx, res, carbon, queues)
    _phase_12(ctx, intent, res, carbon, queues, costs)
    return _phase_13(ctx, intent, res, carbon, queues, costs, audit)
