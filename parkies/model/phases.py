"""调度顺序和各阶段写入的状态。运行 tools/check_phase_flow.py --fix 可更新下表。

    阶段数据流（由 AST 提取，反映每个阶段写入的分组状态字段）：

    阶段 1  HVAC 调度（写入 17 个）
        audit.hvac_coord_diag, carbon.carbon_sig, carbon.charge_mu, carbon.mu,
        intent.pre_bes_envlp, queues.q_prev, res.bs, res.comfort_on, res.ev_states_pre,
        res.hp, res.hr_b, res.hvac_enabled, res.hvac_min, res.hvac_neutral_start_used,
        res.p_ren_surplus, res.pv, res.wt
    阶段 2  BES 动作与安全（写入 11 个）
        intent.bes_ch_int, intent.bes_dis_int, intent.br, intent.hvac_ch_int,
        intent.hvac_dis_int, intent.safe_mode, res.bc, res.bd, res.bes_dynamic_floor,
        res.bes_future_recover, res.bes_required_now
    阶段 3  EV 动作与协调（写入 32 个）
        audit.coord_diag, audit.gsaom_bes_diag, audit.gsaom_diag, audit.gsaom_ev_diag,
        audit.gsaom_hvac_diag, audit.phase1_action_correction, audit.phase1_coord_to_safe,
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
    阶段 6  储能 SOC 更新（写入 4 个）
        carbon.bes_carbon_saving, res.be, res.bes_terminal_dev, res.ee
    阶段 7  碳成本（写入 7 个）
        carbon.carbon_obj, carbon.carbon_quota_t, carbon.carbon_synergy, carbon.cc,
        carbon.cc_tax, carbon.cum_quota_after, carbon.r_ev_carbon
    阶段 8  Lyapunov 虚拟队列更新（实现见 queues.py）（写入 12 个）
        carbon.carbon_queue_quota_t, costs.dissat, queues.bes_eps_eff, queues.bes_pressure,
        queues.ev_deadline_norm_mean, queues.hvac_queue_arrival,
        queues.hvac_queue_pressure, queues.nq, res.ev_departure_gap_by_type_step,
        res.ev_departure_gap_now, res.ev_states_post, res.inflex_gb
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
    阶段 12  奖励计算（写入 15 个）
        costs.baseline_ev_action_tracking, costs.baseline_ev_user_service,
        costs.baseline_ev_v2g_service_credit, costs.dissat, costs.ecost, costs.ev_asym_pen,
        costs.ev_deadline_cost, costs.ev_safety_every_step, costs.ev_service_cost,
        costs.grid_peak_soft, costs.grid_ramp_soft, costs.hvac_soc_drift_cost,
        costs.instant_baseline_reward, costs.recover_deficit_sum, costs.reward
    阶段 13  汇总诊断和返回值（写入 0 个）
"""
from __future__ import annotations

import numpy as np

from parkies.core.constraint_spec import (measure_bes_terminal, step_comfort_violation)
from parkies.core.diagnostics import note_failure
from parkies.model.dispatch import execute_dispatch
from parkies.model.reward import compute_reward
from parkies.model.step_info import build_info

from parkies.model.resources import bes as _bes
from parkies.model.resources import ev as _ev
from parkies.model.resources import hvac as _hvac
from parkies.model.phases_state import (
    StepContext, ActionState, ResourceState, CarbonState, QueueState, RewardState, AuditState,
)


def _load_signal(ctx: StepContext, res: ResourceState, carbon: CarbonState, required):
    """空调协调前后按当前实际功率重算信号，EV 必充功率来自同一快照。"""
    return ctx.env.carbon_load.signal(
        ctx.env, ctx.t, price=ctx.price, mu=carbon.mu, base_load=float(res.bs),
        hvac_load=float(res.hp.sum()), renewable=float(res.pv + res.wt),
        grid_buy=None, ev_must_charge=required)


def _phase_1(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    audit: AuditState,
) -> None:
    """阶段 1 计算空调基线、RPCD 信号和资源包络。"""
    _tmin, _tmax = _hvac.comfort_bounds(ctx.env, ctx.t)
    res.hvac_enabled, res.comfort_on, res.hvac_min = _hvac.operating_schedule(
        ctx.cfg.hvac, ctx.t * ctx.cfg.dt, ctx.data["work"][ctx.t], ctx.data["tout"][ctx.t],
        ctx.cfg.thermal_chi, _tmin, _tmax)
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
    res.ev_states_pre = ctx.env.ev_ctrl.all_states(ctx.env, ctx.t)
    required = (_ev._ev_must_charge_power(ctx.env, ctx.t, res.ev_states_pre)
                if ctx.cfg.ev_must_charge_in_renewable_signal else 0.0)
    carbon.carbon_sig = _load_signal(ctx, res, carbon, required)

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
        carbon.carbon_sig = _load_signal(ctx, res, carbon, required)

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
    intent.pre_bes_envlp = ctx.env.ges_env.compute(ctx.env, ctx.t, res.hp, signal=carbon.carbon_sig, ev_states=res.ev_states_pre,
                                          hvac_enabled=bool(res.hvac_enabled), comfort_on=bool(res.comfort_on),
                                          hvac_min=float(res.hvac_min))

def _phase_2(ctx: StepContext, intent: ActionState, res: ResourceState, carbon: CarbonState) -> None:
    """阶段 2 把策略动作解码为资源预算或直接功率，再应用电池约束。"""
    cfg = ctx.cfg.bes
    intent.safe_mode = str(ctx.cfg.safe_mode).lower()
    if ctx.cfg.aggregate_resource_action:
        # 聚合动作只定义预算，功率由下一阶段的协调器分配。
        intent.hvac_ch_int, intent.hvac_dis_int, intent.bes_ch_int, intent.bes_dis_int = (
            max(float(value), 0.0) for value in ctx.action[:4])
        intent.br = intent.bes_ch_int - intent.bes_dis_int
        res.bc = res.bd = 0.0
    else:
        intent.br = ctx.action[ctx.n_clusters]
        limits = intent.pre_bes_envlp
        res.bc, res.bd = _bes.decode_ratio(cfg, intent.br, limits.bes_ch_max, limits.bes_dis_max)
    if cfg.bes_carbon_aware_dispatch:
        try:
            res.bc, res.bd = _bes.carbon_adjustment(
                cfg, res.bc, res.bd, carbon.mu, ctx.env.bes_mu_bank, carbon.carbon_sig)
        except (AttributeError, TypeError, ValueError, ArithmeticError):
            note_failure(ctx.env, "model.phases.run_step")
    res.bc, res.bd, res.bes_dynamic_floor, res.bes_future_recover, res.bes_required_now = (
        _bes.guard_recovery(cfg, ctx.env.soc, ctx.cfg.horizon - ctx.t - 1, ctx.cfg.dt,
                            intent.safe_mode, intent.br, res.bc, res.bd))


def _phase_3(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    costs: RewardState,
    audit: AuditState,
) -> None:
    """阶段 3 委托调度、约束投影与储能记账。"""
    execute_dispatch(ctx, intent, res, carbon, costs, audit)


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

    pred = _hvac.free_temperature(ctx.env.step_building, ctx.env.temp,
                                  ctx.data["tout"][ctx.t], ctx.data["internal"][:, ctx.t])
    ctx.env.temp = pred + ctx.cfg.thermal_chi * ctx.env.step_hvac.hvac_b * res.hp
    res.Tmin0, res.Tmax0 = _hvac.comfort_bounds(ctx.env, ctx.t)
    res.gta_phase, Tmin, Tmax = _hvac.adjusted_comfort_band(
        ctx.cfg.hvac, ctx.cfg.thermal_chi < 0, ctx.price, res.Tmin0, res.Tmax0)
    res.cv = step_comfort_violation(ctx.env.temp, Tmin, Tmax)
    if not res.comfort_on:
        res.cv = res.cv * 0.0

def _phase_6(ctx: StepContext, res: ResourceState, carbon: CarbonState) -> None:
    """阶段 6：储能 SOC 更新。更新 BES 与 EV 的荷电状态，并做物理边界裁剪。"""

    # === 6. SOC updates ===
    # BES 的资源演化已迁到 resources/bes.py
    _, res.be, carbon.bes_carbon_saving = _bes.step(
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
    res.ev_departure_gap_by_type_step = _qu["ev_departure_gap_by_type_step"]
    res.ev_departure_gap_now = _qu["ev_departure_gap_now"]
    carbon.carbon_queue_quota_t = _qu["carbon_queue_quota"]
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
    costs.curtail_cost_raw = float(ctx.cfg.renewable_curtail_penalty) * res.ren_curtail * ctx.cfg.dt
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
    """阶段 12 汇总成本、漂移和服务惩罚。"""
    compute_reward(ctx, intent, res, carbon, queues, costs)


def _phase_13(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
    audit: AuditState,
) -> tuple:
    """阶段 13 推进时间，记录本步信息并生成下一观测。"""
    ctx.env.prev_action = ctx.action.copy()
    ctx.env.prev_grid_buy = float(res.gb)
    ctx.env.t += 1
    info = build_info(ctx, intent, res, carbon, queues, costs, audit)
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
    _phase_6(ctx, res, carbon)
    _phase_7(ctx, res, carbon)
    _phase_8(ctx, intent, res, carbon, queues, costs)
    _phase_9(ctx, res, costs)
    _phase_10(ctx, intent, res, costs, audit)
    _phase_11(ctx, res, carbon, queues)
    _phase_12(ctx, intent, res, carbon, queues, costs)
    return _phase_13(ctx, intent, res, carbon, queues, costs, audit)
