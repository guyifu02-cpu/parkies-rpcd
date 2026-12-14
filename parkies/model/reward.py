"""奖励分项与目标函数。按步内状态计算，结果写入当前 RewardState。

标量目标 = -(经济 econ + 碳排放 carbon + 约束漂移 drift + 必要终端惩罚 terminal)，
四组分量分别写入 RewardState.r_econ / r_carbon / r_drift / r_terminal。

EV 服务保障只保留一条动态可行能量边界 E_low = max(E_min, E_dep - R)：V2G 余量、
截止缺口与紧急充电功率全部由它派生，并由安全层投影强制执行。因此 EV 的分段惩罚、
机会成本、离站服务成本、恢复债务、截止队列压力与安全间隙是对同一条硬边界的
重复惩罚，不再计入标量目标；但它们的诊断量仍逐项计算并保留在 RewardState 与
指标表中（论文图表要用）。

基线路径（costs.instant_baseline_reward 为真）是论文表 4-7 的对照口径，
按原样保留，不参与四组收敛。
"""

from __future__ import annotations

import numpy as np

from parkies.model.resources import ev as _ev
from parkies.model.phases_state import StepContext, ActionState, ResourceState, CarbonState, QueueState, RewardState


def _smoothing_cost(ctx: StepContext, intent: ActionState):
    smooth = ctx.cfg.action_smooth_w * float(np.mean((ctx.action - ctx.env.prev_action) ** 2))
    previous = ctx.env.prev_action
    previous_bes = (
        max(previous[2], 0.0) - max(previous[3], 0.0) if ctx.cfg.aggregate_resource_action else previous[ctx.n_clusters]
    )
    smooth += float(ctx.cfg.bes_switch_w) * abs(intent.br - previous_bes)
    return smooth


def _asymmetric_penalty(ctx: StepContext, costs: RewardState):
    # [spec:ev_service] EV 低 SOC 分段惩罚：诊断量，不再计入标量目标。
    costs.ev_asym_pen = 0.0
    ev_price_w_pen = max(0.5, ctx.data["price"][min(ctx.t, ctx.cfg.horizon - 1)] / ctx.cfg.ev_price_reference)
    for index in range(ctx.env.ev.n_types):
        cap_i = ctx.env.ev.cap_by_type[index]
        soc_r_i = ctx.env.soc_ev[index] / cap_i
        soc_ref_i = ctx.env.ev.types[index][6]
        soc_d_i = max(0, soc_ref_i - soc_r_i)
        if soc_r_i < ctx.cfg.ev_pen_critical_thr:
            costs.ev_asym_pen += ev_price_w_pen * (
                ctx.cfg.ev_pen_critical * (ctx.cfg.ev_pen_critical_thr - soc_r_i) ** 2 + ctx.cfg.ev_pen_low * soc_d_i
            )
        elif soc_r_i < ctx.cfg.ev_pen_low_thr:
            costs.ev_asym_pen += ev_price_w_pen * (
                ctx.cfg.ev_pen_low * (ctx.cfg.ev_pen_low_thr - soc_r_i) + 3.0 * soc_d_i
            )
        elif soc_r_i < ctx.cfg.ev_pen_mid_thr:
            costs.ev_asym_pen += ev_price_w_pen * ctx.cfg.ev_pen_mid * soc_d_i
        else:
            costs.ev_asym_pen += ev_price_w_pen * ctx.cfg.ev_pen_high * soc_d_i

    costs.ev_asym_pen *= getattr(ctx.cfg, "ev_asym_pen_w", 1.0)
    if (
        (not bool(ctx.cfg.lyapunov_enabled))
        and bool(ctx.cfg.baseline_strict_physical_only)
        and bool(ctx.cfg.baseline_disable_ev_asym_pen)
    ):
        # [spec:ev_service] EV 低 SOC 分段惩罚（状态侧服务压力，非离站缺口）。
        costs.ev_asym_pen = 0.0


def _shape_ev_costs(ctx: StepContext, res: ResourceState, costs: RewardState):
    """只产诊断量：EV 服务由 E_low 硬边界保证，这些分项不再进入标量目标。

    机会成本与恢复债务的诊断值已无字段消费，随权重一起删除；保留的分项仍
    逐项写入 RewardState 供指标表读取。
    """
    costs.ev_safety_every_step = costs.c_safe * res.safety_gap
    if costs.instant_baseline_reward and bool(ctx.cfg.baseline_disable_ev_safety_reward):
        costs.ev_safety_every_step = 0.0
    costs.recover_deficit_sum = 0.0
    for _st in res.ev_states_post:
        costs.recover_deficit_sum += max(0.0, _st.target - _st.soc - _st.future_recover)
    # [spec:ev_service] EV 截止队列压力项。
    costs.ev_deadline_cost = ctx.cfg.ev_deadline_cost_w * sum(ctx.env.queues.ev_deadline) / max(ctx.env.ev.n_types, 1)
    if (not bool(ctx.cfg.lyapunov_enabled)) and bool(ctx.cfg.baseline_disable_reward_shaping):
        costs.ev_deadline_cost = 0.0
        costs.dissat = 0.0
    if ctx.cfg.ev_core_objective:
        costs.ev_asym_pen *= getattr(ctx.cfg, "ev_core_asym_keep", 0.0)
        costs.dissat *= getattr(ctx.cfg, "ev_core_dissat_keep", 0.0)


def _baseline_service(ctx: StepContext, res: ResourceState, costs: RewardState):
    """基线仅按当前可用车辆的服务缺口和动作偏差计费。"""
    _svc_quad_w = float(ctx.cfg.baseline_ev_user_service_w)
    _svc_lin_w = float(ctx.cfg.baseline_ev_user_service_linear_w)
    _p_w = float(ctx.cfg.baseline_ev_user_service_power_w)
    _track_w = float(ctx.cfg.baseline_ev_action_tracking_w)
    _v2g_w = float(ctx.cfg.baseline_ev_v2g_service_w)
    _v2g_track_w = float(ctx.cfg.baseline_ev_v2g_action_tracking_w)
    _v2g_margin_frac = float(ctx.cfg.baseline_ev_v2g_surplus_margin_frac)

    for ev_index in range(ctx.env.ev.n_types):
        if not ctx.env.ev_avail[ev_index, ctx.t]:
            continue
        _typ = ctx.env.ev.types[ev_index]
        _cap = ctx.env.ev.cap_by_type[ev_index]
        _target = ctx.env.ev.ref_kwh_by_type[ev_index]
        _p_ch_max = max(float(_typ[3]) * float(_typ[1]), 1.0)
        _p_dis_max = max(float(_typ[4]) * float(_typ[1]), 1.0)
        _actual_ch_norm = min(1.0, max(float(res.ec_pt[ev_index]), 0.0) / _p_ch_max)
        _actual_dis_norm = min(1.0, max(float(res.ed_pt[ev_index]), 0.0) / _p_dis_max)

        _deficit = max(0.0, _target - float(ctx.env.soc_ev[ev_index]))
        if _deficit > 1e-9:
            _def_norm = min(1.0, _deficit / _cap)
            _desired_ch = min(1.0, _deficit / max(float(ctx.env.ev.eta_ch) * float(ctx.cfg.dt) * _p_ch_max, 1e-6))
            _shortfall_norm = max(0.0, _desired_ch - _actual_ch_norm)
            costs.baseline_ev_user_service += (
                _svc_lin_w * _def_norm + _svc_quad_w * (_def_norm**2) + _p_w * (_shortfall_norm**2)
            )
            costs.baseline_ev_action_tracking += _track_w * (_shortfall_norm**2)

        _surplus = max(0.0, float(ctx.env.soc_ev[ev_index]) - _target - _v2g_margin_frac * _cap)
        if _surplus > 1e-9:
            _surplus_norm = min(1.0, _surplus / max(0.10 * _cap, 1.0))
            _dis_shortfall = max(0.0, _surplus_norm - _actual_dis_norm)
            costs.baseline_ev_v2g_service_credit += _v2g_w * _surplus_norm * _actual_dis_norm
            costs.baseline_ev_action_tracking += _v2g_track_w * (_dis_shortfall**2)


def _instant_objective(
    ctx: StepContext,
    res: ResourceState,
    carbon: CarbonState,
    costs: RewardState,
    energy_cost,
    comfort,
    smooth,
    deg_cost,
    mode,
):
    # [spec:carbon] [spec:comfort] 即时基线仅使用本步排放与舒适度。
    _carbon_price = float(ctx.cfg.carbon_market_price)
    _carbon_scale = max(float(ctx.cfg.carbon_cost_scale), 1.0)
    baseline_instant_carbon = (
        float(ctx.cfg.baseline_instant_carbon_w) * _carbon_price * max(float(carbon.em), 0.0) / 1000.0 / _carbon_scale
    )
    baseline_instant_comfort = float(ctx.cfg.baseline_instant_comfort_w) * float(comfort) ** 2
    if mode in ("instant_control_with_ev_user_service", "instant_ev_service") and _ev._ev_enabled(ctx.env):
        _baseline_service(ctx, res, costs)
    dt = ctx.cfg.dt
    costs.baseline_ev_user_service *= dt
    costs.baseline_ev_action_tracking *= dt
    costs.baseline_ev_v2g_service_credit *= dt
    return (
        ctx.cfg.V_medium * energy_cost
        + costs.curtail_obj
        + baseline_instant_carbon
        + baseline_instant_comfort * dt
        + costs.baseline_ev_user_service
        + costs.baseline_ev_action_tracking
        - costs.baseline_ev_v2g_service_credit
        + smooth
        + deg_cost
        + costs.grid_peak_soft
        + costs.grid_ramp_soft
    )


def _service_cost(ctx: StepContext, res: ResourceState, costs: RewardState):
    # [spec:ev_service] 离站服务成本：诊断量，不再计入标量目标。
    costs.ev_service_cost = 0.0
    for i, state in enumerate(res.ev_states_post):
        deficit = max(0.0, ctx.env.ev.ref_kwh_by_type[i] - ctx.env.soc_ev[i])
        if deficit <= 0:
            continue
        if state.available:
            urgency = 1.0 / max(1.0, state.remaining_now)
            costs.ev_service_cost += deficit * urgency
        else:
            costs.ev_service_cost += max(0.0, state.target - state.soc - state.future_recover)
    costs.ev_service_cost *= ctx.cfg.ev_service_cost_w
    if (not bool(ctx.cfg.lyapunov_enabled)) and bool(ctx.cfg.baseline_disable_reward_shaping):
        costs.ev_service_cost = 0.0
    if ctx.cfg.ev_core_objective:
        costs.ev_service_cost *= getattr(ctx.cfg, "ev_core_service_keep", 0.0)


def _objective_groups(
    ctx: StepContext,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
    energy_cost,
    smooth,
    deg_cost,
    dt,
):
    """把标量目标拆成四组分量。

    组内每一项的公式、单位与权重与原长表达式逐项一致，只是由"一个长表达式"
    改为四组显式求和，便于逐组诊断与论文对照。

    * econ     ：购电成本、弃电、EV 退化成本、动作平滑、电网峰值/爬坡软惩罚
    * carbon   ：碳账本目标（碳价/交易口径由 carbon_load_core 决定）
    * drift    ：Lyapunov 队列耦合漂移、HVAC 队列漂移、BES 瞬时 SOC 偏差、协调裁剪
    * terminal ：EV 离站缺口终端惩罚 + 末时段日末 BES 终端偏差
    """
    econ = (
        ctx.cfg.V_medium * energy_cost
        + costs.curtail_obj
        + deg_cost
        + smooth
        + costs.grid_peak_soft
        + costs.grid_ramp_soft
    )
    carbon_group = (
        carbon.carbon_obj
        if ctx.cfg.carbon_load_core
        else (carbon.cc_tax - carbon.r_ev_carbon + carbon.carbon_synergy)
    )
    drift = (
        (queues.d_coupled if ctx.cfg.lyapunov_enabled else 0.0) / queues.drift_scale
        + costs.hvac_soc_drift_cost
        + ctx.cfg.soc_instant_w * (res.be / max(ctx.cfg.soc_scale, 1)) ** 2 * dt
        + float(costs.coord_trim_pen)
    )
    # [spec:ev_service] 离站缺口终端惩罚：res.terminal_gap = measure_ev_service(...)
    # [spec:bes_terminal] 终端恢复惩罚：res.bes_terminal_dev = measure_bes_terminal(...)
    terminal = costs.c_terminal * res.terminal_gap
    if ctx.t == ctx.cfg.horizon - 1:
        terminal += 2.0 * res.bes_terminal_dev
    return econ, carbon_group, drift, terminal


def compute_reward(
    ctx: StepContext,
    intent: ActionState,
    res: ResourceState,
    carbon: CarbonState,
    queues: QueueState,
    costs: RewardState,
) -> None:
    costs.ecost = ctx.price * res.gb * ctx.cfg.dt
    energy_cost = costs.ecost / ctx.cfg.cost_scale
    comfort = float(np.mean(res.cv)) / ctx.cfg.comfort_scale
    smooth = _smoothing_cost(ctx, intent)
    # 诊断口径保留项：EV 服务由 E_low 硬边界保证，以下分项不再计入标量目标。
    _asymmetric_penalty(ctx, costs)
    deg_cost_raw = (
        float(ctx.cfg.ev_deg_cost_dis) * res.ed * ctx.cfg.dt + float(ctx.cfg.ev_deg_cost_ch) * res.ec * ctx.cfg.dt
    )
    deg_cost = float(ctx.cfg.ev_deg_cost_w) * deg_cost_raw / max(float(ctx.cfg.cost_scale), 1.0)
    mode = str(ctx.cfg.baseline_reward_mode).lower()
    costs.instant_baseline_reward = (
        (not bool(ctx.cfg.lyapunov_enabled))
        and bool(ctx.cfg.baseline_strict_physical_only)
        and mode
        in (
            "instant_control_only",
            "instant",
            "short_horizon",
            "instant_control_with_ev_user_service",
            "instant_ev_service",
        )
    )
    _shape_ev_costs(ctx, res, costs)
    _grid_scale = max(float(ctx.cfg.grid_scale), 1.0)
    costs.grid_peak_soft = (
        float(ctx.cfg.grid_peak_core_w) * (max(res.gb - float(ctx.cfg.grid_peak_soft_ref), 0.0) / _grid_scale) ** 2
    )
    costs.grid_ramp_soft = (
        float(ctx.cfg.grid_ramp_core_w) * ((res.gb - float(getattr(ctx.env, "prev_grid_buy", 0.0))) / _grid_scale) ** 2
    )
    costs.hvac_soc_drift_cost = float(ctx.cfg.hvac_soc_drift_w) * float(np.mean(np.square(queues.hvac_queue_pressure)))

    # 按持续时间累计状态惩罚。能量、排放、动作跳变和离站/终端事件仅结算一次。
    dt = ctx.cfg.dt
    costs.grid_peak_soft *= dt
    costs.hvac_soc_drift_cost *= dt
    costs.ev_asym_pen *= dt
    costs.ev_deadline_cost *= dt
    costs.ev_safety_every_step *= dt
    costs.dissat *= dt
    if costs.instant_baseline_reward:
        # 基线口径（论文表 4-7 对照）保持原样：即时目标 + 离站服务成本。
        obj = _instant_objective(ctx, res, carbon, costs, energy_cost, comfort, smooth, deg_cost, mode)
    else:
        # 四组显式分量；reward = -(econ + carbon + drift + terminal)。
        r_econ, r_carbon, r_drift, r_terminal = _objective_groups(
            ctx, res, carbon, queues, costs, energy_cost, smooth, deg_cost, dt
        )
        costs.set_groups(r_econ, r_carbon, r_drift, r_terminal)
        obj = r_econ + r_carbon + r_drift + r_terminal
    _service_cost(ctx, res, costs)
    # [spec:ev_service] 离站缺口和 [spec:bes_terminal] 日末电池偏差均按原时点加入。
    costs.ev_service_cost *= dt
    if costs.instant_baseline_reward:
        # 基线口径不变：离站服务成本仍按对照口径计入即时基线分支。
        obj += costs.ev_service_cost

    costs.reward = -float(obj)
