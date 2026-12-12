"""协调、队列、安全及奖励配置。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class RPCDConfig:
    """信号、资源协调与边际价值。"""

    marginal_ges_coord_enabled: bool = True
    renewable_high_quantile: float = 0.70
    renewable_curtail_scale: float = 100.0
    renewable_intensity_blend: float = 0.25
    fwd_soc_gap_floor: float = 0.15
    rpcd_net_renewable_enabled: bool = True
    renewable_net_margin_tol: float = 0.05
    unified_ges_coord_enabled: bool = True
    unified_coord_strength: float = 0.65
    coord_hvac_enabled: bool = True
    coord_hvac_max_adjust_ratio: float = 0.22
    coord_hvac_keepaway_margin: float = 0.03
    ges_bes_recover_margin_frac: float = 0.0
    coord_qc_norm: float = 500.0
    coord_qt_norm: float = 20.0
    coord_qb_norm: float = 80.0
    coord_qev_norm: float = 80.0
    mv_action_bias: float = 0.35
    mv_balance_tolerance_kw: float = 5.0
    rpcd_carbon_queue_warm_start: float = 0.0
    rpcd_carbon_queue_daily_margin: float = 0.0
    renewable_low_quantile: float = 0.30
    renewable_charge_weight: float = 0.40
    renewable_discharge_weight: float = 0.18
    renewable_curtail_penalty: float = 0.80
    fwd_coeff_base: float = 0.55
    coord_hvac_charge_gain: float = 0.18
    coord_hvac_release_gain: float = 0.22
    coord_hvac_scarcity_release_gain: float = 0.28
    coord_hvac_surplus_absorb_gain: float = 0.20
    ges_envelope_respect_esoc_target: bool = True
    mv_energy_balance_gain: float = 0.55
    mv_lowcarbon_w: float = 0.75
    mv_highcarbon_w: float = 0.75
    mv_renewable_w: float = 0.55
    mv_price_w: float = 0.40
    mv_qc_w: float = 0.45
    mv_hvac_q_w: float = 0.65
    mv_bes_q_w: float = 0.75
    mv_ev_q_ch_w: float = 1.35
    mv_ev_q_dis_w: float = 2.40
    mv_sat_w: float = 0.55
    mv_depletion_w: float = 0.60
    mv_bes_carbon_w: float = 1.20
    mv_ev_carbon_w: float = 1.40
    mv_ev_soft_pressure_w: float = 1.00
    mv_ev_pressure_dis_w: float = 1.60
    mv_ev_deg_dis_w: float = 0.30
    mv_low_positive_threshold: float = 0.02
    mv_ev_trade_reserve_w: float = 0.45
    mv_ev_v2g_potential_w: float = 0.25
    mv_ev_v2g_opp_w: float = 0.0
    mv_ev_recovery_debt_w: float = 0.25


@dataclass(slots=True)
class LyapunovConfig:
    """约束队列和漂移系数。"""

    V_fast: float = 0.2
    V_medium: float = 0.8
    V_slow: float = 8.0
    V_comfort: float = 1.0
    baseline_drop_queue_state: bool = True
    comfort_queue_gain: float = 0.25
    peak_queue_eps: float = 300.0
    drift_scale: float = 2.0
    carbon_queue_budget_mode: str = "remaining"
    carbon_queue_decay: float = 1.0
    ev_queue_arrival_base: float = 0.0
    ev_deadline_queue_eps: float = 0.002
    ev_deadline_queue_gain: float = 100.0
    ev_deadline_queue_decay: float = 0.65
    use_grid_queue_in_core: bool = False
    lyapunov_enabled: bool = True    # True=LyDDPG, False=DDPG/TD3 (no drift)
    carbon_queue_eps: float = 2.0
    bes_queue_norm: float = 10.0
    grid_queue_norm: float = 300.0
    queue_drift_comfort_scale: float = 1.0
    queue_drift_bes_scale: float = 0.5
    queue_drift_ev_scale: float = 0.5
    queue_drift_carbon_scale: float = 1.5
    hvac_esoc_queue_decay: float = 0.88
    hvac_esoc_queue_gain: float = 18.0
    hvac_esoc_queue_eps: float = 0.015
    hvac_cv_queue_gain: float = 8.0
    bes_queue_decay: float = 0.90
    bes_unified_queue_gain: float = 9.0
    bes_unified_queue_eps: float = 0.020
    bes_queue_ramp_floor: float = 0.35
    bes_queue_capacity_norm: bool = True


@dataclass(slots=True)
class SafetyConfig:
    """安全投影与长期服务开关。"""

    long_term_service_projector: bool = True
    ly_safety_layer: bool = True
    safe_mode: str = "lite"
    gsaom_enabled: bool = True
    gsaom_carbon_guard_enabled: bool = True
    gsaom_carbon_guard_quota_relax: float = 1.00
    gsaom_carbon_guard_safety_margin: float = 0.0
    gsaom_carbon_guard_min_mu: float = 0.05
    gsaom_carbon_trim_ev_first: bool = True
    gsaom_carbon_trim_bes: bool = True
    gsaom_carbon_path_strict: bool = False
    gsaom_ev_guard_enabled: bool = True
    gsaom_ev_guard_charge_margin_kwh: float = 0.0
    gsaom_bes_guard_enabled: bool = True
    gsaom_bes_guard_margin_kwh: float = 0.0
    gsaom_hvac_guard_enabled: bool = True
    gsaom_hvac_guard_use_interior: bool = True
    gsaom_apply_to_lyapunov_only: bool = True
    gsaom_carbon_guard_eps_kw: float = 1e-6
    gsaom_ev_guard_eps_kw: float = 1e-6
    gsaom_bes_guard_eps_kw: float = 1e-6
    gsaom_bes_guard_allow_terminal_discharge: bool = True
    gsaom_hvac_guard_eps_kw: float = 1e-6
    gsaom_hvac_guard_interior_gain: float = 0.18


@dataclass(slots=True)
class RewardConfig:
    """即时、长期与基线目标的权重。"""

    baseline_ev_v2g_surplus_margin_frac: float = 0.0
    baseline_ev_v2g_min_value: float = 0.0
    cost_scale: float = 120.0
    comfort_scale: float = 1.0
    soc_scale: float = 45.0
    ev_core_objective: bool = True
    ev_price_reference: float = 0.38
    c_terminal: float = 1.5
    c_safe: float = 3.0
    ev_deg_cost_dis: float = 0.12
    ev_deg_cost_ch: float = 0.03
    baseline_reward_mode: str = "instant_control_with_ev_user_service"
    baseline_instant_carbon_w: float = 1.0
    baseline_instant_comfort_w: float = 2.0
    baseline_bes_mid_soc_w: float = 0.0
    baseline_ev_user_service_w: float = 120.0
    baseline_ev_user_service_linear_w: float = 45.0
    baseline_ev_user_service_power_w: float = 6.0
    baseline_ev_action_tracking_w: float = 18.0
    baseline_ev_low_value_charge_credit_w: float = 0.0
    baseline_ev_high_value_charge_penalty_w: float = 0.0
    baseline_ev_v2g_service_w: float = 18.0
    baseline_ev_v2g_action_tracking_w: float = 10.0
    gta_precool_bonus_w: float = 0.05
    gta_release_credit_w: float = 0.10
    soc_instant_w: float = 0.28
    action_smooth_w: float = 0.012
    ev_pen_critical: float = 80.0
    ev_pen_critical_thr: float = 0.25
    ev_pen_low: float = 25.0
    ev_pen_low_thr: float = 0.40
    ev_pen_mid: float = 15.0
    ev_pen_mid_thr: float = 0.70
    ev_pen_high: float = 1.0
    ev_deg_cost_w: float = 1.0
    grid_peak_core_w: float = 0.35
    grid_ramp_core_w: float = 0.050
    bes_switch_w: float = 0.006
    coord_trim_penalty_w: float = 0.020
    ev_v2g_opp_q_penalty_w: float = 0.70
    ev_v2g_opp_pressure_penalty_w: float = 0.50
    v2g_service_risk_cost_w: float = 0.06
    v2g_queue_risk_cost_w: float = 0.02
    ev_deadline_cost_w: float = 0.0
    ev_recover_cost_w: float = 1.0
    ev_service_cost_w: float = 1.0
    ev_dissat_w: float = 1.0
    ev_opp_cost_w: float = 1.0
    hvac_soc_drift_w: float = 0.35
