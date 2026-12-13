"""物理资源配置。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class BuildingConfig:
    """楼栋规模、建筑温度边界和外部电力供应。"""

    n_buildings: int = 10
    n_clusters: int = 3
    pv_peak_kw: float = 1000.0
    wt_rated: float = 400.0
    base_load_scale: float = 1.0
    hot_day_delta: float = 0.0
    grid_contract_cap: float = 2200.0
    temp_init: tuple = (25.2, 25.6, 24.9)
    temp_min_work: tuple = (23.0, 22.8, 23.0)
    temp_max_work: tuple = (26.0, 25.8, 26.2)
    temp_min_off: tuple = (21.5, 21.5, 21.5)
    temp_max_off: tuple = (28.0, 28.0, 28.0)
    thermal_a: tuple = (0.90, 0.88, 0.91)
    grid_peak_ref: float = 400.0
    grid_scale: float = 300.0
    thermal_chi: float = -1.0
    grid_peak_soft_ref: float = 1800.0
    grid_import_envelope_enabled: bool = True
    grid_envelope_reserve: float = 0.0
    internal_gain_scale: float = 1.0
    internal_gain_b: tuple = (0.012, 0.015, 0.010)


@dataclass(slots=True)
class HVACConfig:
    """暖通系统功率、舒适带与热储能控制。"""

    gta_precool_temp: float = 0.8
    gta_release_temp: float = 1.5
    hvac_p_max: tuple = (85.0, 95.0, 75.0)
    hvac_b: tuple = (0.032, 0.030, 0.034)
    hvac_schedule: tuple = (
        (0, 6, False, False, 0.00),   # deep night
        (6, 8, True,  False, 0.15),   # precool
        (8, 18, True,  True,  0.13),  # work
        (18, 20, True,  False, 0.06), # transition
        (20, 22, True,  False, 0.06), # cooldown
        (22, 24, False, False, 0.00), # night off
    )
    hvac_esoc_in_state: bool = True
    hvac_min_ratio_work: float = 0.10
    hvac_min_work_extra: float = 0.07
    hvac_free_cooling_margin: float = 0.5
    hvac_base_in_renewable_signal: bool = True
    hvac_esoc_interior_guard: bool = True
    hvac_esoc_min_work: float = 0.20
    hvac_esoc_max_work: float = 0.72
    hvac_esoc_min_off: float = 0.12
    hvac_esoc_max_off: float = 0.82
    hvac_esoc_deadband: float = 0.045
    hvac_interior_guard_gain: float = 0.18
    hvac_esoc_target_prework: float = 0.66
    hvac_esoc_target_work: float = 0.56
    hvac_esoc_target_off: float = 0.42
    hvac_esoc_target_lowcarbon_boost: float = 0.10
    hvac_esoc_target_release_drop: float = 0.16
    hvac_pref_sigma: float = 0.0


@dataclass(slots=True)
class BESConfig:
    """电池容量、效率与终端恢复。"""

    bes_recoverability_guard: bool = True
    bes_capacity: float = 1000.0
    bes_soc_min: float = 150.0
    bes_soc_max: float = 850.0
    bes_soc_init: float = 500.0
    bes_soc_ref: float = 500.0
    bes_recovery_tolerance: float = 0.0
    bes_p_max: float = 300.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    bes_recoverability_lite: bool = True
    bes_recoverability_margin: float = 0.0
    bes_peak_support_enabled: bool = True
    bes_peak_support_margin: float = 80.0
    bes_carbon_aware_dispatch: bool = True
    bes_carbon_discharge_floor: float = 0.35
    bes_high_carbon_charge_floor: float = 0.45


@dataclass(slots=True)
class EVConfig:
    """异构车队、服务需求与 V2G 机会。"""

    ev_enabled: bool = False
    include_subsidy_action: bool = False
    ev_deadline_recoverability_guard: bool = True
    ev_mobility_profile: str = "auto"  # A3 显式指定连接时段和出行能耗协议
    ev_stochastic: bool = False      # 是否启用 EV 到达/SOC 随机化
    ev_arrival_sigma: float = 1.5    # 班次到达/离开时刻抖动（小时，标准差）
    ev_soc_sigma: float = 0.08       # 初始 SOC 相对扰动（标准差）
    ev_no_trip_prob: float = 0.10    # 当日不出车概率
    ev_early_return_prob: float = 0.20  # 末次返场提前一小时概率
    ev_carbon_quota_rate: float = 1.0
    ev_types: tuple = (
        ("private", 120, 50, 7, 5, 0.7, 0.80, 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),
        ("taxi", 40, 60, 30, 20, 0.5, 0.85, 0.2, 0.90, 1.0, 0.5, -0.5, 0.5, 0.8),
        ("bus", 20, 200, 60, 40, 0.8, 0.90, 0.3, 0.90, 0.5, 2.0, -1.5, 0.3, 0.3),
        ("logistic", 20, 80, 22, 15, 0.6, 0.50, 0.2, 0.90, 1.8, 0.3, -1.2, 0.6, 0.6),
    )
    subsidy_max: float = 0.3
    ev_eta_ch: float = 0.92
    ev_eta_dis: float = 0.92
    ev_reserve_margin: float = 0.05
    ev_hard_soc_margin: float = 0.03
    ev_v2g_ref_relax: float = 0.08
    ev_v2g_ref_relax_min: float = 0.0
    ev_grid_headroom_recover: bool = True
    ev_recover_headroom_util: float = 0.85
    ev_recover_include_hvac_headroom: bool = True
    ev_recover_headroom_reserve: float = 80.0
    ev_soft_deadline_thr: float = 0.006
    ev_soft_deadline_sharpness: float = 80.0
    ev_urgent_charge_cap: float = 1.0
    ev_critical_window: float = 4.0
    ev_late_service_slack: float = 0.006
    ev_deadline_current_window: bool = True
    ev_must_charge_in_renewable_signal: bool = True
    ev_v2g_deadline_aware: bool = True
    ev_service_flex_split: bool = True
    ev_must_charge_priority: bool = True
    nonurgent_charge_budget_enabled: bool = True
    ev_v2g_global_q_soft: float = 0.70
    ev_v2g_global_q_hard: float = 0.95
    ev_v2g_pressure_soft: float = 0.65
    ev_v2g_pressure_hard: float = 0.92
    ev_v2g_soft_scale_power: float = 0.85
    ev_v2g_opportunity_floor_enabled: bool = False
    ev_v2g_budget_floor_frac: float = 0.18
    ev_v2g_trade_reserve_enabled: bool = False
    ev_v2g_trade_reserve_frac: float = 0.08
    ev_v2g_lookahead_window: int = 6
    ev_v2g_recovery_debt_enabled: bool = False
    ev_v2g_recovery_debt_decay: float = 0.98
    ev_v2g_recovery_debt_cap_frac: float = 0.15
    conservative_profit_v2g_enabled: bool = True
    param_clean_profit_v2g_enabled: bool = True
    v2g_profit_lookahead_window: int = 6
    v2g_profit_future_quantile: float = 0.30
    v2g_profit_margin: float = 0.02
    v2g_peak_value_max: float = 0.06
    v2g_profit_budget_enabled: bool = True
    v2g_profit_budget_frac: float = 0.10
    v2g_profit_budget_cap_frac: float = 0.12
    v2g_profit_candidate_margin: float = 0.00
    v2g_independent_candidate_enabled: bool = True
    v2g_requires_high_value_window: bool = True
    ev_flex_clean_value_enabled: bool = True
    ev_soft_pressure_warn_frac: float = 0.06
    ev_soft_pressure_warn_steps: float = 2.0
    ev_v2g_opp_threshold: float = 0.35
    ev_v2g_opp_price_w: float = 0.40
    ev_v2g_opp_carbon_w: float = 0.30
    ev_v2g_opp_scarcity_w: float = 0.20
    ev_v2g_opp_flex_w: float = 0.10
    v2g_profit_score_scale: float = 0.20
    v2g_price_threshold: float = 0.65
    v2g_carbon_threshold: float = 0.65
    v2g_grid_pressure_threshold: float = 0.60
    ev_flex_service_q_w_clean: float = 0.30
    ev_flex_service_pressure_w_clean: float = 0.25
    ev_flex_recoverability_w_clean: float = 0.25
    ev_mileage_sigma: float = 0.0


@dataclass(slots=True)
class CarbonConfig:
    """碳强度、配额与碳市场。"""

    use_external_carbon_factor: bool = True
    external_mu_min: float = 0.35
    external_mu_max: float = 0.75
    external_mu_base: float = 0.52
    carbon_tax_rate: float = 100.0
    carbon_quota_base: float = 500.0
    carbon_lambda1: float = 40.0
    carbon_lambda2: float = 80.0
    carbon_lambda3: float = 150.0
    carbon_L1: float = 2000.0
    carbon_L2: float = 5000.0
    mu_base: float = 0.8
    mu_pv_factor: float = 0.4
    mu_wt_factor: float = 0.2
    carbon_load_core: bool = True
    carbon_tax_enabled: bool = False
    carbon_daily_quota: float = 12000.0
    carbon_quota_min_step: float = 0.0
    carbon_cost_scale: float = 120.0
    carbon_mu_low: float | None = None
    carbon_mu_high: float | None = None
    storage_carbon_init: float = 0.50
    renewable_carbon_intensity: float = 0.02
    carbon_market_price: float = 50.0
    carbon_em_norm: float = 250.0
    carbon_synergy_w: float = 0.15
    carbon_reward_price: float = 30.0
    ec_price_carbon_weight: float = 1.0
