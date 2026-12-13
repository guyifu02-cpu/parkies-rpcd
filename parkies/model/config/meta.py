# -*- coding: utf-8 -*-
"""配置元数据：把配置字段组织成有域、有单位、有结构的接口。

本模块不参与运行逻辑，只提供配置目录：每个字段属于哪个族、单位是什么、
哪些字段是结构化（元组）、哪些是运行时派生的。

由 tools/check_config_meta.py 门禁校验：字段必须恰好属于一个族、族里不能有
代码中不存在的字段、结构化字段的元组长度必须与默认值一致、派生量不得被实验覆盖。
"""
from __future__ import annotations

from typing import Dict, List

#: 族名 -> 字段清单（顺序即手册中的呈现顺序）
FAMILIES: Dict[str, List[str]] = {
    '场景修饰与消融': [
        'exp_source_noise',
        'exp_base_noise',
        'exp_carbon_up',
        'exp_carbon_noise',
        'exp_hot_day',
        'exp_load_up',
        'exp_source_down',
        'exp_price_noise',
        'exp_fixed_carbon_factor',
        'exp_flat_price',
        'exp_ev_mobility_stress',
        'exp_bes_flexible',
        'exp_ev_flexible',
        'exp_hvac_flexible',
        'exp_v2g_enabled',
        'exp_price_shift_hours',
        'exp_stress_level',
        'exp_price_scale',
        'ev_mobility_profile', 'ev_mileage_sigma',
        'hvac_pref_sigma',
        'behavior_seed',
        'baseline_keep_long_term_projector',
    ],
    '场景与时序': [
        'aggregate_resource_action', 'base_load_scale', 'dt', 'horizon',
        'hot_day_delta', 'n_buildings', 'n_clusters', 'scenario_name',
    ],
    '派生量': [
        'action_dim', 'state_dim',
    ],
    'BES 物理': [
        'bes_capacity', 'bes_carbon_aware_dispatch', 'bes_carbon_discharge_floor', 'bes_high_carbon_charge_floor',
        'bes_p_max', 'bes_peak_support_enabled', 'bes_peak_support_margin', 'bes_queue_capacity_norm',
        'bes_queue_decay', 'bes_queue_norm', 'bes_queue_ramp_floor', 'bes_recoverability_guard',
        'bes_recoverability_lite', 'bes_recoverability_margin', 'bes_recovery_tolerance', 'bes_soc_init',
        'bes_soc_max', 'bes_soc_min', 'bes_soc_ref', 'bes_switch_w',
        'bes_unified_queue_eps', 'bes_unified_queue_gain', 'eta_ch', 'eta_dis',
    ],
    'HVAC 热模型': [
        'hvac_b', 'hvac_base_in_renewable_signal', 'hvac_cv_queue_gain', 'hvac_esoc_deadband',
        'hvac_esoc_in_state', 'hvac_esoc_interior_guard', 'hvac_esoc_max_off', 'hvac_esoc_max_work',
        'hvac_esoc_min_off', 'hvac_esoc_min_work', 'hvac_esoc_queue_decay', 'hvac_esoc_queue_eps',
        'hvac_esoc_queue_gain', 'hvac_esoc_target_lowcarbon_boost', 'hvac_esoc_target_off', 'hvac_esoc_target_prework',
        'hvac_esoc_target_release_drop', 'hvac_esoc_target_work', 'hvac_free_cooling_margin', 'hvac_interior_guard_gain',
        'hvac_min_ratio_work', 'hvac_min_work_extra', 'hvac_p_max', 'hvac_schedule',
        'hvac_soc_drift_w',
    ],
    'HVAC 温度边界': [
        'temp_init', 'temp_max_off', 'temp_max_work', 'temp_min_off',
        'temp_min_work',
    ],
    'HVAC 热平衡': [
        'internal_gain_b', 'internal_gain_scale', 'thermal_a', 'thermal_chi',
    ],
    'HVAC 预冷与释放': [
        'gta_precool_bonus_w', 'gta_precool_temp', 'gta_release_credit_w', 'gta_release_temp',
    ],
    'EV 车队与服务': [
        'ev_arrival_sigma', 'ev_carbon_quota_rate', 'ev_core_objective', 'ev_critical_window',
        'ev_deadline_cost_w', 'ev_deadline_current_window', 'ev_deadline_queue_decay', 'ev_deadline_queue_eps',
        'ev_deadline_queue_gain', 'ev_deadline_recoverability_guard', 'ev_deg_cost_ch', 'ev_deg_cost_dis',
        'ev_deg_cost_w', 'ev_dissat_w', 'ev_early_return_prob', 'ev_enabled',
        'ev_eta_ch', 'ev_eta_dis', 'ev_flex_clean_value_enabled', 'ev_flex_recoverability_w_clean',
        'ev_flex_service_pressure_w_clean', 'ev_flex_service_q_w_clean', 'ev_grid_headroom_recover', 'ev_hard_soc_margin',
        'ev_late_service_slack', 'ev_must_charge_in_renewable_signal', 'ev_must_charge_priority', 'ev_no_trip_prob',
        'ev_opp_cost_w', 'ev_pen_critical', 'ev_pen_critical_thr', 'ev_pen_high',
        'ev_pen_low', 'ev_pen_low_thr', 'ev_pen_mid', 'ev_pen_mid_thr',
        'ev_price_reference', 'ev_queue_arrival_base', 'ev_recover_cost_w', 'ev_recover_headroom_reserve',
        'ev_recover_headroom_util', 'ev_recover_include_hvac_headroom', 'ev_reserve_margin', 'ev_service_cost_w',
        'ev_service_flex_split', 'ev_soc_sigma', 'ev_soft_deadline_sharpness', 'ev_soft_deadline_thr',
        'ev_soft_pressure_warn_frac', 'ev_soft_pressure_warn_steps', 'ev_stochastic', 'ev_types',
        'ev_urgent_charge_cap', 'ev_v2g_budget_floor_frac', 'ev_v2g_deadline_aware',
        'ev_v2g_global_q_hard', 'ev_v2g_global_q_soft', 'ev_v2g_lookahead_window', 'ev_v2g_opp_carbon_w',
        'ev_v2g_opp_flex_w', 'ev_v2g_opp_pressure_penalty_w', 'ev_v2g_opp_price_w', 'ev_v2g_opp_q_penalty_w',
        'ev_v2g_opp_scarcity_w', 'ev_v2g_opp_threshold', 'ev_v2g_opportunity_floor_enabled',
        'ev_v2g_pressure_hard', 'ev_v2g_pressure_soft', 'ev_v2g_recovery_debt_cap_frac', 'ev_v2g_recovery_debt_decay',
        'ev_v2g_recovery_debt_enabled', 'ev_v2g_ref_relax', 'ev_v2g_ref_relax_min', 'ev_v2g_soft_scale_power',
        'ev_v2g_trade_reserve_enabled', 'ev_v2g_trade_reserve_frac', 'nonurgent_charge_budget_enabled',
    ],
    '碳交易与碳因子': [
        'carbon_L1', 'carbon_L2', 'carbon_cost_scale', 'carbon_daily_quota',
        'carbon_em_norm', 'carbon_lambda1', 'carbon_lambda2', 'carbon_lambda3',
        'carbon_load_core', 'carbon_market_price', 'carbon_mu_high', 'carbon_mu_low',
        'carbon_queue_budget_mode', 'carbon_queue_decay', 'carbon_queue_eps', 'carbon_quota_base',
        'carbon_quota_min_step', 'carbon_reward_price', 'carbon_synergy_w', 'carbon_tax_enabled',
        'carbon_tax_rate', 'ec_price_carbon_weight', 'external_mu_base', 'external_mu_max',
        'external_mu_min', 'mu_base', 'mu_pv_factor', 'mu_wt_factor',
        'use_external_carbon_factor',
    ],
    '可再生能源': [
        'pv_peak_kw', 'renewable_carbon_intensity', 'renewable_charge_weight', 'renewable_curtail_penalty',
        'renewable_curtail_scale', 'renewable_discharge_weight', 'renewable_high_quantile', 'renewable_intensity_blend',
        'renewable_low_quantile', 'renewable_net_margin_tol', 'storage_carbon_init', 'wt_rated',
    ],
    '电网与购电': [
        'grid_contract_cap', 'grid_envelope_reserve', 'grid_import_envelope_enabled', 'grid_peak_core_w',
        'grid_peak_ref', 'grid_peak_soft_ref', 'grid_queue_norm', 'grid_ramp_core_w',
        'grid_scale', 'late_window_grid_cap', 'peak_queue_eps',
    ],
    '物理常数': [
        'V_comfort', 'V_fast', 'V_medium', 'V_slow',
    ],
    '归一化尺度': [
        'comfort_scale', 'cost_scale', 'soc_scale',
    ],
    '边缘协调': [
        'coord_hvac_charge_gain', 'coord_hvac_enabled', 'coord_hvac_keepaway_margin',
        'coord_hvac_max_adjust_ratio', 'coord_hvac_release_gain', 'coord_hvac_scarcity_release_gain', 'coord_hvac_surplus_absorb_gain',
        'coord_qb_norm', 'coord_qc_norm', 'coord_qev_norm',
        'coord_qt_norm', 'coord_trim_penalty_w', 'marginal_ges_coord_enabled',
        'unified_coord_strength', 'unified_ges_coord_enabled',
    ],
    '边际价值权重': [
        'mv_action_bias', 'mv_balance_tolerance_kw', 'mv_bes_carbon_w', 'mv_bes_q_w',
        'mv_depletion_w', 'mv_energy_balance_gain', 'mv_ev_carbon_w', 'mv_ev_deg_dis_w',
        'mv_ev_pressure_dis_w', 'mv_ev_q_ch_w', 'mv_ev_q_dis_w', 'mv_ev_recovery_debt_w',
        'mv_ev_soft_pressure_w', 'mv_ev_trade_reserve_w', 'mv_ev_v2g_opp_w', 'mv_ev_v2g_potential_w',
        'mv_highcarbon_w', 'mv_hvac_q_w', 'mv_low_positive_threshold', 'mv_lowcarbon_w',
        'mv_price_w', 'mv_qc_w', 'mv_renewable_w', 'mv_sat_w',
    ],
    '广义储能包络': [
        'ges_bes_recover_margin_frac', 'ges_envelope_respect_esoc_target',
    ],
    'GSAOM 安全动作修正': [
        'gsaom_apply_to_lyapunov_only', 'gsaom_bes_guard_allow_terminal_discharge', 'gsaom_bes_guard_enabled', 'gsaom_bes_guard_eps_kw',
        'gsaom_bes_guard_margin_kwh', 'gsaom_carbon_guard_enabled', 'gsaom_carbon_guard_eps_kw', 'gsaom_carbon_guard_min_mu',
        'gsaom_carbon_guard_quota_relax', 'gsaom_carbon_guard_safety_margin', 'gsaom_carbon_path_strict', 'gsaom_carbon_trim_bes',
        'gsaom_carbon_trim_ev_first', 'gsaom_enabled', 'gsaom_ev_guard_charge_margin_kwh', 'gsaom_ev_guard_enabled',
        'gsaom_ev_guard_eps_kw', 'gsaom_hvac_guard_enabled', 'gsaom_hvac_guard_eps_kw', 'gsaom_hvac_guard_interior_gain',
        'gsaom_hvac_guard_use_interior',
    ],
    'Lyapunov 队列': [
        'drift_scale', 'lyapunov_enabled', 'queue_drift_bes_scale', 'queue_drift_carbon_scale',
        'queue_drift_comfort_scale', 'queue_drift_ev_scale', 'use_grid_queue_in_core',
    ],
    'RPCD 信号': [
        'rpcd_carbon_queue_daily_margin', 'rpcd_carbon_queue_warm_start', 'rpcd_net_renewable_enabled',
    ],
    'V2G 机会与利润': [
        'conservative_profit_v2g_enabled', 'param_clean_profit_v2g_enabled', 'v2g_carbon_threshold', 'v2g_grid_pressure_threshold',
        'v2g_independent_candidate_enabled', 'v2g_peak_value_max', 'v2g_price_threshold', 'v2g_profit_budget_cap_frac',
        'v2g_profit_budget_enabled', 'v2g_profit_budget_frac', 'v2g_profit_candidate_margin', 'v2g_profit_future_quantile',
        'v2g_profit_lookahead_window', 'v2g_profit_margin', 'v2g_profit_score_scale', 'v2g_queue_risk_cost_w',
        'v2g_requires_high_value_window', 'v2g_service_risk_cost_w',
    ],
    '安全层': [
        'long_term_service_projector', 'ly_safety_layer', 'safe_mode',
    ],
    '奖励权重': [
        'action_smooth_w', 'c_safe', 'c_terminal', 'comfort_queue_gain',
        'soc_instant_w',
    ],
    '前瞻项': [
        'fwd_coeff_base', 'fwd_soc_gap_floor',
    ],
    '补贴': [
        'include_subsidy_action', 'subsidy_max',
    ],
    '基线行为开关': [
        'baseline_basic_state', 'baseline_bes_mid_soc_w', 'baseline_direct_physical_hvac_action', 'baseline_disable_bes_terminal_penalty',
        'baseline_disable_comfort_projection', 'baseline_disable_ev_asym_pen', 'baseline_disable_ev_safety_reward', 'baseline_disable_ev_terminal_penalty',
        'baseline_disable_hvac_interior_guard', 'baseline_disable_reward_shaping', 'baseline_drop_queue_state', 'baseline_drop_rpcd_state',
        'baseline_ev_action_tracking_w', 'baseline_ev_high_value_charge_penalty_w', 'baseline_ev_low_value_charge_credit_w', 'baseline_ev_user_service_linear_w',
        'baseline_ev_user_service_power_w', 'baseline_ev_user_service_w', 'baseline_ev_v2g_action_tracking_w', 'baseline_ev_v2g_min_value',
        'baseline_ev_v2g_service_w', 'baseline_ev_v2g_surplus_margin_frac', 'baseline_hvac_neutral_start', 'baseline_instant_carbon_w',
        'baseline_instant_comfort_w', 'baseline_reward_mode', 'baseline_strict_physical_only',
    ],
    '实验协议': [
        'scenario_seed', 'seed',
    ],
}

#: 族级默认单位（字段级可覆盖）
FAMILY_UNITS: Dict[str, str] = {
    '场景与时序': '',
    '派生量': '',
    'BES 物理': 'kWh / kW / 无量纲',
    'HVAC 热模型': 'kW',
    'HVAC 温度边界': '℃',
    'HVAC 热平衡': '无量纲',
    'HVAC 预冷与释放': '℃ / 无量纲',
    'EV 车队与服务': 'kWh / kW / 无量纲',
    '碳交易与碳因子': '元 / t / kg',
    '可再生能源': 'kW / 无量纲',
    '电网与购电': 'kW',
    '物理常数': 'kWh',
    '归一化尺度': '无量纲',
    '边缘协调': '无量纲',
    '边际价值权重': '无量纲',
    '广义储能包络': '无量纲',
    'GSAOM 安全动作修正': 'kW / kWh',
    'Lyapunov 队列': '无量纲',
    'RPCD 信号': '无量纲',
    'V2G 机会与利润': '元 / 无量纲',
    '安全层': '布尔 / 无量纲',
    '奖励权重': '无量纲',
    '前瞻项': '无量纲',
    '补贴': '无量纲',
    '基线行为开关': '布尔 / 无量纲',
    '实验协议': '整数',
}

#: 结构化字段（元组/列表）：元组长度与每列含义
STRUCTURED: Dict[str, Dict] = {
    'ev_types': {
        'arity': 4,
        'inner_arity': 14,
        'columns': [
            'name', 'count', 'cap_kwh', 'p_ch_kw', 'p_dis_kw',
            'soc_init', 'soc_ref', 'soc_min', 'soc_max', 'price_w',
            'soc_w', 'bias', 'subsidy_w', 'carbon_w',
        ],
    },
    'hvac_p_max': {
        'arity': 3,
        'columns': ['簇0 最大功率', '簇1 最大功率', '簇2 最大功率'],
    },
    'temp_init': {
        'arity': 3,
        'columns': ['簇0 初始温度', '簇1 初始温度', '簇2 初始温度'],
    },
    'temp_min_work': {
        'arity': 3,
        'columns': ['簇0 工作下限', '簇1 工作下限', '簇2 工作下限'],
    },
    'temp_max_work': {
        'arity': 3,
        'columns': ['簇0 工作上限', '簇1 工作上限', '簇2 工作上限'],
    },
    'temp_min_off': {
        'arity': 3,
        'columns': ['簇0 离岗下限', '簇1 离岗下限', '簇2 离岗下限'],
    },
    'temp_max_off': {
        'arity': 3,
        'columns': ['簇0 离岗上限', '簇1 离岗上限', '簇2 离岗上限'],
    },
    'thermal_a': {
        'arity': 3,
        'columns': ['簇0 热衰减', '簇1 热衰减', '簇2 热衰减'],
    },
    'hvac_b': {
        'arity': 3,
        'columns': ['簇0 热增益', '簇1 热增益', '簇2 热增益'],
    },
    'internal_gain_b': {
        'arity': 3,
        'columns': ['簇0 内扰', '簇1 内扰', '簇2 内扰'],
    },
    'hvac_schedule': {
        'arity': 6,
        'inner_arity': 5,
        'columns': ['起始小时', '结束小时', '空调启用', '舒适计入', '最小功率比'],
    },
}

#: 运行时派生量：由 setup/环境填写，实验不得覆盖
DERIVED = ('state_dim', 'action_dim')


def field_family(field: str) -> str:
    '返回字段所属族；未登记时抛 KeyError（门禁负责发现）。'
    for _fam, _names in FAMILIES.items():
        if field in _names:
            return _fam
    raise KeyError(field)


def all_fields() -> List[str]:
    '返回全部登记字段（去重、保持族内顺序）。'
    out: List[str] = []
    for _names in FAMILIES.values():
        out.extend(_names)
    return out


def unit_of(field: str) -> str:
    '返回字段单位（族级默认）。'
    return FAMILY_UNITS.get(field_family(field), )


def is_derived(field: str) -> bool:
    '该字段是否由运行时派生（不应出现在实验 overrides 里）。'
    return field in DERIVED

