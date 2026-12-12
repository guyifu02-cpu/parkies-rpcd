# -*- coding: utf-8 -*-
"""一步调度的显式状态：跨阶段共享量 + 只读上下文。

这些量以前是 run_step 的闭包变量（149 个 nonlocal 声明），共享关系只能靠
phases.py 头部那张数据流表才知道。现在集中成显式对象：读写一眼可见，
且能被静态检查与门禁校验。
    """
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: 未赋值哨兵（与 phases.py 共用同一个对象）
_UNSET = object()


@dataclass
class StepState:
    """一步调度中跨阶段传递的共享量。

    字段默认值统一为 _UNSET，表示本步尚未被赋值（沿用原闭包变量的语义）。
    """
    Tmax0: Any = _UNSET
    Tmin0: Any = _UNSET
    _bes_ch_int: Any = _UNSET
    _bes_dis_int: Any = _UNSET
    _bes_dynamic_floor: Any = _UNSET
    _bes_eps_eff: Any = _UNSET
    _bes_future_recover: Any = _UNSET
    _bes_pressure: Any = _UNSET
    _bes_required_now: Any = _UNSET
    _bes_soc_pre_for_violation_audit: Any = _UNSET
    _comfort_on: Any = _UNSET
    _coord_diag: Any = _UNSET
    _coord_trim_pen: Any = _UNSET
    _cum_emission_before: Any = _UNSET
    _cum_quota_after: Any = _UNSET
    _ei: Any = _UNSET
    _ev_audit_action_coord_by: Any = _UNSET
    _ev_audit_action_pre_coord_by: Any = _UNSET
    _ev_audit_action_safe_by: Any = _UNSET
    _ev_audit_available_by: Any = _UNSET
    _ev_audit_deadline_def_pre_by: Any = _UNSET
    _ev_audit_deadline_recover_pre_by: Any = _UNSET
    _ev_audit_future_recover_pre_by: Any = _UNSET
    _ev_audit_laxity_pre_by: Any = _UNSET
    _ev_audit_must_charge_pre_by: Any = _UNSET
    _ev_audit_names: Any = _UNSET
    _ev_audit_need_pre_by: Any = _UNSET
    _ev_audit_ref_pre_by: Any = _UNSET
    _ev_audit_soc_pre_by: Any = _UNSET
    _ev_audit_target_pre_by: Any = _UNSET
    _ev_audit_urgent_def_pre_by: Any = _UNSET
    _ev_ch_coord_by: Any = _UNSET
    _ev_ch_safe_est_by: Any = _UNSET
    _ev_deadline_norm_mean: Any = _UNSET
    _ev_departure_flag_by_type: Any = _UNSET
    _ev_departure_gap_by_type_step: Any = _UNSET
    _ev_dis_coord_by: Any = _UNSET
    _ev_dis_safe_est_by: Any = _UNSET
    _ev_flex_int: Any = _UNSET
    _ev_ref_gap_by_type_snapshot: Any = _UNSET
    _ev_safety_gap_by_type_snapshot: Any = _UNSET
    _ev_states_post: Any = _UNSET
    _ev_target_gap_by_type_snapshot: Any = _UNSET
    _ev_target_post_by_type: Any = _UNSET
    _ev_v2g_int: Any = _UNSET
    _gsaom_bes_diag: Any = _UNSET
    _gsaom_diag: Any = _UNSET
    _gsaom_ev_diag: Any = _UNSET
    _gsaom_hvac_diag: Any = _UNSET
    _gsaom_report_diag: Any = _UNSET
    _gsaom_violation_diag: Any = _UNSET
    _hvac_ch_int: Any = _UNSET
    _hvac_coord_diag: Any = _UNSET
    _hvac_dis_int: Any = _UNSET
    _hvac_enabled: Any = _UNSET
    _hvac_neutral_start_used: Any = _UNSET
    _hvac_queue_arrival: Any = _UNSET
    _hvac_queue_pressure: Any = _UNSET
    _instant_baseline_reward: Any = _UNSET
    _phase1_action_correction: Any = _UNSET
    _phase1_coord_to_safe: Any = _UNSET
    _phase1_correction_rate: Any = _UNSET
    _phase1_decoded_actor_dispatch_kw: Any = _UNSET
    _phase1_executed_dispatch_kw: Any = _UNSET
    _phase1_legacy_pre_coord_dispatch_kw: Any = _UNSET
    _phase1_raw_to_coord: Any = _UNSET
    _phase2_coord_dispatch_kw: Any = _UNSET
    _pre_bes_envlp: Any = _UNSET
    _q_prev: Any = None
    _ren_absorb: Any = _UNSET
    _safe_mode: Any = _UNSET
    baseline_ev_action_tracking: Any = _UNSET
    baseline_ev_carbon_action_bias: Any = _UNSET
    baseline_ev_user_service: Any = _UNSET
    baseline_ev_v2g_service_credit: Any = _UNSET
    bc: Any = _UNSET
    bd: Any = _UNSET
    be: Any = _UNSET
    bes_carbon_saving: Any = _UNSET
    bes_terminal_dev: Any = _UNSET
    br: Any = _UNSET
    bs: Any = _UNSET
    c_safe: Any = _UNSET
    c_terminal: Any = _UNSET
    carbon_obj: Any = _UNSET
    carbon_queue_quota_t: Any = _UNSET
    carbon_quota_t: Any = _UNSET
    carbon_sig: Any = _UNSET
    carbon_synergy: Any = _UNSET
    cc: Any = _UNSET
    cc_tax: Any = _UNSET
    charge_mu: Any = _UNSET
    curtail_cost_raw: Any = _UNSET
    curtail_obj: Any = _UNSET
    cv: Any = _UNSET
    d_coupled: Any = _UNSET
    dbes: Any = _UNSET
    dca: Any = _UNSET
    dcomfort: Any = _UNSET
    dev: Any = _UNSET
    dg: Any = _UNSET
    dissat: Any = _UNSET
    dpeak: Any = _UNSET
    drift_scale: Any = _UNSET
    ec: Any = _UNSET
    ec_pt: Any = _UNSET
    ecost: Any = _UNSET
    ed: Any = _UNSET
    ed_pt: Any = _UNSET
    ee: Any = _UNSET
    em: Any = _UNSET
    em_norm: Any = _UNSET
    ev_asym_pen: Any = _UNSET
    ev_avoided_emission: Any = _UNSET
    ev_charge_energies: Any = _UNSET
    ev_charge_mus: Any = _UNSET
    ev_deadline_cost: Any = _UNSET
    ev_departure_gap_now: Any = _UNSET
    ev_ref_gap_snapshot: Any = _UNSET
    ev_safety_every_step: Any = _UNSET
    ev_service_cost: Any = _UNSET
    gb: Any = _UNSET
    grid_peak_soft: Any = _UNSET
    grid_ramp_soft: Any = _UNSET
    gta_phase: Any = _UNSET
    hp: Any = _UNSET
    hr_b: Any = _UNSET
    hvac_ges_metrics: Any = _UNSET
    hvac_min: Any = _UNSET
    hvac_soc_drift_cost: Any = _UNSET
    i: Any = _UNSET
    inflex_gb: Any = _UNSET
    mu: Any = _UNSET
    nq: Any = _UNSET
    p_ren_surplus: Any = _UNSET
    pv: Any = _UNSET
    r_ev_carbon: Any = _UNSET
    recover_deficit_sum: Any = _UNSET
    ren_absorb_flex: Any = _UNSET
    ren_available: Any = _UNSET
    ren_curtail: Any = _UNSET
    ren_used_total: Any = _UNSET
    renewable_utilization: Any = _UNSET
    reward: Any = _UNSET
    safety_gap: Any = _UNSET
    soc_new: Any = _UNSET
    subsidy_level: Any = _UNSET
    terminal_gap: Any = _UNSET
    wt: Any = _UNSET


@dataclass
class StepContext:
    """一步调度的只读上下文（不跨阶段写）。
    """
    env: Any
    action: Any
    cfg: Any
    t: int
    data: Any
    price: float
    n_buildings: int
    n_clusters: int


def is_unset(value: Any) -> bool:
    """判断某个共享量是否尚未赋值。
    """
    return value is _UNSET

