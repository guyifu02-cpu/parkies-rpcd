"""单步调度的输入与分组状态。必填结果由生产阶段初始化，缺失时立即报错。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from parkies.model.config import CampusConfig
    from parkies.model.env import ParkIESEnv
    from parkies.model.physics.envelope import GESEnvelope, HVACGESMetrics
    from parkies.model.resources.ev import EVControlState
    from parkies.model.coordination.signals import RPCDSignals


@dataclass(frozen=True, slots=True)
class StepContext:
    env: ParkIESEnv
    action: np.ndarray
    cfg: CampusConfig
    t: int
    data: dict
    price: float
    n_buildings: int
    n_clusters: int


@dataclass(slots=True)
class ActionState:
    bes_ch_int: float = 0.0
    bes_dis_int: float = 0.0
    ev_flex_int: float = 0.0
    ev_v2g_int: float = 0.0
    hvac_ch_int: float = 0.0
    hvac_dis_int: float = 0.0
    phase1_decoded_actor_dispatch_kw: np.ndarray = field(init=False, repr=False)
    phase1_executed_dispatch_kw: np.ndarray = field(init=False, repr=False)
    phase1_legacy_pre_coord_dispatch_kw: np.ndarray = field(init=False, repr=False)
    phase2_coord_dispatch_kw: np.ndarray = field(init=False, repr=False)
    pre_bes_envlp: GESEnvelope = field(init=False, repr=False)
    safe_mode: str = field(init=False, repr=False)
    br: float = field(init=False, repr=False)
    subsidy_level: float = field(init=False, repr=False)


@dataclass(slots=True)
class ResourceState:
    Tmax0: np.ndarray = field(init=False, repr=False)
    Tmin0: np.ndarray = field(init=False, repr=False)
    bes_dynamic_floor: float = field(init=False, repr=False)
    bes_future_recover: float = field(init=False, repr=False)
    bes_required_now: float = field(init=False, repr=False)
    comfort_on: bool = field(init=False, repr=False)
    ev_departure_flag_by_type: np.ndarray = field(init=False, repr=False)
    ev_departure_gap_by_type_step: np.ndarray = field(init=False, repr=False)
    ev_ref_gap_by_type_snapshot: np.ndarray = field(init=False, repr=False)
    ev_safety_gap_by_type_snapshot: np.ndarray = field(init=False, repr=False)
    ev_states_post: list[EVControlState] = field(init=False, repr=False)
    ev_target_gap_by_type_snapshot: np.ndarray = field(init=False, repr=False)
    ev_target_post_by_type: np.ndarray = field(init=False, repr=False)
    hvac_enabled: bool = field(init=False, repr=False)
    hvac_neutral_start_used: bool = field(init=False, repr=False)
    ren_absorb: float = field(init=False, repr=False)
    bc: float = field(init=False, repr=False)
    bd: float = field(init=False, repr=False)
    be: float = field(init=False, repr=False)
    bes_terminal_dev: float = field(init=False, repr=False)
    bs: float = field(init=False, repr=False)
    cv: np.ndarray = field(init=False, repr=False)
    ec: float = field(init=False, repr=False)
    ec_pt: np.ndarray = field(init=False, repr=False)
    ed: float = field(init=False, repr=False)
    ed_pt: np.ndarray = field(init=False, repr=False)
    ee: float = field(init=False, repr=False)
    ev_departure_gap_now: float = field(init=False, repr=False)
    ev_ref_gap_snapshot: float = field(init=False, repr=False)
    gb: float = field(init=False, repr=False)
    gta_phase: str = field(init=False, repr=False)
    hp: np.ndarray = field(init=False, repr=False)
    hr_b: np.ndarray = field(init=False, repr=False)
    hvac_ges_metrics: HVACGESMetrics = field(init=False, repr=False)
    hvac_min: float = field(init=False, repr=False)
    inflex_gb: float = field(init=False, repr=False)
    p_ren_surplus: float = field(init=False, repr=False)
    pv: float = field(init=False, repr=False)
    ren_absorb_flex: float = field(init=False, repr=False)
    ren_available: float = field(init=False, repr=False)
    ren_curtail: float = field(init=False, repr=False)
    ren_used_total: float = field(init=False, repr=False)
    renewable_utilization: float = field(init=False, repr=False)
    safety_gap: float = field(init=False, repr=False)
    soc_new: np.ndarray = field(init=False, repr=False)
    terminal_gap: float = field(init=False, repr=False)
    wt: float = field(init=False, repr=False)


@dataclass(slots=True)
class CarbonState:
    cum_emission_before: float = field(init=False, repr=False)
    cum_quota_after: float = field(init=False, repr=False)
    bes_carbon_saving: float = field(init=False, repr=False)
    carbon_obj: float = field(init=False, repr=False)
    carbon_queue_quota_t: float = field(init=False, repr=False)
    carbon_quota_t: float = field(init=False, repr=False)
    carbon_sig: RPCDSignals = field(init=False, repr=False)
    carbon_synergy: float = field(init=False, repr=False)
    cc: float = field(init=False, repr=False)
    cc_tax: float = field(init=False, repr=False)
    charge_mu: float = field(init=False, repr=False)
    em: float = field(init=False, repr=False)
    em_norm: float = field(init=False, repr=False)
    ev_avoided_emission: float = field(init=False, repr=False)
    ev_charge_energies: list[float] = field(init=False, repr=False)
    ev_charge_mus: list[float] = field(init=False, repr=False)
    mu: float = field(init=False, repr=False)
    r_ev_carbon: float = field(init=False, repr=False)


@dataclass(slots=True)
class QueueState:
    bes_eps_eff: float = field(init=False, repr=False)
    bes_pressure: float = field(init=False, repr=False)
    ev_deadline_norm_mean: float = field(init=False, repr=False)
    hvac_queue_arrival: np.ndarray = field(init=False, repr=False)
    hvac_queue_pressure: np.ndarray = field(init=False, repr=False)
    q_prev: dict[str, Any] = field(init=False, repr=False)
    d_coupled: float = field(init=False, repr=False)
    dbes: float = field(init=False, repr=False)
    dca: float = field(init=False, repr=False)
    dcomfort: float = field(init=False, repr=False)
    dev: float = field(init=False, repr=False)
    dg: float = field(init=False, repr=False)
    dpeak: float = field(init=False, repr=False)
    drift_scale: float = field(init=False, repr=False)
    nq: int = field(init=False, repr=False)


@dataclass(slots=True)
class RewardState:
    coord_trim_pen: float = field(init=False, repr=False)
    instant_baseline_reward: bool = field(init=False, repr=False)
    baseline_ev_action_tracking: float = 0.0
    baseline_ev_carbon_action_bias: float = 0.0
    baseline_ev_user_service: float = 0.0
    baseline_ev_v2g_service_credit: float = 0.0
    c_safe: float = field(init=False, repr=False)
    c_terminal: float = field(init=False, repr=False)
    curtail_cost_raw: float = field(init=False, repr=False)
    curtail_obj: float = field(init=False, repr=False)
    dissat: float = field(init=False, repr=False)
    ecost: float = field(init=False, repr=False)
    ev_asym_pen: float = field(init=False, repr=False)
    ev_deadline_cost: float = field(init=False, repr=False)
    ev_safety_every_step: float = field(init=False, repr=False)
    ev_service_cost: float = field(init=False, repr=False)
    grid_peak_soft: float = field(init=False, repr=False)
    grid_ramp_soft: float = field(init=False, repr=False)
    hvac_soc_drift_cost: float = field(init=False, repr=False)
    recover_deficit_sum: float = field(init=False, repr=False)
    reward: float = field(init=False, repr=False)


@dataclass(slots=True)
class AuditState:
    bes_soc_pre_for_violation_audit: float = field(init=False, repr=False)
    coord_diag: dict = field(init=False, repr=False)
    ev_audit_action_coord_by: np.ndarray = field(init=False, repr=False)
    ev_audit_action_pre_coord_by: np.ndarray = field(init=False, repr=False)
    ev_audit_action_safe_by: np.ndarray = field(init=False, repr=False)
    ev_audit_available_by: np.ndarray = field(init=False, repr=False)
    ev_audit_deadline_def_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_deadline_recover_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_future_recover_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_laxity_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_must_charge_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_names: list[str] = field(init=False, repr=False)
    ev_audit_need_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_ref_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_soc_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_target_pre_by: np.ndarray = field(init=False, repr=False)
    ev_audit_urgent_def_pre_by: np.ndarray = field(init=False, repr=False)
    ev_ch_coord_by: np.ndarray = field(init=False, repr=False)
    ev_ch_safe_est_by: np.ndarray = field(init=False, repr=False)
    ev_dis_coord_by: np.ndarray = field(init=False, repr=False)
    ev_dis_safe_est_by: np.ndarray = field(init=False, repr=False)
    gsaom_bes_diag: dict = field(init=False, repr=False)
    gsaom_diag: dict = field(init=False, repr=False)
    gsaom_ev_diag: dict = field(init=False, repr=False)
    gsaom_hvac_diag: dict = field(init=False, repr=False)
    gsaom_report_diag: dict = field(init=False, repr=False)
    gsaom_violation_diag: dict = field(init=False, repr=False)
    hvac_coord_diag: dict = field(init=False, repr=False)
    phase1_action_correction: float = field(init=False, repr=False)
    phase1_coord_to_safe: float = field(init=False, repr=False)
    phase1_correction_rate: float = field(init=False, repr=False)
    phase1_raw_to_coord: float = field(init=False, repr=False)
