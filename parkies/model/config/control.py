# -*- coding: utf-8 -*-
from __future__ import annotations

"""强化学习与约束控制参数：队列、奖励、协调器权重、算法超参。"""

from dataclasses import dataclass


@dataclass
class RLCfg:
    """强化学习与约束控制参数（队列、奖励、协调、算法超参）。"""

    # Raw DRL baselines share the same aggregate
    # 6D interface but bypass the proposed marginal coordinator.

    baseline_drop_queue_state: bool = True

    baseline_disable_reward_shaping: bool = True

    baseline_disable_ev_terminal_penalty: bool = False

    # Final baseline protocol: ordinary DDPG/TD3/SAC/Rule/MPC are not
    # goal-free. They use an instantaneous control objective, but they do not
    # use long-horizon constraint penalties or Lyapunov queues.  In particular,
    # there is no EV SOC safety target beyond the hard physical SOC lower bound.
    baseline_reward_mode: str = "instant_control_with_ev_user_service"

    baseline_disable_ev_safety_reward: bool = True

    baseline_disable_bes_terminal_penalty: bool = True

    baseline_instant_carbon_w: float = 1.0

    baseline_instant_comfort_w: float = 2.0

    baseline_bes_mid_soc_w: float = 0.0

    # Fixed EV user-service objective for conventional DRL baselines.  This is
    # not a Lyapunov queue, not deadline recoverability, and not a SOC safety
    # floor.  It is a conventional EV-DRL target-tracking/anxiety term: plugged
    # EV fleets receive a fixed penalty when current SOC is below the user target.
    # Balanced conventional EV-DRL objective for ordinary DDPG/TD3/SAC
    # baselines.  The target is an *instantaneous* user-service/V2G control
    # objective, not a Lyapunov queue, not future recoverability, and not a
    # terminal-gap penalty.
    baseline_ev_user_service_w: float = 120.0

    baseline_ev_user_service_linear_w: float = 45.0

    baseline_ev_user_service_power_w: float = 6.0

    baseline_ev_action_tracking_w: float = 18.0

    baseline_ev_low_value_charge_credit_w: float = 0.0

    baseline_ev_high_value_charge_penalty_w: float = 0.0

    # Fixed immediate V2G value for ordinary DRL baselines. This is NOT a
    # Lyapunov/deadline/recoverability mechanism: it rewards discharging
    # surplus EV energy above the user target. It is not gated by carbon price.
    baseline_ev_v2g_service_w: float = 18.0

    baseline_ev_v2g_action_tracking_w: float = 10.0

    # LyDDPG stability lock: by default, do not alter the proposed method's
    # original carbon queue initialization or daily quota pressure.  These are
    # kept at zero unless a script explicitly enables a sensitivity test.
    rpcd_carbon_queue_warm_start: float = 0.0

    rpcd_carbon_queue_daily_margin: float = 0.0

    internal_gain_scale: float = 1.0

    late_window_grid_cap: float = 1900.0

    carbon_synergy_w: float = 0.15

    carbon_reward_price: float = 30.0

    gta_precool_bonus_w: float = 0.05

    gta_release_credit_w: float = 0.10

    internal_gain_b: tuple = (0.012, 0.015, 0.010)

    comfort_queue_gain: float = 0.25

    soc_instant_w: float = 0.28

    action_smooth_w: float = 0.012

    peak_queue_eps: float = 300.0

    drift_scale: float = 2.0

    # P0 uses remaining-budget allocation so Q_C is a forward pressure rather
    # than a fixed hourly exceedance counter.
    carbon_queue_budget_mode: str = "remaining"

    gsaom_apply_to_lyapunov_only: bool = True

    gsaom_carbon_guard_eps_kw: float = 1e-6

    gsaom_ev_guard_eps_kw: float = 1e-6

    gsaom_bes_guard_eps_kw: float = 1e-6

    gsaom_bes_guard_allow_terminal_discharge: bool = True

    gsaom_hvac_guard_eps_kw: float = 1e-6

    gsaom_hvac_guard_interior_gain: float = 0.18

    carbon_queue_decay: float = 1.0

    ev_queue_arrival_base: float = 0.0

    ev_deadline_queue_eps: float = 0.002

    ev_deadline_queue_gain: float = 100.0

    ev_deadline_queue_decay: float = 0.65

    use_grid_queue_in_core: bool = False

    # === Renewable absorption / RPCD signal ===
    renewable_low_quantile: float = 0.30

    renewable_charge_weight: float = 0.40

    renewable_discharge_weight: float = 0.18

    renewable_curtail_penalty: float = 0.80

    ec_price_carbon_weight: float = 1.0

    # === Lyapunov drift control (formerly mode) ===
    lyapunov_enabled: bool = True    # True=LyDDPG, False=DDPG/TD3 (no drift)

    fwd_coeff_base: float = 0.55

    ev_pen_critical: float = 80.0

    ev_pen_critical_thr: float = 0.25

    ev_pen_low: float = 25.0

    ev_pen_low_thr: float = 0.40

    ev_pen_mid: float = 15.0

    ev_pen_mid_thr: float = 0.70

    ev_pen_high: float = 1.0

    ev_deg_cost_w: float = 1.0

    # === Queue thresholds (formerly hardcoded) ===
    carbon_queue_eps: float = 2.0

    bes_queue_norm: float = 10.0

    grid_queue_norm: float = 300.0

    # === Queue drift scaling (formerly hardcoded) ===
    queue_drift_comfort_scale: float = 1.0

    queue_drift_bes_scale: float = 0.5

    queue_drift_ev_scale: float = 0.5

    queue_drift_carbon_scale: float = 1.5

    grid_peak_core_w: float = 0.35

    grid_ramp_core_w: float = 0.050

    bes_switch_w: float = 0.006

    hvac_interior_guard_gain: float = 0.18

    coord_trim_penalty_w: float = 0.020

    coord_hvac_charge_gain: float = 0.18

    coord_hvac_release_gain: float = 0.22

    coord_hvac_scarcity_release_gain: float = 0.28

    coord_hvac_surplus_absorb_gain: float = 0.20

    # /P0.1: unified envelope + score-based coordinator.  Q_C now directly
    # changes HVAC/BES allocation rather than only appearing in reward drift.
    ges_envelope_respect_esoc_target: bool = True

    coord_ev_charge_score_gain: float = 0.60

    coord_ev_discharge_score_gain: float = 0.80

    coord_ev_v2g_potential_gain: float = 0.30

    coord_ev_deadline_discharge_penalty: float = 0.90

    coord_ev_high_carbon_charge_penalty: float = 0.70

    coord_queue_driven_release_enabled: bool = True

    coord_release_score_thr: float = 0.55

    coord_qc_release_gain: float = 0.10

    coord_queue_release_frac: float = 0.08

    coord_queue_release_cap_kw: float = 160.0

    coord_charge_score_thr: float = 0.25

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

    ev_v2g_opp_threshold: float = 0.35

    ev_v2g_opp_price_w: float = 0.40

    ev_v2g_opp_carbon_w: float = 0.30

    ev_v2g_opp_scarcity_w: float = 0.20

    ev_v2g_opp_flex_w: float = 0.10

    ev_v2g_opp_q_penalty_w: float = 0.70

    ev_v2g_opp_pressure_penalty_w: float = 0.50

    mv_ev_trade_reserve_w: float = 0.45

    mv_ev_v2g_potential_w: float = 0.25

    # Opportunity floor should affect not only the EV_v2g budget but
    # also the EV discharge marginal value, otherwise the candidate sorter may
    # still prefer charging even when V2G is safe and valuable.
    mv_ev_v2g_opp_w: float = 0.0

    mv_ev_recovery_debt_w: float = 0.25

    v2g_profit_score_scale: float = 0.20

    v2g_service_risk_cost_w: float = 0.06

    v2g_queue_risk_cost_w: float = 0.02

    v2g_price_threshold: float = 0.65

    v2g_carbon_threshold: float = 0.65

    v2g_grid_pressure_threshold: float = 0.60

    ev_flex_service_q_w_clean: float = 0.30

    ev_flex_service_pressure_w_clean: float = 0.25

    ev_flex_recoverability_w_clean: float = 0.25

    # EV reward weights that were previously read through getattr() but never
    # declared here, so they could not be reached by cfg_overrides and silently
    # fell back to the defaults below.  Declaring them keeps current behaviour
    # identical while making them tunable (see baseline branch in setup.py).
    ev_deadline_cost_w: float = 0.0
    ev_recover_cost_w: float = 1.0
    ev_service_cost_w: float = 1.0
    ev_dissat_w: float = 1.0
    ev_opp_cost_w: float = 1.0

    # HVAC 虚拟储能队列：HVAC ESOC 低于目标时提前累积压力，舒适违约另计。
    hvac_esoc_queue_decay: float = 0.88

    hvac_esoc_queue_gain: float = 18.0

    hvac_esoc_queue_eps: float = 0.015

    hvac_cv_queue_gain: float = 8.0

    hvac_esoc_target_prework: float = 0.66

    hvac_esoc_target_work: float = 0.56

    hvac_esoc_target_off: float = 0.42

    hvac_esoc_target_lowcarbon_boost: float = 0.10

    hvac_esoc_target_release_drop: float = 0.16

    hvac_soc_drift_w: float = 0.35

    # BES 队列：日前可恢复性压力，避免"先放空再补救"与 EV 必须充电争功率。
    bes_queue_decay: float = 0.90

    bes_unified_queue_gain: float = 9.0

    bes_unified_queue_eps: float = 0.020

    bes_queue_ramp_floor: float = 0.35

    bes_queue_capacity_norm: bool = True
