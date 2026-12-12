# -*- coding: utf-8 -*-
from __future__ import annotations

"""物理与算例模型参数：多能流、HVAC、BES、EV、碳、市场。"""

from dataclasses import dataclass


@dataclass
class ModelCfg:
    """物理与算例模型参数（多能流、HVAC、BES、EV、碳、市场）。"""

    horizon: int = 24

    dt: float = 1.0

    scenario_name: str = "normal"

    n_buildings: int = 10

    n_clusters: int = 3

    ev_enabled: bool = False

    include_subsidy_action: bool = False

    # /P1.2: resource-level aggregate action semantics.
    # Actor dimensions no longer depend on HVAC cluster count or EV type count.
    # P0/P1 without EV: [HVAC_ch, HVAC_dis, BES_ch, BES_dis].
    # EV enabled:       [HVAC_ch, HVAC_dis, BES_ch, BES_dis, EV_flex, EV_v2g].
    aggregate_resource_action: bool = True

    marginal_ges_coord_enabled: bool = True

    # Strict baseline isolation (paper fair-comparison protocol).
    # When enabled for non-Lyapunov DRL baselines, DDPG/TD3/SAC receive only
    # basic physical state features and physical action clipping. They do not
    # receive RPCD signals, Lyapunov queues, recoverability-pressure features,
    # long-horizon service projectors, or queue-shaped reward terms.
    baseline_basic_state: bool = False

    baseline_drop_rpcd_state: bool = True

    baseline_strict_physical_only: bool = False

    # When False for strict raw-DRL baselines, HVAC aggregate actions start from
    # the physical minimum HVAC ratio rather than the expert comfort-neutral
    # controller.  RPCD-LyDDPG keeps the comfort-neutral GES baseline.
    baseline_hvac_neutral_start: bool = True

    # Strict raw-DRL baselines should not inherit the HVAC comfort-feasibility
    # projection either.  When True, baseline HVAC clipping is only physical
    # [hvac_min, 1] rather than temperature-bound projection.
    baseline_disable_comfort_projection: bool = False

    # Strict raw-DRL baselines use direct physical HVAC actions instead of the
    # generalized-storage HVAC action around a comfort-neutral baseline.
    baseline_direct_physical_hvac_action: bool = False

    # Strict raw-DRL baselines do not receive dense EV service shaping.  EV
    # deadline is evaluated post-hoc as a long-term constraint.
    baseline_disable_ev_asym_pen: bool = False

    baseline_ev_v2g_surplus_margin_frac: float = 0.0

    baseline_ev_v2g_min_value: float = 0.0

    # Paper-fair baseline protocol (E1-refactor).  Physical feasibility is always
    # enforced by the plant model, but long-horizon service projectors belong to
    # the proposed Lyapunov/RPCD mechanism.  For non-Lyapunov DRL baselines these
    # switches are disabled in exp_common_final.make_cfg(), so DDPG/TD3/SAC keep
    # only hard physical bounds and can expose EV deadline/BES recovery/carbon
    # long-term degradation instead of inheriting the proposed recovery guards.
    long_term_service_projector: bool = True

    ev_deadline_recoverability_guard: bool = True

    bes_recoverability_guard: bool = True

    baseline_disable_hvac_interior_guard: bool = True

    # Park standard-case sizing.  PV/WT and grid contract are explicit so that
    # renewable absorption and peak shaving have physical meaning.
    pv_peak_kw: float = 1000.0

    wt_rated: float = 400.0

    base_load_scale: float = 1.0

    hot_day_delta: float = 0.0

    # --- 扩展：EV 出行链随机化（默认关闭，开启后由 scenario_seed 采样） ---
    ev_stochastic: bool = False      # 是否启用 EV 到达/SOC 随机化

    ev_arrival_sigma: float = 1.5    # 班次到达/离开时刻抖动（小时，标准差）

    ev_soc_sigma: float = 0.08       # 初始 SOC 相对扰动（标准差）

    ev_no_trip_prob: float = 0.10    # 当日不出车概率

    ev_early_return_prob: float = 0.20  # 提前返场（全天可充）概率

    grid_contract_cap: float = 2200.0

    # External dynamic grid carbon factor.  Local PV/WT already reduce grid_buy;
    # using an external mu(t) avoids double-counting local renewable reductions.
    use_external_carbon_factor: bool = True

    external_mu_min: float = 0.35

    external_mu_max: float = 0.75

    external_mu_base: float = 0.52

    V_fast: float = 0.2

    V_medium: float = 0.8

    V_slow: float = 8.0

    V_comfort: float = 1.0

    carbon_tax_rate: float = 100.0

    ev_carbon_quota_rate: float = 1.0

    # P0: Heterogeneous EV fleet
    ev_types: tuple = (
        ("private", 120, 50, 7, 5, 0.7, 0.80, 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),
        ("taxi", 40, 60, 30, 20, 0.5, 0.85, 0.2, 0.90, 1.0, 0.5, -0.5, 0.5, 0.8),
        ("bus", 20, 200, 60, 40, 0.8, 0.90, 0.3, 0.90, 0.5, 2.0, -1.5, 0.3, 0.3),
        ("logistic", 20, 80, 22, 15, 0.6, 0.50, 0.2, 0.90, 1.8, 0.3, -1.2, 0.6, 0.6),
    )

    subsidy_max: float = 0.3

    carbon_quota_base: float = 500.0

    carbon_lambda1: float = 40.0

    carbon_lambda2: float = 80.0

    carbon_lambda3: float = 150.0

    carbon_L1: float = 2000.0

    carbon_L2: float = 5000.0

    mu_base: float = 0.8

    mu_pv_factor: float = 0.4

    mu_wt_factor: float = 0.2

    gta_precool_temp: float = 0.8

    gta_release_temp: float = 1.5

    # Shared battery energy storage system (BES)
    # Master-thesis standard case: BES is sized as a visible fast storage
    # resource, instead of being dominated by the EV fleet.
    bes_capacity: float = 1000.0

    bes_soc_min: float = 150.0

    bes_soc_max: float = 850.0

    bes_soc_init: float = 500.0

    bes_soc_ref: float = 500.0

    # BES 终端恢复容差（kWh）：终端 SOC 允许偏离 bes_soc_ref 的最大幅度。
    # 该容差同时进入 GSAOM 守卫的目标带与可行性判定，两侧口径同源。
    # 0 表示未启用：沿用全局 FeasibilityThresholds.bes_final_soc_dev 与守卫默认裕度。
    bes_recovery_tolerance: float = 0.0

    bes_p_max: float = 300.0

    eta_ch: float = 0.95

    eta_dis: float = 0.95

    # EV 充/放电效率（论文表 3-2 取 0.92/0.92）。与 BES 的 eta_ch/eta_dis 分开，
    # 使 EV 侧效率可独立做敏感性分析，且不再以字面量硬编码在物理模型里。
    ev_eta_ch: float = 0.92

    ev_eta_dis: float = 0.92

    # Multi-building HVAC and thermal model
    hvac_p_max: tuple = (85.0, 95.0, 75.0)

    temp_init: tuple = (25.2, 25.6, 24.9)

    temp_min_work: tuple = (23.0, 22.8, 23.0)

    temp_max_work: tuple = (26.0, 25.8, 26.2)

    temp_min_off: tuple = (21.5, 21.5, 21.5)

    temp_max_off: tuple = (28.0, 28.0, 28.0)

    thermal_a: tuple = (0.90, 0.88, 0.91)

    hvac_b: tuple = (0.032, 0.030, 0.034)

    # Additional grid-side penalties for robust/perturbation experiments.
    grid_peak_ref: float = 400.0

    # Safety layer / action projection parameters used by Ly-DDPG
    ly_safety_layer: bool = True

    # === HVAC schedule: (start_h, end_h, hvac_enabled, comfort_counted, hvac_min)
    hvac_schedule: tuple = (
        (0, 6, False, False, 0.00),   # deep night
        (6, 8, True,  False, 0.15),   # precool
        (8, 18, True,  True,  0.13),  # work
        (18, 20, True,  False, 0.06), # transition
        (20, 22, True,  False, 0.06), # cooldown
        (22, 24, False, False, 0.00), # night off
    )

    # Normalization scales
    cost_scale: float = 120.0

    comfort_scale: float = 1.0

    soc_scale: float = 45.0

    grid_scale: float = 300.0

    # Optional experiment labels/controls, filled dynamically.
    thermal_chi: float = -1.0

    # 观测维度：不由配置推导，由 framework.setup.make_env 按实际观测长度填写
    state_dim: int = 0

    action_dim: int = 9

    # === PCD-LyDDPG core switches ===
    safe_mode: str = "lite"

    carbon_load_core: bool = True

    carbon_tax_enabled: bool = False

    carbon_daily_quota: float = 12000.0

    carbon_quota_min_step: float = 0.0

    carbon_cost_scale: float = 120.0

    # === GSAOM: carbon remaining-budget final safety filter ===
    # This is a minimal final filter after the existing RPCD/GES marginal
    # coordinator. It does not replace HVAC/BES/EV recoverability guards; it
    # trims only nonessential flexible charging when the coordinated action would
    # spend the remaining daily carbon budget too quickly.
    gsaom_enabled: bool = True

    gsaom_carbon_guard_enabled: bool = True

    gsaom_carbon_guard_quota_relax: float = 1.00

    gsaom_carbon_guard_safety_margin: float = 0.0

    gsaom_carbon_guard_min_mu: float = 0.05

    gsaom_carbon_trim_ev_first: bool = True

    gsaom_carbon_trim_bes: bool = True

    # Diagnostic/optional strict mode.  Default False keeps the paper's main
    # carbon constraint as a horizon-level cumulative budget.  When True, the
    # carbon guard also enforces a linear cumulative carbon path at each step.
    gsaom_carbon_path_strict: bool = False

    # === GSAOM: EV next-departure recoverability final filter ===
    # This is placed after the GES marginal coordinator and before the carbon
    # guard. It does not replace the EV model; it only enforces that an EV type
    # can still reach its service target at the next plug-window departure.
    gsaom_ev_guard_enabled: bool = True

    gsaom_ev_guard_charge_margin_kwh: float = 0.0

    # === GSAOM: unified device recoverability filters ===
    # These complete the device-side GSAOM before the carbon remaining-budget
    # guard.  The order is EV -> BES -> HVAC -> Carbon.
    gsaom_bes_guard_enabled: bool = True

    gsaom_bes_guard_margin_kwh: float = 0.0

    gsaom_hvac_guard_enabled: bool = True

    gsaom_hvac_guard_use_interior: bool = True

    carbon_mu_low: float | None = None

    carbon_mu_high: float | None = None

    ev_core_objective: bool = True

    ev_reserve_margin: float = 0.05

    ev_hard_soc_margin: float = 0.03

    ev_v2g_ref_relax: float = 0.08

    # Optional explicit lower bound for EV V2G reference relaxation.
    # Keep 0.0 so experiment overrides such as ev_v2g_ref_relax=0.02 are honored.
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

    renewable_high_quantile: float = 0.70

    renewable_curtail_scale: float = 100.0

    # === GES / electric-carbon coupling core (v7) ===
    hvac_esoc_in_state: bool = True

    storage_carbon_init: float = 0.50

    renewable_carbon_intensity: float = 0.02

    renewable_intensity_blend: float = 0.25

    carbon_market_price: float = 50.0

    # === HVAC control (formerly hardcoded in park_env.step) ===
    hvac_min_ratio_work: float = 0.10

    hvac_min_work_extra: float = 0.07

    hvac_free_cooling_margin: float = 0.5

    # === EV safety & queue (formerly hardcoded) ===
    ev_price_reference: float = 0.38

    fwd_soc_gap_floor: float = 0.15

    c_terminal: float = 1.5

    c_safe: float = 3.0

    ev_deg_cost_dis: float = 0.12

    ev_deg_cost_ch: float = 0.03

    carbon_em_norm: float = 250.0

    # === recoverability-aware refinements ===
    # 1) Net-renewable adequacy: R in RPCD means renewable adequacy after
    #    baseline load, neutral HVAC demand and must-charge EV pressure, not raw PV/WT.
    rpcd_net_renewable_enabled: bool = True

    renewable_net_margin_tol: float = 0.05

    ev_must_charge_in_renewable_signal: bool = True

    hvac_base_in_renewable_signal: bool = True

    # 2) Soft terminal recoverability guards. These are not full safety mode;
    #    they only block actions that make terminal recovery physically impossible.
    bes_recoverability_lite: bool = True

    bes_recoverability_margin: float = 0.0

    ev_v2g_deadline_aware: bool = True

    # 3) Light grid-interaction regularization. Kept mild to avoid suppressing
    #    useful GES actions; it only discourages extreme import spikes/ramps.
    grid_peak_soft_ref: float = 1800.0

    # === constrained-allocation refinements ===
    # Separate mandatory service/recovery from flexible low-carbon/economic actions.
    ev_service_flex_split: bool = True

    ev_must_charge_priority: bool = True

    nonurgent_charge_budget_enabled: bool = True

    grid_import_envelope_enabled: bool = True

    grid_envelope_reserve: float = 0.0

    bes_peak_support_enabled: bool = True

    bes_peak_support_margin: float = 80.0

    # HVAC virtual storage is kept inside a comfort interior band, not on the
    # absolute comfort boundary.
    hvac_esoc_interior_guard: bool = True

    hvac_esoc_min_work: float = 0.20

    hvac_esoc_max_work: float = 0.72

    hvac_esoc_min_off: float = 0.12

    hvac_esoc_max_off: float = 0.82

    # === unified generalized-storage coordinator ===
    # Treat HVAC/BES/EV as three generalized storage resources.  The actor emits
    # intent; this soft coordinator allocates scarce/surplus power using queues
    # and RPCD electric-carbon signals, while the lower safety layer keeps only
    # physical feasibility.
    unified_ges_coord_enabled: bool = True

    unified_coord_strength: float = 0.65

    coord_hvac_enabled: bool = True

    coord_hvac_max_adjust_ratio: float = 0.22

    coord_hvac_keepaway_margin: float = 0.03

    coord_bes_first_trim: bool = True

    coord_add_surplus_charge_enabled: bool = True

    coord_surplus_charge_frac: float = 0.55

    ges_bes_recover_margin_frac: float = 0.0

    coord_qc_norm: float = 500.0

    coord_qt_norm: float = 20.0

    coord_qb_norm: float = 80.0

    coord_qev_norm: float = 80.0

    coord_ev_enabled: bool = True

    # /P1.2 marginal-value GES coordinator.  These weights are grouped by
    # physical/resource role rather than tuned for a single scenario.
    mv_action_bias: float = 0.35

    mv_balance_tolerance_kw: float = 5.0

    # Keep service safety, but avoid suppressing all V2G
    # whenever the *average* EV deadline queue is non-zero.  The global queue is
    # now a soft fleet-level budget scaler, while hard blocking is applied per
    # EV type by must-charge/recoverability pressure below.
    ev_v2g_global_q_cut: float = 0.78  # legacy alias; kept for old scripts/teacher

    ev_v2g_global_q_soft: float = 0.70

    ev_v2g_global_q_hard: float = 0.95

    ev_v2g_pressure_cut: float = 0.92  # legacy alias now used as hard type gate

    ev_v2g_pressure_soft: float = 0.65

    ev_v2g_pressure_hard: float = 0.92

    ev_v2g_soft_scale_power: float = 0.85

    # Opportunistic V2G budget floor.  This is not an all-day floor: it activates
    # only when price/carbon/scarcity value is high and EV service pressure is low.
    ev_v2g_opportunity_floor_enabled: bool = False

    ev_v2g_budget_floor_frac: float = 0.18

    # Anticipatory EV inventory preparation: when a high-value V2G window is
    # visible in the short lookahead, low-carbon/renewable charging gets extra
    # marginal value so the fleet has tradable energy later.
    ev_v2g_trade_reserve_enabled: bool = False

    ev_v2g_trade_reserve_frac: float = 0.08

    ev_v2g_lookahead_window: int = 6

    # After V2G discharge, add a light recovery-debt signal to future EV charging
    # marginal value.  This makes V2G a recoverable temporary loan rather than a
    # one-way service-risk action.
    ev_v2g_recovery_debt_enabled: bool = False

    ev_v2g_recovery_debt_decay: float = 0.98

    ev_v2g_recovery_debt_cap_frac: float = 0.15

    # === Conservative-ProfitV2G final patch ===
    # Use one physically interpretable EV-V2G net-profit signal instead of
    # stacking many normalized price/carbon/scarcity bonuses and service-cost
    # penalties.  All terms below are RMB/kWh before being normalized to a
    # coordinator score.
    conservative_profit_v2g_enabled: bool = True

    # ParamClean-ProfitV2G-R2:
    # Keep a single RMB/kWh V2G net-profit channel.  EV charging and EV V2G
    # are no longer compared through a pile of mixed-scale score terms.  Service
    # safety remains in the must-charge / pressure gates; economic V2G is opened
    # only when the net-profit signal is positive and the current slot is a high
    # value window.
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

    hvac_esoc_deadband: float = 0.045

    # P0 electric-carbon action coupling for BES.  Low-carbon stored energy is
    # preferentially released in high-carbon hours, while high-carbon charging is
    # softly suppressed unless renewable/low-price signals dominate.
    bes_carbon_aware_dispatch: bool = True

    bes_carbon_discharge_floor: float = 0.35

    bes_high_carbon_charge_floor: float = 0.45
