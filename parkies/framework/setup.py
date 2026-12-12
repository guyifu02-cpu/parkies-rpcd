# -*- coding: utf-8 -*-
"""实验框架：配置合成（方法档位 + 实验覆盖）与环境构建。"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from parkies.model.config import CampusConfig
from parkies.model.env import ParkIESEnv
from parkies.core.diagnostics import note_failure
from parkies.model.config.constants import CONSTANT_FIELDS

FINAL_BASE_OVERRIDES = dict(
    ev_enabled=True,
    include_subsidy_action=False,
    pv_peak_kw=1000.0,
    wt_rated=400.0,
    grid_contract_cap=2200.0,
    late_window_grid_cap=1900.0,
    bes_capacity=1000.0,
    bes_soc_min=150.0,
    bes_soc_max=850.0,
    bes_soc_init=500.0,
    bes_soc_ref=500.0,
    bes_p_max=300.0,
    safe_mode="lite",
    carbon_load_core=True,
    carbon_tax_enabled=False,
    carbon_synergy_w=0.0,
    ev_carbon_quota_rate=0.0,
    carbon_daily_quota=12000.0,
    carbon_cost_scale=None,  # patched in make_cfg after cfg.cost_scale exists
    carbon_mu_low=None,
    carbon_mu_high=None,
    carbon_queue_decay=1.0,
    use_grid_queue_in_core=False,
    hvac_esoc_in_state=True,
    storage_carbon_init=0.50,
    renewable_carbon_intensity=0.02,
    renewable_intensity_blend=0.25,
    carbon_market_price=50.0,
    ec_price_carbon_weight=1.0,
    use_external_carbon_factor=True,
    ev_core_objective=True,
    ev_queue_arrival_base=0.0,
    ev_dissat_w=0.0,
    ev_recover_cost_w=0.0,
    ev_service_cost_w=0.0,
    ev_asym_pen_w=0.0,
    ev_opp_cost_w=0.0,
    ev_deadline_cost_w=0.04,
    ev_deadline_queue_eps=0.0015,
    ev_deadline_queue_gain=125.0,
    ev_deadline_queue_decay=0.68,
    ev_reserve_margin=0.05,
    ev_hard_soc_margin=0.03,
    ev_v2g_ref_relax=0.08,
    conservative_profit_v2g_enabled=True,
    param_clean_profit_v2g_enabled=True,
    ev_v2g_opportunity_floor_enabled=False,
    ev_v2g_trade_reserve_enabled=False,
    ev_v2g_recovery_debt_enabled=False,
    ev_deg_cost_dis=0.12,
    ev_deg_cost_ch=0.03,
    v2g_profit_margin=0.02,
    v2g_profit_score_scale=0.20,
    v2g_service_risk_cost_w=0.06,
    v2g_queue_risk_cost_w=0.02,
    v2g_profit_budget_frac=0.10,
    v2g_profit_budget_cap_frac=0.12,
    v2g_independent_candidate_enabled=True,
    v2g_requires_high_value_window=True,
    ev_flex_clean_value_enabled=True,
    ev_service_flex_split=True,
    ev_must_charge_priority=True,
    nonurgent_charge_budget_enabled=True,
    grid_import_envelope_enabled=True,
    bes_peak_support_enabled=True,
    queue_drift_ev_scale=0.75,
    queue_drift_carbon_scale=0.7,
    queue_drift_bes_scale=0.45,
    V_medium=0.9,
    V_slow=4.0,
    V_fast=0.2,
    renewable_curtail_penalty=0.80,
    renewable_curtail_scale=100.0,
    renewable_charge_weight=0.40,
    renewable_discharge_weight=0.18,
    grid_peak_core_w=0.35,
    grid_ramp_core_w=0.05,
    hvac_esoc_interior_guard=True,
    gta_precool_temp=0.8,
    gta_release_temp=1.5,
)

_HERE = Path(__file__).resolve().parent

_PROJECT_ROOT = _HERE.parent

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_cfg(
    seed: int,
    lyapunov_enabled: bool = True,
    ly_safety_layer: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
    allow_constant_overrides: bool = False,
) -> CampusConfig:
    """合成完整配置对象。

    输入：seed 与实验 overrides（含 lyapunov/safety 开关）
    结构：
    1. ModelCfg（物理参数）+ RLCfg（算法参数）
    2. 应用 overrides（含场景修饰 _apply_env_experiment_modifiers）
    3. 组装 CampusConfig 并做一致性校验
    输出：CampusConfig

    """
    cfg = CampusConfig(n_buildings=10, n_clusters=3, seed=seed)
    for k, v in FINAL_BASE_OVERRIDES.items():
        # Keep behavior: carbon_cost_scale follows cfg.cost_scale.
        if k == "carbon_cost_scale" and v is None:
            v = cfg.cost_scale
        setattr(cfg, k, v)
    cfg.lyapunov_enabled = bool(lyapunov_enabled)
    cfg.ly_safety_layer = bool(ly_safety_layer)
    # Baseline isolation: proposed RPCD-LyDDPG uses the marginal GES
    # coordinator; raw DDPG/TD3/SAC baselines bypass it.  E1-refactor: baselines
    # no longer inherit long-term service projectors (EV deadline must-charge,
    # deadline-aware V2G floor, BES terminal recoverability floor, HVAC ESOC
    # interior guard).  They retain hard physical feasibility through the plant
    # model and raw aggregate mapping, which is the fair comparison for a
    # Lyapunov long-term-constraint method.
    if not bool(lyapunov_enabled):
        cfg.marginal_ges_coord_enabled = False
        cfg.unified_ges_coord_enabled = False
        cfg.aggregate_resource_action = False
        cfg.include_subsidy_action = False
        cfg.long_term_service_projector = False
        cfg.ev_deadline_recoverability_guard = False
        cfg.ev_v2g_deadline_aware = False
        cfg.bes_recoverability_guard = False
        cfg.bes_recoverability_lite = False
        cfg.hvac_esoc_interior_guard = False
        # Keep baselines as raw actor + physical safety only.  These flags are
        # disabled for audit clarity even though the raw-safety path does not call
        # the proposed marginal coordinator.
        cfg.conservative_profit_v2g_enabled = False
        cfg.param_clean_profit_v2g_enabled = False
        cfg.v2g_independent_candidate_enabled = False
    else:
        cfg.marginal_ges_coord_enabled = True
        cfg.unified_ges_coord_enabled = True
        cfg.long_term_service_projector = True
        cfg.ev_deadline_recoverability_guard = True
        cfg.bes_recoverability_guard = True
        # LyDDPG stability lock: keep the proposed method's original learning
        # protocol here.  Baseline-reward refactors must not silently change
        # carbon queue warm-start, carbon margin, teacher mixing, BC strength,
        # or exploration noise for RPCD-LyDDPG.
    if overrides:
        # 模型常量是物理/规模/协议固定值（见 docs/模型常数表.md），不是旋钮。
        # 覆盖它们属于"以为在调参、实际改了物理常数"，直接拒绝。
        _frozen = [] if allow_constant_overrides else sorted(set(overrides) & CONSTANT_FIELDS)
        if _frozen:
            raise ValueError(
                "以下字段是模型常量，不能通过 overrides 覆盖："
                f"{_frozen}（见 docs/模型常数表.md）"
            )
        for k, v in overrides.items():
            setattr(cfg, k, v)
    # Enforce the baseline fair-comparison protocol after experiment overrides,
    # unless a script explicitly asks for the old protected baseline by setting
    # baseline_keep_long_term_projector=True.
    if (not bool(lyapunov_enabled)) and (not bool(getattr(cfg, "baseline_keep_long_term_projector", False))):
        # Strict baseline isolation: DDPG/TD3/SAC keep the same physical plant
        # and the same hard action clipping, but receive no proposed
        # Lyapunov/RPCD/long-term-service mechanisms.  This block is applied
        # *after* experiment overrides so E1/E2/E8 cannot accidentally turn the
        # proposed mechanism back on for baselines.
        cfg.marginal_ges_coord_enabled = False
        cfg.unified_ges_coord_enabled = False
        # Baselines use the conventional direct physical action space rather
        # than the proposed 6D generalized-storage aggregate action interface.
        cfg.aggregate_resource_action = False
        cfg.include_subsidy_action = False
        cfg.long_term_service_projector = False
        cfg.ev_deadline_recoverability_guard = False
        cfg.ev_v2g_deadline_aware = False
        cfg.bes_recoverability_guard = False
        cfg.bes_recoverability_lite = False
        if bool(cfg.baseline_disable_hvac_interior_guard):
            cfg.hvac_esoc_interior_guard = False

        # No RPCD/Lyapunov/queue/recoverability state for ordinary DRL
        # baselines.  ParkIESEnv._state() reads these flags and returns a
        # basic physical state vector.
        cfg.baseline_basic_state = True
        cfg.baseline_drop_queue_state = True
        cfg.baseline_drop_rpcd_state = True
        cfg.baseline_strict_physical_only = True
        # Baselines do not inherit the expert comfort-neutral HVAC controller;
        # they start from the physical minimum HVAC ratio and the actor learns
        # HVAC regulation subject only to physical clipping.
        cfg.baseline_hvac_neutral_start = False
        cfg.baseline_disable_comfort_projection = True
        cfg.baseline_direct_physical_hvac_action = True

        # Baseline reward protocol: ordinary DDPG/TD3/SAC are not goal-free,
        # but their objective is instantaneous control only.  EV deadline, BES
        # terminal recovery, carbon quota, and cumulative comfort are kept as
        # post-hoc long-term constraints instead of fixed reward penalties.
        cfg.baseline_reward_mode = "instant_control_with_ev_user_service"
        cfg.baseline_disable_ev_asym_pen = True
        cfg.baseline_disable_ev_terminal_penalty = True
        cfg.baseline_disable_ev_safety_reward = True
        cfg.baseline_disable_bes_terminal_penalty = True
        cfg.baseline_instant_carbon_w = float(cfg.baseline_instant_carbon_w)
        cfg.baseline_instant_comfort_w = float(cfg.baseline_instant_comfort_w)
        cfg.baseline_bes_mid_soc_w = 0.0
        # Conventional fixed-reward EV-DRL target: below user target => charge;
        # above user target with high current value => V2G.  No deadline queue,
        # no future recoverability, no terminal EVGap penalty.
        cfg.baseline_ev_user_service_w = float(cfg.baseline_ev_user_service_w)
        cfg.baseline_ev_user_service_linear_w = float(cfg.baseline_ev_user_service_linear_w)
        cfg.baseline_ev_user_service_power_w = float(cfg.baseline_ev_user_service_power_w)
        cfg.baseline_ev_action_tracking_w = float(cfg.baseline_ev_action_tracking_w)
        cfg.baseline_ev_low_value_charge_credit_w = 0.0
        cfg.baseline_ev_high_value_charge_penalty_w = 0.0
        cfg.baseline_ev_v2g_service_w = float(cfg.baseline_ev_v2g_service_w)
        cfg.baseline_ev_v2g_action_tracking_w = float(cfg.baseline_ev_v2g_action_tracking_w)
        cfg.baseline_ev_v2g_surplus_margin_frac = 0.0
        cfg.baseline_ev_v2g_min_value = 0.0

        # Remove queue-shaped service/recoverability reward terms.  Baselines
        # are still evaluated by the same post-hoc safe-RL metrics, but their
        # training objective does not use the proposed long-horizon signals.
        cfg.baseline_disable_reward_shaping = True
        cfg.ev_core_objective = False
        cfg.ev_deadline_cost_w = 0.0
        cfg.ev_recover_cost_w = 0.0
        cfg.ev_service_cost_w = 0.0
        cfg.ev_dissat_w = 0.0
        cfg.ev_opp_cost_w = 0.0
        cfg.ev_deadline_queue_gain = 0.0
        cfg.ev_deadline_queue_eps = 0.0
        cfg.ev_deadline_queue_decay = 0.0
        cfg.v2g_service_risk_cost_w = 0.0
        cfg.v2g_queue_risk_cost_w = 0.0
        cfg.ev_flex_service_q_w_clean = 0.0
        cfg.ev_flex_service_pressure_w_clean = 0.0
    # Recompute derived fields after all experiment overrides.
    if hasattr(cfg, "__post_init__"):
        cfg.__post_init__()
    return cfg

def make_env(
    seed: int,
    lyapunov_enabled: bool = True,
    ly_safety_layer: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
    allow_constant_overrides: bool = False,
) -> Tuple[CampusConfig, ParkIESEnv]:
    cfg = make_cfg(seed, lyapunov_enabled, ly_safety_layer, overrides,
                   allow_constant_overrides=allow_constant_overrides)
    env = ParkIESEnv(cfg)
    env = _apply_env_experiment_modifiers(env)
    # Synchronize cfg.state_dim with the actual environment state.  Some EV-on
    # stage overrides add diagnostic state features after dataclass __post_init__.
    try:
        cfg.state_dim = int(len(env.reset()))
    except Exception:
        note_failure(None, "framework.setup.make_env")
        pass
    return cfg, env

def _apply_env_experiment_modifiers(env: ParkIESEnv) -> ParkIESEnv:
    """Apply scenario/signal modifiers that are intentionally outside the config package.

    These switches are used only by the paper experiments.  They let ablation
    scripts remove price/carbon/RPCD information or impose source-load-carbon-EV
    stress without editing the main environment/reward code.
    """
    cfg = env.cfg
    data = getattr(env, "data", None)
    if isinstance(data, dict):
        if bool(getattr(cfg, "exp_flat_price", False)) and "price" in data:
            data["price"] = np.full_like(data["price"], float(np.mean(data["price"])))
        if bool(getattr(cfg, "exp_load_up", False)) and "base" in data:
            lv = float(getattr(cfg, "exp_stress_level", 0.0))
            data["base"] = data["base"] * (1.0 + lv)
        if bool(getattr(cfg, "exp_hot_day", False)) and "tout" in data:
            lv = float(getattr(cfg, "exp_stress_level", 0.0))
            data["tout"] = data["tout"] + 8.0 * lv
        if bool(getattr(cfg, "exp_source_down", False)):
            lv = float(getattr(cfg, "exp_stress_level", 0.0))
            if "pv" in data:
                data["pv"] = data["pv"] * (1.0 - lv)
            if hasattr(env, "wt_power"):
                env.wt_power = np.asarray(env.wt_power) * (1.0 - lv)
    if bool(getattr(cfg, "exp_fixed_carbon_factor", False)) and hasattr(env, "mu_grid_profile"):
        env.mu_grid_profile = np.full_like(env.mu_grid_profile, float(np.mean(env.mu_grid_profile)))
    if bool(getattr(cfg, "exp_carbon_up", False)) and hasattr(env, "mu_grid_profile"):
        lv = float(getattr(cfg, "exp_stress_level", 0.0))
        env.mu_grid_profile = np.asarray(env.mu_grid_profile) * (1.0 + lv)
    if bool(getattr(cfg, "exp_carbon_noise", False)) and hasattr(env, "mu_grid_profile"):
        lv = float(getattr(cfg, "exp_stress_level", 0.0))
        rng = np.random.default_rng(int(cfg.seed) + 919)
        env.mu_grid_profile = np.asarray(env.mu_grid_profile) * (1.0 + rng.normal(0.0, lv, size=len(env.mu_grid_profile)))
        env.mu_grid_profile = np.clip(env.mu_grid_profile, 0.05, 1.5)

    # Robustness/generalization modifiers for RPCD input streams.
    if isinstance(data, dict):
        if "price" in data and getattr(cfg, "exp_price_scale", None) is not None:
            data["price"] = np.asarray(data["price"], dtype=float) * float(getattr(cfg, "exp_price_scale"))
        if "price" in data and bool(getattr(cfg, "exp_price_noise", False)):
            lv = float(getattr(cfg, "exp_stress_level", 0.0))
            rng = np.random.default_rng(int(cfg.seed) + 202)
            data["price"] = np.asarray(data["price"], dtype=float) * (1.0 + rng.normal(0.0, lv, size=len(data["price"])))
            data["price"] = np.clip(data["price"], 0.05, None)
        if "price" in data and int(getattr(cfg, "exp_price_shift_hours", 0) or 0) != 0:
            data["price"] = np.roll(np.asarray(data["price"], dtype=float), int(getattr(cfg, "exp_price_shift_hours")))
        if bool(getattr(cfg, "exp_source_noise", False)):
            lv = float(getattr(cfg, "exp_stress_level", 0.0))
            rng = np.random.default_rng(int(cfg.seed) + 303)
            if "pv" in data:
                data["pv"] = np.clip(np.asarray(data["pv"], dtype=float) * (1.0 + rng.normal(0.0, lv, size=len(data["pv"]))), 0.0, None)
            if hasattr(env, "wt_power"):
                env.wt_power = np.clip(np.asarray(env.wt_power, dtype=float) * (1.0 + rng.normal(0.0, lv, size=len(env.wt_power))), 0.0, None)
        if "base" in data and bool(getattr(cfg, "exp_base_noise", False)):
            lv = float(getattr(cfg, "exp_stress_level", 0.0))
            rng = np.random.default_rng(int(cfg.seed) + 404)
            base = np.asarray(data["base"], dtype=float)
            data["base"] = np.clip(base * (1.0 + rng.normal(0.0, lv, size=base.shape)), 0.0, None)

    if bool(getattr(cfg, "exp_ev_mobility_stress", False)) and hasattr(env, "ev"):
        # Stress the existing EV model without changing env internals: reduce initial SOC.
        lv = float(getattr(cfg, "exp_stress_level", 0.0))
        if hasattr(env, "soc_ev"):
            env.soc_ev = np.asarray(env.soc_ev, dtype=float) * max(0.0, 1.0 - 0.35 * lv)
    return env
