# -*- coding: utf-8 -*-
"""实验框架：配置合成（方法档位 + 实验覆盖）与环境构建。"""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from parkies.model.config import CampusConfig, DEFAULTS, FIELD_DOMAIN, DOMAINS
from parkies.model.env import ParkIESEnv
from parkies.model.config.meta import DERIVED
from parkies.model.config.constants import CONSTANT_FIELDS

# 只列与物理模型默认值不同的论文协议。先合并实验覆盖，再锁定对照方法。
_PAPER = dict(
    ev_enabled=True, carbon_synergy_w=0., ev_carbon_quota_rate=0.,
    ev_dissat_w=0., ev_recover_cost_w=0., ev_service_cost_w=0., ev_asym_pen_w=0.,
    ev_opp_cost_w=0., ev_deadline_cost_w=.04, ev_deadline_queue_eps=.0015,
    ev_deadline_queue_gain=125., ev_deadline_queue_decay=.68,
    queue_drift_ev_scale=.75, queue_drift_carbon_scale=.7, queue_drift_bes_scale=.45,
    V_medium=.9, V_slow=4.,
)

# 普通 DRL 只使用物理状态和即时目标，不继承所提方法的协调与长期投影。
_BASELINE = dict(
    marginal_ges_coord_enabled=False, unified_ges_coord_enabled=False,
    aggregate_resource_action=False, include_subsidy_action=False,
    long_term_service_projector=False, ev_deadline_recoverability_guard=False,
    ev_v2g_deadline_aware=False, bes_recoverability_guard=False, bes_recoverability_lite=False,
    hvac_esoc_interior_guard=False, baseline_basic_state=True, baseline_strict_physical_only=True,
    baseline_disable_comfort_projection=True, baseline_direct_physical_hvac_action=True,
    baseline_reward_mode="instant_control_with_ev_user_service", baseline_disable_ev_asym_pen=True,
    baseline_disable_ev_terminal_penalty=True, baseline_disable_ev_safety_reward=True,
    baseline_ev_v2g_surplus_margin_frac=0., baseline_disable_reward_shaping=True,
    ev_core_objective=False, ev_deadline_cost_w=0., ev_recover_cost_w=0., ev_service_cost_w=0.,
    ev_dissat_w=0., ev_opp_cost_w=0., ev_deadline_queue_gain=0., ev_deadline_queue_eps=0.,
    ev_deadline_queue_decay=0.,
)

# Only explicitly supported optional keys may cross the experiment boundary.
_LABELS = frozenset({
    "config", "scenario_group", "sensitivity_family", "sensitivity_target",
    "sensitivity_parameter", "sensitivity_factor",
})
_MODEL_OPTIONS = frozenset({
    "carbon_hourly_quota", "carbon_price_high", "carbon_price_low", "ev_asym_pen_w",
    "ev_core_asym_keep", "ev_core_dissat_keep", "ev_core_opp_keep", "ev_core_recover_keep",
    "ev_core_service_keep", "ev_teacher_v2g_margin",
    "ev_v2g_recover_margin_effective",
    "wt_cut_in", "wt_cut_out", "wt_rated_wind",
})
_AGENT_OPTIONS = frozenset({
    "exp_batch_size", "exp_gamma", "exp_learning_rate", "exp_noise_decay",
    "exp_noise_std_init", "exp_noise_std_min",
    "safe_bc_enabled", "safe_bc_lambda", "safe_bc_start_ep", "safe_bc_warmup_steps",
})
_OPTIONAL_KEYS = _LABELS | _MODEL_OPTIONS | _AGENT_OPTIONS


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _flatten(overrides, allow_constants):
    """两种参数写法共用同一套重复、归属、派生字段和常量检查。"""
    flat = {}
    for name, value in (overrides or {}).items():
        # 旧版恢复裕度仅在边界转换，资源层只读取一个值。
        if name == "ev_v2g_recover_margin_default_unlocked":
            name = "ev_v2g_recover_margin_effective"
        if name in DOMAINS:
            if not isinstance(value, dict):
                raise ValueError(f"Expected a mapping for {name}")
            for field, item in value.items():
                if FIELD_DOMAIN.get(field) != name or field in flat:
                    raise ValueError(f"Unknown or duplicate field {name}.{field}")
                flat[field] = item
        elif name in flat:
            raise ValueError(f"Duplicate field {name}")
        else:
            flat[name] = value
    if "horizon" not in flat and flat.get("dt") in (1., .25):
        flat["horizon"] = round(24 / flat["dt"])
    invalid = (flat.keys() - DEFAULTS.keys() - _OPTIONAL_KEYS) | (flat.keys() & set(DERIVED))
    if invalid:
        raise ValueError(f"未知或派生的配置字段 {sorted(invalid)}")
    frozen = flat.keys() & CONSTANT_FIELDS
    if frozen and not allow_constants:
        raise ValueError(f"以下字段是模型常量，不能通过 overrides 覆盖：{sorted(frozen)}（见 docs/模型常数表.md）")
    return flat


def make_cfg(
    seed: int,
    lyapunov_enabled: bool = True,
    ly_safety_layer: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
    allow_constant_overrides: bool = False,
) -> CampusConfig:
    """只构造一次 CampusConfig，未覆盖的值由各配置域提供。"""
    values = dict(_PAPER, seed=seed, lyapunov_enabled=bool(lyapunov_enabled),
                  ly_safety_layer=bool(ly_safety_layer))
    values.update(_flatten(overrides, allow_constant_overrides))
    # 对照方法不能被场景参数隐式升级为学习协调策略。
    if not lyapunov_enabled and values["lyapunov_enabled"]:
        raise ValueError("Cannot enable lyapunov_enabled on a baseline")
    # 以合并后的开关选择方法，避免关闭队列后仍使用聚合预算接口。
    if not values["lyapunov_enabled"]:
        values.update(_BASELINE)
    extras = {key: values.pop(key) for key in _OPTIONAL_KEYS.intersection(values)}
    cfg = CampusConfig(**values)
    for key, value in extras.items():
        setattr(cfg, key, value)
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
    cfg.state_dim = len(env.reset())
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
        if bool(cfg.exp_flat_price) and "price" in data:
            data["price"] = np.full_like(data["price"], float(np.mean(data["price"])))
        if bool(cfg.exp_load_up) and "base" in data:
            lv = float(cfg.exp_stress_level)
            data["base"] = data["base"] * (1.0 + lv)
        if bool(cfg.exp_hot_day) and "tout" in data:
            lv = float(cfg.exp_stress_level)
            data["tout"] = data["tout"] + 8.0 * lv
        if bool(cfg.exp_source_down):
            lv = float(cfg.exp_stress_level)
            if "pv" in data:
                data["pv"] = data["pv"] * (1.0 - lv)
            if hasattr(env, "wt_power"):
                env.wt_power = np.asarray(env.wt_power) * (1.0 - lv)
    if bool(cfg.exp_fixed_carbon_factor) and hasattr(env, "mu_grid_profile"):
        env.mu_grid_profile = np.full_like(env.mu_grid_profile, float(np.mean(env.mu_grid_profile)))
    if bool(cfg.exp_carbon_up) and hasattr(env, "mu_grid_profile"):
        lv = float(cfg.exp_stress_level)
        env.mu_grid_profile = np.asarray(env.mu_grid_profile) * (1.0 + lv)
    if bool(cfg.exp_carbon_noise) and hasattr(env, "mu_grid_profile"):
        lv = float(cfg.exp_stress_level)
        rng = np.random.default_rng(int(cfg.seed) + 919)
        env.mu_grid_profile = np.asarray(env.mu_grid_profile) * (1.0 + rng.normal(0.0, lv, size=len(env.mu_grid_profile)))
        env.mu_grid_profile = np.clip(env.mu_grid_profile, 0.05, 1.5)

    # Robustness/generalization modifiers for RPCD input streams.
    if isinstance(data, dict):
        if "price" in data and cfg.exp_price_scale != 1.0:
            data["price"] = np.asarray(data["price"], dtype=float) * float(cfg.exp_price_scale)
        if "price" in data and bool(cfg.exp_price_noise):
            lv = float(cfg.exp_stress_level)
            rng = np.random.default_rng(int(cfg.seed) + 202)
            data["price"] = np.asarray(data["price"], dtype=float) * (1.0 + rng.normal(0.0, lv, size=len(data["price"])))
            data["price"] = np.clip(data["price"], 0.05, None)
        if "price" in data and int(cfg.exp_price_shift_hours or 0) != 0:
            data["price"] = np.roll(np.asarray(data["price"], dtype=float), round(cfg.exp_price_shift_hours / cfg.dt))
        if bool(cfg.exp_source_noise):
            lv = float(cfg.exp_stress_level)
            rng = np.random.default_rng(int(cfg.seed) + 303)
            if "pv" in data:
                data["pv"] = np.clip(np.asarray(data["pv"], dtype=float) * (1.0 + rng.normal(0.0, lv, size=len(data["pv"]))), 0.0, None)
            if hasattr(env, "wt_power"):
                env.wt_power = np.clip(np.asarray(env.wt_power, dtype=float) * (1.0 + rng.normal(0.0, lv, size=len(env.wt_power))), 0.0, None)
        if "base" in data and bool(cfg.exp_base_noise):
            lv = float(cfg.exp_stress_level)
            rng = np.random.default_rng(int(cfg.seed) + 404)
            base = np.asarray(data["base"], dtype=float)
            data["base"] = np.clip(base * (1.0 + rng.normal(0.0, lv, size=base.shape)), 0.0, None)

    if cfg.exp_ev_mobility_stress and cfg.ev_types == DEFAULTS["ev_types"]:
        # E4 supplies its own stressed fleet. Apply the generic reduction only to the default fleet.
        lv = float(cfg.exp_stress_level)
        scale = max(0.0, 1.0 - 0.35 * lv)
        env.ev.soc_init = np.maximum(env.ev.soc_min, np.asarray(env.ev.soc_init) * scale).tolist()
    return env
