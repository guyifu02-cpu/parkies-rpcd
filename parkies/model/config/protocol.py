# -*- coding: utf-8 -*-
from __future__ import annotations

"""实验协议参数：种子、回合、检查点、评测节奏。"""

from dataclasses import dataclass


@dataclass
class ProtocolCfg:
    """实验协议参数（种子、回合、检查点、评测节奏）。"""

    seed: int = 0

    # Randomness is disentangled: seed controls training/exploration; scenario_seed
    # controls weather, wind and demand profiles.  This makes multi-seed stability
    # a training-stability test rather than a different-day test.
    scenario_seed: int | None = 2026

    # 场景扰动和资源消融。算法超参由各 agent 的 Config 持有。
    exp_source_noise: bool = False
    exp_base_noise: bool = False
    exp_carbon_up: bool = False
    exp_carbon_noise: bool = False
    exp_hot_day: bool = False
    exp_load_up: bool = False
    exp_source_down: bool = False
    exp_price_noise: bool = False
    exp_fixed_carbon_factor: bool = False
    exp_flat_price: bool = False
    exp_ev_mobility_stress: bool = False
    exp_bes_flexible: bool = True
    exp_ev_flexible: bool = True
    exp_hvac_flexible: bool = True
    exp_v2g_enabled: bool = True
    exp_price_shift_hours: int = 0
    exp_stress_level: float = 0.0
    exp_price_scale: float = 1.0
    ev_mileage_sigma: float = 0.0
    hvac_pref_sigma: float = 0.0
    behavior_seed: int | None = None
    baseline_keep_long_term_projector: bool = False
