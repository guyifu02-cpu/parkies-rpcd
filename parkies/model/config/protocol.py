"""实验协议与场景配置。"""
from __future__ import annotations

from dataclasses import dataclass


def queue_coefficients(decay, dt):
    """把小时递推 q' = decay*q + arrival 转为等效的恒定输入子步。"""
    if dt == 1:
        return float(decay), 1.0
    step_decay = float(decay) ** dt
    return step_decay, dt if decay == 1 else (1 - step_decay) / (1 - decay)


@dataclass(slots=True)
class ExperimentConfig:
    """时域、种子、消融和对照协议。"""

    def forecast_stop(self, t: int) -> int:
        """日内窗口含当前时段，返回切片右端点。小时基线保留原有信息范围。"""
        return self.horizon if self.dt == 1.0 else min(t + round(4 / self.dt), self.horizon)

    horizon: int = 24
    dt: float = 1.0
    scenario_name: str = "normal"
    aggregate_resource_action: bool = True
    baseline_basic_state: bool = False
    baseline_drop_rpcd_state: bool = True
    baseline_strict_physical_only: bool = False
    baseline_hvac_neutral_start: bool = True
    baseline_disable_comfort_projection: bool = False
    baseline_direct_physical_hvac_action: bool = False
    baseline_disable_ev_asym_pen: bool = False
    baseline_disable_hvac_interior_guard: bool = True
    state_dim: int = 0
    action_dim: int = 9
    baseline_disable_reward_shaping: bool = True
    baseline_disable_ev_terminal_penalty: bool = False
    baseline_disable_ev_safety_reward: bool = True
    baseline_disable_bes_terminal_penalty: bool = True
    late_window_grid_cap: float = 1900.0
    seed: int = 0
    scenario_seed: int | None = 2026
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
    behavior_seed: int | None = None
    baseline_keep_long_term_projector: bool = False
