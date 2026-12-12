# -*- coding: utf-8 -*-
from __future__ import annotations

"""场景基线：五个基准场景的 overrides 及其无参包装。"""

from typing import Dict


def e1_medium_conflict_overrides(
    scenario_seed: int = 2024,
    carbon_quota: float = 11500.0,
) -> Dict:
    """Final E1 medium-conflict scene with C11500 carbon quota.

    Final protocol use:
    - E1/E2/E6/E6b/E7/E8/E9/E10/E11 inherit this scene.
    - scenario_seed defaults to 2024, matching the previously validated MediumConflict scene.
    - carbon_daily_quota defaults to 11500 to prioritize RPCD-LyDDPG feasibility.
    """
    return dict(
        config=f"E1_MediumConflict_s{scenario_seed}_C{int(carbon_quota)}",
        scenario_group="main_algorithm_comparison",
        scenario_name="e1_medium_conflict",
        scenario_seed=int(scenario_seed),

        base_load_scale=1.08,
        hot_day_delta=2.0,
        internal_gain_scale=1.10,

        # C11500 final EV fleet: mild deadline/service conflict, not G13 boundary.
        ev_types=(
            ("private", 105, 50, 7, 5, 0.67, 0.85, 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),
            ("taxi",     55, 60, 30, 20, 0.47, 0.90, 0.2, 0.90, 1.0, 0.5, -0.5, 0.5, 0.8),
            ("bus",      20, 200, 60, 40, 0.77, 0.92, 0.3, 0.92, 0.5, 2.0, -1.5, 0.3, 0.3),
            ("logistic", 28, 80, 22, 15, 0.57, 0.56, 0.2, 0.90, 1.8, 0.3, -1.2, 0.6, 0.6),
        ),
        ev_deadline_queue_gain=150.0,
        ev_deadline_cost_w=0.06,

        use_external_carbon_factor=True,
        external_mu_base=0.56,
        external_mu_min=0.36,
        external_mu_max=0.84,
        ec_price_carbon_weight=1.0,
        carbon_daily_quota=float(carbon_quota),
        carbon_quota_min_step=120.0,

        grid_peak_core_w=0.55,
        grid_ramp_core_w=0.08,
        grid_contract_cap=2000.0,
        late_window_grid_cap=1700.0,
    )


def normal_base_overrides(scenario_seed: int = 2024) -> Dict:
    """Final normal / nominal base scene.

    Final protocol use:
    - A-series experiments.
    - E3/E4/E5 normal-base experiments.
    """
    return dict(
        config=f"G0_NormalBase_s{scenario_seed}",
        scenario_group="normal_base",
        scenario_name="normal",
        scenario_seed=int(scenario_seed),
        base_load_scale=1.0,
        hot_day_delta=0.0,
        internal_gain_scale=1.0,
        pv_peak_kw=1000.0,
        wt_rated=400.0,
        grid_contract_cap=2200.0,
        late_window_grid_cap=1900.0,
        use_external_carbon_factor=True,
        external_mu_base=0.52,
        external_mu_min=0.35,
        external_mu_max=0.75,
        ec_price_carbon_weight=1.0,
        carbon_daily_quota=12000.0,
        carbon_quota_min_step=0.0,
        bes_capacity=1000.0,
        bes_soc_min=150.0,
        bes_soc_max=850.0,
        bes_soc_init=500.0,
        bes_soc_ref=500.0,
        bes_p_max=300.0,
        ev_enabled=True,
        ev_deadline_cost_w=0.04,
        ev_deadline_queue_eps=0.0015,
        ev_deadline_queue_gain=125.0,
        ev_deadline_queue_decay=0.68,
        safe_mode="lite",
        carbon_load_core=True,
        carbon_tax_enabled=False,
        hvac_esoc_in_state=True,
        marginal_ges_coord_enabled=True,
    )


def e4_bounded_base_overrides(scenario_seed: int = 2024) -> Dict:
    """Normal-base E4 bounded-robustness scene with active but feasible carbon quota.

    E4 is not a pressure-boundary test.  The quota is tightened from the loose
    normal-base value (12000) to 8800 so carbon is non-redundant, but the
    single-factor perturbation specs below still raise the quota when the
    physical demand/source condition changes.  This keeps E4 in the
    within-bound robust-feasible regime; E5 is responsible for crossing the
    pressure boundary.
    """
    d = normal_base_overrides(scenario_seed=scenario_seed)
    d.update(
        config=f"E4_BoundedRobust_Normal_s{scenario_seed}_C8800",
        scenario_group="bounded_robustness_base",
        scenario_name="normal_bounded_robustness",
        carbon_daily_quota=8800.0,
    )
    return d


def e3_generalization_train_base_overrides(scenario_seed: int = 2024) -> Dict:
    """Training/validation base for E3 generalization with active carbon quota.

    E3 final scenario evaluation already uses scenario-specific carbon quotas.
    This base fixes the checkpoint-selection/logging issue: the training
    checkpoint validation should not remain on the loose normal-base C12000
    quota, otherwise checkpoint logs still show CarbonExcess around -3000 and
    carbon is almost inactive during selection.
    """
    d = normal_base_overrides(scenario_seed=scenario_seed)
    d.update(
        config=f"E3_GeneralizationTrain_G0_s{scenario_seed}_C8800",
        scenario_group="generalization_train_base",
        scenario_name="normal_generalization_train",
        carbon_daily_quota=8800.0,
    )
    return d


def e5_pressure_train_base_overrides(scenario_seed: int = 2024) -> Dict:
    """Nominal active-carbon training base for E5 pressure-boundary testing.

    E5 should identify the pressure boundary of the final controller from a
    non-redundant nominal carbon budget, not from the old loose C12000 base.
    """
    d = normal_base_overrides(scenario_seed=scenario_seed)
    d.update(
        config=f"E5_PressureTrain_CP0_s{scenario_seed}_C8800",
        scenario_group="pressure_train_base",
        scenario_name="normal_pressure_train",
        carbon_daily_quota=8800.0,
    )
    return d


def scene_normal():
    """正常基准场景：s2024，碳配额 12000。"""
    return normal_base_overrides(scenario_seed=2024)


def scene_conflict():
    """中等冲突场景：s2024，碳配额 11500（E1/E2/E6/E9–E12 用）。"""
    return e1_medium_conflict_overrides(scenario_seed=2024, carbon_quota=11500.0)


def scene_generalization():
    """E3 泛化训练基准。"""
    return e3_generalization_train_base_overrides(2024)


def scene_robustness():
    """E4 鲁棒性训练基准。"""
    return e4_bounded_base_overrides(2024)


def scene_pressure():
    """E5 压力边界训练基准。"""
    return e5_pressure_train_base_overrides(2024)
