# -*- coding: utf-8 -*-
from __future__ import annotations

"""HVAC 虚拟储能变体（A1）。"""

from parkies.framework.cases import as_cases
from dataclasses import dataclass
import numpy as np
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class HVACVariant:
    group: str
    config: str
    description: str
    overrides: Dict[str, Any]
    ly_safety_layer: bool = True


def _tuple10(v: float):
    """标量 → 10 维元组（HVAC 分楼栋参数）。"""
    return (float(v),) * 10


def _comfort_bounds(work_min: float, work_max: float, off_min: float = 21.5, off_max: float = 28.0) -> Dict[str, Any]:
    return dict(
        temp_min_work=_tuple10(work_min),
        temp_max_work=_tuple10(work_max),
        temp_min_off=_tuple10(off_min),
        temp_max_off=_tuple10(off_max),
    )


def _thermal_tuple(vals: Sequence[float], n: int = 10) -> Tuple[float, ...]:
    vals = list(vals)
    if not vals:
        vals = [0.9]
    reps = int(np.ceil(n / len(vals)))
    return tuple((vals * reps)[:n])


@as_cases("object")
def hvac_variants() -> List[HVACVariant]:
    """Return all A1 HVAC experiment variants."""
    # ---- 1. 基准与舒适区间变体 ----
    variants: List[HVACVariant] = []

    # A1-1: HVAC flexibility / queue / teacher / full control.
    # ---- 2. 热参数 / 容量变体 ----
    variants += [
        HVACVariant(
            group="A1-1_flexibility",
            config="H0_scheduled_baseline",
            description="HVAC action is fixed at -1; only the schedule minimum is used; no comfort safety projection.",
            ly_safety_layer=False,
            overrides=dict(
                exp_hvac_flexible=False,
                hvac_esoc_interior_guard=False,
                queue_drift_comfort_scale=0.0,
            ),
        ),
        HVACVariant(
            group="A1-1_flexibility",
            config="H1_safety_only",
            description="HVAC action is fixed at -1, but the safety projection may raise HVAC power to avoid comfort violations.",
            ly_safety_layer=True,
            overrides=dict(
                exp_hvac_flexible=False,
                hvac_esoc_interior_guard=False,
                queue_drift_comfort_scale=0.0,
            ),
        ),
        HVACVariant(
            group="A1-1_flexibility",
            config="H2_queue_HVAC",
            description="HVAC is flexible and comfort queue is active; teacher disabled to isolate queue-driven HVAC learning.",
            ly_safety_layer=True,
            overrides=dict(
                exp_hvac_flexible=True,
                hvac_esoc_interior_guard=True,
                queue_drift_comfort_scale=1.25,
            ),
        ),
                HVACVariant(
            group="A1-1_flexibility",
            config="H3_teacher_HVAC",
            description="Teacher-guided HVAC virtual-storage, no RPCD marginal coordinator.",
            ly_safety_layer=True,
            overrides=dict(
                exp_hvac_flexible=True,
                hvac_esoc_interior_guard=True,
                queue_drift_comfort_scale=1.0,
                marginal_ges_coord_enabled=False,
            ),
        ),
HVACVariant(
            group="A1-1_flexibility",
            config="H4_full_HVAC_RPCD",
            description="Full default RPCD-LyDDPG HVAC virtual-storage control.",
            ly_safety_layer=True,
            overrides=dict(
                exp_hvac_flexible=True,
                hvac_esoc_interior_guard=True,
                queue_drift_comfort_scale=1.0,
            ),
        ),
    ]

    # A1-2: comfort-band width sensitivity.
    variants += [
        HVACVariant("A1-2_comfort_band", "C0_strict_24_25", "Strict work comfort band, smaller HVAC virtual-storage capacity.", {**_comfort_bounds(24.0, 25.0)}),
        HVACVariant("A1-2_comfort_band", "C1_normal", "Default work comfort band.", {}),
        HVACVariant("A1-2_comfort_band", "C2_relaxed_23_26p5", "Relaxed work comfort band.", {**_comfort_bounds(23.0, 26.5)}),
        HVACVariant("A1-2_comfort_band", "C3_wide_22p5_27", "Wide work comfort band, larger virtual-storage capacity but weaker comfort preference.", {**_comfort_bounds(22.5, 27.0)}),
    ]

    # A1-3: building thermal inertia sensitivity.
    variants += [
        HVACVariant("A1-3_thermal_inertia", "I0_low_inertia", "Low thermal inertia: indoor temperature follows outdoor/internal heat faster.", dict(thermal_a=_tuple10(0.80), hvac_b=_tuple10(0.040))),
        HVACVariant("A1-3_thermal_inertia", "I1_base_inertia", "Default thermal inertia.", {}),
        HVACVariant("A1-3_thermal_inertia", "I2_high_inertia", "High thermal inertia: stronger pre-cooling/release capability.", dict(thermal_a=_tuple10(0.96), hvac_b=_tuple10(0.025))),
        HVACVariant("A1-3_thermal_inertia", "I3_heterogeneous_inertia", "Heterogeneous building inertia and HVAC coefficients.", dict(
            thermal_a=_thermal_tuple([0.82, 0.86, 0.90, 0.94, 0.97]),
            hvac_b=_thermal_tuple([0.044, 0.038, 0.032, 0.028, 0.024]),
            internal_gain_b=_thermal_tuple([0.010, 0.012, 0.014, 0.016, 0.018]),
        )),
    ]

    # A1-4: weather / thermal-load scenarios.
    variants += [
        HVACVariant("A1-4_weather", "W1_normal_day", "Nominal weather.", dict(scenario_name="normal", hot_day_delta=0.0, internal_gain_scale=1.0)),
        HVACVariant("A1-4_weather", "W2_hot_day", "Hot weather HVAC pressure.", dict(scenario_name="high_temperature", hot_day_delta=2.0, internal_gain_scale=1.05)),
        HVACVariant("A1-4_weather", "W3_extreme_hot", "Extreme high outdoor temperature.", dict(scenario_name="extreme_hot", hot_day_delta=5.0, internal_gain_scale=1.10)),
        HVACVariant("A1-4_weather", "W4_hot_high_internal", "Hot day plus higher internal gains.", dict(scenario_name="hot_high_internal", hot_day_delta=4.0, internal_gain_scale=1.25)),
    ]

    # A1-5: HVAC-BES-EV coordination.
    variants += [
        HVACVariant("A1-5_HVAC_BES_synergy", "HB0_no_flex_storage", "No HVAC/BES/EV flexible storage; only fixed HVAC schedule and safety.", dict(
            exp_hvac_flexible=False, exp_bes_flexible=False, exp_ev_flexible=False,
            hvac_esoc_interior_guard=False,
        )),
        HVACVariant("A1-5_HVAC_BES_synergy", "HB1_HVAC_only", "Only HVAC virtual storage is flexible; BES/EV flexible actions masked.", dict(
            exp_hvac_flexible=True, exp_bes_flexible=False, exp_ev_flexible=False,
            hvac_esoc_interior_guard=True,
        )),
        HVACVariant("A1-5_HVAC_BES_synergy", "HB2_BES_only", "Only BES is flexible; HVAC action fixed and EV flexible actions masked.", dict(
            exp_hvac_flexible=False, exp_bes_flexible=True, exp_ev_flexible=False,
            hvac_esoc_interior_guard=False,
        )),
        HVACVariant("A1-5_HVAC_BES_synergy", "HB3_HVAC_BES", "HVAC and BES are flexible; EV flexible actions masked except service protection.", dict(
            exp_hvac_flexible=True, exp_bes_flexible=True, exp_ev_flexible=False,
            hvac_esoc_interior_guard=True,
        )),
        HVACVariant("A1-5_HVAC_BES_synergy", "HB4_HVAC_BES_EV_noC", "HVAC+BES+EV flexible storage without carbon-aware control; keeps carbon accounting for fair CO2/quota evaluation.", dict(
            exp_hvac_flexible=True, exp_bes_flexible=True, exp_ev_flexible=True,
            hvac_esoc_interior_guard=True,

            # Keep carbon accounting and the same daily quota so HB4 can be
            # compared fairly with HB5 on CO2/CarbonExcess.  Only the carbon
            # control signals/costs are disabled below.
            carbon_load_core=True, use_external_carbon_factor=True,
            carbon_daily_quota=12000.0,

            # Disable electric-carbon control contributions.
            carbon_market_price=0.0,
            carbon_lambda1=0.0, carbon_lambda2=0.0, carbon_lambda3=0.0,
            carbon_reward_price=0.0,
            ec_price_carbon_weight=0.0,
            queue_drift_carbon_scale=0.0,
            carbon_queue_decay=0.0,

            # Disable carbon marginal-value terms in the GES coordinator.
            mv_lowcarbon_w=0.0, mv_highcarbon_w=0.0, mv_qc_w=0.0,
            mv_bes_carbon_w=0.0, mv_ev_carbon_w=0.0,
        )),
        HVACVariant("A1-5_HVAC_BES_synergy", "HB5_full_RPCD", "Full RPCD-LyDDPG with HVAC+BES+EV and carbon/deadline coupling.", dict(
            exp_hvac_flexible=True, exp_bes_flexible=True, exp_ev_flexible=True,
            hvac_esoc_interior_guard=True,
        )),
    ]

    return variants
