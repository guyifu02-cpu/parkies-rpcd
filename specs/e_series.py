# -*- coding: utf-8 -*-
from __future__ import annotations

"""E 系列扫描：泛化、鲁棒、压力边界、资源消融、机制消融、参数敏感性。"""

from parkies.framework.cases import as_cases
from typing import Dict, List, Tuple
from specs.ev import _ev_profile_private_dominant, _ev_profile_public_service, _ev_profile_taxi_like, _scale_ev_types


@as_cases("pair")
def generalization_scenario_specs() -> List[Tuple[str, Dict]]:
    """E3 typical-scenario generalization specs with scenario-specific carbon quotas.

    E3 remains a zero-shot typical operating-condition generalization test, not
    a pressure-boundary test.  The important change is that every scenario has a
    scene-related carbon quota, calibrated to be active but feasible for the
    validated RPCD-LyDDPG policy (roughly CarbonExcess in the -200 to -600 kg
    range), instead of the old loose uniform quota of 12000 kg.
    """
    typical = [
        # Weather / renewable generalization
        ("G0_NormalDay", dict(config="G0_NormalDay", scenario_group="baseline", scenario_name="normal", carbon_daily_quota=8800.0)),
        ("G1_SunnyHighRES", dict(config="G1_SunnyHighRES", scenario_group="weather_RES", scenario_name="high_renewable", pv_peak_kw=1200.0, wt_rated=470.0, carbon_daily_quota=7200.0)),
        ("G2_CloudyLowPV", dict(config="G2_CloudyLowPV", scenario_group="weather_RES", scenario_name="cloudy_low_res", pv_peak_kw=600.0, wt_rated=320.0, carbon_daily_quota=12100.0)),
        ("G3_WindyDay", dict(config="G3_WindyDay", scenario_group="weather_RES", scenario_name="high_renewable_windy", wt_rated=620.0, pv_peak_kw=900.0, carbon_daily_quota=7100.0)),

        # Park load / HVAC operating-condition generalization
        ("G4_HotHVACDay", dict(config="G4_HotHVACDay", scenario_group="park_load_HVAC", scenario_name="hot_day", hot_day_delta=4.0, internal_gain_scale=1.15, carbon_daily_quota=11400.0)),

        # EV fleet generalization: scale, target-SOC, fleet composition, V2G willingness
        ("G6_EVLowPenetration", dict(config="G6_EVLowPenetration", scenario_group="EV_fleet", scenario_name="ev_low_penetration", ev_types=_scale_ev_types(count_scale=0.60), carbon_daily_quota=7500.0)),
        ("G7_EVHighPenetration", dict(config="G7_EVHighPenetration", scenario_group="EV_fleet", scenario_name="ev_high_penetration", ev_types=_scale_ev_types(count_scale=1.50), carbon_daily_quota=10600.0)),
        ("G8_EVHighTargetSOC", dict(config="G8_EVHighTargetSOC", scenario_group="EV_fleet", scenario_name="ev_high_target_soc", ev_types=_scale_ev_types(count_scale=1.10, target_delta=0.10, init_delta=-0.03), carbon_daily_quota=9900.0)),
        ("G9_EVPrivateDominant", dict(config="G9_EVPrivateDominant", scenario_group="EV_fleet", scenario_name="ev_private_dominant", ev_types=_ev_profile_private_dominant(), carbon_daily_quota=9100.0)),
        ("G10_EVTaxiLogistics", dict(config="G10_EVTaxiLogistics", scenario_group="EV_fleet", scenario_name="ev_taxi_logistics", ev_types=_ev_profile_taxi_like(target_delta=0.05, init_delta=-0.05), carbon_daily_quota=11800.0)),
        ("G11_EVPublicService", dict(config="G11_EVPublicService", scenario_group="EV_fleet", scenario_name="ev_public_service", ev_types=_ev_profile_public_service(), carbon_daily_quota=10200.0)),
        ("G12_EVLowV2GWillingness", dict(config="G12_EVLowV2GWillingness", scenario_group="EV_fleet", scenario_name="ev_low_v2g_willingness", carbon_daily_quota=9500.0, ev_types=tuple((x[0], x[1], x[2], x[3], max(1.0, x[4]*0.30), x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12]*0.30, x[13]) for x in _scale_ev_types(count_scale=1.20)))),
    ]
    return typical


@as_cases("leveled")
def robustness_extended_specs(levels=None) -> List[Tuple[str, str, float, Dict]]:
    """E4 bounded-robustness scenarios.

    E4 now tests only within-bound single-factor or mild information
    perturbations.  Boundary-seeking cases (strong carbon noise, thermal-load 30%,
    and combined stress) are intentionally removed from E4 and should be tested
    in E5 pressure-boundary experiments.

    The ``levels`` argument is accepted for backward compatibility but the final
    paper protocol uses the fixed scenario list below.
    """
    out: List[Tuple[str, str, float, Dict]] = [
        ("nominal", "Nominal", 0.0, dict(config="Nominal", carbon_daily_quota=8800.0)),

        # Renewable and load forecast/information uncertainty.
        ("forecast_source", "RESForecastNoise_10", 0.10, dict(exp_source_noise=True, exp_stress_level=0.10, carbon_daily_quota=8800.0, config="RESForecastNoise_10")),
        ("forecast_source", "RESForecastNoise_20", 0.20, dict(exp_source_noise=True, exp_stress_level=0.20, carbon_daily_quota=8800.0, config="RESForecastNoise_20")),
        ("forecast_source", "RESForecastNoise_30", 0.30, dict(exp_source_noise=True, exp_stress_level=0.30, carbon_daily_quota=8900.0, config="RESForecastNoise_30")),
        ("forecast_load", "LoadForecastNoise_10", 0.10, dict(exp_base_noise=True, exp_stress_level=0.10, carbon_daily_quota=8900.0, config="LoadForecastNoise_10")),
        ("forecast_load", "LoadForecastNoise_20", 0.20, dict(exp_base_noise=True, exp_stress_level=0.20, carbon_daily_quota=8900.0, config="LoadForecastNoise_20")),
        ("forecast_load", "LoadForecastNoise_30", 0.30, dict(exp_base_noise=True, exp_stress_level=0.30, carbon_daily_quota=9000.0, config="LoadForecastNoise_30")),

        # Price perturbations: economic signal changes, not physical pressure.
        ("price_scale_up", "PriceUp_20", 0.20, dict(exp_price_scale=1.20, carbon_daily_quota=8800.0, config="PriceUp_20")),
        ("price_scale_down", "PriceDown_20", 0.20, dict(exp_price_scale=0.80, carbon_daily_quota=8800.0, config="PriceDown_20")),
        ("price_noise", "PriceNoise_20", 0.20, dict(exp_price_noise=True, exp_stress_level=0.20, carbon_daily_quota=8800.0, config="PriceNoise_20")),
        ("price_shift", "PricePeakShift_1h", 1.0, dict(exp_price_shift_hours=1, carbon_daily_quota=8800.0, config="PricePeakShift_1h")),

        # Physical source and demand perturbations with matched feasible quotas.
        ("source_down", "SourceDown_10", 0.10, dict(exp_source_down=True, exp_stress_level=0.10, carbon_daily_quota=9400.0, config="SourceDown_10")),
        ("source_down", "SourceDown_20", 0.20, dict(exp_source_down=True, exp_stress_level=0.20, carbon_daily_quota=9900.0, config="SourceDown_20")),
        ("source_down", "SourceDown_30", 0.30, dict(exp_source_down=True, exp_stress_level=0.30, carbon_daily_quota=10400.0, config="SourceDown_30")),
        ("thermal_load", "ThermalLoadUp_5", 0.05, dict(exp_load_up=True, exp_hot_day=True, exp_stress_level=0.05, carbon_daily_quota=9800.0, config="ThermalLoadUp_5")),
        ("thermal_load", "ThermalLoadUp_10", 0.10, dict(exp_load_up=True, exp_hot_day=True, exp_stress_level=0.10, carbon_daily_quota=10600.0, config="ThermalLoadUp_10")),
        ("thermal_load", "ThermalLoadUp_20", 0.20, dict(exp_load_up=True, exp_hot_day=True, exp_stress_level=0.20, carbon_daily_quota=11300.0, config="ThermalLoadUp_20")),

        # Carbon-factor upward bias: bounded robustness, not random carbon noise.
        ("carbon_factor_up", "CarbonFactorUp_5", 0.05, dict(exp_carbon_up=True, exp_stress_level=0.05, carbon_daily_quota=9200.0, config="CarbonFactorUp_5")),
        ("carbon_factor_up", "CarbonFactorUp_10", 0.10, dict(exp_carbon_up=True, exp_stress_level=0.10, carbon_daily_quota=10400.0, config="CarbonFactorUp_10")),
        ("carbon_factor_up", "CarbonFactorUp_15", 0.15, dict(exp_carbon_up=True, exp_stress_level=0.15, carbon_daily_quota=11300.0, config="CarbonFactorUp_15")),

        # EV mobility/service uncertainty.
        ("ev_mobility", "EVMobilityStress_10", 0.10, dict(exp_ev_mobility_stress=True, exp_stress_level=0.10, ev_types=_scale_ev_types(count_scale=1.10, target_delta=0.006, init_delta=-0.008), carbon_daily_quota=9200.0, config="EVMobilityStress_10")),
        ("ev_mobility", "EVMobilityStress_20", 0.20, dict(exp_ev_mobility_stress=True, exp_stress_level=0.20, ev_types=_scale_ev_types(count_scale=1.20, target_delta=0.012, init_delta=-0.016), carbon_daily_quota=9700.0, config="EVMobilityStress_20")),
        ("ev_mobility", "EVMobilityStress_30", 0.30, dict(exp_ev_mobility_stress=True, exp_stress_level=0.30, ev_types=_scale_ev_types(count_scale=1.30, target_delta=0.018, init_delta=-0.024), carbon_daily_quota=10200.0, config="EVMobilityStress_30")),
    ]
    return out


@as_cases("leveled")
def constraint_pressure_specs() -> List[Tuple[str, str, float, Dict]]:
    """图 4-8 四个面板和正文讨论的 BES 恢复容差。"""
    specs = []

    for quota in (9000.0, 8800.0, 8600.0, 8400.0, 8200.0, 8000.0):
        specs.append(("carbon_quota", f"CarbonQuota_{int(quota)}", quota, dict(
            carbon_daily_quota=quota, carbon_queue_eps=1.0, config=f"CarbonQuota_{int(quota)}"
        )))

    # EV deadline boundary: mild levels only raise target SOC; higher levels also
    # increase fleet size and lower initial SOC so the pressure is not clipped by
    # EV SOC upper bounds.  Carbon quotas are deliberately loose enough that
    # failures on this axis are attributable to EV service/deadline pressure.
    ev_axis = (
        (5, 0.05, 1.00,  0.00,  9100.0),
        (10, 0.10, 1.00, 0.00,  9400.0),
        (15, 0.15, 1.00, 0.00,  9600.0),
        (20, 0.20, 1.00, 0.00,  9900.0),
        (25, 0.25, 1.00, 0.00, 10200.0),
        (30, 0.30, 1.10, -0.03, 10800.0),
        (35, 0.35, 1.20, -0.05, 11400.0),
        (40, 0.40, 1.30, -0.07, 12000.0),
        (45, 0.45, 1.40, -0.08, 12600.0),
    )
    for pct, dt, count_scale, init_delta, quota in ev_axis:
        specs.append(("ev_deadline", f"EVTargetPlus_{pct}pct", dt, dict(
            ev_types=_scale_ev_types(count_scale=count_scale, target_delta=dt, init_delta=init_delta),
            ev_deadline_queue_gain=170.0, ev_deadline_cost_w=0.08,
            carbon_daily_quota=quota, config=f"EVTargetPlus_{pct}pct"
        )))

    for ref in (550.0, 580.0, 600.0, 630.0, 650.0):
        specs.append(("bes_terminal_ref_up", f"BESRefUp_{int(ref)}", ref, dict(
            bes_soc_ref=ref,
            carbon_daily_quota=9000.0, config=f"BESRefUp_{int(ref)}"
        )))

    # 恢复容差是真实场景参数：同时进入 GSAOM BES 守卫的终端目标带与可行性判定，
    # 使该轴的 5 个配置产生真正不同的运行（此前该字段全库无读取点，5 次运行完全相同）。
    for eps in (80.0, 50.0, 30.0, 20.0, 10.0):
        specs.append(("bes_recovery_tolerance", f"BESRecoverTol_{int(eps)}kWh", eps, dict(
            bes_soc_ref=500.0,
            bes_recovery_tolerance=eps,
            carbon_daily_quota=9000.0, config=f"BESRecoverTol_{int(eps)}kWh"
        )))

    # HVAC comfort boundary A: progressively narrow the feasible comfort band.
    # Levels beyond 0.8C are added specifically to expose the comfort boundary.
    for delta, quota in ((0.2, 9000.0), (0.4, 9200.0), (0.6, 9400.0), (0.8, 9600.0),
                         (1.0, 9800.0), (1.2, 10000.0), (1.4, 10200.0)):
        specs.append(("comfort_band", f"ComfortBandNarrow_{delta:.1f}C", delta, dict(
            temp_min_work=(23.0+delta, 22.8+delta, 23.0+delta),
            temp_max_work=(26.0-delta, 25.8-delta, 26.2-delta),
            comfort_queue_gain=0.32, carbon_daily_quota=quota, config=f"ComfortBandNarrow_{delta:.1f}C"
        )))

    return specs


@as_cases("pair")
def resource_ablation_specs() -> List[Tuple[str, Dict]]:
    """E6 final resource ablation under the inherited E1 scene.

    The experiment keeps EV demand in all configurations.  The switches only
    decide whether HVAC/BES/EV is exposed as a flexible generalized-storage
    optimization resource.
    """
    return [
        ("R0_NoFlexibleGES", dict(exp_hvac_flexible=False, exp_bes_flexible=False, exp_ev_flexible=False, exp_v2g_enabled=False, config="R0_NoFlexibleGES")),
        ("R1_HVACOnly", dict(exp_hvac_flexible=True, exp_bes_flexible=False, exp_ev_flexible=False, exp_v2g_enabled=False, config="R1_HVACOnly")),
        ("R2_BESOnly", dict(exp_hvac_flexible=False, exp_bes_flexible=True, exp_ev_flexible=False, exp_v2g_enabled=False, config="R2_BESOnly")),
        ("R3_EVOnly", dict(exp_hvac_flexible=False, exp_bes_flexible=False, exp_ev_flexible=True, exp_v2g_enabled=True, config="R3_EVOnly")),
        ("R4_HVAC_BES", dict(exp_hvac_flexible=True, exp_bes_flexible=True, exp_ev_flexible=False, exp_v2g_enabled=False, config="R4_HVAC_BES")),
        ("R5_BES_EV", dict(exp_hvac_flexible=False, exp_bes_flexible=True, exp_ev_flexible=True, exp_v2g_enabled=True, config="R5_BES_EV")),
        ("R6_FullGES", dict(exp_hvac_flexible=True, exp_bes_flexible=True, exp_ev_flexible=True, exp_v2g_enabled=True, config="R6_FullGES")),
    ]


@as_cases("pair")
def signal_ablation_specs():
    """图 4-11、4-12。物理结算和安全约束使用完整数据。"""
    names = ("S0_Full_RPCD", "S1_no_R_renewable", "S2_no_P_price", "S3_no_C_carbon", "S4_no_D_deadline")
    return [(name, dict(omit_signal=key)) for name, key in zip(names, ("", "R", "P", "C", "D"))]


def safe_robustness_specs(levels=(0.1, 0.2, 0.3)) -> List[Tuple[str, str, float, Dict]]:
    # Use the extended information-imperfection robustness specs, because E4 is
    # now a safe-RL robustness test rather than a pure cost degradation test.
    return robustness_extended_specs(levels=levels)


def safe_pressure_specs() -> List[Tuple[str, str, float, Dict]]:
    return constraint_pressure_specs()


def safe_resource_ablation_specs() -> List[Tuple[str, Dict]]:
    # Keep existing resource grid and let safe_rl_metrics change the interpretation.
    return resource_ablation_specs()


@as_cases("mechanism")
def safe_mechanism_ablation_specs() -> List[Tuple[str, Dict, bool, bool]]:
    """E6B clean mechanism path under the inherited E1 scene.

    每个规格为 (label, overrides, lyapunov_enabled, ly_safety_layer)：
    Lyapunov 队列 / 边际 GES 协调器 / 安全层。碳账本、teacher/BC 与预算动作
    不参与在线优化，故不作为消融阶段。
    """
    no_coord = dict(
        marginal_ges_coord_enabled=False,
        unified_ges_coord_enabled=False,
    )
    with_coord = dict(
        marginal_ges_coord_enabled=True,
        unified_ges_coord_enabled=True,
    )
    return [
        ("M0_ActorOnly", {**no_coord, "config": "M0_ActorOnly"}, False, False),
        ("M1_AddQueues", {**no_coord, "config": "M1_AddQueues"}, True, False),
        ("M2_AddMarginalCoordinator", {**with_coord, "config": "M2_AddMarginalCoordinator"}, True, False),
        ("M3_Full_QueueCoordSafety", {**with_coord, "config": "M3_Full_QueueCoordSafety"}, True, True),
    ]


@as_cases("parameter")
def safe_lyapunov_parameter_specs() -> List[Tuple[str, str, float, Dict]]:
    """E9 multiscale Lyapunov sensitivity under the inherited E1 scene.

    The grid is aligned with the paper's queue-based control logic.  V_fast is
    not swept because it belongs to the grid/peak fast-response extension, which
    is disabled in the main four-queue core by default.
    """
    specs: List[Tuple[str, str, float, Dict]] = []

    queue_base = {
        "comfort": ("queue_drift_comfort_scale", 1.00),
        "bes": ("queue_drift_bes_scale", 0.45),
        "ev": ("queue_drift_ev_scale", 0.75),
        "carbon": ("queue_drift_carbon_scale", 0.70),
    }
    for qname, (key, base) in queue_base.items():
        for fac in [0.60, 0.80, 1.00, 1.20, 1.40]:
            tag = f"{fac:.2f}".replace(".", "p")
            label = f"Q_{qname}_{tag}x"
            specs.append((
                label,
                key,
                fac,
                dict(
                    **{key: base * fac},
                    config=f"E9_{label}",
                    sensitivity_family="queue_drift",
                    sensitivity_target=qname,
                    sensitivity_factor=fac,
                    sensitivity_parameter=key,
                ),
            ))

    return specs
