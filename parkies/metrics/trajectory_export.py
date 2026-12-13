"""Enhanced summary and daily-trajectory export utilities for GES-RPCD-LyDDPG.

This module is intentionally post-processing oriented.  It does not change the
control policy or reward.  It only aggregates the `info` dictionaries emitted by
ParkIESEnv.step() into:

1) paper-ready scalar metrics for cross-seed/method comparison;
2) detailed 24-hour trajectory rows for mechanism plots.

The functions are robust to missing keys, so they can be used with older v6/v7
runs as long as the usual info fields exist.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


from parkies.core.numeric import parse_floats
from parkies.core.numeric import to_float as fval
from parkies.core.constraint_spec import measure_carbon


def ssum(traj: Sequence[Mapping[str, Any]], key: str, default: float = 0.0) -> float:
    return float(sum(fval(d.get(key, default), default) for d in traj))


def smean(traj: Sequence[Mapping[str, Any]], key: str, default: float = 0.0) -> float:
    if not traj:
        return float(default)
    return float(np.mean([fval(d.get(key, default), default) for d in traj]))


def smax(traj: Sequence[Mapping[str, Any]], key: str, default: float = 0.0) -> float:
    if not traj:
        return float(default)
    return float(max(fval(d.get(key, default), default) for d in traj))


def smin(traj: Sequence[Mapping[str, Any]], key: str, default: float = 0.0) -> float:
    if not traj:
        return float(default)
    return float(min(fval(d.get(key, default), default) for d in traj))


def last(traj: Sequence[Mapping[str, Any]], key: str, default: Any = 0.0) -> Any:
    if not traj:
        return default
    return traj[-1].get(key, default)


def q_stats(traj: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    vals = []
    for d in traj:
        arr = parse_floats(d.get(key))
        if arr:
            vals.append(float(np.mean(arr)))
    if not vals:
        return {f"{key}_mean": 0.0, f"{key}_max": 0.0, f"{key}_final": 0.0}
    return {f"{key}_mean": float(np.mean(vals)),
            f"{key}_max": float(np.max(vals)),
            f"{key}_final": float(vals[-1])}


def _ramp_metrics(grid: np.ndarray) -> Dict[str, float]:
    if grid.size <= 1:
        return dict(grid_ramp_abs_sum=0.0, grid_ramp_max=0.0, grid_ramp_std=0.0)
    ramp = np.diff(grid)
    return dict(grid_ramp_abs_sum=float(np.sum(np.abs(ramp))),
                grid_ramp_max=float(np.max(np.abs(ramp))),
                grid_ramp_std=float(np.std(ramp)))


def _carbon_mode_counts(traj: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    modes: Dict[str, int] = {}
    for d in traj:
        m = str(d.get("carbon_mode", "unknown"))
        modes[m] = modes.get(m, 0) + 1
    return modes


def summarize_trajectory(traj: Sequence[Mapping[str, Any]], cfg: Any = None, env: Any = None) -> Dict[str, float]:
    """把逐时步轨迹汇总成一行统计。

    输入：traj（list[dict]，每步记录）、可选 cfg
    1. 数值列解析（parse_floats）
    2. 成本/碳/可再生/负荷类求和与均值
    3. 动作与队列统计（q_stats、ramp、碳模式计数）
    4. 组装扁平 dict
    输出：一行 dict（可直接写 CSV）

    """
    traj = list(traj)
    if not traj:
        return {}
    dt = fval(cfg.dt, 1.0) if cfg is not None else 1.0

    grid = np.array([fval(d.get("grid_buy", 0.0)) for d in traj], dtype=float)
    mu = np.array([fval(d.get("mu_grid", 0.0)) for d in traj], dtype=float)
    hvac = np.array([fval(d.get("hvac_total", 0.0)) for d in traj], dtype=float)

    ele = ssum(traj, "ele_cost")
    cc_trade = ssum(traj, "carbon_cost")
    cc_tax = ssum(traj, "carbon_tax")
    cc_total = cc_trade + cc_tax
    curtail_cost = ssum(traj, "curtail_cost")
    v2g_credit = ssum(traj, "r_ev_carbon")

    ren_avail = ssum(traj, "ren_available") * dt
    ren_used = ssum(traj, "ren_used_total") * dt
    curtail = ssum(traj, "ren_curtail") * dt
    renewable_utilization = float(ren_used / max(ren_avail, 1e-9))
    curtailment_rate = float(curtail / max(ren_avail, 1e-9))

    cv = ssum(traj, "comfort_violation") * dt
    ev_term = fval(last(traj, "ev_terminal_violation", 0.0))
    bes_dev = fval(last(traj, "bes_deviation", 0.0))
    co2 = fval(last(traj, "cum_emission", 0.0))
    quota = fval(last(traj, "cum_carbon_quota", 0.0))
    peak = float(np.max(grid))
    valley = float(np.min(grid))
    mean_grid = float(np.mean(grid))
    grid_energy = float(np.sum(grid) * dt)
    peak_valley = peak - valley

    ev_ch = ssum(traj, "ev_ch") * dt
    ev_dis = ssum(traj, "ev_dis") * dt
    bes_ch = ssum(traj, "bes_ch") * dt
    bes_dis = ssum(traj, "bes_dis") * dt
    hvac_energy = float(np.sum(hvac) * dt)
    hvac_vch = ssum(traj, "hvac_virtual_charge")
    hvac_vdis = ssum(traj, "hvac_virtual_discharge")

    # Device-level carbon metrics are cumulative in the final info.
    hvac_carbon_shift = fval(last(traj, "hvac_carbon_shift_cum", ssum(traj, "hvac_carbon_shift")))
    bes_avoided = fval(last(traj, "bes_avoided_emission_cum", ssum(traj, "bes_carbon_saving")))
    ev_avoided = fval(last(traj, "ev_avoided_emission_cum", ssum(traj, "ev_avoided_emission")))

    # Carbon-aware charging ratios: power-weighted diagnostic from mu threshold.
    mu_low_vals = [fval(d.get("mu_low", np.nan), np.nan) for d in traj]
    mu_low_clean = [x for x in mu_low_vals if not math.isnan(x)]
    mu_low = float(np.mean(mu_low_clean)) if mu_low_clean else float(np.quantile(mu, 0.35))
    ev_low_carbon_ch = float(sum(fval(d.get("ev_ch", 0.0)) * dt for d in traj if fval(d.get("mu_grid", 0.0)) <= mu_low))
    bes_low_carbon_ch = float(sum(fval(d.get("bes_ch", 0.0)) * dt for d in traj if fval(d.get("mu_grid", 0.0)) <= mu_low))
    mu_high_vals = [fval(d.get("mu_high", np.nan), np.nan) for d in traj]
    mu_high_clean = [x for x in mu_high_vals if not math.isnan(x)]
    mu_high = float(np.mean(mu_high_clean)) if mu_high_clean else float(np.quantile(mu, 0.70))
    ev_high_carbon_dis = float(sum(fval(d.get("ev_dis", 0.0)) * dt for d in traj if fval(d.get("mu_grid", 0.0)) >= mu_high))
    bes_high_carbon_dis = float(sum(fval(d.get("bes_dis", 0.0)) * dt for d in traj if fval(d.get("mu_grid", 0.0)) >= mu_high))

    # HVAC electric-carbon response diagnostics.  HVAC is a comfort-limited
    # virtual storage resource, so we measure whether its virtual charging happens
    # in low-carbon hours and whether its virtual release happens in high-carbon
    # hours.  These are diagnostics only; they do not change reward/control.
    hvac_low_carbon_ch = float(sum(
        fval(d.get("hvac_virtual_charge", 0.0))
        for d in traj if fval(d.get("mu_grid", 0.0)) <= mu_low
    ))
    hvac_high_carbon_dis = float(sum(
        fval(d.get("hvac_virtual_discharge", 0.0))
        for d in traj if fval(d.get("mu_grid", 0.0)) >= mu_high
    ))
    hvac_low_carbon_charge_ratio = float(hvac_low_carbon_ch / max(hvac_vch, 1e-9))
    hvac_high_carbon_release_ratio = float(hvac_high_carbon_dis / max(hvac_vdis, 1e-9))
    hvac_carbon_response_score = float(0.5 * hvac_low_carbon_charge_ratio + 0.5 * hvac_high_carbon_release_ratio)

    storage_ch_total = ev_ch + bes_ch
    storage_dis_total = ev_dis + bes_dis

    # Queue statistics.
    q_ev = q_stats(traj, "q_ev_deadline")
    q_hvac = q_stats(traj, "q_hvac")
    q_carbon = dict(q_carbon_mean=smean(traj, "q_carbon"),
                    q_carbon_max=smax(traj, "q_carbon"),
                    q_carbon_final=fval(last(traj, "q_carbon", 0.0)))
    q_bes = dict(q_bes_mean=smean(traj, "q_soc"),
                 q_bes_max=smax(traj, "q_soc"),
                 q_bes_final=fval(last(traj, "q_soc", 0.0)))

    # Satisfaction-style bounded diagnostics.  These are not reward terms.
    comfort_satisfaction = float(1.0 / (1.0 + cv))
    ev_satisfaction = float(1.0 / (1.0 + ev_term / 100.0))
    bes_recovery_score = float(1.0 / (1.0 + bes_dev / 100.0))
    grid_smooth_score = float(1.0 / (1.0 + peak_valley / max(mean_grid, 1.0)))
    carbon_quota_score = float(1.0 / (1.0 + max(co2 - quota, 0.0) / max(quota, 1.0))) if quota > 0 else 0.0

    # A paper-level scalar for ranking in tables; lower is better.  Kept separate
    # from RL reward and from the training validation score.
    paper_score = float(
        (ele + cc_total + curtail_cost - v2g_credit)
        + 120.0 * cv
        + 1.0 * ev_term
        + 1.5 * bes_dev
        + 0.05 * peak
        + 3000.0 * curtailment_rate
        + 20.0 * (
            q_ev.get("q_ev_deadline_mean", 0.0)
            + q_hvac.get("q_hvac_mean", 0.0)
            + q_carbon.get("q_carbon_mean", 0.0)
            + q_bes.get("q_bes_mean", 0.0)
        )
    )

    out: Dict[str, float] = dict(
        # Economy / original compatibility
        net_cost=float(ele + cc_total + curtail_cost - v2g_credit),
        ele_cost=float(ele), carbon_cost=float(cc_total), carbon_trade_cost=float(cc_trade),
        carbon_tax_cost=float(cc_tax), curtail_cost=float(curtail_cost), v2g_credit=float(v2g_credit),
        # Renewable / carbon
        curtailment=float(curtail), renewable_available=float(ren_avail), renewable_used=float(ren_used),
        renewable_utilization=renewable_utilization, curtailment_rate=curtailment_rate,
        co2=float(co2), carbon_quota=float(quota), carbon_excess=measure_carbon(co2, quota),
        avg_mu_grid=float(np.mean(mu)), weighted_mu_grid=float(np.sum(mu * grid) / max(np.sum(grid), 1e-9)),
        carbon_intensity_per_grid_energy=float(co2 / max(grid_energy, 1e-9)),
        # Grid / peak-valley
        peak=peak, grid_peak=peak, grid_valley=valley, grid_mean=mean_grid,
        grid_std=float(np.std(grid)), grid_peak_valley=float(peak_valley), grid_energy=grid_energy,
        grid_load_factor=float(mean_grid / max(peak, 1e-9)),
        peak_hour=float(np.argmax(grid) * dt),
        # Constraint/service
        cv=float(cv), comfort_violation=float(cv), comfort_violation_hours=float(sum(1 for d in traj if fval(d.get("comfort_violation", 0.0)) > 1e-8)) * dt,
        ev_term=float(ev_term), ev_terminal_violation=float(ev_term),
        ev_departure_gap_sum=ssum(traj, "ev_departure_gap_current"),
        ev_departure_gap_max=smax(traj, "ev_departure_gap_current"),
        ev_recover_deficit_sum=ssum(traj, "ev_recover_deficit"),
        ev_recover_deficit_max=smax(traj, "ev_recover_deficit"),
        ev_safety_violation_sum=ssum(traj, "ev_safety_violation"),
        bes_dev=float(bes_dev), bes_deviation=float(bes_dev), bes_soc_min=smin(traj, "bes_min"),
        # HVAC-GES
        hvac_energy=float(hvac_energy), hvac_virtual_charge=float(hvac_vch), hvac_virtual_discharge=float(hvac_vdis),
        hvac_virtual_throughput=float(hvac_vch + hvac_vdis),
        hvac_esoc_mean=float(smean(traj, "hvac_esoc_mean")), hvac_esoc_final=fval(last(traj, "hvac_esoc_mean", 0.0)),
        hvac_esoc_min=smin(traj, "hvac_esoc_mean"), hvac_esoc_max=smax(traj, "hvac_esoc_mean"),
        hvac_esoc_std_time=float(np.std([fval(d.get("hvac_esoc_mean", 0.0)) for d in traj])),
        hvac_esoc_std=float(smean(traj, "hvac_esoc_std")), hvac_carbon_shift=float(hvac_carbon_shift),
        hvac_low_carbon_charge_kwh=float(hvac_low_carbon_ch),
        hvac_high_carbon_release_kwh=float(hvac_high_carbon_dis),
        hvac_low_carbon_charge_ratio=float(hvac_low_carbon_charge_ratio),
        hvac_high_carbon_release_ratio=float(hvac_high_carbon_release_ratio),
        hvac_carbon_response_score=float(hvac_carbon_response_score),
        # BES
        bes_ch=float(bes_ch), bes_dis=float(bes_dis), bes_throughput=float(bes_ch + bes_dis),
        bes_final_soc=fval(last(traj, "bes_end", last(traj, "soc", 0.0))),
        bes_mu_bank_final=fval(last(traj, "bes_mu_bank", 0.0)),
        bes_avoided_emission=float(bes_avoided), bes_low_carbon_charge_ratio=float(bes_low_carbon_ch / max(bes_ch, 1e-9)),
        # EV
        ev_ch=float(ev_ch), ev_dis=float(ev_dis), ev_throughput=float(ev_ch + ev_dis),
        ev_v2g_ratio=float(ev_dis / max(ev_ch, 1e-9)),
        ev_ref_gap_mean=smean(traj, "ev_ref_gap_snapshot"), ev_ref_gap_final=fval(last(traj, "ev_ref_gap_snapshot", 0.0)),
        ev_avoided_emission=float(ev_avoided), ev_low_carbon_charge_ratio=float(ev_low_carbon_ch / max(ev_ch, 1e-9)),
        ev_high_carbon_discharge_ratio=float(ev_high_carbon_dis / max(ev_dis, 1e-9)),
        bes_high_carbon_discharge_ratio=float(bes_high_carbon_dis / max(bes_dis, 1e-9)),
        carbon_aware_charge_ratio=smean(traj, "ev_carbon_aware_charge_ratio"),
        # GES aggregate
        ges_charge_total=float(hvac_vch + bes_ch + ev_ch),
        ges_discharge_total=float(hvac_vdis + bes_dis + ev_dis),
        ges_throughput_total=float(hvac_vch + hvac_vdis + bes_ch + bes_dis + ev_ch + ev_dis),
        ges_avoided_emission_total=float(hvac_carbon_shift + bes_avoided + ev_avoided),
        storage_charge_total=float(storage_ch_total), storage_discharge_total=float(storage_dis_total),
        storage_low_carbon_charge_ratio=float((ev_low_carbon_ch + bes_low_carbon_ch) / max(storage_ch_total, 1e-9)),
        storage_high_carbon_discharge_ratio=float((ev_high_carbon_dis + bes_high_carbon_dis) / max(storage_dis_total, 1e-9)),
        long_term_projection_energy=ssum(traj, "LongTermProjectionEnergy") * dt,
        action_projection_energy=ssum(traj, "ActionProjectionEnergy") * dt,
        # Safety diagnostics.  These are post-hoc observability metrics
        # and do not imply that a certified GSAOM shield is active.
        action_correction_magnitude=smean(traj, "ActionCorrectionMagnitude"),
        action_correction_max=smax(traj, "ActionCorrectionMagnitude"),
        correction_rate=smean(traj, "CorrectionRate"),
        safety_projection_distance=smean(traj, "SafetyProjectionDistance"),
        raw_to_coord_correction=smean(traj, "RawToCoordCorrection"),
        coord_to_safe_correction=smean(traj, "CoordToSafeCorrection"),
        mean_coord_to_safe_correction=smean(traj, "CoordToSafeCorrection"),
        max_coord_to_safe_correction=smax(traj, "CoordToSafeCorrection"),
        gsaom_active_rate=smean(traj, "GSAOMActive"),
        gsaom_carbon_guard_trigger_rate=smean(traj, "GSAOMCarbonGuardTriggered"),
        carbon_guard_emission_reduction=ssum(traj, "CarbonGuardEmissionReduction"),
        carbon_guard_grid_reduction_kwh=ssum(traj, "CarbonGuardGridReductionKW") * dt,
        carbon_guard_ev_flex_trim_kwh=ssum(traj, "CarbonGuardEVFlexTrimKW") * dt,
        carbon_guard_bes_charge_trim_kwh=ssum(traj, "CarbonGuardBESChargeTrimKW") * dt,
        carbon_guard_residual_excess_kw_mean=smean(traj, "CarbonGuardResidualExcessKW"),
        raw_physical_only=smean(traj, "RawPhysicalOnly"),
        long_term_projector_active=smean(traj, "LongTermProjectorActive"),
        ev_deadline_guard_active=smean(traj, "EVDeadlineGuardActive"),
        bes_recoverability_guard_active=smean(traj, "BESRecoverabilityGuardActive"),
        hvac_interior_guard_active=smean(traj, "HVACInteriorGuardActive"),
        # Satisfaction and scalar diagnostics
        comfort_satisfaction=comfort_satisfaction, ev_satisfaction=ev_satisfaction,
        bes_recovery_score=bes_recovery_score, grid_smooth_score=grid_smooth_score,
        carbon_quota_score=carbon_quota_score, paper_score=paper_score,
    )
    out.update(_ramp_metrics(grid))
    out.update(q_ev); out.update(q_hvac); out.update(q_carbon); out.update(q_bes)
    # Store mode counts as numeric mode_<name> entries for CSV friendliness.
    for mode, count in _carbon_mode_counts(traj).items():
        out[f"mode_{mode}_hours"] = float(count) * dt
    return out


def _d_component(d: Mapping[str, Any], idx: int) -> float:
    arr = d.get("d_components", None)
    vals = parse_floats(arr)
    return vals[idx] if idx < len(vals) else 0.0


def trajectory_rows(traj: Sequence[Mapping[str, Any]], cfg: Any = None) -> List[Dict[str, Any]]:
    """Return one paper-ready row per time step for daily mechanism plots.

    """
    dt = fval(cfg.dt, 1.0) if cfg is not None else 1.0
    rows: List[Dict[str, Any]] = []
    cum_grid_energy = 0.0
    # ---- ① 遍历 enumerate(traj) ----
    for k, d in enumerate(traj):
        pv = fval(d.get("pv", 0.0)); wt = fval(d.get("wt", 0.0))
        base = fval(d.get("base_load", 0.0)); hvac = fval(d.get("hvac_total", 0.0))
        ev_ch = fval(d.get("ev_ch", 0.0)); ev_dis = fval(d.get("ev_dis", 0.0))
        bes_ch = fval(d.get("bes_ch", 0.0)); bes_dis = fval(d.get("bes_dis", 0.0))
        grid = fval(d.get("grid_buy", 0.0)); cum_grid_energy += grid * dt
        qev = parse_floats(d.get("q_ev_deadline"))
        qhvac = parse_floats(d.get("q_hvac"))
        action = parse_floats(d.get("action"))
        row: Dict[str, Any] = dict(
            Hour=int(d.get("t", k)) * dt,
            Price=fval(d.get("price", 0.0)), EcPrice=fval(d.get("ec_price", 0.0)),
            PV=pv, WT=wt, Renewable=pv+wt, BaseLoad=base, HVAC=hvac,
            TotalLoadBeforeDischarge=base+hvac+bes_ch+ev_ch,
            NetRenewableSurplus=fval(d.get("p_ren_surplus", max(0.0, pv+wt-base-hvac))),
            Grid=grid, CumGridEnergy=cum_grid_energy, PeakSoFar=fval(d.get("peak_grid", grid)),
            MuGrid=fval(d.get("mu_grid", 0.0)), CO2Cum=fval(d.get("cum_emission", 0.0)),
            CarbonQuotaCum=fval(d.get("cum_carbon_quota", 0.0)),
            CarbonQuotaStep=fval(d.get("carbon_quota_step", 0.0)),
            CarbonExcessStep=fval(d.get("carbon_excess_step", 0.0)),
            CarbonTrade=fval(d.get("carbon_trade", d.get("carbon_cost", 0.0))),
            CarbonMode=str(d.get("carbon_mode", "")),
            ChargeScore=fval(d.get("carbon_charge_score", 0.0)),
            DischargeScore=fval(d.get("carbon_discharge_score", 0.0)),
            ShiftScore=fval(d.get("carbon_shift_score", 0.0)),
            RenAvailable=fval(d.get("ren_available", 0.0)), RenUsed=fval(d.get("ren_used_total", 0.0)),
            RenCurtail=fval(d.get("ren_curtail", 0.0)), RenUtil=fval(d.get("renewable_utilization", 0.0)),
            RenAbsorbFlex=fval(d.get("ren_absorb_flex", 0.0)),
            BESch=bes_ch, BESdis=bes_dis, BESsoc=fval(d.get("bes_end", d.get("soc", 0.0))),
            BESdev=fval(d.get("bes_deviation", 0.0)), Q_BES=fval(d.get("q_soc", 0.0)),
            BESmu=fval(d.get("bes_mu_bank", 0.0)), BESavoidStep=fval(d.get("bes_carbon_saving", 0.0)),
            BESavoidCum=fval(d.get("bes_avoided_emission_cum", 0.0)),
            EVch=ev_ch, EVdis=ev_dis, EVchByType=d.get("ev_ch_by_type", ""), EVdisByType=d.get("ev_dis_by_type", ""),
            EVsoc=d.get("soc_ev", d.get("ev_soc_end", "")), EVsocEnd=d.get("ev_soc_end", ""), EVsocMin=d.get("ev_soc_min", ""),
            EVrecoverDef=fval(d.get("ev_recover_deficit", 0.0)), EVrefGap=fval(d.get("ev_ref_gap_snapshot", 0.0)),
            EVdepartGapNow=fval(d.get("ev_departure_gap_current", 0.0)), EVtermCum=fval(d.get("ev_terminal_violation", 0.0)),
            Q_EV_mean=float(np.mean(qev)) if qev else 0.0, Q_EV_max=float(np.max(qev)) if qev else 0.0,
            EVmuBank=d.get("ev_mu_bank", ""), EVavoidStep=fval(d.get("ev_avoided_emission", 0.0)),
            EVavoidCum=fval(d.get("ev_avoided_emission_cum", 0.0)),
            EVcarbonAware=fval(d.get("ev_carbon_aware_charge_ratio", 0.0)),
            TempMean=fval(d.get("temp_mean", 0.0)), TempMin=fval(d.get("temp_min", 0.0)), TempMax=fval(d.get("temp_max", 0.0)),
            TempByCluster=d.get("temp_by_cluster", ""),
            ESOCm=fval(d.get("hvac_esoc_mean", 0.0)), ESOCstd=fval(d.get("hvac_esoc_std", 0.0)),
            ESOCByCluster=d.get("hvac_esoc_by_cluster", ""), HVACBase=fval(d.get("hvac_base_power", 0.0)),
            HVACvch=fval(d.get("hvac_virtual_charge", 0.0)), HVACvdis=fval(d.get("hvac_virtual_discharge", 0.0)),
            HVACvchCum=fval(d.get("hvac_virtual_charge_cum", 0.0)), HVACvdisCum=fval(d.get("hvac_virtual_discharge_cum", 0.0)),
            HVACcarbonShift=fval(d.get("hvac_carbon_shift", 0.0)), HVACcarbonShiftCum=fval(d.get("hvac_carbon_shift_cum", 0.0)),
            HVACLowCarbonChargeFlag=1.0 if fval(d.get("mu_grid", 0.0)) <= fval(d.get("mu_low", 0.5), 0.5) else 0.0,
            HVACHighCarbonReleaseFlag=1.0 if fval(d.get("mu_grid", 0.0)) >= fval(d.get("mu_high", 0.6), 0.6) else 0.0,
            CV=fval(d.get("comfort_violation", 0.0)),
            Q_HVAC_mean=float(np.mean(qhvac)) if qhvac else 0.0, Q_HVAC_max=float(np.max(qhvac)) if qhvac else 0.0,
            Q_Carbon=fval(d.get("q_carbon", 0.0)), Q_Peak=fval(d.get("q_peak", 0.0)), Q_Grid=fval(d.get("q_grid", 0.0)),
            Reward=fval(d.get("reward", 0.0)), D_coupled=fval(d.get("d_coupled", 0.0)),
            D_comfort=_d_component(d, 0), D_bes=_d_component(d, 1), D_ev=_d_component(d, 2), D_carbon=_d_component(d, 3),
            ActionHVAC1=action[0] if len(action) > 0 else 0.0,
            ActionHVAC2=action[1] if len(action) > 1 else 0.0,
            ActionHVAC3=action[2] if len(action) > 2 else 0.0,
            ActionBES=action[3] if len(action) > 3 else 0.0,
            ActionEV1=action[4] if len(action) > 4 else 0.0,
            ActionEV2=action[5] if len(action) > 5 else 0.0,
            ActionEV3=action[6] if len(action) > 6 else 0.0,
            ActionEV4=action[7] if len(action) > 7 else 0.0,
            ActionSubsidy=action[8] if len(action) > 8 else 0.0,
        )
        rows.append(row)
    # ---- 返回结果 ----
    return rows
