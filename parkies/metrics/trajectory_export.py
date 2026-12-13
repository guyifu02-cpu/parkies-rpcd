"""按物理时间汇总第四章用到的设备、电网及碳指标。"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from parkies.core.numeric import parse_floats, to_float as fval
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


def last(traj: Sequence[Mapping[str, Any]], key: str, default: Any = 0.0) -> Any:
    if not traj:
        return default
    return traj[-1].get(key, default)


def _queue_stats(traj, key):
    """先按设备求每步均值，再沿时间计算均值与最大值。"""
    vals = []
    for d in traj:
        arr = parse_floats(d.get(key))
        if arr:
            vals.append(float(np.mean(arr)))
    return (float(np.mean(vals)), max(vals)) if vals else (0., 0.)


def _carbon_threshold(traj, key, mu, quantile):
    """优先沿用仿真期间的碳强度阈值。旧轨迹缺少阈值时由分位数回退。"""
    vals = [x for d in traj if math.isfinite(x := fval(d.get(key), np.nan))]
    return float(np.mean(vals) if vals else np.quantile(mu, quantile))


def summarize_trajectory(traj: Sequence[Mapping[str, Any]], cfg: Any = None, env: Any = None) -> Dict[str, float]:
    traj = list(traj)
    if not traj:
        return {}
    dt = fval(cfg.dt, 1.0) if cfg is not None else 1.0

    grid = np.array([fval(d.get("grid_buy", 0.0)) for d in traj], dtype=float)
    mu = np.array([fval(d.get("mu_grid", 0.0)) for d in traj], dtype=float)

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
    grid_energy = float(np.sum(grid) * dt)

    ev_ch = ssum(traj, "ev_ch") * dt
    ev_dis = ssum(traj, "ev_dis") * dt
    bes_ch = ssum(traj, "bes_ch") * dt
    bes_dis = ssum(traj, "bes_dis") * dt
    hvac_vch = ssum(traj, "hvac_virtual_charge")
    hvac_vdis = ssum(traj, "hvac_virtual_discharge")

    # EV 和 BES 逐步记录功率，HVAC 虚拟充放电已经是能量。
    mu_low = _carbon_threshold(traj, "mu_low", mu, .35)
    mu_high = _carbon_threshold(traj, "mu_high", mu, .70)
    low = [d for d, m in zip(traj, mu) if m <= mu_low]
    high = [d for d, m in zip(traj, mu) if m >= mu_high]
    ev_low_carbon_ch = sum(fval(d.get("ev_ch")) * dt for d in low)
    bes_low_carbon_ch = sum(fval(d.get("bes_ch")) * dt for d in low)
    hvac_carbon_response_score = .5 * (
        ssum(low, "hvac_virtual_charge") / max(hvac_vch, 1e-9)
        + ssum(high, "hvac_virtual_discharge") / max(hvac_vdis, 1e-9)
    )

    storage_ch_total = ev_ch + bes_ch
    q_ev, q_ev_max = _queue_stats(traj, "q_ev_deadline")
    q_hvac, q_hvac_max = _queue_stats(traj, "q_hvac")
    q_bes = smean(traj, "q_soc")
    q_carbon = smean(traj, "q_carbon")
    backlog = q_hvac + q_bes + q_ev + q_carbon
    return dict(
        net_cost=ele + cc_total + curtail_cost - v2g_credit,
        co2=co2, carbon_quota=quota, carbon_excess=measure_carbon(co2, quota),
        renewable_available=ren_avail, renewable_utilization=renewable_utilization,
        curtailment_rate=curtailment_rate, grid_energy=grid_energy, peak=peak,
        comfort_violation=cv, comfort_violation_hours=sum(fval(d.get("comfort_violation")) > 1e-8 for d in traj) * dt,
        hvac_virtual_throughput=hvac_vch + hvac_vdis, hvac_carbon_response_score=hvac_carbon_response_score,
        bes_final_soc=fval(last(traj, "bes_end", last(traj, "soc"))), bes_dev=bes_dev,
        bes_throughput=bes_ch + bes_dis, bes_low_carbon_charge_ratio=bes_low_carbon_ch / max(bes_ch, 1e-9),
        ev_term=ev_term, ev_dis=ev_dis, ev_throughput=ev_ch + ev_dis,
        storage_low_carbon_charge_ratio=(ev_low_carbon_ch + bes_low_carbon_ch) / max(storage_ch_total, 1e-9),
        queue_backlog=backlog, q_hvac_max=q_hvac_max, q_bes_max=smax(traj, "q_soc"),
        q_ev_max=q_ev_max, q_carbon_max=smax(traj, "q_carbon"), q_carbon_mean=q_carbon,
        action_correction_magnitude=smean(traj, "ActionCorrectionMagnitude"),
        decision_time_ms=smean(traj, "decision_time_ms"),
    )


def trajectory_rows(traj, cfg=None):
    """导出图 4-4 的逐时物理量。"""
    from parkies.metrics.schema import TRACE_COLUMNS
    dt = cfg.dt if cfg is not None else 1.
    return [dict(Hour=i * dt, **{k: d[k] for k in TRACE_COLUMNS}) for i, d in enumerate(traj)]
