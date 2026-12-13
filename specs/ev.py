# -*- coding: utf-8 -*-
from __future__ import annotations

"""EV 车队规格：车型构成、渗透率（A3）。"""

from parkies.framework.cases import EVExperimentSpec
from parkies.core.numeric import clip as _clip
from parkies.framework.cases import _spec
from parkies.framework.cases import as_cases
from typing import Dict, List, Optional, Tuple


EVType = Tuple[str, int, float, float, float, float, float, float, float, float, float, float, float, float]


TYPE_ORDER = ("private", "taxi", "bus", "logistic")


BASE_TYPE_PARAMS: Dict[str, Dict[str, float]] = {
    "private": dict(count=120, cap=50, p_ch=7,  p_dis=5,  init=0.70, target=0.80, soc_min=0.20, soc_max=0.95,
                    price_sens=1.5, soc_sens=1.2, bias=-1.0, subsidy_sens=0.8, carbon_sens=1.0),
    "taxi":    dict(count=40,  cap=60, p_ch=30, p_dis=20, init=0.50, target=0.85, soc_min=0.20, soc_max=0.90,
                    price_sens=1.0, soc_sens=0.5, bias=-0.5, subsidy_sens=0.5, carbon_sens=0.8),
    "bus":     dict(count=20,  cap=200,p_ch=60, p_dis=40, init=0.80, target=0.90, soc_min=0.30, soc_max=0.90,
                    price_sens=0.5, soc_sens=2.0, bias=-1.5, subsidy_sens=0.3, carbon_sens=0.3),
    "logistic":dict(count=20,  cap=80, p_ch=22, p_dis=15, init=0.60, target=0.50, soc_min=0.20, soc_max=0.90,
                    price_sens=1.8, soc_sens=0.3, bias=-1.2, subsidy_sens=0.6, carbon_sens=0.6),
}


def _scale_ev_types(count_scale: float = 1.0, target_delta: float = 0.0, init_delta: float = 0.0):
    """Return EV type tuples scaled around the v72a standard-case fleet.

    Tuple format: (name, n, cap, p_ch, p_dis, soc_init, soc_ref, soc_min,
    soc_max, price_w, soc_w, bias, subsidy_w, carbon_w).
    """
    base = make_ev_types()
    out = []
    for t in base:
        tt = list(t)
        tt[1] = int(max(0, round(float(tt[1]) * count_scale)))
        tt[5] = max(float(tt[7]), min(float(tt[8]), float(tt[5]) + init_delta))
        tt[6] = max(float(tt[7]), min(float(tt[8]), float(tt[6]) + target_delta))
        out.append(tuple(tt))
    return tuple(out)


def _ev_profile_private_dominant(target_delta: float = 0.0, init_delta: float = 0.0):
    """Commuter/private-car dominated EV fleet for E3 generalization."""
    return (
        ("private", 220, 50, 7, 5, max(0.2, min(0.95, 0.70 + init_delta)), max(0.2, min(0.95, 0.80 + target_delta)), 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),
        ("taxi", 18, 60, 30, 20, max(0.2, min(0.90, 0.50 + init_delta)), max(0.2, min(0.90, 0.85 + target_delta)), 0.2, 0.90, 1.0, 0.5, -0.5, 0.5, 0.8),
        ("bus", 8, 200, 60, 40, max(0.3, min(0.90, 0.80 + init_delta)), max(0.3, min(0.90, 0.90 + target_delta)), 0.3, 0.90, 0.5, 2.0, -1.5, 0.3, 0.3),
        ("logistic", 12, 80, 22, 15, max(0.2, min(0.90, 0.60 + init_delta)), max(0.2, min(0.90, 0.50 + target_delta)), 0.2, 0.90, 1.8, 0.3, -1.2, 0.6, 0.6),
    )


def _ev_profile_taxi_like(target_delta: float = 0.0, init_delta: float = -0.05):
    """High-turnover taxi/logistics fleet with short effective controllable windows."""
    return (
        ("private", 70, 50, 7, 5, max(0.2, min(0.95, 0.65 + init_delta)), max(0.2, min(0.95, 0.82 + target_delta)), 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),
        ("taxi", 120, 60, 30, 20, max(0.2, min(0.90, 0.45 + init_delta)), max(0.2, min(0.90, 0.88 + target_delta)), 0.2, 0.90, 1.0, 0.5, -0.5, 0.5, 0.8),
        ("bus", 10, 200, 60, 40, max(0.3, min(0.90, 0.78 + init_delta)), max(0.3, min(0.90, 0.90 + target_delta)), 0.3, 0.90, 0.5, 2.0, -1.5, 0.3, 0.3),
        ("logistic", 80, 80, 22, 15, max(0.2, min(0.90, 0.55 + init_delta)), max(0.2, min(0.90, 0.60 + target_delta)), 0.2, 0.90, 1.8, 0.3, -1.2, 0.6, 0.6),
    )


def _ev_profile_public_service(target_delta: float = 0.0, init_delta: float = 0.0):
    """Bus/logistics-heavy fleet with larger batteries and stronger V2G potential."""
    return (
        ("private", 60, 50, 7, 5, max(0.2, min(0.95, 0.70 + init_delta)), max(0.2, min(0.95, 0.80 + target_delta)), 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),
        ("taxi", 30, 60, 30, 20, max(0.2, min(0.90, 0.50 + init_delta)), max(0.2, min(0.90, 0.85 + target_delta)), 0.2, 0.90, 1.0, 0.5, -0.5, 0.5, 0.8),
        ("bus", 55, 200, 60, 40, max(0.3, min(0.90, 0.80 + init_delta)), max(0.3, min(0.90, 0.90 + target_delta)), 0.3, 0.90, 0.5, 2.0, -1.5, 0.3, 0.3),
        ("logistic", 55, 80, 22, 15, max(0.2, min(0.90, 0.60 + init_delta)), max(0.2, min(0.90, 0.55 + target_delta)), 0.2, 0.90, 1.8, 0.3, -1.2, 0.6, 0.6),
    )


def make_ev_types(
    counts: Optional[Dict[str, int]] = None,
    init_soc: Optional[Dict[str, float] | float] = None,
    target_soc: Optional[Dict[str, float] | float] = None,
    cap_scale: float = 1.0,
    charge_scale: float = 1.0,
    discharge_scale: float = 1.0,
    discharge_scale_by_type: Optional[Dict[str, float]] = None,
    subsidy_scale: float = 1.0,
    carbon_scale: float = 1.0,
    homogeneous_params: Optional[Dict[str, float]] = None,
) -> Tuple[EVType, EVType, EVType, EVType]:
    """Create a four-type heterogeneous EV fleet tuple compatible with CampusConfig."""
    out: List[EVType] = []
    counts = counts or {}
    discharge_scale_by_type = discharge_scale_by_type or {}

    def val(x, key, default):
        if isinstance(x, dict):
            return float(x.get(key, default))
        if x is None:
            return float(default)
        return float(x)

    for typ in TYPE_ORDER:
        p = dict(BASE_TYPE_PARAMS[typ])
        if homogeneous_params is not None:
            # 保留四个聚合类别以维持动作布局，但赋予完全相同的物理/用户参数。
            p.update(homogeneous_params)
        n = int(counts.get(typ, p["count"]))
        cap = float(p["cap"]) * float(cap_scale)
        p_ch = float(p["p_ch"]) * float(charge_scale)
        p_dis = float(p["p_dis"]) * float(discharge_scale) * float(discharge_scale_by_type.get(typ, 1.0))
        s0 = _clip(val(init_soc, typ, p["init"]), 0.05, 0.98)
        st = _clip(val(target_soc, typ, p["target"]), 0.05, 0.98)
        out.append((
            typ, n, cap, p_ch, p_dis, s0, st, float(p["soc_min"]), float(p["soc_max"]),
            float(p["price_sens"]), float(p["soc_sens"]), float(p["bias"]),
            float(p["subsidy_sens"]) * float(subsidy_scale),
            float(p["carbon_sens"]) * float(carbon_scale),
        ))
    return tuple(out)  # type: ignore[return-value]


def scale_counts(scale: float) -> Dict[str, int]:
    return {k: max(1, int(round(BASE_TYPE_PARAMS[k]["count"] * scale))) for k in TYPE_ORDER}


def mix_counts(private: int, taxi: int, bus: int, logistic: int) -> Dict[str, int]:
    return {"private": int(private), "taxi": int(taxi), "bus": int(bus), "logistic": int(logistic)}


def type_mix_specs() -> List[EVExperimentSpec]:
    """Mild type-mix cases; no taxi/bus stress windows in core A3."""
    mixes = [
        ("T_balanced", mix_counts(50, 50, 50, 50), "Balanced four-class fleet."),
        ("T_private_dominant", mix_counts(140, 20, 20, 20), "Private-car dominant fleet with longer average dwell time."),
        ("T_taxi_dominant", mix_counts(70, 80, 25, 25), "Moderately taxi-rich fleet without fragmented stress windows."),
        ("T_bus_dominant_mild", mix_counts(55, 25, 80, 40), "Moderately bus-rich fleet under nominal depot availability."),
        ("T_logistic_dominant", mix_counts(70, 25, 25, 80), "Moderately logistics/public-service rich fleet."),
    ]
    out = []
    for name, counts, desc in mixes:
        out.append(_spec("A3-2_type_mix", name, desc,
                         ev_types=make_ev_types(counts=counts),
                         tag="EV车型结构", mech="Fleet composition changes flexible-storage availability under nominal conditions."))
    return out


@as_cases("object")
def ev_fleet_specs():
    """图 4-17、4-18 共用四车型基准。"""
    return type_mix_specs() + [
        _spec("A3-3_penetration", f"P{v:.2f}x".replace(".", "p"), f"EV penetration {v}",
              ev_types=make_ev_types(counts=scale_counts(v)))
        for v in (.5, .75, 1., 1.25)
    ]
