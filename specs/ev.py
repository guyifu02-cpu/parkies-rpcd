# -*- coding: utf-8 -*-
from __future__ import annotations

"""EV 车队规格：车型构成、渗透率、SOC 分布、停留时长、V2G 意愿等（A3）。"""

from parkies.framework.cases import EVExperimentSpec
from parkies.core.numeric import clip as _clip
from parkies.framework.cases import _spec
from parkies.framework.cases import as_cases
from typing import Dict, List, Optional, Sequence, Tuple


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


def homogeneity_specs() -> List[EVExperimentSpec]:
    """Conservative normal-scenario EV heterogeneity cases.

    These cases are intended for A-series mechanism explanation, not EV pressure
    boundary testing.  Extreme taxi/bus stress and very high targets are kept out of
    core A3 so that A3 isolates ordinary fleet heterogeneity under the nominal day.
    """
    hom = dict(count=50, cap=70, p_ch=15, p_dis=10, init=0.62, target=0.80, soc_min=0.20, soc_max=0.92,
               price_sens=1.0, soc_sens=1.0, bias=-0.9, subsidy_sens=0.6, carbon_sens=0.7)
    return [
        _spec("A3-1_homogeneity", "H0_HomogeneousFull",
              "All four aggregate EV classes use identical physical and user parameters under common commute windows.",
              overrides={"ev_mobility_profile": "uniform"},
              ev_types=make_ev_types(homogeneous_params=hom),
              tag="EV同质基准", mech="Homogeneous mobile storage baseline under nominal operation."),
        _spec("A3-1_homogeneity", "H1_Homo_MildSOCDispersion",
              "Homogeneous fleet with mild type-level initial-SOC dispersion.",
              overrides={"ev_mobility_profile": "uniform"},
              ev_types=make_ev_types(homogeneous_params=hom, init_soc={"private": 0.50, "taxi": 0.58, "bus": 0.68, "logistic": 0.72}),
              tag="SOC异质", mech="Mild SOC dispersion changes flexible charging/V2G room."),
        _spec("A3-1_homogeneity", "H2_Homo_MildDeadlineHetero",
              "Homogeneous physical fleet with nominal type-specific plug-in windows.",
              overrides={"ev_mobility_profile": "typed_uniform_energy"},
              ev_types=make_ev_types(homogeneous_params=hom),
              tag="deadline异质", mech="Nominal deadline heterogeneity without service-boundary stress."),
        _spec("A3-1_homogeneity", "H3_Hetero_TypeOnly",
              "Different vehicle capacities/power/targets with common commute availability.",
              overrides={"ev_mobility_profile": "commute"},
              ev_types=make_ev_types(),
              tag="车型异质", mech="Physical vehicle-class heterogeneity changes aggregate power and SOC margins."),
        _spec("A3-1_homogeneity", "H4_HeterogeneousNominal",
              "Nominal heterogeneous EV fleet with type-specific availability and driving profile.",
              overrides={"ev_mobility_profile": "typed"},
              ev_types=make_ev_types(),
              tag="完全异质", mech="Realistic but non-extreme mobile-storage heterogeneity."),
    ]


def type_mix_specs() -> List[EVExperimentSpec]:
    """Mild type-mix cases; no taxi/bus stress windows in core A3."""
    mixes = [
        ("T0_Balanced", mix_counts(50, 50, 50, 50), "Balanced four-class fleet."),
        ("T1_PrivateDominant", mix_counts(140, 20, 20, 20), "Private-car dominant fleet with longer average dwell time."),
        ("T2_TaxiMild", mix_counts(80, 70, 25, 25), "Moderately taxi-rich fleet without fragmented stress windows."),
        ("T3_BusMild", mix_counts(80, 25, 55, 40), "Moderately bus-rich fleet under nominal depot availability."),
        ("T4_LogisticMild", mix_counts(70, 25, 25, 80), "Moderately logistics/public-service rich fleet."),
        ("T5_PublicServiceBalanced", mix_counts(60, 40, 40, 60), "Public-service oriented but non-extreme fleet."),
        ("T6_PrivatePublicFlexible", mix_counts(100, 20, 20, 60), "Long-dwell private and public-service vehicles dominate."),
    ]
    out = []
    for name, counts, desc in mixes:
        out.append(_spec("A3-2_type_mix", name, desc,
                         ev_types=make_ev_types(counts=counts),
                         tag="EV车型结构", mech="Fleet composition changes flexible-storage availability under nominal conditions."))
    return out


def _level_specs(group, levels, label, desc, *, ev=None, ov=None, tag="", mech=""):
    """统一的"档位 → 变体"生成器：四类同构扫描（渗透率/目标SOC/碳激励/V2G意愿）共用。"""
    out = []
    for v in levels:
        out.append(_spec(group, label(v), desc(v),
                         ev_types=make_ev_types(**(ev(v) if ev else {})),
                         overrides=(ov(v) if ov else None),
                         tag=tag, mech=mech))
    return out


def penetration_specs() -> List[EVExperimentSpec]:
    """EV 渗透率 0.6x / 0.8x / 1.0x / 1.2x / 1.4x。"""
    return _level_specs(
        "A3-3_penetration", [0.60, 0.80, 1.00, 1.20, 1.40],
        lambda v: f"P{int(v*100):03d}_EVPen{v:.2f}x",
        lambda v: f"EV fleet count scaled to {v:.2f}x nominal under normal operation.",
        ev=lambda v: dict(counts=scale_counts(v)),
        tag="渗透率",
        mech="EV penetration affects available mobile storage and must-charge demand without turning A3 into a pressure test.")


def soc_distribution_specs() -> List[EVExperimentSpec]:
    cases = [
        ("SOC0_MildLowMean045", {"private": 0.45, "taxi": 0.42, "bus": 0.62, "logistic": 0.50}, "Mildly low initial SOC."),
        ("SOC1_LowMixed", {"private": 0.50, "taxi": 0.45, "bus": 0.68, "logistic": 0.55}, "Low/mixed initial SOC."),
        ("SOC2_Nominal", None, "Nominal initial SOC."),
        ("SOC3_HighMixed", {"private": 0.72, "taxi": 0.60, "bus": 0.82, "logistic": 0.68}, "Higher initial SOC."),
        ("SOC4_BimodalMild", {"private": 0.45, "taxi": 0.55, "bus": 0.80, "logistic": 0.75}, "Mild bimodal SOC distribution."),
    ]
    out = []
    for name, init, desc in cases:
        out.append(_spec("A3-4_soc_distribution", name, desc,
                         ev_types=make_ev_types(init_soc=init) if init is not None else make_ev_types(),
                         tag="初始SOC", mech="Initial SOC distribution changes must-charge energy and V2G headroom."))
    return out


def target_soc_specs() -> List[EVExperimentSpec]:
    """统一目标 SOC 0.76 / 0.80 / 0.82 / 0.85。"""
    return _level_specs(
        "A3-5_target_soc", [0.76, 0.80, 0.82, 0.85],
        lambda v: f"TAR{int(v*100):02d}_Target{v:.2f}",
        lambda v: f"Unified EV target SOC {v:.2f} in a conservative normal-service range.",
        ev=lambda v: dict(target_soc=v),
        tag="目标SOC",
        mech="Moderate target-SOC variation tests deadline-aware service without extreme infeasibility.")


def dwell_time_specs() -> List[EVExperimentSpec]:
    modes = [
        ("D0_LongDwellPlus20", "long_plus20", "Plug-in windows expanded by about 20%."),
        ("D1_NominalDwell", "typed", "Nominal type-specific plug-in windows."),
        ("D2_ShortDwellMinus20", "short_minus20", "Plug-in windows shortened by about 20%."),
    ]
    return [_spec("A3-6_dwell_deadline", name, desc,
                  ev_types=make_ev_types(),
                  overrides={"ev_mobility_profile": mode},
                  tag="停留时间/deadline", mech="Nominal dwell-window variation tests EV recoverability without boundary stress.")
            for name, mode, desc in modes]


def v2g_willingness_specs() -> List[EVExperimentSpec]:
    """V2G 意愿 0 / 0.25 / 0.5 / 0.75 / 1.0。"""
    return _level_specs(
        "A3-7_v2g_willingness", [0.00, 0.25, 0.50, 0.75, 1.00],
        lambda v: f"W{int(v*100):03d}_V2GWill{v:.2f}",
        lambda v: f"Aggregate V2G willingness/discharging capacity scaled to {v:.2f}.",
        ev=lambda v: dict(discharge_scale=v if v > 0 else 0.0),
        ov=lambda v: {"exp_v2g_enabled": bool(v > 0)},
        tag="V2G意愿",
        mech="V2G is not free storage; user willingness controls available discharge power.")


def v2g_degradation_and_incentive_specs() -> List[EVExperimentSpec]:
    deg = [
        ("DEG0_NoDegCost", 0.00, 0.00),
        ("DEG1_LowDegCost", 0.08, 0.02),
        ("DEG2_MidDegCost", 0.20, 0.05),
        ("DEG3_HighDegCost", 0.50, 0.12),
        ("DEG4_VeryHighDegCost", 1.00, 0.25),
    ]
    inc = [
        ("INC0_NoSubsidy", 0.0, 0.0),
        ("INC1_LowSubsidy", 0.10, 0.5),
        ("INC2_MidSubsidy", 0.30, 1.0),
        ("INC3_HighSubsidy", 0.50, 1.5),
        ("INC4_VeryHighSubsidy", 1.00, 2.0),
    ]
    out: List[EVExperimentSpec] = []
    for name, dis_c, ch_c in deg:
        out.append(_spec("A3-7b_v2g_degradation", name, f"EV battery degradation proxy costs dis={dis_c}, ch={ch_c}.",
                         ev_types=make_ev_types(), overrides={"ev_deg_cost_dis": dis_c, "ev_deg_cost_ch": ch_c},
                         tag="电池退化", mech="Higher degradation cost suppresses V2G and transfers flexibility to BES/HVAC."))
    for name, subsidy_max, sens in inc:
        out.append(_spec("A3-7c_v2g_incentive", name, f"EV V2G/low-carbon participation subsidy maximum {subsidy_max}.",
                         ev_types=make_ev_types(subsidy_scale=sens), overrides={"subsidy_max": subsidy_max},
                         tag="激励补贴", mech="Incentives can unlock V2G, but too high subsidy increases net system cost."))
    return out


def price_carbon_response_specs() -> List[EVExperimentSpec]:
    specs = [
        _spec("A3-8_price_carbon_deadline", "C0_PriceOnly", "EV responds to electricity price; carbon profile is flattened.",
              ev_types=make_ev_types(carbon_scale=0.0), overrides={"exp_fixed_carbon_factor": True},
              tag="价格响应", mech="Price-only charging may shift energy into low-price but not necessarily low-carbon periods."),
        _spec("A3-8_price_carbon_deadline", "C1_FixedCarbon", "Fixed carbon factor with price signal.",
              ev_types=make_ev_types(carbon_scale=0.3), overrides={"exp_fixed_carbon_factor": True},
              tag="固定碳因子", mech="Fixed carbon signals cannot represent time-varying low-carbon windows."),
        _spec("A3-8_price_carbon_deadline", "C2_DynamicCarbon", "Dynamic carbon factor with stronger carbon scaling.",
              ev_types=make_ev_types(carbon_scale=1.5),
              tag="动态碳因子", mech="Dynamic carbon factor guides low-carbon charging."),
        _spec("A3-8_price_carbon_deadline", "C3_PriceDynamicCarbon", "Price and dynamic carbon are both active.",
              ev_types=make_ev_types(carbon_scale=1.0), tag="电价+动态碳", mech="Price-carbon coordination creates economic low-carbon scheduling."),
        _spec("A3-8_price_carbon_deadline", "C4_FullRPCD", "Price, renewable, dynamic carbon and deadline are active.",
              ev_types=make_ev_types(carbon_scale=1.0), tag="完整RPCD", mech="Deadline signal protects user service while price/carbon reduce operating cost."),
        _spec("A3-8b_price_carbon_mismatch", "PC0_Aligned", "Low electricity price aligns with low carbon factor.",
              ev_types=make_ev_types(), tag="电碳同向"),
        _spec("A3-8b_price_carbon_mismatch", "PC1_PartialMismatch", "Electricity price and carbon factor are partially mismatched.",
              ev_types=make_ev_types(), tag="电碳部分错位"),
        _spec("A3-8b_price_carbon_mismatch", "PC2_Conflict", "Low electricity price conflicts with high carbon factor.",
              ev_types=make_ev_types(), tag="电碳冲突"),
    ]
    return specs


def carbon_quota_incentive_specs() -> List[EVExperimentSpec]:
    """EV 碳配额激励强度 0 / 0.25 / 0.5 / 1.0 / 1.5。"""
    return _level_specs(
        "A3-8c_carbon_quota_incentive", [0.0, 0.25, 0.50, 1.00, 1.50],
        lambda v: f"CQ{int(v*100):03d}_CarbonQuotaIncent{v:.2f}",
        lambda v: f"EV carbon-quota incentive intensity {v:.2f}x.",
        ev=lambda v: dict(subsidy_scale=1.0 + v, carbon_scale=1.0 + 0.5 * v),
        ov=lambda v: {"ev_carbon_quota_rate": v, "subsidy_max": min(0.3 + 0.2 * v, 0.8)},
        tag="EV碳配额激励",
        mech="Carbon-quota incentive transfers low-carbon value to EV users and changes V2G willingness.")


def core_ev_specs() -> List[EVExperimentSpec]:
    """Default A3 core pack: conservative nominal EV heterogeneity only."""
    out: List[EVExperimentSpec] = []
    out += homogeneity_specs()
    out += type_mix_specs()
    out += penetration_specs()
    out += soc_distribution_specs()
    out += target_soc_specs()
    out += dwell_time_specs()
    out += v2g_willingness_specs()
    return out


def full_ev_specs() -> List[EVExperimentSpec]:
    out = core_ev_specs()
    out += v2g_degradation_and_incentive_specs()
    out += price_carbon_response_specs()
    out += carbon_quota_incentive_specs()
    return out


@as_cases("object")
def selected_ev_specs(mode: str = "core", groups: Optional[Sequence[str]] = None) -> List[EVExperimentSpec]:
    specs = full_ev_specs() if mode == "full" else core_ev_specs()
    if not groups:
        return specs
    wanted = set(groups)
    return [s for s in specs if s.group in wanted or s.group.split("_", 1)[0] in wanted]


def ev_fleet_specs():
    """A3 主实验。各扫描轴共用修订后的车型出行基准。"""
    return selected_ev_specs(mode="core")
