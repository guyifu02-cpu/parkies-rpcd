# -*- coding: utf-8 -*-
"""安全层：统一安全动作投影（GSAOM）。"""


# ==========================================================================
# 并入自 lyapunov.py
# ==========================================================================

import numpy as np
from parkies.core.numeric import vec_str
from parkies.model.coordination import marginal as _coord
from parkies.model.resources import ev as _ev, hvac as _hvac



# ==========================================================================
# 并入自 safety_projection.py
# ==========================================================================

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence
from parkies.core.diagnostics import failure_counts, note_failure


@dataclass
class GSAOMReport:
    """Standard output container for Unified-GSAOM."""
    coord_action: np.ndarray
    safe_action: np.ndarray
    delta_action: np.ndarray
    correction_magnitude: float
    violation_report: Dict[str, Any] = field(default_factory=dict)
    active_constraint_flags: str = "comfort=0;bes=0;ev=0;carbon=0"
    module_reports: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def as_diag(self) -> Dict[str, Any]:
        """Return a flat diagnostic dictionary for CSV logging."""
        return {
            "GSAOM_CoordAction": vec_str(_as_vec(self.coord_action), ndigits=6),
            "GSAOM_SafeAction": vec_str(_as_vec(self.safe_action), ndigits=6),
            "GSAOM_DeltaAction": vec_str(_as_vec(self.delta_action), ndigits=6),
            "GSAOM_CorrectionMagnitude": float(self.correction_magnitude),
            "GSAOM_ActiveConstraintFlags": str(self.active_constraint_flags),
        }


class UnifiedGSAOM:
    """Paper-facing Unified-GSAOM interface.

    The public methods are named as in the thesis/paper:
        project_ev(), project_bes(), project_hvac(), project_carbon().

    Each method delegates to the environment's implementation to preserve the
    validated control behavior.  This avoids having Phase2A/2B/2C development
    names appear in the final control chain.
    """

    def __init__(self, env: Any):
        self.env = env

    def project_ev(self, t: int, ev_actions: Sequence[float], *, price: float = 0.0, mu: float = 0.5):
        return project_ev(self.env, t, ev_actions, price=price, mu=mu)

    def project_bes(self, t: int, charge_kw: float, discharge_kw: float):
        return project_bes(self.env, t, charge_kw, discharge_kw)

    def project_hvac(self, t: int, hvac_power, *, hvac_enabled: bool = True,
                     comfort_on: bool = True, hvac_min: float = 0.0):
        return project_hvac(self.env, 
            t, hvac_power,
            hvac_enabled=hvac_enabled,
            comfort_on=comfort_on,
            hvac_min=hvac_min,
        )

    def project_carbon(self, t: int, base_load: float, hvac_power, pv: float, wt: float,
                       bes_charge_kw: float, bes_discharge_kw: float, ev_actions,
                       *, bes_required_now: float = 0.0, price: float = 0.0, mu: float = 0.5):
        return project_carbon(self.env, 
            t, base_load, hvac_power, pv, wt, bes_charge_kw, bes_discharge_kw, ev_actions,
            bes_required_now=bes_required_now,
            price=price,
            mu=mu,
        )

    @staticmethod
    def build_report(coord_action, safe_action,
                     *, coord_violation_report: Optional[Dict[str, Any]] = None,
                     executed_violation_report: Optional[Dict[str, Any]] = None,
                     module_reports: Optional[Dict[str, Dict[str, Any]]] = None) -> GSAOMReport:
        coord = _as_vec(coord_action)
        safe = _as_vec(safe_action)
        if coord.shape != safe.shape:
            n = max(coord.size, safe.size)
            coord = np.pad(coord, (0, max(0, n - coord.size)))[:n]
            safe = np.pad(safe, (0, max(0, n - safe.size)))[:n]
        delta = safe - coord
        correction = float(np.sum(np.abs(delta)))
        evr = executed_violation_report or {}
        cvr = coord_violation_report or {}
        violation_report = {
            "CoordFinalViolationFOM": float(cvr.get("ViolationFOMFinal", 0.0)),
            "ExecutedFinalViolationFOM": float(evr.get("ViolationFOMFinal", 0.0)),
            "CoordPathViolationFOM": float(cvr.get("ViolationFOMPath", cvr.get("ViolationFOM", 0.0))),
            "ExecutedPathViolationFOM": float(evr.get("ViolationFOMPath", evr.get("ViolationFOM", 0.0))),
            "CoordFinalActiveConstraintFlags": str(cvr.get("ActiveConstraintFlagsFinal", "comfort=0;bes=0;ev=0;carbon=0")),
            "ExecutedFinalActiveConstraintFlags": str(evr.get("ActiveConstraintFlagsFinal", "comfort=0;bes=0;ev=0;carbon=0")),
        }
        flags = violation_report["ExecutedFinalActiveConstraintFlags"]
        return GSAOMReport(
            coord_action=coord,
            safe_action=safe,
            delta_action=delta,
            correction_magnitude=correction,
            violation_report=violation_report,
            active_constraint_flags=flags,
            module_reports=module_reports or {},
        )


def _record_guard_failure(env, name: str) -> None:
    """记录安全守卫的降级次数（不改变控制行为，只让静默失效变得可观测）。

    统一走 parkies.core.diagnostics.note_failure：全库只有一套降级计数器，
    安全守卫用 "gsaom." 前缀区分，其余模块用各自的模块名。
    """
    note_failure(env, "gsaom." + name)


def gsaom_failure_counts(env) -> dict:
    """返回本次运行中各守卫的降级次数（正常应为空）。

    数据来自统一计数器 parkies.core.diagnostics.failure_counts，
    这里只取 "gsaom." 前缀的条目。
    """
    return {k[len("gsaom."):]: v for k, v in failure_counts(env).items()
            if k.startswith("gsaom.")}


def _as_vec(x) -> np.ndarray:
    try:
        return np.asarray(x, dtype=float).reshape(-1)
    except Exception:
        return np.zeros(0, dtype=float)


# ======================================================================
# 安全投影：EV（原 env.project_ev + resources.ev._ev_grid_headroom）
# ======================================================================



def project_ev(env, t: int, ev_actions: list[float], price: float = 0.0, mu: float = 0.5):
    """EV 动作投影（逐类限幅 + 服务优先）。

    输入：EV 聚合预算动作、可用窗口/SOC/截止约束
    1. 逐类功率限幅（p_ch/p_dis、SOC 余量、V2G 可恢复量）
    2. 必须充电服务保护
    3. 安全投影与诊断记录
    输出：投影后的 EV 动作

    """
    cfg = env.cfg
    n = int(getattr(env.ev, "n_types", 0))
    diag = {
        "GSAOMEVGuardActive": 0,
        "GSAOMEVGuardTriggered": 0,
        "EVGuardChargeAddKW": 0.0,
        "EVGuardDischargeTrimKW": 0.0,
        "EVGuardRequiredChargeKWByType": env._diag_vec_str(np.zeros(n)),
        "EVGuardRecoverMarginKWhByType": env._diag_vec_str(np.zeros(n)),
        "EVGuardTriggeredByType": env._diag_vec_str(np.zeros(n)),
        "EVGuardDepartureSlotByType": env._diag_vec_str(np.zeros(n)),
        "EVGuardActionBeforeByType": env._diag_vec_str(np.zeros(n)),
        "EVGuardActionAfterByType": env._diag_vec_str(np.zeros(n)),
    }
    actions = [float(x) for x in list(ev_actions)]
    if len(actions) < n:
        actions += [0.0] * (n - len(actions))
    actions = actions[:n]
    active = bool(cfg.gsaom_enabled) and bool(cfg.gsaom_ev_guard_enabled)
    if bool(cfg.gsaom_apply_to_lyapunov_only):
        active = active and bool(cfg.lyapunov_enabled)
    if not active or n <= 0:
        return actions, diag

    before = np.asarray(actions, dtype=float).copy()
    req_kw_by = np.zeros(n, dtype=float)
    margin_by = np.zeros(n, dtype=float)
    trig_by = np.zeros(n, dtype=float)
    dep_by = np.zeros(n, dtype=float) - 1.0
    dt = float(cfg.dt)
    eta_ch = float(getattr(env.ev, "eta_ch", 1.0))
    eta_dis = float(getattr(env.ev, "eta_dis", 1.0))
    margin_kwh = float(cfg.gsaom_ev_guard_charge_margin_kwh)
    try:
        states = env.ev_ctrl.all_states(env, int(t))
    except Exception:
        _record_guard_failure(env, "ev_states")
        states = []
    for i in range(n):
        try:
            if i >= len(states):
                continue
            st = states[i]
            if not bool(getattr(st, "available", False)):
                actions[i] = 0.0
                continue
            dep = _ev._ev_next_departure_slot(env, i, int(t))
            if dep is None:
                continue
            dep_by[i] = float(dep)
            p_ch = max(float(getattr(st, "p_ch", 0.0)), 1e-9)
            p_dis = max(float(getattr(st, "p_dis", 0.0)), 1e-9)
            target = float(getattr(st, "target", getattr(st, "soc_ref", 0.0)))
            soc0 = float(getattr(st, "soc", 0.0))
            # Energy consumed from the current step through the next
            # departure check.  This matches EVFleet.step(), which subtracts
            # drive energy before departure gap accounting at each slot.
            if hasattr(env, "ev_drive_by_type"):
                drive_to_dep = float(np.sum(env.ev_drive_by_type[i, int(t):int(dep)+1]))
            elif hasattr(env, "ev_drive"):
                cap = max(float(getattr(st, "cap", 1.0)), 1.0)
                drive_to_dep = float(np.sum(env.ev_drive[int(t):int(dep)+1])) * cap / max(float(getattr(env.ev, "total_cap", cap)), 1.0)
            else:
                drive_to_dep = 0.0
            future_slots = 0.0
            if hasattr(env, "ev_avail"):
                for k in range(int(t) + 1, int(dep) + 1):
                    if bool(env.ev_avail[i, k]):
                        future_slots += 1.0
            else:
                future_slots = max(0.0, float(dep - int(t)))
            future_charge_e = p_ch * eta_ch * future_slots * dt
            required_e = max(0.0, target + drive_to_dep + margin_kwh - soc0 - future_charge_e)
            required_kw = min(p_ch, required_e / max(eta_ch * dt, 1e-9))
            req_kw_by[i] = float(required_kw)
            a0 = float(actions[i])
            if required_kw > float(cfg.gsaom_ev_guard_eps_kw):
                # Current action must be charging, not V2G.  Otherwise the
                # next departure can fail even if the old urgent must-charge
                # lower bound is satisfied.
                old_ch = max(a0, 0.0) * p_ch
                old_dis = max(-a0, 0.0) * p_dis
                new_ch = max(old_ch, required_kw)
                actions[i] = float(np.clip(new_ch / max(p_ch, 1e-9), 0.0, 1.0))
                diag["EVGuardChargeAddKW"] += max(0.0, new_ch - old_ch)
                diag["EVGuardDischargeTrimKW"] += old_dis
                trig_by[i] = 1.0
                continue

            # If there is no required current charge, still cap V2G so the
            # EV can recover before the next departure after the discharge.
            margin_e = soc0 + future_charge_e - drive_to_dep - target - margin_kwh
            margin_by[i] = float(margin_e)
            if a0 < 0.0:
                max_dis_kw = max(0.0, margin_e) * eta_dis / max(dt, 1e-9)
                max_dis_norm = float(np.clip(max_dis_kw / max(p_dis, 1e-9), 0.0, 1.0))
                if abs(a0) > max_dis_norm:
                    old_dis = abs(a0) * p_dis
                    new_dis = max_dis_norm * p_dis
                    actions[i] = -max_dis_norm
                    diag["EVGuardDischargeTrimKW"] += max(0.0, old_dis - new_dis)
                    trig_by[i] = 1.0
        except Exception:
            _record_guard_failure(env, "ev_per_type")
            continue
    diag["GSAOMEVGuardActive"] = 1
    diag["GSAOMEVGuardTriggered"] = 1 if float(np.sum(trig_by)) > 0 else 0
    diag["EVGuardRequiredChargeKWByType"] = env._diag_vec_str(req_kw_by)
    diag["EVGuardRecoverMarginKWhByType"] = env._diag_vec_str(margin_by)
    diag["EVGuardTriggeredByType"] = env._diag_vec_str(trig_by)
    diag["EVGuardDepartureSlotByType"] = env._diag_vec_str(dep_by)
    diag["EVGuardActionBeforeByType"] = env._diag_vec_str(before)
    diag["EVGuardActionAfterByType"] = env._diag_vec_str(np.asarray(actions, dtype=float))
    try:
        env._gsaom_ev_required_charge_kw_by_type = np.asarray(req_kw_by, dtype=float).copy()
    except Exception:
        _record_guard_failure(env, "ev_req_export")
    return actions, diag


# ======================================================================
# 安全投影：BES / HVAC / 碳预算（原 env.ParkIESEnv.project_*，已并入安全层）
# ======================================================================

def project_bes(env, t: int, bc: float, bd: float):
    """BES 动作投影（SOC/功率限幅 + 可恢复性）。

    输入：BES 预算动作
    1. 功率与 SOC 边界裁剪
    2. 可恢复性/终端约束检查
    3. 诊断记录
    输出：投影后的 BES 功率

    """
    cfg = env.cfg
    diag = {
        "GSAOMBESGuardActive": 0,
        "GSAOMBESGuardTriggered": 0,
        "BESGuardSocBefore": float(getattr(env, "soc", 0.0)),
        "BESGuardSocAfterBefore": 0.0,
        "BESGuardSocAfterAfter": 0.0,
        "BESGuardRecoverableLower": 0.0,
        "BESGuardRecoverableUpper": 0.0,
        "BESGuardFutureChargeKWh": 0.0,
        "BESGuardFutureDischargeKWh": 0.0,
        "BESGuardRequiredChargeKW": 0.0,
        "BESGuardRequiredDischargeKW": 0.0,
        "BESGuardChargeAddKW": 0.0,
        "BESGuardChargeTrimKW": 0.0,
        "BESGuardDischargeAddKW": 0.0,
        "BESGuardDischargeTrimKW": 0.0,
    }
    active = env._gsaom_is_active() and bool(cfg.gsaom_bes_guard_enabled)
    if not active:
        try:
            env._gsaom_bes_required_charge_kw = float(max(bc, 0.0)) if float(bc) > 0 else 0.0
        except Exception:
            _record_guard_failure(env, "bes_required_export_inactive")
            env._gsaom_bes_required_charge_kw = 0.0
        return float(max(bc, 0.0)), float(max(bd, 0.0)), diag

    bc0 = float(max(bc, 0.0)); bd0 = float(max(bd, 0.0))
    dt = float(cfg.dt)
    eta_ch = max(float(cfg.eta_ch), 1e-9)
    eta_dis = max(float(cfg.eta_dis), 1e-9)
    pmax = max(float(cfg.bes_p_max), 0.0)
    soc0 = float(getattr(env, "soc", 0.0))
    ref = float(cfg.bes_soc_ref)
    remaining = max(int(cfg.horizon) - int(t) - 1, 0)
    future_charge = pmax * eta_ch * remaining * dt
    future_discharge = pmax * remaining * dt / eta_dis
    margin = max(float(cfg.gsaom_bes_guard_margin_kwh), 0.0)
    # 终端恢复容差：终端 SOC 允许落在 [ref - band, ref + band] 内。
    # band 同时吸收 GSAOM 守卫默认裕度与场景级恢复容差（bes_recovery_tolerance），
    # 保证“机制允许的带”与“可行性判定用的带”是同一个带；
    # 此前 margin > 0 时上下界反号，会被下面的 low > high 兜底静默吞掉。
    band = margin + max(float(cfg.bes_recovery_tolerance or 0.0), 0.0)
    low = max(float(cfg.bes_soc_min), ref - band - future_charge)
    high = min(float(cfg.bes_soc_max), ref + band + future_discharge)
    if low > high:
        # In rare infeasible configurations, prioritize the physical range.
        low = min(low, high)
    soc_after0 = soc0 + eta_ch * bc0 * dt - bd0 * dt / eta_dis
    bc1, bd1 = bc0, bd0
    diag.update({
        "GSAOMBESGuardActive": 1,
        "BESGuardSocAfterBefore": float(soc_after0),
        "BESGuardRecoverableLower": float(low),
        "BESGuardRecoverableUpper": float(high),
        "BESGuardFutureChargeKWh": float(future_charge),
        "BESGuardFutureDischargeKWh": float(future_discharge),
    })

    eps = float(cfg.gsaom_bes_guard_eps_kw)
    # Too low: trim discharge first, then add required charge.
    if soc_after0 < low - 1e-9:
        deficit = low - soc_after0
        if bd1 > 1e-9:
            trim_dis_kw = min(bd1, deficit * eta_dis / max(dt, 1e-9))
            bd1 -= trim_dis_kw
            diag["BESGuardDischargeTrimKW"] += float(trim_dis_kw)
            deficit = max(0.0, deficit - trim_dis_kw * dt / eta_dis)
        if deficit > 1e-9:
            add_ch_kw = min(max(pmax - bc1, 0.0), deficit / max(eta_ch * dt, 1e-9))
            bc1 += add_ch_kw
            diag["BESGuardChargeAddKW"] += float(add_ch_kw)
            diag["BESGuardRequiredChargeKW"] = float(add_ch_kw)
        diag["GSAOMBESGuardTriggered"] = 1
    # Too high: trim charge first, then add terminal discharge if allowed.
    elif soc_after0 > high + 1e-9:
        surplus = soc_after0 - high
        if bc1 > 1e-9:
            trim_ch_kw = min(bc1, surplus / max(eta_ch * dt, 1e-9))
            bc1 -= trim_ch_kw
            diag["BESGuardChargeTrimKW"] += float(trim_ch_kw)
            surplus = max(0.0, surplus - trim_ch_kw * eta_ch * dt)
        if surplus > 1e-9 and bool(cfg.gsaom_bes_guard_allow_terminal_discharge):
            add_dis_kw = min(max(pmax - bd1, 0.0), surplus * eta_dis / max(dt, 1e-9))
            bd1 += add_dis_kw
            diag["BESGuardDischargeAddKW"] += float(add_dis_kw)
            diag["BESGuardRequiredDischargeKW"] = float(add_dis_kw)
        diag["GSAOMBESGuardTriggered"] = 1

    # Avoid simultaneous strong charge/discharge after projection when possible.
    if bc1 > eps and bd1 > eps:
        net_soc = eta_ch * bc1 * dt - bd1 * dt / eta_dis
        if net_soc >= 0.0:
            # Preserve net charging with no simultaneous discharge.
            bc_new = min(pmax, net_soc / max(eta_ch * dt, 1e-9))
            diag["BESGuardDischargeTrimKW"] += float(bd1)
            if bc_new < bc1:
                diag["BESGuardChargeTrimKW"] += float(bc1 - bc_new)
            bc1, bd1 = bc_new, 0.0
        else:
            bd_new = min(pmax, (-net_soc) * eta_dis / max(dt, 1e-9))
            diag["BESGuardChargeTrimKW"] += float(bc1)
            if bd_new < bd1:
                diag["BESGuardDischargeTrimKW"] += float(bd1 - bd_new)
            bc1, bd1 = 0.0, bd_new
        diag["GSAOMBESGuardTriggered"] = 1

    bc1 = float(np.clip(bc1, 0.0, pmax))
    bd1 = float(np.clip(bd1, 0.0, pmax))
    soc_after1 = soc0 + eta_ch * bc1 * dt - bd1 * dt / eta_dis
    diag["BESGuardSocAfterAfter"] = float(soc_after1)
    # Required charge protected from carbon trimming is charge added or kept
    # to satisfy the lower recoverable band.
    req_protect = max(float(diag.get("BESGuardRequiredChargeKW", 0.0)), 0.0)
    try:
        env._gsaom_bes_required_charge_kw = float(max(req_protect, 0.0))
    except Exception:
        _record_guard_failure(env, "bes_required_export")
    return bc1, bd1, diag


def project_hvac(env, t: int, hp, *, hvac_enabled: bool = True,
                 comfort_on: bool = True, hvac_min: float = 0.0):
    """Phase2C GSAOM HVAC comfort/recoverability final guard.

    It re-projects coordinated HVAC power onto the physical comfort-feasible
    set and, optionally, the interior ESOC band.  This does not add a new
    HVAC policy; it makes the already-existing HVAC comfort projection a
    logged final GSAOM component.

    """
    cfg = env.cfg
    hp0 = np.asarray(hp, dtype=float).copy()
    diag = {
        "GSAOMHVACGuardActive": 0,
        "GSAOMHVACGuardTriggered": 0,
        "HVACGuardCorrectionKW": 0.0,
        "HVACGuardPowerBeforeKW": float(np.sum(hp0)),
        "HVACGuardPowerAfterKW": float(np.sum(hp0)),
        "HVACGuardESOCMin": 0.0,
        "HVACGuardESOCMax": 0.0,
        "HVACGuardESOCMean": 0.0,
    }
    active = env._gsaom_is_active() and bool(cfg.gsaom_hvac_guard_enabled)
    if not active:
        return hp0, diag
    pmax = np.maximum(np.asarray(cfg.hvac_p_max, dtype=float), 1e-6)
    hr = hp0 / pmax
    hr1 = _hvac._project_hvac_physical_ratio(env, int(t), hr, bool(hvac_enabled), bool(comfort_on), float(hvac_min))
    hp1 = hr1 * pmax
    # Optional interior ESOC guard, mirroring the earlier HVAC interior guard
    # but applied after GES coordination as the final HVAC GSAOM step.
    if bool(cfg.gsaom_hvac_guard_use_interior) and bool(hvac_enabled) and bool(comfort_on):
        try:
            is_work_t = float(env.data["work"][int(t)])
            near_work = (6 <= int(t) < 8)
            tmin = np.asarray(cfg.temp_min_work if (is_work_t > 0.5 or near_work) else cfg.temp_min_off, dtype=float)
            tmax = np.asarray(cfg.temp_max_work if (is_work_t > 0.5 or near_work) else cfg.temp_max_off, dtype=float)
            span = np.maximum(tmax - tmin, 1e-6)
            if float(cfg.thermal_chi) < 0:
                esoc_b = (tmax - np.asarray(env.temp, dtype=float)) / span
            else:
                esoc_b = (np.asarray(env.temp, dtype=float) - tmin) / span
            esoc_min = float(cfg.hvac_esoc_min_work if (is_work_t > 0.5 or near_work) else cfg.hvac_esoc_min_off)
            esoc_max = float(cfg.hvac_esoc_max_work if (is_work_t > 0.5 or near_work) else cfg.hvac_esoc_max_off)
            gain = float(cfg.gsaom_hvac_guard_interior_gain)
            n_cl = int(cfg.n_clusters) if bool(getattr(env, "use_clusters", False)) else int(cfg.n_buildings)
            for ci in range(n_cl):
                mask = (env.cl == ci) if hasattr(env, "cl") else np.ones(len(hp1), dtype=bool)
                if int(np.sum(mask)) == 0:
                    continue
                eavg = float(np.mean(esoc_b[mask]))
                if eavg > esoc_max:
                    hr1[mask] = np.minimum(hr1[mask], float(hvac_min) + gain * max(0.0, esoc_max - esoc_min))
                elif eavg < esoc_min:
                    hr1[mask] = np.maximum(hr1[mask], float(hvac_min) + gain)
            hr1 = _hvac._project_hvac_physical_ratio(env, int(t), hr1, bool(hvac_enabled), bool(comfort_on), float(hvac_min))
            hp1 = hr1 * pmax
            diag["HVACGuardESOCMin"] = float(np.min(esoc_b)) if len(esoc_b) else 0.0
            diag["HVACGuardESOCMax"] = float(np.max(esoc_b)) if len(esoc_b) else 0.0
            diag["HVACGuardESOCMean"] = float(np.mean(esoc_b)) if len(esoc_b) else 0.0
        except Exception:
            _record_guard_failure(env, "hvac_esoc_guard")
    corr = float(np.sum(np.abs(hp1 - hp0)))
    diag["GSAOMHVACGuardActive"] = 1
    diag["GSAOMHVACGuardTriggered"] = 1 if corr > float(cfg.gsaom_hvac_guard_eps_kw) else 0
    diag["HVACGuardCorrectionKW"] = float(corr)
    diag["HVACGuardPowerAfterKW"] = float(np.sum(hp1))
    return hp1, diag


def project_carbon(env, t: int, bs: float, hp, pv: float, wt: float,
                                bc: float, bd: float, ev_actions: list[float],
                                bes_required_now: float, price: float, mu: float):
    """GSAOM.project_carbon: carbon remaining-budget projection.

    The existing marginal coordinator remains the economic allocator. This
    final projection only trims nonessential current charging when the
    coordinated action would exceed the current remaining-budget carbon
    allowance. It preserves EV next-departure required charge and BES
    terminal-recovery charge.

    """
    cfg = env.cfg
    diag = {
        "GSAOMActive": 0,
        "GSAOMCarbonGuardActive": 0,
        "GSAOMCarbonGuardTriggered": 0,
        "CarbonGuardAllowedEmission": 0.0,
        "CarbonGuardPredEmissionBefore": 0.0,
        "CarbonGuardPredEmissionAfter": 0.0,
        "CarbonGuardEmissionReduction": 0.0,
        "CarbonGuardGridReductionKW": 0.0,
        "CarbonGuardEVFlexTrimKW": 0.0,
        "CarbonGuardBESChargeTrimKW": 0.0,
        "CarbonGuardResidualExcessKW": 0.0,
        "CarbonGuardMode": "inactive",
        "CarbonGuardPathStrict": 0,
    }
    active = bool(cfg.gsaom_enabled) and bool(cfg.gsaom_carbon_guard_enabled)
    if bool(cfg.gsaom_apply_to_lyapunov_only):
        active = active and bool(cfg.lyapunov_enabled)
    if not active:
        return hp, float(bc), float(bd), list(ev_actions), diag

    daily_quota = float(cfg.carbon_daily_quota)
    if daily_quota <= 1e-9:
        return hp, float(bc), float(bd), list(ev_actions), diag

    ev_actions = [float(x) for x in list(ev_actions)]
    ch0, dis0 = _coord._estimate_ev_step_power_by_type(env, t, ev_actions, price, mu)
    grid0 = max(float(bs + float(np.sum(hp)) + float(bc) + float(np.sum(ch0)) - float(pv) - float(wt) - float(bd) - float(np.sum(dis0))), 0.0)
    mu_eff = max(float(mu), float(cfg.gsaom_carbon_guard_min_mu))
    em0 = mu_eff * grid0 * float(cfg.dt)
    remaining_steps = max(int(cfg.horizon) - int(t), 1)
    remaining_budget = daily_quota - float(getattr(env, "cum_emission", 0.0)) - float(cfg.gsaom_carbon_guard_safety_margin)
    # Main-paper mode: horizon-level cumulative carbon budget.  Optional
    # path-strict mode enforces a linear cumulative carbon path at every
    # step; it is intended for safety ablation, not as the default constraint.
    if bool(cfg.gsaom_carbon_path_strict):
        horizon = max(int(cfg.horizon), 1)
        cum_path_quota_after = daily_quota * float(int(t) + 1) / float(horizon)
        allowed = max(0.0, cum_path_quota_after - float(getattr(env, "cum_emission", 0.0)))
        guard_mode = "path_strict"
    else:
        allowed = max(0.0, remaining_budget / remaining_steps) * float(cfg.gsaom_carbon_guard_quota_relax)
        guard_mode = "horizon_budget"
    diag.update({
        "GSAOMActive": 1,
        "GSAOMCarbonGuardActive": 1,
        "CarbonGuardAllowedEmission": float(allowed),
        "CarbonGuardPredEmissionBefore": float(em0),
        "CarbonGuardMode": str(guard_mode),
        "CarbonGuardPathStrict": int(bool(cfg.gsaom_carbon_path_strict)),
    })

    excess_em = max(float(em0) - float(allowed), 0.0)
    if excess_em <= 1e-9:
        diag["CarbonGuardPredEmissionAfter"] = float(em0)
        return hp, float(bc), float(bd), ev_actions, diag

    need_kw = excess_em / max(mu_eff * float(cfg.dt), 1e-6)
    diag["GSAOMCarbonGuardTriggered"] = 1

    # 1) Trim nonurgent EV flexible charging first.
    try:
        must = _ev._ev_must_charge_power_by_type(env, t) if bool(cfg.ev_service_flex_split) else np.zeros(len(ev_actions))
        if len(must) < len(ev_actions):
            must = np.resize(np.asarray(must, dtype=float), len(ev_actions))
        # EV GSAOM may have raised the true departure-consistent required
        # charge above the old urgent must-charge. Carbon trimming may only
        # remove optional EV flex, never this hard EV service charge.
        try:
            ev_req = np.asarray(getattr(env, "_gsaom_ev_required_charge_kw_by_type", np.zeros(len(ev_actions))), dtype=float).reshape(-1)
            if ev_req.size < len(ev_actions):
                ev_req = np.resize(ev_req, len(ev_actions))
            must = np.maximum(np.asarray(must, dtype=float), ev_req[:len(ev_actions)])
        except Exception:
            _record_guard_failure(env, "carbon_must_fallback")
            must = np.asarray(must, dtype=float)
        order = sorted(range(len(ev_actions)), key=lambda i: max(ch0[i] - (must[i] if i < len(must) else 0.0), 0.0), reverse=True)
        if bool(cfg.gsaom_carbon_trim_ev_first):
            for i in order:
                if need_kw <= float(cfg.gsaom_carbon_guard_eps_kw):
                    break
                if i >= len(ch0):
                    continue
                st_p = float(env.ev.ch_max[i]) if i < len(env.ev.ch_max) else 0.0
                must_i = float(must[i]) if i < len(must) else 0.0
                nonurgent = max(float(ch0[i]) - must_i, 0.0)
                if nonurgent <= 1e-9 or st_p <= 1e-9:
                    continue
                red = min(nonurgent, need_kw)
                ch_new = max(float(ch0[i]) - red, must_i, 0.0)
                ev_actions[i] = float(np.clip(ch_new / max(st_p, 1e-6), 0.0, 1.0))
                diag["CarbonGuardEVFlexTrimKW"] += float(red)
                need_kw -= float(red)
    except Exception:
        _record_guard_failure(env, "carbon_ev_trim")
        pass

    # 2) Trim nonessential BES charge above terminal-recovery requirement.
    if need_kw > float(cfg.gsaom_carbon_guard_eps_kw) and bool(cfg.gsaom_carbon_trim_bes):
        nonurgent_bes = max(float(bc) - max(float(bes_required_now), 0.0), 0.0)
        if nonurgent_bes > 1e-9:
            red = min(nonurgent_bes, need_kw)
            bc = max(float(bc) - red, max(float(bes_required_now), 0.0), 0.0)
            diag["CarbonGuardBESChargeTrimKW"] += float(red)
            need_kw -= float(red)

    ch1, dis1 = _coord._estimate_ev_step_power_by_type(env, t, ev_actions, price, mu)
    grid1 = max(float(bs + float(np.sum(hp)) + float(bc) + float(np.sum(ch1)) - float(pv) - float(wt) - float(bd) - float(np.sum(dis1))), 0.0)
    em1 = mu_eff * grid1 * float(cfg.dt)
    diag["CarbonGuardPredEmissionAfter"] = float(em1)
    diag["CarbonGuardEmissionReduction"] = float(max(em0 - em1, 0.0))
    diag["CarbonGuardGridReductionKW"] = float(max(grid0 - grid1, 0.0))
    diag["CarbonGuardResidualExcessKW"] = float(max(need_kw, 0.0))
    return hp, float(max(bc, 0.0)), float(max(bd, 0.0)), ev_actions, diag
