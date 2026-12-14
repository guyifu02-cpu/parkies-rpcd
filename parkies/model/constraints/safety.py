# -*- coding: utf-8 -*-
"""安全层：统一安全动作投影（GSAOM）。"""


# ==========================================================================
# 并入自 lyapunov.py
# ==========================================================================

import numpy as np
from parkies.core.numeric import vec_str
from parkies.model.coordination import marginal as _coord
from parkies.model.physics import feasible as _feasible
from parkies.model.resources import ev as _ev, hvac as _hvac



# ==========================================================================
# 并入自 safety_projection.py
# ==========================================================================

from contextlib import contextmanager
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

    The environment supplies state. Resource modules supply physical limits.
    """

    def __init__(self, env: Any):
        self.env = env

    def project_ev(self, t: int, ev_actions: Sequence[float], *, price: float = 0.0, mu: float = 0.5, states=None):
        return project_ev(self.env, t, ev_actions, price=price, mu=mu, states=states)

    def project_bes(self, t: int, charge_kw: float, discharge_kw: float, *, envelope=None):
        return project_bes(self.env, t, charge_kw, discharge_kw, envelope=envelope)

    def project_hvac(self, t: int, hvac_power, *, hvac_enabled: bool = True,
                     comfort_on: bool = True, hvac_min: float = 0.0,
                     hvac_band=None, absorbs_coordinator: bool = False):
        return project_hvac(self.env,
            t, hvac_power,
            hvac_enabled=hvac_enabled,
            comfort_on=comfort_on,
            hvac_min=hvac_min,
            hvac_band=hvac_band,
            absorbs_coordinator=absorbs_coordinator,
        )

    def project_carbon(self, t: int, base_load: float, hvac_power, pv: float, wt: float,
                       bes_charge_kw: float, bes_discharge_kw: float, ev_actions,
                       *, bes_required_now: float = 0.0, price: float = 0.0, mu: float = 0.5,
                       subsidy: float = 0., states=None, envelope=None):
        return project_carbon(self.env,
            t, base_load, hvac_power, pv, wt, bes_charge_kw, bes_discharge_kw, ev_actions,
            bes_required_now=bes_required_now,
            price=price,
            mu=mu, subsidy=subsidy, states=states, envelope=envelope,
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
        # 比例归一往返（hp/p_max*p_max）会留下 ~1e-14 的浮点残差；协调器不再
        # 重复投影后，coord→safe 的残差应报告为 0，而不是把舍入噪声当成修正。
        delta = np.where(np.abs(delta) < 1e-12, 0.0, delta)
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
    """记录安全守卫失败，调用方负责中止未经验证的调度步。

    统一走 parkies.core.diagnostics.note_failure：全库只有一套降级计数器，
    安全守卫用 "gsaom." 前缀区分，其余模块用各自的模块名。
    """
    note_failure(env, "gsaom." + name)


@contextmanager
def guard_step(env, name):
    """Reject this simulation step before committing any device state."""
    try:
        yield
    except Exception as exc:
        _record_guard_failure(env, name)
        raise RuntimeError(f"GSAOM {name} failed at t={env.t}: {exc}") from exc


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



def project_ev(env, t: int, ev_actions: list[float], price: float = 0.0, mu: float = 0.5, states=None):
    """EV 动作投影（逐类限幅 + 服务优先）。

    输入：EV 聚合预算动作、可用窗口/SOC/截止约束
    1. 逐类功率限幅（p_ch/p_dis、SOC 余量、V2G 可恢复量）
    2. 必须充电服务保护
    3. 安全投影与诊断记录
    输出：投影后的 EV 动作

    服务需求与 V2G 余量直接读 EVControlState 的统一边界派生量，并经
    ``physics.feasible.ev_power_bounds`` 换算成逐车型功率（与包络同一份
    换算）。动作已满足边界时保持原值，守卫只在实际越界时裁剪。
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
    if len(actions) != n or not np.isfinite(actions).all():
        raise ValueError("Invalid EV actions for this fleet")
    active = env._gsaom_is_active() and cfg.gsaom_ev_guard_enabled
    if not active or n <= 0:
        return actions, diag

    before = np.asarray(actions, dtype=float).copy()
    req_kw_by = np.zeros(n, dtype=float)
    margin_by = np.zeros(n, dtype=float)
    trig_by = np.zeros(n, dtype=float)
    dep_by = np.zeros(n, dtype=float) - 1.0
    dt = float(cfg.dt)
    eta_dis = float(getattr(env.ev, "eta_dis", 1.0))
    eps_kw = float(cfg.gsaom_ev_guard_eps_kw)
    try:
        states = states if states is not None else env.ev_ctrl.all_states(env, int(t))
    except Exception:
        _record_guard_failure(env, "ev_states")
        raise
    # 统一 E_low 边界 → 逐车型功率上限（与包络同一份换算）。
    charge_kw, v2g_kw = _feasible.ev_power_bounds(states, eta_dis, dt)
    for i in range(n):
        try:
            st = states[i]
            if not bool(getattr(st, "available", False)):
                actions[i] = 0.0
                continue
            dep_by[i] = t + st.connected_slots - 1
            p_ch, p_dis = st.p_ch, st.p_dis
            required_kw = float(charge_kw[i])
            req_kw_by[i] = required_kw
            a0 = float(actions[i])
            if required_kw > eps_kw:
                # 当前动作必须是充电：截止缺口下 V2G 意图直接翻转为充电。
                old_ch = max(a0, 0.0) * p_ch
                old_dis = max(-a0, 0.0) * p_dis
                if old_ch < required_kw:
                    new_ch = required_kw
                    actions[i] = float(np.clip(new_ch / max(p_ch, 1e-9), 0.0, 1.0))
                    diag["EVGuardChargeAddKW"] += max(0.0, new_ch - old_ch)
                    diag["EVGuardDischargeTrimKW"] += old_dis
                elif not (0.0 <= a0 <= 1.0):
                    # 动作已满足强制充电；仅在越出 [-1,1] 时沿用旧限幅。
                    actions[i] = float(np.clip(old_ch / max(p_ch, 1e-9), 0.0, 1.0))
                # 已在 [0,1] 且满足缺口：守卫恒等，保持原动作、不引入舍入。
                trig_by[i] = 1.0
                continue

            # 无当前强制充电时，V2G 不得超过统一边界给出的可放余量。
            margin_by[i] = float(st.v2g_margin)
            if a0 < 0.0:
                max_dis_kw = float(v2g_kw[i])
                max_dis_norm = float(np.clip(max_dis_kw / max(p_dis, 1e-9), 0.0, 1.0))
                if abs(a0) > max_dis_norm:
                    old_dis = abs(a0) * p_dis
                    new_dis = max_dis_norm * p_dis
                    actions[i] = -max_dis_norm
                    diag["EVGuardDischargeTrimKW"] += max(0.0, old_dis - new_dis)
                    trig_by[i] = 1.0
        except Exception:
            _record_guard_failure(env, f"ev_per_type.{i}")
            raise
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
        raise
    return actions, diag


# ======================================================================
# 安全投影：BES / HVAC / 碳预算（原 env.ParkIESEnv.project_*，已并入安全层）
# ======================================================================

def project_bes(env, t: int, bc: float, bd: float, *, envelope=None):
    """BES 动作投影（SOC/功率限幅 + 可恢复性）。

    输入：BES 预算动作
    1. 功率与 SOC 边界裁剪
    2. 可恢复性/终端约束检查
    3. 诊断记录
    输出：投影后的 BES 功率

    终端可恢复带由 ``physics.feasible`` 计算；包络已带出同裕度（默认两者
    均为 0，即 ``bes_recoverability_margin == gsaom_bes_guard_margin_kwh``）
    的终端带时直接复用，否则按安全层裕度独立计算。该守卫的**上界裁剪**
    （终端可恢复上界 + 充放互斥）与包络的下界/功率限制不是同一约束，保留。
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
    guard_margin = float(cfg.gsaom_bes_guard_margin_kwh)
    reusable = (
        envelope is not None
        and getattr(envelope, "bes_low", None) is not None
        and getattr(envelope, "bes_band_margin", None) is not None
        and float(envelope.bes_band_margin) == guard_margin
    )
    if reusable:
        # 包络已按同一裕度算过终端带，直接复用（默认配置下即如此）。
        low = envelope.bes_low
        high = envelope.bes_high
        future_charge = envelope.bes_future_charge
        future_discharge = envelope.bes_future_discharge
    else:
        low, high, future_charge, future_discharge = _feasible.bes_guard_band(env, int(t))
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
    # 即使协调器已经提供了部分或全部必需充电量，碳守卫也必须保护它。
    req_protect = min(bc1, max(0., (low - soc0) / (eta_ch * dt)))
    diag["BESGuardRequiredChargeKW"] = float(req_protect)
    try:
        env._gsaom_bes_required_charge_kw = float(max(req_protect, 0.0))
    except Exception:
        _record_guard_failure(env, "bes_required_export")
        raise
    return bc1, bd1, diag


def project_hvac(env, t: int, hp, *, hvac_enabled: bool = True,
                 comfort_on: bool = True, hvac_min: float = 0.0,
                 hvac_band=None, absorbs_coordinator: bool = False):
    """GSAOM HVAC 最终守卫（物理舒适带 + 内部 ESOC 带）。

    物理边界只有一份：包络把 ``[lo, hi]`` 物理比例带随 ``GESEnvelope`` 带出，
    本函数用同一份带做投影判定；``hvac_band`` 未提供时（独立调用）才重新
    计算物理带。

    ``absorbs_coordinator=True`` 表示协调器已把最终物理投影交给安全层
    （``_dispatch_result(guard_hvac=False)``）：本函数先完成协调器的比例归一
    与投影，再施加内部 ESOC 守卫。两条路径都用 ``physics.feasible`` 的恒等
    判定跳过已经落在可行像内的重复裁剪——执行功率与旧实现逐位一致，但不再
    重算热平衡、舒适带，也不再把同一物理带投影两遍。
    """
    cfg = env.cfg
    raw = np.asarray(hp, dtype=float).copy()
    diag = {
        "GSAOMHVACGuardActive": 0,
        "GSAOMHVACGuardTriggered": 0,
        "HVACGuardCorrectionKW": 0.0,
        "HVACGuardPowerBeforeKW": float(np.sum(raw)),
        "HVACGuardPowerAfterKW": float(np.sum(raw)),
        "HVACGuardESOCMin": 0.0,
        "HVACGuardESOCMax": 0.0,
        "HVACGuardESOCMean": 0.0,
    }
    active = env._gsaom_is_active() and bool(cfg.gsaom_hvac_guard_enabled)
    if not active:
        return raw, diag
    n_b = int(cfg.n_buildings)
    pmax = np.maximum(np.asarray(cfg.hvac_p_max, dtype=float), 1e-6)
    band = hvac_band
    if bool(hvac_enabled) and band is None:
        band = _feasible.hvac_ratio_band(env, int(t), bool(comfort_on))
    if absorbs_coordinator:
        # 协调器不再裁剪：这里补上协调器的比例归一 + 唯一一次物理投影。
        if not bool(hvac_enabled):
            hp0 = np.zeros(n_b, dtype=float)
        else:
            hr0 = np.maximum(raw, 0.0) / pmax
            if _feasible.hvac_projection_is_identity(
                    env, int(t), hr0, True, bool(comfort_on), float(hvac_min), band=band):
                hr_c = hr0
            else:
                hr_c = _feasible.project_hvac_ratio(
                    env, int(t), hr0, True, bool(comfort_on), float(hvac_min), band=band)
            hp0 = hr_c * pmax
    else:
        hp0 = raw
    # 旧安全层的物理投影：输入已在可行像内时投影恒等，直接跳过数值裁剪。
    if not bool(hvac_enabled):
        hr1 = np.zeros(n_b, dtype=float)
        hp1 = hr1 * pmax
    else:
        hr = hp0 / pmax
        if _feasible.hvac_projection_is_identity(
                env, int(t), hr, True, bool(comfort_on), float(hvac_min), band=band):
            hr1 = hr
        else:
            hr1 = _feasible.project_hvac_ratio(
                env, int(t), hr, True, bool(comfort_on), float(hvac_min), band=band)
        hp1 = hr1 * pmax
    diag["HVACGuardPowerBeforeKW"] = float(np.sum(hp0))
    # Optional interior ESOC guard, mirroring the earlier HVAC interior guard
    # but applied after GES coordination as the final HVAC GSAOM step.
    if bool(cfg.gsaom_hvac_guard_use_interior) and bool(hvac_enabled) and bool(comfort_on):
        try:
            hr2, esoc_b = _hvac.interior_ratio(
                env, t, hr1, hvac_min, cfg.gsaom_hvac_guard_interior_gain, clip_esoc=True)
            if not np.array_equal(hr2, hr1):
                # 只有内部带真的改变了比例才需要再次投影；否则旧实现也是恒等。
                if _feasible.hvac_projection_is_identity(
                        env, int(t), hr2, True, bool(comfort_on), float(hvac_min), band=band):
                    hr1 = hr2
                    hp1 = hr1 * pmax
                else:
                    hr1 = _feasible.project_hvac_ratio(
                        env, int(t), hr2, True, bool(comfort_on), float(hvac_min), band=band)
                    hp1 = hr1 * pmax
            diag["HVACGuardESOCMin"] = float(np.min(esoc_b)) if len(esoc_b) else 0.0
            diag["HVACGuardESOCMax"] = float(np.max(esoc_b)) if len(esoc_b) else 0.0
            diag["HVACGuardESOCMean"] = float(np.mean(esoc_b)) if len(esoc_b) else 0.0
        except Exception:
            _record_guard_failure(env, "hvac_esoc_guard")
            raise
    corr = float(np.sum(np.abs(hp1 - hp0)))
    diag["GSAOMHVACGuardActive"] = 1
    diag["GSAOMHVACGuardTriggered"] = 1 if corr > float(cfg.gsaom_hvac_guard_eps_kw) else 0
    diag["HVACGuardCorrectionKW"] = float(corr)
    diag["HVACGuardPowerAfterKW"] = float(np.sum(hp1))
    return hp1, diag


def project_carbon(env, t: int, bs: float, hp, pv: float, wt: float,
                                bc: float, bd: float, ev_actions: list[float],
                                bes_required_now: float, price: float, mu: float, subsidy: float = 0., states=None,
                                envelope=None):
    """GSAOM.project_carbon: carbon remaining-budget projection.

    The existing marginal coordinator remains the economic allocator. This
    final projection only trims nonessential current charging when the
    coordinated action would exceed the current remaining-budget carbon
    allowance. It preserves EV next-departure required charge and BES
    terminal-recovery charge.

    该守卫依赖 ``cum_emission`` 的跨时段累计预算，不属于包络的单步可行域，
    因此不能并入包络；EV 必需充电量复用包络的 ``ev_must_ch_by_type``，BES
    必需充电量沿用上一步守卫导出的 ``bes_required_now``。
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
    active = env._gsaom_is_active() and cfg.gsaom_carbon_guard_enabled
    if not active:
        return hp, float(bc), float(bd), list(ev_actions), diag

    daily_quota = float(cfg.carbon_daily_quota)
    if daily_quota <= 1e-9:
        return hp, float(bc), float(bd), list(ev_actions), diag

    ev_actions = [float(x) for x in list(ev_actions)]
    ch0, dis0 = _coord._estimate_ev_step_power_by_type(env, t, ev_actions, price, mu, subsidy)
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
        must_env = getattr(envelope, "ev_must_ch_by_type", None) if envelope is not None else None
        if bool(cfg.ev_service_flex_split):
            if must_env is not None and len(must_env) == len(ev_actions):
                # 包络已由同一批 EVControlState 算出强制充电量（= urgent_kw），复用。
                must = np.asarray(must_env, dtype=float).copy()
            else:
                must = _ev._ev_must_charge_power_by_type(env, t, states)
        else:
            must = np.zeros(len(ev_actions))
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
            raise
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
        raise

    # 2) Trim nonessential BES charge above terminal-recovery requirement.
    if need_kw > float(cfg.gsaom_carbon_guard_eps_kw) and bool(cfg.gsaom_carbon_trim_bes):
        nonurgent_bes = max(float(bc) - max(float(bes_required_now), 0.0), 0.0)
        if nonurgent_bes > 1e-9:
            red = min(nonurgent_bes, need_kw)
            bc = max(float(bc) - red, max(float(bes_required_now), 0.0), 0.0)
            diag["CarbonGuardBESChargeTrimKW"] += float(red)
            need_kw -= float(red)

    ch1, dis1 = _coord._estimate_ev_step_power_by_type(env, t, ev_actions, price, mu, subsidy)
    grid1 = max(float(bs + float(np.sum(hp)) + float(bc) + float(np.sum(ch1)) - float(pv) - float(wt) - float(bd) - float(np.sum(dis1))), 0.0)
    em1 = mu_eff * grid1 * float(cfg.dt)
    diag["CarbonGuardPredEmissionAfter"] = float(em1)
    diag["CarbonGuardEmissionReduction"] = float(max(em0 - em1, 0.0))
    diag["CarbonGuardGridReductionKW"] = float(max(grid0 - grid1, 0.0))
    diag["CarbonGuardResidualExcessKW"] = float(max(need_kw, 0.0))
    return hp, float(max(bc, 0.0)), float(max(bd, 0.0)), ev_actions, diag
