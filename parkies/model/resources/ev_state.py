"""EV 状态计算。输入按车型与当前时刻切片，无园区对象或隐式历史。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from parkies.core.numeric import clip as _clip
from parkies.model.config import EVConfig


@dataclass(frozen=True, slots=True)
class VehicleState:
    idx: int
    name: str
    cap: float
    p_ch: float
    p_dis: float
    soc: float
    soc_min: float
    soc_ref: float
    soc_max: float


@dataclass(frozen=True, slots=True)
class MobilityProfile:
    """两个数组均从当前时段开始。执行后只扣除还未发生的行程。"""

    available: np.ndarray
    drive: np.ndarray
    after_step: bool = False


@dataclass(frozen=True, slots=True)
class RecoveryWindow:
    """全车队共享的未来时段，从下一时段起。无限电模式无需提供数组。"""

    dt: float
    eta_ch: float
    total_charger_kw: np.ndarray | None = None
    headroom_kw: np.ndarray | None = None
    recover_margin: float = 0.005

    def recoverable(self, p_ch, available, remaining, cfg: EVConfig) -> float:
        if not cfg.ev_grid_headroom_recover:
            return float(p_ch * self.eta_ch * max(remaining, 0.0) * self.dt)
        if self.headroom_kw is None or self.total_charger_kw is None:
            raise ValueError("Grid-aware recovery requires a fleet load and a headroom forecast")
        if len(available) != len(self.headroom_kw) or len(available) != len(self.total_charger_kw):
            raise ValueError("Recovery forecast must cover exactly the future slots")
        recover = 0.0
        # 按原时序累加，避免向量归约改变浮点加法顺序。
        for k in np.flatnonzero(available):
            share = p_ch / max(float(self.total_charger_kw[k]), 1e-6)
            headroom = max(0.0, float(self.headroom_kw[k]))
            usable = min(p_ch, headroom * share * float(cfg.ev_recover_headroom_util))
            recover += usable * self.eta_ch * self.dt
        return float(max(0.0, recover))


@dataclass
class EVControlState:
    idx: int
    name: str
    available: bool
    cap: float
    soc: float
    soc_ratio: float
    soc_min: float
    soc_ref: float
    soc_max: float
    p_ch: float
    p_dis: float
    remaining_now: float
    remaining_future: float
    future_drive: float
    future_recover: float
    # Deadline-aware recoverability diagnostics.
    # need: energy still required to satisfy the current service/departure target.
    # deadline_recover: energy recoverable before the active plug-window ends.
    # laxity = deadline_recover - need; positive means EV is still flexible,
    # negative means the EV has become a must-charge service load.
    need: float
    deadline_recover: float
    current_window_recover: float
    laxity: float
    laxity_norm: float
    recoverability_pressure: float
    reserve: float
    target: float
    deadline_deficit: float
    service_deficit: float
    v2g_margin: float
    v2g_safe_floor: float = 0.0
    v2g_recover_margin: float = 0.0
    urgent_deficit: float = 0.0
    flexible_soc: float = 0.0

    def required_kw(self, eta_ch, dt, deficit):
        """将能量缺口换成不超过车型额定功率的本步充电需求。"""
        if not self.available or deficit <= 1e-9:
            return 0.0
        return min(self.p_ch, deficit / (eta_ch * dt))


def compute_state(
    vehicle_state: VehicleState, mobility_profile: MobilityProfile, recovery_window: RecoveryWindow, ev_config: EVConfig
) -> EVControlState:
    """从出行窗口推导离站缺口、可恢复能量与安全放电下界。"""
    v, profile, window, cfg = vehicle_state, mobility_profile, recovery_window, ev_config
    cap, soc = v.cap, v.soc
    p_ch, p_dis = max(v.p_ch, 1e-6), max(v.p_dis, 1e-6)
    soc_min, soc_ref, soc_max = v.soc_min, v.soc_ref, v.soc_max
    if not len(profile.available) or len(profile.drive) != len(profile.available):
        raise ValueError("Availability and drive must cover the same nonempty time window")
    available = bool(profile.available[0])
    future = profile.available[1:]
    remaining_now = float(np.sum(profile.available))
    remaining_future = float(np.sum(future))
    # 当前连续停靠窗口不能跨越离站时段。
    current_window_future = 0.0
    if available:
        for plugged in future:
            if not plugged:
                break
            current_window_future += 1.0
    start = int(profile.after_step)
    future_drive = max(0.0, float(np.sum(profile.drive[start:])))
    window_end = 1 + int(current_window_future)
    window_drive = float(np.sum(profile.drive[start:window_end])) if available else 0.0
    future_recover = window.recoverable(p_ch, future, remaining_future, cfg)
    # 余量特征、紧迫阈值与奖励统一用小时。recoverable 的输入仍为离散步数。
    remaining_now *= window.dt
    remaining_future *= window.dt
    current_window_recover = float(p_ch * window.eta_ch * max(current_window_future, 0.0) * window.dt)
    deadline_recover = (
        current_window_recover if (available and bool(cfg.ev_deadline_current_window)) else future_recover
    )

    # Both lower bounds refer to energy BEFORE the outstanding trips.
    # Reserve covers the rest of the day, reference applies at departure.
    reserve_margin = float(cfg.ev_reserve_margin) * cap
    hard_margin = float(cfg.ev_hard_soc_margin) * cap
    reserve = min(soc_max, max(soc_min + hard_margin, soc_min + future_drive + reserve_margin))
    service_target = min(soc_max, max(soc_ref + window_drive, reserve))

    # Deadline deficit means: even if all future plugged-in slots charge at
    # max power, the service target still cannot be reached unless we charge now.
    need = max(0.0, service_target - soc)
    laxity = float(deadline_recover - need)
    laxity_norm = float(laxity / max(cap, 1.0))
    deadline_deficit = max(0.0, need - deadline_recover)
    service_deficit = need
    recoverability_pressure = float(deadline_deficit / max(cap, 1.0))

    # Deadline-aware V2G floor.  EV may discharge only energy above the floor.
    # The floor is the max of hard physical safety, relaxed reference SOC, and
    # what is needed to remain recoverable before departure.
    ref_relax = max(float(cfg.ev_v2g_ref_relax), float(cfg.ev_v2g_ref_relax_min)) * cap
    legacy_floor = max(reserve, soc_ref - ref_relax)
    rec_margin = window.recover_margin * cap
    recover_floor = max(soc_min + hard_margin, service_target - deadline_recover + rec_margin)
    # E1-refactor: deadline/recoverability V2G floors are part of the
    # proposed long-term service projector.  Raw DRL baselines should keep
    # only physical SOC safety, otherwise EV deadline feasibility is solved
    # for them before the policy acts.  The deadline diagnostics above are
    # still computed for evaluation/queues.
    _ev_guard = bool(cfg.ev_deadline_recoverability_guard)
    if _ev_guard and bool(cfg.ev_v2g_deadline_aware):
        v2g_floor = max(legacy_floor, recover_floor)
    elif _ev_guard:
        v2g_floor = legacy_floor
    else:
        v2g_floor = soc_min + hard_margin
    v2g_margin = max(0.0, soc - v2g_floor)

    # Urgent deficit is used by the allocation layer.  It is intentionally
    # Stricter than service_deficit but much softer than the always-on
    # margin.  Outside the critical window, only true unrecoverable deadline
    # deficit is mandatory.  Inside the late window, part of service deficit
    # becomes mandatory after a small slack.
    urgent_deficit = deadline_deficit if _ev_guard else 0.0
    if _ev_guard and remaining_future <= float(cfg.ev_critical_window):
        late_def = max(0.0, service_deficit - float(cfg.ev_late_service_slack) * cap)
        urgent_deficit = max(urgent_deficit, late_def)

    return EVControlState(
        idx=v.idx,
        name=v.name,
        available=available,
        cap=cap,
        soc=soc,
        soc_ratio=soc / cap,
        soc_min=soc_min,
        soc_ref=soc_ref,
        soc_max=soc_max,
        p_ch=p_ch,
        p_dis=p_dis,
        remaining_now=remaining_now,
        remaining_future=remaining_future,
        future_drive=future_drive,
        future_recover=future_recover,
        need=need,
        deadline_recover=deadline_recover,
        current_window_recover=current_window_recover,
        laxity=laxity,
        laxity_norm=laxity_norm,
        recoverability_pressure=recoverability_pressure,
        reserve=reserve,
        target=service_target,
        deadline_deficit=deadline_deficit,
        service_deficit=service_deficit,
        v2g_margin=v2g_margin,
        v2g_safe_floor=v2g_floor,
        v2g_recover_margin=max(0.0, soc - recover_floor),
        urgent_deficit=urgent_deficit,
        flexible_soc=v2g_margin,
    )


def project_ratio(
    st: EVControlState, action: float, mode: str, cfg: EVConfig, dt: float, eta_ch: float, eta_dis: float
) -> float:
    """按已计算的车型状态投影动作，不访问车队、队列或历史数据。"""
    a = float(action)
    mode = str(mode).lower()
    if not st.available:
        return 0.0

    hard_margin = float(cfg.ev_hard_soc_margin) * st.cap
    if st.soc <= st.soc_min + hard_margin:
        a = max(a, 0.0)

    if mode == "full":
        # Conservative mode: true deadline deficit must be charged now.
        if st.deadline_deficit > 1e-6:
            required = st.deadline_deficit / max(eta_ch * dt * st.p_ch, 1e-6)
            a = max(a, _clip(required, 0.0, 1.0))
            a = max(a, 0.0)
        if st.soc <= max(st.reserve, st.soc_ref - 0.03 * st.cap):
            a = max(a, 0.0)
    else:
        guarded = cfg.ev_deadline_recoverability_guard
        if guarded and st.urgent_deficit > 1e-6 and st.remaining_future <= cfg.ev_critical_window:
            req = st.urgent_deficit / max(eta_ch * dt * st.p_ch, 1e-6)
            pressure = st.urgent_deficit / max(st.cap, 1.0)
            gate = 1.0 / (1.0 + np.exp(-cfg.ev_soft_deadline_sharpness * (pressure - cfg.ev_soft_deadline_thr)))
            cap = 1.0 if st.remaining_future <= 1.0 else float(cfg.ev_urgent_charge_cap)
            a = max(a, min(cap, req * gate))
        if a < 0.0:
            margin = st.v2g_margin if guarded else st.soc - (st.soc_min + hard_margin)
            limit = margin * eta_dis / max(st.p_dis * dt, 1e-6)
            a = -min(abs(a), max(0.0, limit))
    return _clip(a, -1.0, 1.0)
