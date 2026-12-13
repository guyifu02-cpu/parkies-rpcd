"""EV 状态计算。输入按车型与当前时刻切片，无园区对象或隐式历史。

服务保障只有一条动态可行能量边界：

    E_low = max(E_min, E_dep - eta_ch * sum_{t+1}^{t_dep-1} Pbar_ch * dt)

其余量（V2G 余量、截止缺口、紧急充电功率）全部由它派生，不再叠加
参考 SOC 松弛、软截止 sigmoid 或备用裕度第二套规则。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from parkies.core.numeric import clip as _clip
from parkies.model.config import EVConfig

# 原 ev_reserve_margin 的等效数值：备用裕度并入离站目标的下限，
# 不再作为可调参数暴露，避免它与动态边界叠加成第二条服务规则。
_DEPARTURE_RESERVE_MARGIN = 0.05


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


def connected_slots(available) -> int:
    """当前连续接入时段数，含本步。首次断开后的再接入不能用于本次离站。"""
    for k, plugged in enumerate(available):
        if not plugged:
            return k
    return len(available)


def required_charge_kw(available, p_ch, eta_ch, dt, deficit):
    """缺口以 kWh 计，输出车端额定功率限制下的电网侧 kW。"""
    if not available or deficit <= 1e-9:
        return 0.0
    return min(p_ch, deficit / (eta_ch * dt))


def _recovery_horizon(available: bool, slots: int, future) -> int:
    """本次离站前仍可充电的未来时段数（从下一时段起）。

    车辆已接入时取当前连续接入窗口的剩余部分；尚未接入时取下一次接入窗口
    直到该窗口离站。两者都只看“本次离站”之前，避免把离站后的再接入算进
    可以提前透支的能量。
    """
    if available:
        return max(0, slots - 1)
    arrivals = np.flatnonzero(future)
    if arrivals.size == 0:
        return 0
    first = int(arrivals[0])
    return first + connected_slots(future[first:])


def _window_recover(window: RecoveryWindow, p_ch, horizon: int, future, cfg: EVConfig) -> float:
    """未来窗口内按共享电网余量折算的可恢复能量；窗口外置为不可用。"""
    mask = np.zeros(np.shape(future), dtype=bool)
    horizon = min(max(int(horizon), 0), mask.size)
    mask[:horizon] = future[:horizon]
    return window.recoverable(p_ch, mask, float(np.sum(mask)), cfg)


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
    # 统一动态可行能量边界派生的服务量：
    # need = max(0, E_dep - soc)；deadline_recover = 离站前可恢复能量；
    # laxity = deadline_recover - need；deadline_deficit = max(0, E_low - soc)。
    need: float
    deadline_recover: float
    laxity: float
    laxity_norm: float
    recoverability_pressure: float
    target: float
    deadline_deficit: float
    connected_slots: int
    urgent_kw: float
    v2g_margin: float
    v2g_safe_floor: float = 0.0
    urgent_deficit: float = 0.0

    @property
    def service_deficit(self):
        return self.need

    @property
    def flexible_soc(self):
        return self.v2g_margin


def compute_state(
    vehicle_state: VehicleState, mobility_profile: MobilityProfile, recovery_window: RecoveryWindow, ev_config: EVConfig
) -> EVControlState:
    """从出行窗口推导离站目标、离站前可恢复能量与唯一放电下界。"""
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
    slots = connected_slots(profile.available)
    start = int(profile.after_step)
    future_drive = max(0.0, float(np.sum(profile.drive[start:])))
    # 本次离站前尚未发生的行程耗电；离站后才走的行程不计入本次离站目标。
    window_drive = float(np.sum(profile.drive[start:slots])) if available else 0.0
    future_recover = window.recoverable(p_ch, future, remaining_future, cfg)
    # 余量特征、紧迫阈值与奖励统一用小时。recoverable 的输入仍为离散步数。
    remaining_now *= window.dt
    remaining_future *= window.dt

    hard_margin = float(cfg.ev_hard_soc_margin) * cap
    e_min = soc_min + hard_margin
    # 原 reserve = min(soc_max, max(soc_min + hard, soc_min + 未来行程 + 备用裕度))
    # 的口径保留为 E_dep 的下限，但未来行程改为“本次离站前”的行程，备用裕度数值
    # 并入这里，不再作为可调参数叠加第二条服务规则。
    departure_floor = max(soc_min + hard_margin,
                          soc_min + window_drive + _DEPARTURE_RESERVE_MARGIN * cap)
    e_dep = min(soc_max, max(soc_ref + window_drive, departure_floor))
    # 离站前可恢复能量：与 E_low 求和区间严格同源（t+1 .. t_dep-1）。
    # recover_margin 作为恢复能量折减并入 R，而不是再加一条下限。
    recover_horizon = _recovery_horizon(available, slots, future)
    deadline_recover = max(
        0.0, _window_recover(window, p_ch, recover_horizon, future, cfg) - window.recover_margin * cap)

    need = max(0.0, e_dep - soc)
    laxity = float(deadline_recover - need)
    laxity_norm = float(laxity / max(cap, 1.0))

    # 原始基线仅保护物理下限；服务保护打开后继续扣除离站前可恢复能量。
    if cfg.ev_deadline_recoverability_guard:
        e_low = max(e_min, e_dep - deadline_recover)
    else:
        e_low = e_min
    deadline_deficit = max(0.0, e_low - soc)
    # V2G 放电余量、截止缺口与紧急充电功率都由同一 E_low 派生，禁止另算一套。
    v2g_margin = max(0.0, soc - e_low)
    urgent_kw = required_charge_kw(available, p_ch, window.eta_ch, window.dt, deadline_deficit)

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
        laxity=laxity,
        laxity_norm=laxity_norm,
        recoverability_pressure=float(deadline_deficit / max(cap, 1.0)),
        target=e_dep,
        deadline_deficit=deadline_deficit,
        connected_slots=slots,
        urgent_kw=urgent_kw,
        v2g_margin=v2g_margin,
        v2g_safe_floor=e_low,
        urgent_deficit=deadline_deficit,
    )


def project_ratio(
    st: EVControlState, action: float, mode: str, cfg: EVConfig, dt: float, eta_ch: float, eta_dis: float
) -> float:
    """按已计算的车型状态投影动作，不访问车队、队列或历史数据。"""
    a = float(action)
    mode = str(mode).lower()
    if not st.available:
        return 0.0

    if mode == "full":
        # 保守模式：截止缺口必须在当步充电，且不得在离站目标以下继续放电。
        if st.deadline_deficit > 1e-6:
            required = st.deadline_deficit / max(eta_ch * dt * st.p_ch, 1e-6)
            a = max(a, _clip(required, 0.0, 1.0))
        if st.soc <= st.target:
            a = max(a, 0.0)
    else:
        # 截止缺口存在时只能充电；缺口的唯一来源是 v2g_safe_floor。
        if st.deadline_deficit > 1e-6:
            required = st.deadline_deficit / max(eta_ch * dt * st.p_ch, 1e-6)
            a = max(a, min(1.0, required))
        if a < 0.0:
            limit = st.v2g_margin * eta_dis / max(st.p_dis * dt, 1e-6)
            a = -min(abs(a), max(0.0, limit))
    return _clip(a, -1.0, 1.0)
