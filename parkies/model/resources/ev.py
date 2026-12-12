"""EV 资源模块：车队状态机（原 model/ev.py）+ 车队能力计算。

资源函数第一个参数是 env 实例，
其余签名与原方法完全一致。env 通过 __getattr__ 回落到这里，
因此既有调用点 ``self._xxx(...)`` 不需要改动。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from parkies.core.diagnostics import note_failure
from parkies.core.numeric import clip as _clip
from parkies.model.resources import hvac as _hvac_res


def _ev_enabled(env) -> bool:
    """Whether EV fleet control is active in the current staged experiment."""
    return bool(env.cfg.ev_enabled) and int(getattr(env.ev, "n_types", 0)) > 0


def _ev_must_charge_power(env, t: int) -> float:
    """Minimum urgent EV charging power implied by deadline deficits.

    This is a signal feature rather than a hard action.  It enters the R part
    of RPCD so that renewable adequacy is evaluated against unavoidable EV
    service pressure.
    """
    if not _ev_enabled(env):
        return 0.0
    try:
        p = 0.0
        for st in env.ev_ctrl.all_states(env, t):
            if not st.available:
                continue
            if st.deadline_deficit > 1e-6:
                p += min(st.p_ch, st.deadline_deficit / max(env.ev.eta_ch * env.cfg.dt, 1e-6))
        return float(p)
    except Exception:
        return 0.0


def _ev_must_charge_power_by_type(env, t: int):
    """Urgent EV charging power by type for service/flex separation.

    v7.2a delegates this decision to EVController.  The previous v7.2
    implementation added ev_service_margin * cap at every hour, which
    unintentionally converted a soft service margin into mandatory charging
    and locked out EV V2G.

    P1-13：控制器抛错时**不得**静默返回全零——全零会被上层读成"没有服务压力"，
    协调器随即放开 V2G 放电，直接威胁 EV 离站服务。这里退回到保守估算。
    """
    if not _ev_enabled(env):
        return np.zeros(0, dtype=float)
    try:
        if hasattr(env.ev_ctrl, "must_charge_power_by_type"):
            return env.ev_ctrl.must_charge_power_by_type(env, t)
    except Exception:
        note_failure(env, "ev_must_charge_controller")
    return _ev_must_charge_power_conservative(env, t)


def _ev_must_charge_power_conservative(env, t: int):
    """Conservative per-type must-charge power used when the controller fails.

    首选 EVController.state 的 urgent_deficit（必须充电的紧急缺口）；控制器状态
    不可用时，用 SOC 相对参考值的缺口做同口径估算。只有 EV 未启用或车型数为 0
    时才返回全零数组。
    """
    try:
        n_types = int(getattr(env.ev, "n_types", 0))
    except Exception:
        return np.zeros(0, dtype=float)
    if n_types <= 0:
        return np.zeros(0, dtype=float)
    denom = max(float(getattr(env.ev, "eta_ch", 1.0)) * float(env.cfg.dt), 1e-6)
    # 1) 控制器状态重算
    try:
        out = np.zeros(n_types, dtype=float)
        for i in range(n_types):
            st = env.ev_ctrl.state(env, t, i)
            if not bool(getattr(st, "available", False)):
                continue
            deficit = max(0.0, float(getattr(st, "urgent_deficit", 0.0)))
            out[i] = min(float(getattr(st, "p_ch", 0.0)), deficit / denom)
        return out
    except Exception:
        note_failure(env, "ev_must_charge_conservative")
    # 2) SOC 缺口估算（与控制器 urgent_deficit 同口径）
    try:
        out = np.zeros(n_types, dtype=float)
        soc_ref = np.asarray(getattr(env.ev, "soc_ref", []), dtype=float).reshape(-1)
        soc_ev = np.asarray(getattr(env, "soc_ev", []), dtype=float).reshape(-1)
        p_ch_max = np.asarray(getattr(env.ev, "ch_max", []), dtype=float).reshape(-1)
        for i in range(min(n_types, soc_ref.size, soc_ev.size)):
            need = max(0.0, float(soc_ref[i]) - float(soc_ev[i]))
            p = need / denom
            if i < p_ch_max.size:
                p = min(float(p_ch_max[i]), p)
            out[i] = max(0.0, p)
        return out
    except Exception:
        # 连状态/缺口都取不到时的最后兜底，仍不得抛异常。
        return np.zeros(n_types, dtype=float)


def _ev_grid_headroom(env, t: int) -> float:
    """Approximate future grid headroom available for EV recovery.

    This is a state/recoverability estimate, not a hard dispatch rule.
    """
    cfg = env.cfg
    k = int(max(0, min(int(t), int(cfg.horizon) - 1)))
    try:
        base = float(np.asarray(env.data.get("base"))[:, k].sum())
    except Exception:
        base = 0.0
    pv = float(env.data.get("pv", np.zeros(cfg.horizon))[k]) if isinstance(getattr(env, "data", None), dict) else 0.0
    wt = float(getattr(env, "wt_power", np.zeros(cfg.horizon))[k])
    hvac = _hvac_res._hvac_neutral_baseline_sum(env, k) if bool(cfg.ev_recover_include_hvac_headroom) else 0.0
    cap = env._grid_import_cap(k) - float(cfg.ev_recover_headroom_reserve)
    inflexible_import = max(0.0, base + hvac - pv - wt)
    return float(max(0.0, cap - inflexible_import))




def _ev_next_departure_slot(env, i: int, t: int) -> int | None:
    """Return the last available slot of the current plug-in window.

    The EV service metric is departure-based.  For an available EV type at
    time t, the next departure is the first k >= t such that the vehicle is
    available at k and unavailable at k+1.  None means the type is not
    currently plugged in.
    """
    try:
        if not hasattr(env, "ev_avail"):
            return int(env.cfg.horizon) - 1
        horizon = int(env.cfg.horizon)
        t = int(max(0, min(int(t), horizon - 1)))
        if not bool(env.ev_avail[int(i), t]):
            return None
        for k in range(t, horizon):
            avail_now = bool(env.ev_avail[int(i), k])
            avail_next = bool(env.ev_avail[int(i), k + 1]) if k + 1 < horizon else False
            if avail_now and (not avail_next):
                return int(k)
    except Exception:
        return None
    return None


# ======================================================================
# 以下为 EV 车队状态机（原 parkies/model/ev.py，已并入本模块）
# ======================================================================

def _quantile(x, q: float, default: float) -> float:
    try:
        arr = np.asarray(x, dtype=float).reshape(-1)
        if arr.size == 0:
            return float(default)
        return float(np.quantile(arr, q))
    except Exception:
        return float(default)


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


class EVController:
    """Renewable-price-carbon-deadline EV controller.

    Normalized EV actions follow the existing environment convention:
      a_i > 0: charge, a_i < 0: discharge / V2G.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Internal tunables with safe defaults.  These are deliberately read
    # through helper methods so old config files remain valid.
    # ------------------------------------------------------------------
    def _effective_ref_relax(self) -> float:
        # Honor experiment overrides directly.  The main -aligned default is
        # set explicitly in config/make_cfg (0.08), while ev_v2g_ref_relax_min can
        # still be used by a scenario to impose a documented floor.
        cfg = self.cfg
        val = float(cfg.ev_v2g_ref_relax)
        floor = float(cfg.ev_v2g_ref_relax_min)
        return max(val, floor)

    def _effective_recover_margin(self) -> float:
        # Do not use the old 2% recover margin as a hard V2G lock.  For the
        # aggregate model, 0.5% keeps a safety buffer but restores flexibility.
        cfg = self.cfg
        if hasattr(cfg, "ev_v2g_recover_margin_effective"):
            return float(getattr(cfg, "ev_v2g_recover_margin_effective"))
        return float(getattr(cfg, "ev_v2g_recover_margin_default_unlocked", 0.005))

    def _critical_window(self) -> float:
        return float(self.cfg.ev_critical_window)

    def _late_slack(self) -> float:
        return float(self.cfg.ev_late_service_slack)

    def _recover_headroom_util(self) -> float:
        # Fraction of predicted future grid headroom treated as reliably usable by this EV type.
        return float(self.cfg.ev_recover_headroom_util)

    def _future_recover_energy(self, env, t: int, i: int, p_ch: float) -> float:
        """Future recoverable EV energy with optional grid-headroom awareness.

        The old estimate was p_ch * remaining_plugged_hours. That is too
        optimistic under low-RES, hot-HVAC and high-load scenarios because a
        future plug-in window may exist while grid headroom does not.
        """
        cfg = env.cfg
        dt = float(cfg.dt)
        eta = float(getattr(env.ev, "eta_ch", 1.0))
        if not bool(cfg.ev_grid_headroom_recover):
            remaining_future = float(np.sum(env.ev_avail[i, t + 1:])) if hasattr(env, "ev_avail") else float(max(0, cfg.horizon - t - 1))
            return float(p_ch * eta * max(remaining_future, 0.0) * dt)

        recover = 0.0
        horizon = int(cfg.horizon)
        for k in range(int(t) + 1, horizon):
            if hasattr(env, "ev_avail") and not bool(env.ev_avail[i, k]):
                continue
            total_p_ch = 0.0
            try:
                for j, typ_j in enumerate(env.ev.types):
                    if hasattr(env, "ev_avail") and not bool(env.ev_avail[j, k]):
                        continue
                    total_p_ch += max(float(typ_j[3]) * float(typ_j[1]), 0.0)
            except Exception:
                total_p_ch = p_ch
            share = p_ch / max(total_p_ch, 1e-6)
            headroom = max(0.0, float(_ev_grid_headroom(env, k)))
            usable = min(p_ch, headroom * share * self._recover_headroom_util())
            recover += usable * eta * dt
        return float(max(0.0, recover))

    # ---------- state construction ----------
    def state(self, env, t: int, i: int) -> EVControlState:
        """汇总 EV 控制器状态：可用窗口、SOC、目标与截止缺口，供观测与协调使用。

        """
        cfg = env.cfg
        typ = env.ev.types[i]
        name = str(typ[0])
        n_vehicle = float(typ[1])
        cap_one = float(typ[2])
        cap = max(n_vehicle * cap_one, 1.0)
        p_ch = max(float(typ[3]) * n_vehicle, 1e-6)
        p_dis = max(float(typ[4]) * n_vehicle, 1e-6)
        soc = float(env.soc_ev[i])
        soc_min = float(typ[7]) * cap
        soc_ref = float(typ[6]) * cap
        soc_max = float(typ[8]) * cap

        if hasattr(env, "ev_avail"):
            tt = min(t, env.cfg.horizon - 1)
            available = bool(env.ev_avail[i, tt])
            remaining_now = float(np.sum(env.ev_avail[i, t:]))
            remaining_future = float(np.sum(env.ev_avail[i, t + 1:]))
            # Consecutive slots until the next unplug event.  Departure-service
            # constraints should be protected at every plug-window end, not only
            # at the final end of the simulated day.
            current_window_future = 0.0
            if available:
                for kk in range(int(t) + 1, int(cfg.horizon)):
                    if bool(env.ev_avail[i, kk]):
                        current_window_future += 1.0
                    else:
                        break
        else:
            available = True
            remaining_now = float(max(1, cfg.horizon - t))
            remaining_future = float(max(0, cfg.horizon - t - 1))
            current_window_future = remaining_future

        # P0-5：口径对齐 constraints/safety.py 的 drive_to_dep
        # （np.sum(env.ev_drive_by_type[i, int(t):int(dep)+1])）：
        # 决策时刻 t 的 SOC 尚未扣除 drive[t]（行驶能耗与本步充放同时结算），
        # 因此服务目标必须覆盖"当前时刻起到日末"的全部行驶能耗，
        # 否则 EV 服务需求被系统性低估。
        if hasattr(env, "ev_drive_by_type"):
            future_drive = max(0.0, float(np.sum(env.ev_drive_by_type[i, t:])))
        elif hasattr(env, "ev_drive"):
            future_drive = max(0.0, float(np.sum(env.ev_drive[t:])) * cap / max(float(env.ev.total_cap), 1.0))
        else:
            future_drive = 0.0

        future_recover = self._future_recover_energy(env, t, i, p_ch)
        current_window_recover = float(p_ch * float(getattr(env.ev, "eta_ch", 1.0)) * max(current_window_future, 0.0) * float(cfg.dt))
        deadline_recover = current_window_recover if (available and bool(cfg.ev_deadline_current_window)) else future_recover

        # The service target is the energy required to finish the remaining day
        # around soc_ref after future driving.  It is clipped to physical limits.
        # Unlike , an additional soft target margin is NOT embedded here;
        # soft margins are handled by queues/terminal cost and late-window must-charge.
        reserve_margin = float(cfg.ev_reserve_margin) * cap
        hard_margin = float(cfg.ev_hard_soc_margin) * cap
        reserve = min(soc_max, max(soc_min + hard_margin, soc_min + future_drive + reserve_margin))
        service_target = min(soc_max, max(soc_ref, reserve))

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
        ref_relax = self._effective_ref_relax() * cap
        legacy_floor = max(reserve, soc_ref - ref_relax)
        rec_margin = self._effective_recover_margin() * cap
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
        if _ev_guard and remaining_future <= self._critical_window():
            late_def = max(0.0, service_deficit - self._late_slack() * cap)
            urgent_deficit = max(urgent_deficit, late_def)

        return EVControlState(
            idx=i, name=name, available=available, cap=cap, soc=soc,
            soc_ratio=soc / cap, soc_min=soc_min, soc_ref=soc_ref, soc_max=soc_max,
            p_ch=p_ch, p_dis=p_dis, remaining_now=remaining_now,
            remaining_future=remaining_future, future_drive=future_drive,
            future_recover=future_recover, need=need, deadline_recover=deadline_recover,
            current_window_recover=current_window_recover, laxity=laxity,
            laxity_norm=laxity_norm, recoverability_pressure=recoverability_pressure,
            reserve=reserve, target=service_target,
            deadline_deficit=deadline_deficit, service_deficit=service_deficit,
            v2g_margin=v2g_margin, v2g_safe_floor=v2g_floor,
            v2g_recover_margin=max(0.0, soc - recover_floor),
            urgent_deficit=urgent_deficit,
            flexible_soc=max(0.0, soc - v2g_floor),
        )

    def all_states(self, env, t: int) -> List[EVControlState]:
        return [self.state(env, t, i) for i in range(env.ev.n_types)]

    # ---------- service/flex split helpers ----------
    def must_charge_power(self, env, t: int, i: int) -> float:
        """Mandatory EV charging power for service-first allocation.

        This returns only *urgent* charging, not a soft SOC comfort margin.  It is
        the key fix that prevents the allocation layer from overwriting every V2G
        action with positive charging.
        """
        st = self.state(env, t, i)
        if not st.available or st.urgent_deficit <= 1e-9:
            return 0.0
        p = st.urgent_deficit / max(float(env.ev.eta_ch) * float(env.cfg.dt), 1e-6)
        return float(min(st.p_ch, max(0.0, p)))

    def must_charge_power_by_type(self, env, t: int) -> np.ndarray:
        return np.asarray([self.must_charge_power(env, t, i) for i in range(env.ev.n_types)], dtype=float)

    def must_charge_power_total(self, env, t: int) -> float:
        return float(np.sum(self.must_charge_power_by_type(env, t)))

    # ---------- safety projection ----------
    def project_action(self, env, t: int, i: int, action: float, mode: str = "lite") -> Tuple[float, EVControlState]:
        """Project a normalized EV action to a feasible range.

        Lite mode protects hard SOC and caps V2G by deadline-aware flexible SOC;
        it does not force soft service margins to charge every hour.

        """
        st = self.state(env, t, i)
        cfg = env.cfg
        a = float(action)
        mode = str(mode).lower()
        if not st.available:
            return 0.0, st

        hard_margin = float(cfg.ev_hard_soc_margin) * st.cap
        if st.soc <= st.soc_min + hard_margin:
            a = max(a, 0.0)

        if mode == "full":
            # Conservative mode: true deadline deficit must be charged now.
            if st.deadline_deficit > 1e-6:
                required = st.deadline_deficit / max(env.ev.eta_ch * cfg.dt * st.p_ch, 1e-6)
                a = max(a, _clip(required, 0.0, 1.0))
                a = max(a, 0.0)
            if st.soc <= max(st.reserve, st.soc_ref - 0.03 * st.cap):
                a = max(a, 0.0)
        else:
            # Soft recoverability envelope. This is not a scenario-specific hard
            # rule: the lower bound grows smoothly with deadline pressure and
            # leaves the actor room whenever the service pressure is small.  It is
            # disabled for raw baselines in the fair E1 protocol.
            if bool(cfg.ev_deadline_recoverability_guard):
                if st.urgent_deficit > 1e-6 and st.remaining_future <= self._critical_window():
                    req = st.urgent_deficit / max(env.ev.eta_ch * cfg.dt * st.p_ch, 1e-6)
                    pressure = st.urgent_deficit / max(st.cap, 1.0)
                    thr = float(cfg.ev_soft_deadline_thr)
                    sharp = float(cfg.ev_soft_deadline_sharpness)
                    gate = 1.0 / (1.0 + np.exp(-sharp * (pressure - thr)))
                    cap = float(cfg.ev_urgent_charge_cap)
                    if st.remaining_future <= 1.0:
                        cap = 1.0
                    a = max(a, min(cap, req * gate))
                if a < 0.0:
                    max_dis_norm = st.v2g_margin * env.ev.eta_dis / max(st.p_dis * cfg.dt, 1e-6)
                    a = -min(abs(a), max(0.0, max_dis_norm))
            elif a < 0.0:
                # Physical reserve only.  HeterogeneousEVFleet.step() also clips
                # to the hard SOC minimum, but keeping this here makes projection
                # diagnostics explicit and avoids impossible power requests.
                max_dis_norm = max(0.0, (st.soc - (st.soc_min + hard_margin)) * env.ev.eta_dis / max(st.p_dis * cfg.dt, 1e-6))
                a = -min(abs(a), max_dis_norm)

        # ---- 返回结果 ----
        return _clip(a, -1.0, 1.0), st

    def project_actions(self, env, t: int, actions, mode: str = "lite"):
        projected = []
        states = []
        for i, a in enumerate(list(actions)[:env.ev.n_types]):
            pa, st = self.project_action(env, t, i, float(a), mode=mode)
            projected.append(pa)
            states.append(st)
        while len(projected) < env.ev.n_types:
            projected.append(0.0)
        return projected, states

    # ---------- EV mobile-storage potential ----------
    def bidirectional_potential_state(self, st: EVControlState,
                                      renewable_forecast_score: float = 0.0,
                                      carbon_value: float = 0.0) -> float:
        """Lightweight V2G potential score in [0, 1].

        Inspired by bidirectional-charging-potential ideas in EV scheduling
        literature, this score is deliberately simple and online-safe.  It is
        not a hard constraint; it informs the GES coordinator about which EV
        types are worth using for V2G after service feasibility is protected.
        """
        cap = max(float(st.cap), 1.0)
        max_dis_component = float(np.clip((st.v2g_margin / cap) / 0.30, 0.0, 1.0))
        time_flex_component = float(np.clip(st.remaining_future / max(2.0 * self._critical_window(), 1.0), 0.0, 1.0))
        deadline_safe_component = float(1.0 - np.clip((st.deadline_deficit / cap) / 0.05, 0.0, 1.0))
        renewable_component = float(np.clip(renewable_forecast_score, 0.0, 1.0))
        carbon_component = float(np.clip(float(carbon_value) / 0.25, 0.0, 1.0))
        score = (0.35 * max_dis_component
                 + 0.22 * time_flex_component
                 + 0.23 * deadline_safe_component
                 + 0.10 * renewable_component
                 + 0.10 * carbon_component)
        return float(np.clip(score, 0.0, 1.0))

    # ---------- teacher ----------
    def teacher_action(self, env, t: int, i: int, price: float, mu: float,
                       price_low: float, price_high: float,
                       carbon_low: float = 0.48, carbon_high: float = 0.58,
                       renewable_score: float = 0.0,
                       low_renewable: bool = False,
                       high_renewable: bool = False) -> Tuple[float, EVControlState, Dict[str, float]]:
        """Soft RPCD teacher action for one EV type.

        Deadline service dominates.  When service is safe, high price/high carbon
        can produce mild V2G even if renewable is not extremely low; low renewable
        simply strengthens the signal.

        """
        cfg = env.cfg
        st = self.state(env, t, i)
        if not st.available:
            return 0.0, st, {"reason": "unavailable"}

        must_p = self.must_charge_power(env, t, i)
        if must_p > 1e-6:
            return _clip(max(0.30, must_p / max(st.p_ch, 1e-6)), 0.0, 1.0), st, {"reason": "urgent_deadline"}
        if st.soc < st.reserve:
            strength = (st.reserve - st.soc) / max(env.ev.eta_ch * cfg.dt * st.p_ch, 1e-6)
            return _clip(max(0.25, strength), 0.0, 1.0), st, {"reason": "reserve"}

        low_price = price <= price_low
        high_price = price >= price_high
        low_carbon = mu <= carbon_low
        high_carbon = mu >= carbon_high

        # Charge when low-price/low-carbon/renewable is favorable and there is a
        # real service gap.  This is guidance only; allocation may cap it.
        charge_priority = 0.0
        if low_price:
            charge_priority += 0.25
        if low_carbon:
            charge_priority += 0.20
        if high_renewable:
            charge_priority += 0.30 + 0.15 * float(np.clip(renewable_score, 0.0, 1.0))
        if t < 7 or t >= 22:
            charge_priority += 0.08
        if charge_priority > 0.25 and st.service_deficit > 0.04 * st.cap:
            strength = 0.12 + 0.42 * min(1.0, st.service_deficit / max(0.30 * st.cap, 1.0)) + 0.18 * float(np.clip(renewable_score, 0.0, 1.0))
            return _clip(strength, 0.10, 0.80), st, {"reason": "rpc_charge"}

        # V2G at high-price and high-carbon hours if service margin is healthy.
        # Low renewable is no longer a hard gate; it amplifies the V2G strength.
        v2g_trigger_margin = float(getattr(cfg, "ev_teacher_v2g_margin", 0.015)) * st.cap
        if high_price and high_carbon and st.v2g_margin > v2g_trigger_margin:
            soc_margin = _clip(st.v2g_margin / max(0.35 * st.cap, 1.0), 0.0, 1.0)
            carbon_pressure = _clip((mu - carbon_high) / max(0.80 - carbon_high, 1e-6), 0.0, 1.0)
            price_pressure = _clip((price - price_high) / max(1.20 - price_high, 1e-6), 0.0, 1.0)
            renewable_release = 1.0 - float(np.clip(renewable_score, 0.0, 1.0))
            driver = max(carbon_pressure, price_pressure, 0.35 * renewable_release)
            strength = 0.10 + 0.42 * soc_margin * max(driver, 0.25)
            max_by_reserve = st.v2g_margin * env.ev.eta_dis / max(st.p_dis * cfg.dt, 1e-6)
            return -_clip(min(strength, max_by_reserve), 0.0, 0.65), st, {"reason": "v2g_price_carbon"}

        return 0.0, st, {"reason": "idle"}

    def teacher_actions(self, env, t: int, price: float = None, mu: float = None, signal=None):
        """生成教师动作：基于前瞻/规则给出安全参考动作，用于安全行为克隆。

        """
        d = env.data
        cfg = env.cfg
        tt = min(t, cfg.horizon - 1)
        price = float(d["price"][tt]) if price is None else float(price)
        pv = float(d["pv"][tt])
        wt = float(getattr(env, "wt_power", np.zeros(cfg.horizon))[tt])
        bs = float(d["base"][:, tt].sum())
        if mu is None:
            mu = float(env._grid_mu(tt, pv, wt, bs + 1.0)) if hasattr(env, "_grid_mu") else float(env.carbon.mu_grid(pv, wt, bs + 1.0))
        pl = _quantile(d["price"], 0.35, 0.45)
        ph = _quantile(d["price"], 0.70, 0.80)
        try:
            _pv = np.asarray(d.get("pv", []), dtype=float)
            _base = np.asarray(d.get("base", []), dtype=float)
            _base_sum = _base.sum(axis=0) if _base.ndim == 2 else _base
            _wt = np.asarray(getattr(env, "wt_power", np.zeros_like(_pv)), dtype=float)
            _mu_prof = np.asarray([
                (env._grid_mu(k, float(_pv[k]), float(_wt[k]), float(_base_sum[k]) + 1.0)
                 if hasattr(env, "_grid_mu") else env.carbon.mu_grid(float(_pv[k]), float(_wt[k]), float(_base_sum[k]) + 1.0))
                for k in range(min(len(_pv), len(_wt), len(_base_sum)))
            ], dtype=float)
            cl = _quantile(_mu_prof, 0.35, 0.48)
            ch = _quantile(_mu_prof, 0.70, 0.58)
        except Exception:
            cl, ch = 0.48, 0.58
        cl = float(cfg.carbon_mu_low if cfg.carbon_mu_low is not None else cl)
        ch = float(cfg.carbon_mu_high if cfg.carbon_mu_high is not None else ch)
        if signal is None and hasattr(env, "carbon_load"):
            try:
                hvac_base_for_r = _hvac_res._hvac_neutral_baseline_sum(env, t) if bool(cfg.hvac_base_in_renewable_signal) else 0.0
                ev_must_for_r = self.must_charge_power_total(env, t) if bool(cfg.ev_must_charge_in_renewable_signal) else 0.0
                signal = env.carbon_load.signal(env, t, price=price, mu=mu, base_load=bs,
                                                 hvac_load=hvac_base_for_r, renewable=pv + wt,
                                                 ev_must_charge=ev_must_for_r)
            except Exception:
                signal = None
        renewable_score = float(getattr(signal, "renewable_score", 0.0)) if signal is not None else 0.0
        low_renewable = bool(getattr(signal, "low_renewable", False)) if signal is not None else False
        high_renewable = bool(getattr(signal, "high_renewable", False)) if signal is not None else False
        acts, states, meta = [], [], []
        for i in range(env.ev.n_types):
            a, st, m = self.teacher_action(env, t, i, price, mu, pl, ph, cl, ch,
                                           renewable_score=renewable_score,
                                           low_renewable=low_renewable,
                                           high_renewable=high_renewable)
            acts.append(a)
            states.append(st)
            meta.append(m)
        return np.asarray(acts, dtype=np.float32), states, meta

    # ---------- queues / metrics ----------
    def deadline_queue_next(self, q_prev: float, st: EVControlState) -> float:
        """Update the EV service virtual queue.

        P1.1 uses recoverability pressure rather than raw remaining time: the
        queue rises only when the remaining energy need cannot be recovered in
        the remaining plug-in opportunity.  This queue is the EV deadline shadow
        price used by the state, reward and GES coordinator.
        """
        decay = float(self.cfg.ev_deadline_queue_decay)
        gain = float(self.cfg.ev_deadline_queue_gain)
        eps = float(self.cfg.ev_deadline_queue_eps)
        pressure = float(getattr(st, "recoverability_pressure", st.deadline_deficit / max(st.cap, 1.0)))
        return max(0.0, decay * float(q_prev) + gain * pressure - eps)

    def deadline_norm_mean(self, states: List[EVControlState]) -> float:
        if not states:
            return 0.0
        return float(np.mean([st.deadline_deficit / max(st.cap, 1.0) for st in states]))

    def state_features(self, states: List[EVControlState]) -> List[float]:
        """Per-type EV features for scenario generalization.

        These features expose the actual structure that changes in E3: availability,
        power/capacity ratio, target SOC, hard SOC floor, deadline deficit and V2G
        margin.
        """
        feat = []
        for st in states:
            cap = max(st.cap, 1.0)
            feat += [
                1.0 if st.available else 0.0,
                st.remaining_now / 24.0,
                st.remaining_future / 24.0,
                st.future_drive / cap,
                st.future_recover / cap,
                st.deadline_recover / cap,
                st.need / cap,
                st.deadline_deficit / cap,
                st.laxity_norm,
                st.recoverability_pressure,
                st.service_deficit / cap,
                st.v2g_margin / cap,
                st.p_ch / cap,
                st.p_dis / cap,
                st.target / cap,
                st.soc_min / cap,
                st.soc_ratio,
            ]
        return feat


# ======================================================================
# 自 env.ParkIESEnv 逐字迁出
# ======================================================================

def _diag_ev_action_kw(env, ev_actions, ev_states) -> tuple[float, float]:
    """Convert per-type EV action ratios to aggregate charge/discharge kW.

    This is diagnostic-only.  It does not change the EV controller.
    """
    ch = 0.0
    dis = 0.0
    try:
        for act, st in zip(list(ev_actions), list(ev_states)):
            a = float(act)
            if a >= 0.0:
                ch += a * float(getattr(st, "p_ch", 0.0))
            else:
                dis += (-a) * float(getattr(st, "p_dis", 0.0))
    except Exception:
        return 0.0, 0.0
    return float(max(ch, 0.0)), float(max(dis, 0.0))


def _ev_power_from_action(env, actions, ev_states):
    """由聚合 EV 动作估计充/放功率（协调器共用，不改 EVFleet 状态）。"""
    cfg = env.cfg
    ch = np.zeros(len(actions))
    dis = np.zeros(len(actions))
    for i, (act, st) in enumerate(zip(actions, ev_states)):
        if not st.available:
            continue
        if act >= 0:
            room = max((st.soc_max - st.soc) / max(env.ev.eta_ch * cfg.dt, 1e-6), 0.0)
            ch[i] = min(float(act) * st.p_ch, st.p_ch, room)
        else:
            flex_dis = st.v2g_margin * env.ev.eta_dis / max(cfg.dt, 1e-6)
            dis[i] = min(abs(float(act)) * st.p_dis, st.p_dis, max(flex_dis, 0.0))
    return ch, dis


def _protect_must_charge(env, ev_actions, ev_states, must_p):
    """必须充电服务保护：可用 EV 的聚合动作不低于 must-charge 需求。"""
    for i, st in enumerate(ev_states):
        if i >= len(ev_actions) or not st.available:
            continue
        if must_p[i] > 1e-9:
            ev_actions[i] = max(ev_actions[i], min(1.0, must_p[i] / max(st.p_ch, 1e-6)))
            ev_actions[i] = max(ev_actions[i], 0.0)
    return ev_actions
