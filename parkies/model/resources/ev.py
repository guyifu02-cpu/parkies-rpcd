"""EV 资源模型，统一计算离站服务、可调能力和充放电边界。"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from parkies.model.config.protocol import queue_coefficients
from parkies.model.resources import hvac as _hvac_res
from parkies.model.resources.ev_state import (
    EVControlState, MobilityProfile, RecoveryWindow, VehicleState, compute_state, project_ratio,
)


def _ev_enabled(env) -> bool:
    """Whether EV fleet control is active in the current staged experiment."""
    return bool(env.cfg.ev_enabled) and int(getattr(env.ev, "n_types", 0)) > 0


def _ev_must_charge_power(env, t: int, states=None) -> float:
    """RPCD 只计入统一边界给出的截止硬缺口，不计入可恢复的服务裕度。"""
    states = states if states is not None else env.ev_ctrl.all_states(env, t)
    return float(sum(st.urgent_kw for st in states if st.urgent_deficit > 1e-6))


def _ev_must_charge_power_by_type(env, t: int, states=None):
    """分配层使用包含临近离站裕度的紧急充电量。"""
    if not _ev_enabled(env):
        return np.zeros(0, dtype=float)
    return env.ev_ctrl.must_charge_power_by_type(env, t, states=states)


# 各时段基础负荷之和：只依赖当日 base 曲线，按 episode 内容签名缓存。
_BASE_SUMS_CACHE: dict = {"key": None, "value": None}

#: 当前快照的逐时段输入表 k -> (base, pv, wt, hvac, cap)。
_HEADROOM_BATCH: dict = {}


def _base_column_sums(env):
    """各时段基础负荷之和（按 episode 内容签名缓存）。

    每个时段都用与标量路径相同的归约 ``base[:, k].sum()`` 计算，数值逐位一致；
    曲线内容变化（换 episode / 就地改写）时签名失效，自动重算。
    """
    data = getattr(env, "data", None)
    raw = None
    if isinstance(data, dict):
        try:
            raw = data.get("base")
        except Exception:
            raw = None
    arr = None
    key = None
    try:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim != 2:
            arr = None
        else:
            key = (arr.shape, arr.tobytes())
    except Exception:
        arr = None
    cache = _BASE_SUMS_CACHE
    if arr is not None and cache["key"] == key:
        return cache["value"]
    if arr is None:
        cache["key"] = None
        cache["value"] = None
        return None
    value = np.array([arr[:, k].sum() for k in range(arr.shape[1])], dtype=float)
    cache["key"] = key
    cache["value"] = value
    return value


def _headroom_inputs(env, ks):
    """一次算好若干未来时段的 (base, pv, wt, hvac, cap)。

    返回 ``k -> (base, pv, wt, hvac, cap)``。其中 HVAC 中性基线用一次
    ``(N, n_buildings)`` 向量化算完（替代逐时段重算 10 栋楼），其余输入
    与标量路径取自同一份数据。任何一步不可用时抛异常，由调用方回退到
    逐时段计算，异常行为与原实现一致。
    """
    cfg = env.cfg
    k_arr = np.asarray(ks, dtype=int).reshape(-1)
    if k_arr.size == 0:
        return {}
    kk = np.clip(k_arr, 0, int(cfg.horizon) - 1)
    base_sums = _base_column_sums(env)
    base = np.zeros(kk.size, dtype=float) if base_sums is None else base_sums[kk]
    data = getattr(env, "data", None)
    pv_raw = data.get("pv", np.zeros(cfg.horizon)) if isinstance(data, dict) else np.zeros(cfg.horizon)
    pv = np.asarray(pv_raw, dtype=float)[kk]
    wt = np.asarray(getattr(env, "wt_power", np.zeros(cfg.horizon)), dtype=float)[kk]
    if bool(cfg.ev_recover_include_hvac_headroom):
        hvac = _hvac_res.comfort_neutral_baseline_power_series(env, kk)
    else:
        hvac = np.zeros(kk.size, dtype=float)
    caps = [env._grid_import_cap(int(k)) for k in kk]
    return {int(k): (float(base[i]), float(pv[i]), float(wt[i]), float(hvac[i]), float(caps[i]))
            for i, k in enumerate(kk)}


def _ev_grid_headroom(env, t: int) -> float:
    """Approximate future grid headroom available for EV recovery.

    This is a state/recoverability estimate, not a hard dispatch rule.
    """
    cfg = env.cfg
    k = int(max(0, min(int(t), int(cfg.horizon) - 1)))
    cached = _HEADROOM_BATCH.get(k)
    if cached is not None:
        base, pv, wt, hvac, cap = cached
    else:
        try:
            base = float(np.asarray(env.data.get("base"))[:, k].sum())
        except Exception:
            base = 0.0
        pv = float(env.data.get("pv", np.zeros(cfg.horizon))[k]) if isinstance(getattr(env, "data", None), dict) else 0.0
        wt = float(getattr(env, "wt_power", np.zeros(cfg.horizon))[k])
        hvac = _hvac_res._hvac_neutral_baseline_sum(env, k) if bool(cfg.ev_recover_include_hvac_headroom) else 0.0
        cap = env._grid_import_cap(k)
    cap = cap - float(cfg.ev_recover_headroom_reserve)
    inflexible_import = max(0.0, base + hvac - pv - wt)
    return float(max(0.0, cap - inflexible_import))


def _recovery_window(env, t: int) -> RecoveryWindow:
    """每次快照只按车型顺序汇总一次充电容量，每个未来时段只预测一次电网余量。"""
    global _HEADROOM_BATCH
    cfg = env.cfg
    margin = getattr(cfg, "ev_v2g_recover_margin_effective", 0.005)
    total = headroom = None
    if cfg.ev_grid_headroom_recover:
        total = np.zeros(max(cfg.horizon - t - 1, 0))
        active = np.zeros(total.size, dtype=bool)
        for j, typ in enumerate(env.ev.types):
            plugged = np.asarray(env.ev_avail[j, t + 1:], dtype=bool)
            active |= plugged
            total[plugged] += max(float(typ[3]) * float(typ[1]), 0.0)
        headroom = np.zeros_like(total)
        # 窗外只知道车队预约计划。用最后一个预测时段的可用功率作持久性估计。
        length = cfg.experiment.forecast_stop(t) - t - 1
        need = np.flatnonzero(active[:length])
        if need.size:
            # 逐时段的输入（base/pv/wt/HVAC 中性基线/电网上限）一次性算好，
            # 逐时段仍走原来的标量算术，数值逐位不变。
            previous = _HEADROOM_BATCH
            try:
                _HEADROOM_BATCH = _headroom_inputs(env, t + 1 + need)
            except Exception:
                _HEADROOM_BATCH = {}
            try:
                for k in need:
                    headroom[k] = _ev_grid_headroom(env, t + 1 + int(k))
            finally:
                _HEADROOM_BATCH = previous
        if length < total.size:
            headroom[length:] = headroom[length - 1] if active[length - 1] else _ev_grid_headroom(env, t + length)
    return RecoveryWindow(float(cfg.dt), float(env.ev.eta_ch), total, headroom, float(margin))


def _vehicle_inputs(env, t: int, i: int, after_step: bool):
    fleet = env.ev
    vehicle = VehicleState(i, str(fleet.types[i][0]), fleet.cap_by_type[i],
                           fleet.ch_max[i], fleet.dis_max[i], float(env.soc_ev[i]),
                           fleet.soc_min[i], fleet.soc_ref[i], fleet.soc_max[i])
    profile = MobilityProfile(env.ev_avail[i, t:], env.ev_drive_by_type[i, t:], after_step)
    return vehicle, profile


class EVController:
    """Renewable-price-carbon-deadline EV controller.

    Normalized EV actions follow the existing environment convention:
      a_i > 0: charge, a_i < 0: discharge / V2G.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    compute_state = staticmethod(compute_state)

    def state(self, env, t: int, i: int, *, after_step: bool = False) -> EVControlState:
        """兼容逐车型调用，整车队计算使用 all_states 共享同一预测。"""
        return self.compute_state(*_vehicle_inputs(env, t, i, after_step),
                                  _recovery_window(env, t), env.cfg.ev)

    def all_states(self, env, t: int, *, after_step: bool = False) -> List[EVControlState]:
        if not env.ev.n_types:
            return []
        window = _recovery_window(env, t)
        return [self.compute_state(*_vehicle_inputs(env, t, i, after_step), window, env.cfg.ev)
                for i in range(env.ev.n_types)]

    def must_charge_power(self, env, t: int, i: int) -> float:
        return self.state(env, t, i).urgent_kw

    def must_charge_power_by_type(self, env, t: int, *, states=None) -> np.ndarray:
        states = states if states is not None else self.all_states(env, t)
        return np.asarray([st.urgent_kw for st in states], dtype=float)

    def must_charge_power_total(self, env, t: int, *, states=None) -> float:
        return float(np.sum(self.must_charge_power_by_type(env, t, states=states)))

    # ---------- safety projection ----------
    def project_action(self, env, t: int, i: int, action: float, mode: str = "lite", *, state=None) -> Tuple[float, EVControlState]:
        """Project a normalized EV action to a feasible range.

        Lite mode protects hard SOC and caps V2G by deadline-aware flexible SOC;
        it does not force soft service margins to charge every hour.

        """
        st = state if state is not None else self.state(env, t, i)
        return project_ratio(st, action, mode, env.cfg.ev, env.cfg.dt, env.ev.eta_ch, env.ev.eta_dis), st

    def project_actions(self, env, t: int, actions, mode: str = "lite", *, states=None):
        states = states if states is not None else self.all_states(env, t)
        projected = [self.project_action(env, t, i, float(a), mode=mode, state=state)[0]
                     for i, (a, state) in enumerate(zip(actions, states))]
        used = len(projected)
        projected.extend([0.0] * (env.ev.n_types - used))
        return projected, states[:used]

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
        time_flex_component = float(np.clip(st.remaining_future / max(2.0 * float(self.cfg.ev_critical_window), 1.0), 0.0, 1.0))
        deadline_safe_component = float(1.0 - np.clip((st.deadline_deficit / cap) / 0.05, 0.0, 1.0))
        renewable_component = float(np.clip(renewable_forecast_score, 0.0, 1.0))
        carbon_component = float(np.clip(float(carbon_value) / 0.25, 0.0, 1.0))
        score = (0.35 * max_dis_component
                 + 0.22 * time_flex_component
                 + 0.23 * deadline_safe_component
                 + 0.10 * renewable_component
                 + 0.10 * carbon_component)
        return float(np.clip(score, 0.0, 1.0))

    # ---------- queues / metrics ----------
    def deadline_queue_next(self, q_prev: float, st: EVControlState) -> float:
        """Update the EV service virtual queue.

        P1.1 uses recoverability pressure rather than raw remaining time: the
        queue rises only when the remaining energy need cannot be recovered in
        the remaining plug-in opportunity.  This queue is the EV deadline shadow
        price used by the state, reward and GES coordinator.
        """
        decay, weight = queue_coefficients(self.cfg.ev_deadline_queue_decay, self.cfg.dt)
        gain = float(self.cfg.ev_deadline_queue_gain)
        eps = float(self.cfg.ev_deadline_queue_eps)
        pressure = float(getattr(st, "recoverability_pressure", st.deadline_deficit / max(st.cap, 1.0)))
        return max(0.0, decay * float(q_prev) + gain * pressure * weight - eps * weight)

    def deadline_norm_mean(self, states: List[EVControlState]) -> float:
        if not states:
            return 0.0
        return float(np.mean([st.deadline_deficit / max(st.cap, 1.0) for st in states]))

    def state_features(self, states: List[EVControlState], *, hide_deadline=False) -> List[float]:
        """逐车型最小充分特征（5 维/车型）：可用性、SOC、服务缺口、可放余量、剩余时间。

        其余 12 维（可用窗口、未来行程/恢复量、目标/下限、功率/容量等静态常数、
        deadline_deficit/laxity/recoverability 等 E_low 的中间推导）要么是静态类型
        参数、要么可由这 5 维与硬边界 E_low 推出，故从观测中删除。
        D 消融（hide_deadline）屏蔽所有由行程和离站目标推算的服务信号：缺口、
        V2G 余量、剩余时间置 0，只保留可用性与 SOC；物理可行域仍按真实行程计算。
        """
        feat = []
        for st in states:
            cap = max(st.cap, 1.0)
            feat.append(float(st.available))
            feat.append(float(st.soc_ratio))
            if hide_deadline:
                feat += [0.0, 0.0, 0.0]
            else:
                feat += [
                    float(st.need / cap),
                    float(st.v2g_margin / cap),
                    float(min(st.remaining_now, 24.0) / 24.0),
                ]
        return feat


# ======================================================================
# 自 env.ParkIESEnv 逐字迁出
# ======================================================================

def action_power(ev_actions, ev_states) -> tuple[float, float]:
    """按原车型顺序汇总动作对应的理论充电和放电功率。"""
    ch = dis = 0.0
    for action, st in zip(ev_actions, ev_states):
        a = float(action)
        if a >= 0.0:
            ch += a * float(st.p_ch)
        else:
            dis += (-a) * float(st.p_dis)
    return float(max(ch, 0.0)), float(max(dis, 0.0))


def _protect_must_charge(ev_actions, ev_states, must_p):
    """必须充电服务保护：可用 EV 的聚合动作不低于 must-charge 需求。"""
    for i, st in enumerate(ev_states):
        if i >= len(ev_actions) or not st.available:
            continue
        if must_p[i] > 1e-9:
            ev_actions[i] = max(ev_actions[i], min(1.0, must_p[i] / max(st.p_ch, 1e-6)))
    return ev_actions
