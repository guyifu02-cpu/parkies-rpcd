"""PureLyap 基线。聚合动作和直接动作共用物理量，保留各自的策略系数。"""

import numpy as np

from parkies.core.numeric import clip, quantile
from parkies.model.coordination.v2g import future_opportunity
from parkies.model.physics.envelope import ev_state_summary
from parkies.model.resources import bes, ev, hvac


def _required_bes_ratio(cfg, soc, t):
    if not cfg.bes_recoverability_lite:
        return None
    _, _, required = bes.recovery_limits(cfg.bes, soc, cfg.horizon - t - 1, cfg.dt)
    if required > 1e-6:
        return np.clip(max(0.35, required / max(cfg.bes_p_max, 1e-6)), 0.0, 0.95)
    return None


# ======================================================================
# 规则教师（原 resources/ev.py::teacher_action(s)，唯一消费者是 PureLyap 的非聚合路径）
# ======================================================================
def _teacher_action(env, cfg, state, t: int, price: float, mu: float, price_low: float, price_high: float,
                    carbon_low: float = 0.48, carbon_high: float = 0.58,
                    renewable_score: float = 0.0, high_renewable: bool = False) -> float:
    """按价格/碳/可再生的阈值给出一条车型的规则动作（只服务 PureLyap 基线）。"""
    st = state
    if not st.available:
        return 0.0
    if st.urgent_kw > 1e-6:
        return clip(max(0.30, st.urgent_kw / max(st.p_ch, 1e-6)), 0.0, 1.0)

    low_price = price <= price_low
    high_price = price >= price_high
    low_carbon = mu <= carbon_low
    high_carbon = mu >= carbon_high

    charge_priority = 0.0
    if low_price:
        charge_priority += 0.25
    if low_carbon:
        charge_priority += 0.20
    if high_renewable:
        charge_priority += 0.30 + 0.15 * float(np.clip(renewable_score, 0.0, 1.0))
    if t * cfg.dt < 7 or t * cfg.dt >= 22:
        charge_priority += 0.08
    if charge_priority > 0.25 and st.service_deficit > 0.04 * st.cap:
        strength = (0.12 + 0.42 * min(1.0, st.service_deficit / max(0.30 * st.cap, 1.0))
                    + 0.18 * float(np.clip(renewable_score, 0.0, 1.0)))
        return clip(strength, 0.10, 0.80)

    v2g_trigger_margin = float(getattr(cfg, "ev_teacher_v2g_margin", 0.015)) * st.cap
    if high_price and high_carbon and st.v2g_margin > v2g_trigger_margin:
        soc_margin = clip(st.v2g_margin / max(0.35 * st.cap, 1.0), 0.0, 1.0)
        carbon_pressure = clip((mu - carbon_high) / max(0.80 - carbon_high, 1e-6), 0.0, 1.0)
        price_pressure = clip((price - price_high) / max(1.20 - price_high, 1e-6), 0.0, 1.0)
        renewable_release = 1.0 - float(np.clip(renewable_score, 0.0, 1.0))
        driver = max(carbon_pressure, price_pressure, 0.35 * renewable_release)
        strength = 0.10 + 0.42 * soc_margin * max(driver, 0.25)
        max_by_reserve = st.v2g_margin * env.ev.eta_dis / max(st.p_dis * cfg.dt, 1e-6)
        return -clip(min(strength, max_by_reserve), 0.0, 0.65)
    return 0.0


def _teacher_actions(env, t: int, price: float = None, mu: float = None, signal=None, *, states=None):
    """生成逐车型教师动作：基于前瞻/规则给出安全参考动作，用于 PureLyap 非聚合路径。"""
    d = env.data
    cfg = env.cfg
    tt = min(t, cfg.horizon - 1)
    price = float(d["price"][tt]) if price is None else float(price)
    pv = float(d["pv"][tt])
    wt = float(getattr(env, "wt_power", np.zeros(cfg.horizon))[tt])
    bs = float(d["base"][:, tt].sum())
    if mu is None:
        mu = (float(env._grid_mu(tt, pv, wt, bs + 1.0)) if hasattr(env, "_grid_mu")
              else float(env.carbon.mu_grid(pv, wt, bs + 1.0)))
    stop = cfg.experiment.forecast_stop(tt)
    pl = quantile(d["price"][:stop], 0.35, 0.45)
    ph = quantile(d["price"][:stop], 0.70, 0.80)
    try:
        _pv = np.asarray(d.get("pv", []), dtype=float)
        _base = np.asarray(d.get("base", []), dtype=float)
        _base_sum = _base.sum(axis=0) if _base.ndim == 2 else _base
        _wt = np.asarray(getattr(env, "wt_power", np.zeros_like(_pv)), dtype=float)
        _mu_prof = np.asarray([
            (env._grid_mu(k, float(_pv[k]), float(_wt[k]), float(_base_sum[k]) + 1.0)
             if hasattr(env, "_grid_mu")
             else env.carbon.mu_grid(float(_pv[k]), float(_wt[k]), float(_base_sum[k]) + 1.0))
            for k in range(min(stop, len(_pv), len(_wt), len(_base_sum)))
        ], dtype=float)
        cl = quantile(_mu_prof, 0.35, 0.48)
        ch = quantile(_mu_prof, 0.70, 0.58)
    except Exception:
        cl, ch = 0.48, 0.58
    cl = float(cfg.carbon_mu_low if cfg.carbon_mu_low is not None else cl)
    ch = float(cfg.carbon_mu_high if cfg.carbon_mu_high is not None else ch)
    states = states if states is not None else env.ev_ctrl.all_states(env, t)
    if signal is None and hasattr(env, "carbon_load"):
        try:
            hvac_base_for_r = (hvac._hvac_neutral_baseline_sum(env, t)
                               if bool(cfg.hvac_base_in_renewable_signal) else 0.0)
            ev_must_for_r = (env.ev_ctrl.must_charge_power_total(env, t, states=states)
                             if bool(cfg.ev_must_charge_in_renewable_signal) else 0.0)
            signal = env.carbon_load.signal(env, t, price=price, mu=mu, base_load=bs,
                                            hvac_load=hvac_base_for_r, renewable=pv + wt,
                                            ev_must_charge=ev_must_for_r)
        except Exception:
            signal = None
    renewable_score = float(getattr(signal, "renewable_score", 0.0)) if signal is not None else 0.0
    high_renewable = bool(getattr(signal, "high_renewable", False)) if signal is not None else False
    return np.asarray([
        _teacher_action(env, cfg, states[i], tt, price, mu, pl, ph, cl, ch,
                        renewable_score=renewable_score, high_renewable=high_renewable)
        for i in range(env.ev.n_types)
    ], dtype=np.float32)


def _aggregate_ev(a, env, cfg, t, mu, csig, qE_norm, states):
    # 只算车队汇总（软压力/碳价值/V2G 潜力），不重建整份包络。
    summary = ev_state_summary(
        env, t, states if states is not None else env.ev_ctrl.all_states(env, t),
        mu, float(csig.renewable_score),
    )
    soft = float(summary["ev_soft_pressure_mean"])
    cval = float(summary["ev_carbon_value_mean"])
    flex = float(summary["ev_flexibility_mean"])
    # 该基线始终使用前瞻信号，协调器另有独立开关。
    emissions = getattr(env, "mu_grid_profile", None)
    future_opp = future_opportunity(
        cfg,
        t,
        np.asarray(env.data["price"], dtype=float),
        None if emissions is None else np.asarray(emissions, dtype=float),
    )
    reserve_boost = (
        0.35 * future_opp if (csig.charge_score > 0.35 or csig.renewable_score > 0.35 or csig.low_carbon) else 0.0
    )
    a[4] = np.clip(
        0.18 + 0.45 * csig.charge_score + 0.25 * csig.renewable_score + 0.45 * qE_norm + 0.40 * soft + reserve_boost,
        0.0,
        0.95,
    )
    q_hard = float(cfg.ev_v2g_global_q_hard)
    pressure_hard = float(cfg.ev_v2g_pressure_hard)
    if qE_norm < q_hard and soft < pressure_hard and csig.discharge_score > 0.45:
        a[5] = np.clip(
            0.22 + 0.55 * csig.discharge_score + 0.30 * cval + 0.20 * flex - 0.70 * qE_norm - 0.55 * soft, 0.0, 0.85
        )


def _aggregate_action(a, env, cfg, t, mu, csig, states):
    soc_gap = (cfg.bes_soc_ref - env.soc) / max(cfg.bes_capacity, 1.0)
    qE = np.asarray(env.queues.ev_deadline, dtype=float)
    qE_norm = float(np.clip(np.mean(qE) / max(float(cfg.coord_qev_norm), 1.0), 0.0, 1.5)) if qE.size else 0.0
    if csig.high_renewable or csig.low_carbon or csig.charge_score >= csig.discharge_score + 0.08:
        a[0] = np.clip(0.22 + 0.55 * csig.charge_score + 0.25 * csig.renewable_score, 0.0, 0.95)
    elif csig.discharge_score >= 0.45 and csig.high_carbon:
        a[1] = np.clip(0.18 + 0.65 * csig.discharge_score, 0.0, 0.85)
    required = _required_bes_ratio(cfg, env.soc, t)
    if required is not None:
        a[2] = required
    elif csig.charge_score >= csig.discharge_score + 0.08:
        a[2] = np.clip(0.20 + 0.55 * csig.charge_score + 0.20 * csig.renewable_score + 0.60 * soc_gap, 0.0, 0.90)
    elif csig.discharge_score >= 0.50 and env.soc > cfg.bes_soc_min + 0.20 * cfg.bes_capacity:
        a[3] = np.clip(0.20 + 0.65 * csig.discharge_score, 0.0, 0.90)
    if env.ev.n_types and cfg.action_dim >= 6:
        _aggregate_ev(a, env, cfg, t, mu, csig, qE_norm, states)


def _target_esoc(cfg, tt, csig, comfort_queue):
    if 6 <= tt * cfg.dt < 8:
        esoc_target = float(cfg.hvac_esoc_target_prework)
    elif csig.high_renewable and (csig.low_carbon or csig.low_price or csig.renewable_surplus > 0):
        esoc_target = min(0.68, float(cfg.hvac_esoc_max_work))
    elif csig.high_price and csig.high_carbon and csig.low_renewable:
        esoc_target = max(0.25, float(cfg.hvac_esoc_min_work) + 0.05)
    elif csig.low_price or csig.low_carbon:
        esoc_target = 0.58
    else:
        esoc_target = 0.50
    q_hvac = np.asarray(comfort_queue, dtype=float)
    if q_hvac.size and float(np.max(q_hvac)) > 1.0:
        esoc_target = max(esoc_target, 0.58)
    return esoc_target


def _cluster_action(a, env, cfg, tt, csig, n_cl):
    d = env.data
    if not (d["work"][tt] > 0.5 or 6 <= tt * cfg.dt < 8):
        return
    esoc_target = _target_esoc(cfg, tt, csig, env.queues.comfort)
    tmin, tmax = cfg.temp_min_work, cfg.temp_max_work
    span = np.maximum(np.asarray(tmax, dtype=float) - np.asarray(tmin, dtype=float), 1e-6)
    if cfg.thermal_chi < 0:  # cooling: high ESOC means lower target temperature
        t_target = np.asarray(tmax, dtype=float) - esoc_target * span
    else:  # heating: high ESOC means higher target temperature
        t_target = np.asarray(tmin, dtype=float) + esoc_target * span
    pred_no = hvac.free_temperature(env.step_building, env.temp, d["tout"][tt], d["internal"][:, tt])
    denom = float(cfg.thermal_chi) * env.step_hvac.hvac_b
    p_req = (t_target - pred_no) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    p_req = np.clip(p_req, 0.0, cfg.hvac_p_max)
    try:
        p_base = env.ges.comfort_neutral_baseline_power(env, tt, np.asarray(tmin), np.asarray(tmax))
        hvac_min = 0.15 if 6 <= tt * cfg.dt < 8 else 0.13
        low, high = hvac.ratio_limits(env, tt, True, True, hvac_min)
        p_lo, p_hi = low * cfg.hvac_p_max, high * cfg.hvac_p_max
        p_base = np.clip(p_base, p_lo, p_hi)
        p_req = np.clip(p_req, p_lo, p_hi)
        for ci in range(n_cl):
            mask = (env.cl == ci) if hasattr(env, "cl") else np.array([ci])
            if np.sum(mask) <= 0:
                continue
            base_kw = float(np.sum(p_base[mask]))
            req_kw = float(np.sum(p_req[mask]))
            hi_kw = float(np.sum(p_hi[mask]))
            lo_kw = float(np.sum(p_lo[mask]))
            if req_kw >= base_kw:
                a[ci] = np.clip((req_kw - base_kw) / max(hi_kw - base_kw, 1e-6), 0.0, 1.0)
            else:
                a[ci] = -np.clip((base_kw - req_kw) / max(base_kw - lo_kw, 1e-6), 0.0, 1.0)
    except Exception:
        hvac_ratio_b = np.clip(p_req / np.maximum(cfg.hvac_p_max, 1e-6), 0.0, 1.0)
        for ci in range(n_cl):
            mask = (env.cl == ci) if hasattr(env, "cl") else np.array([ci])
            hvac_ratio = (
                float(np.mean(hvac_ratio_b[mask])) if np.sum(mask) > 0 else float(hvac_ratio_b[ci % len(hvac_ratio_b)])
            )
            a[ci] = 2.0 * np.clip(hvac_ratio, 0.0, 1.0) - 1.0


def _direct_bes(cfg, soc, t, csig):
    gap = (cfg.bes_soc_ref - soc) / max(cfg.bes_capacity, 1.0)
    required = _required_bes_ratio(cfg, soc, t)
    if required is not None:
        return required
    if csig.high_renewable or csig.charge_score >= csig.discharge_score + 0.10:
        return np.clip(0.20 + 0.52 * csig.charge_score + 0.22 * csig.renewable_score + 0.8 * gap, 0.0, 0.90)
    if csig.discharge_score >= 0.55 and csig.low_renewable and soc > cfg.bes_soc_min + 0.30 * cfg.bes_capacity:
        return -0.70 * csig.discharge_score
    return np.clip(0.45 * gap, -0.20, 0.20)


def lyap_action(env, cfg, t):
    """按当前队列与价格信号给出预算或直接动作。"""
    a = np.zeros(cfg.action_dim, dtype=np.float32)
    n_cl = cfg.n_clusters if getattr(env, "use_clusters", False) else cfg.n_buildings
    if not bool(cfg.aggregate_resource_action):
        a[:n_cl] = -1.0
    d = env.data
    tt = min(t, cfg.horizon - 1)
    price = float(d["price"][tt])
    price_high = quantile(d["price"][:cfg.experiment.forecast_stop(t)], 0.70, 0.80)
    bs = float(d["base"][:, tt].sum())
    pv, wt = float(d["pv"][tt]), float(env.wt_power[tt])
    mu = float(env._grid_mu(tt, pv, wt, bs + 1.0))
    hvac_base = hvac._hvac_neutral_baseline_sum(env, t) if cfg.hvac_base_in_renewable_signal else 0.0
    states = env.ev_ctrl.all_states(env, t) if cfg.ev_must_charge_in_renewable_signal else None
    ev_must = ev._ev_must_charge_power(env, t, states) if states is not None else 0.0
    csig = env.carbon_load.signal(
        env, t, price=price, mu=mu, base_load=bs, hvac_load=hvac_base, renewable=pv + wt, ev_must_charge=ev_must
    )
    if cfg.aggregate_resource_action:
        _aggregate_action(a, env, cfg, t, mu, csig, states)
    else:
        _cluster_action(a, env, cfg, tt, csig, n_cl)
        a[n_cl] = _direct_bes(cfg, env.soc, t, csig)
        start = n_cl + 1
        ratios = _teacher_actions(env, t, price=price, mu=mu, signal=csig, states=states)
        a[start : start + len(ratios)] = ratios
        sub_idx = start + env.ev.n_types
        if sub_idx < cfg.action_dim and price >= price_high and csig.high_carbon and np.any(ratios < -1e-4):
            a[sub_idx] = 0.55
    return np.clip(a, -1.0, 1.0).astype(np.float32)
