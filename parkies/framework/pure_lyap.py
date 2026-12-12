# -*- coding: utf-8 -*-
"""PureLyap 基线策略：按队列积压与漂移最小化选择动作（无学习）。"""

import numpy as np

from parkies.model.physics.carbon import CarbonLoadController
from parkies.model.resources.ev import EVController, _quantile
from parkies.model.resources import bes as _bes, ev as _ev, hvac as _hvac


def lyap_action(env, cfg, t):
    """PureLyap 基线：按队列积压与漂移最小化选择动作（无学习策略）。

    """
    # ---- 1. 动作向量初始化与规模 ----
    a = np.zeros(cfg.action_dim, dtype=np.float32)
    n_cl = cfg.n_clusters if getattr(env, "use_clusters", False) else cfg.n_buildings
    # Legacy layout uses per-cluster HVAC actions.  aggregate layout uses
    # fixed resource-level budgets and should start from zero budgets.
    if not bool(cfg.aggregate_resource_action):
        # HVAC action convention is [-1,1] -> [0,1] power ratio.  Default -1 means
        # off/minimum schedule; otherwise a zero action would unintentionally mean
        # 50% HVAC output during teacher prefill.
        a[:n_cl] = -1.0
    # ---- 2. 读取当日外生数据（电价/负荷/风光） ----
    d = env.data
    tt = min(t, cfg.horizon - 1)
    price = float(d["price"][tt])
    price_high = _quantile(d["price"], 0.70, 0.80)

    bs = float(d["base"][:, tt].sum())
    pv = float(d["pv"][tt])
    wt = float(getattr(env, "wt_power", np.zeros(cfg.horizon))[tt])
    mu = float(env._grid_mu(tt, pv, wt, bs + 1.0)) if hasattr(env, "_grid_mu") else (float(env.carbon.mu_grid(pv, wt, bs + 1.0)) if hasattr(env, "carbon") else 0.6)
    # ---- 3. 碳负荷控制器 ----
    cctrl = getattr(env, "carbon_load", None) or CarbonLoadController(cfg)
    hvac_base_for_r = _hvac._hvac_neutral_baseline_sum(env, t) if bool(cfg.hvac_base_in_renewable_signal) else 0.0
    ev_must_for_r = _ev._ev_must_charge_power(env, t) if bool(cfg.ev_must_charge_in_renewable_signal) else 0.0
    csig = cctrl.signal(env, t, price=price, mu=mu, base_load=bs, hvac_load=hvac_base_for_r, renewable=pv+wt, ev_must_charge=ev_must_for_r)

    # Aggregate-resource teacher: fixed action dimension independent of
    # HVAC cluster count and EV type count.  Actions are resource-level budgets
    # [HVAC_ch, HVAC_dis, BES_ch, BES_dis, EV_flex, EV_v2g].
    if bool(cfg.aggregate_resource_action):
        soc_gap = (cfg.bes_soc_ref - env.soc) / max(cfg.bes_capacity, 1.0)
        qE = np.asarray(env.queues.ev_deadline, dtype=float)
        qE_norm = float(np.clip(np.mean(qE) / max(float(cfg.coord_qev_norm), 1.0), 0.0, 1.5)) if qE.size else 0.0
        # HVAC aggregate call: thermal storage charge/discharge budget.
        if csig.high_renewable or csig.low_carbon or csig.charge_score >= csig.discharge_score + 0.08:
            a[0] = np.clip(0.22 + 0.55 * csig.charge_score + 0.25 * csig.renewable_score, 0.0, 0.95)
            a[1] = 0.0
        elif csig.discharge_score >= 0.45 and csig.high_carbon:
            a[0] = 0.0
            a[1] = np.clip(0.18 + 0.65 * csig.discharge_score, 0.0, 0.85)
        # BES aggregate budget.
        bes_req_now = 0.0
        if bool(cfg.bes_recoverability_lite):
            _, _, bes_req_now = _bes._bes_recoverability_limits(env, t)
        if bes_req_now > 1e-6:
            a[2] = np.clip(max(0.35, bes_req_now / max(cfg.bes_p_max, 1e-6)), 0.0, 0.95)
            a[3] = 0.0
        elif csig.charge_score >= csig.discharge_score + 0.08:
            a[2] = np.clip(0.20 + 0.55 * csig.charge_score + 0.20 * csig.renewable_score + 0.60 * soc_gap, 0.0, 0.90)
            a[3] = 0.0
        elif csig.discharge_score >= 0.50 and env.soc > cfg.bes_soc_min + 0.20 * cfg.bes_capacity:
            a[2] = 0.0
            a[3] = np.clip(0.20 + 0.65 * csig.discharge_score, 0.0, 0.90)
        # EV fleet aggregate budgets.
        if getattr(env, "ev", None) is not None and getattr(env.ev, "n_types", 0) > 0 and cfg.action_dim >= 6:
            try:
                envlp = env.ges_env.compute(env, t, np.zeros(cfg.n_buildings), signal=csig)
                soft = float(getattr(envlp, "ev_soft_pressure_mean", 0.0))
                cval = float(getattr(envlp, "ev_carbon_value_mean", 0.0))
                flex = float(getattr(envlp, "ev_flexibility_mean", 0.0))
            except Exception:
                soft, cval, flex = 0.0, 0.0, 0.0

            # Teacher: teach the full closed loop.
            # (1) Low-carbon/renewable hours prepare a small tradable reserve
            #     when a high-price/high-carbon V2G window is visible soon.
            # (2) High-value hours release V2G if fleet service pressure is low.
            def _future_v2g_opp():
                try:
                    w = max(1, int(cfg.ev_v2g_lookahead_window))
                    j0 = min(int(t) + 1, int(cfg.horizon) - 1)
                    j1 = min(int(t) + 1 + w, int(cfg.horizon))
                    price_arr = np.asarray(env.data.get("price", []), dtype=float)
                    if price_arr.size <= 0 or j1 <= j0:
                        return 0.0
                    pl = float(np.quantile(price_arr, 0.35)); ph = float(np.quantile(price_arr, 0.75))
                    pscore = np.clip((price_arr[j0:j1] - pl) / max(ph - pl, 1e-6), 0.0, 1.0)
                    if hasattr(env, "mu_grid_profile"):
                        mu_arr = np.asarray(env.mu_grid_profile, dtype=float)
                        ml = float(cfg.external_mu_min)
                        mh = float(cfg.external_mu_max)
                        mscore = np.clip((mu_arr[j0:j1] - ml) / max(mh - ml, 1e-6), 0.0, 1.0)
                    else:
                        mscore = np.zeros_like(pscore)
                    return float(np.clip(np.max(0.55 * pscore + 0.45 * mscore), 0.0, 1.0))
                except Exception:
                    return 0.0

            future_opp = _future_v2g_opp()
            reserve_boost = 0.35 * future_opp if (csig.charge_score > 0.35 or csig.renewable_score > 0.35 or csig.low_carbon) else 0.0
            a[4] = np.clip(0.18 + 0.45 * csig.charge_score + 0.25 * csig.renewable_score
                           + 0.45 * qE_norm + 0.40 * soft + reserve_boost, 0.0, 0.95)

            q_hard = float(cfg.ev_v2g_global_q_hard)
            pressure_hard = float(cfg.ev_v2g_pressure_hard)
            if qE_norm < q_hard and soft < pressure_hard and csig.discharge_score > 0.45:
                a[5] = np.clip(0.22 + 0.55 * csig.discharge_score + 0.30 * cval + 0.20 * flex
                               - 0.70 * qE_norm - 0.55 * soft, 0.0, 0.85)
            else:
                a[5] = 0.0
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    # HVAC-GES: choose a target ESOC, convert it to target temperature, then to
    # cluster HVAC power ratio.  This avoids the old bug where writing 0.34 into
    # action space actually meant (0.34+1)/2=67% HVAC output.
    def _ratio_to_action(r):
        return 2.0 * np.clip(r, 0.0, 1.0) - 1.0

    if d["work"][tt] > 0.5 or (6 <= tt < 8):
        if 6 <= tt < 8:
            esoc_target = float(cfg.hvac_esoc_target_prework)
        elif csig.high_renewable and (csig.low_carbon or csig.low_price or csig.renewable_surplus > 0):
            esoc_target = min(0.68, float(cfg.hvac_esoc_max_work))
        elif csig.high_price and csig.high_carbon and csig.low_renewable:
            esoc_target = max(0.25, float(cfg.hvac_esoc_min_work) + 0.05)
        elif csig.low_price or csig.low_carbon:
            esoc_target = 0.58
        else:
            esoc_target = 0.50
        # Comfort pressure overrides aggressive release.
        q_hvac = np.asarray(env.queues.comfort, dtype=float)
        if q_hvac.size and float(np.max(q_hvac)) > 1.0:
            esoc_target = max(esoc_target, 0.58)

        if d["work"][tt] > 0.5 or (6 <= tt < 8):
            tmin = cfg.temp_min_work
            tmax = cfg.temp_max_work
        else:
            tmin = cfg.temp_min_off
            tmax = cfg.temp_max_off
        span = np.maximum(np.asarray(tmax, dtype=float) - np.asarray(tmin, dtype=float), 1e-6)
        if cfg.thermal_chi < 0:  # cooling: high ESOC means lower target temperature
            t_target = np.asarray(tmax, dtype=float) - esoc_target * span
        else:  # heating: high ESOC means higher target temperature
            t_target = np.asarray(tmin, dtype=float) + esoc_target * span
        pred_no = (cfg.thermal_a * env.temp
                   + (1.0 - cfg.thermal_a) * d["tout"][tt]
                   + cfg.internal_gain_b * d["internal"][:, tt])
        denom = float(cfg.thermal_chi) * cfg.hvac_b
        p_req = (t_target - pred_no) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
        p_req = np.clip(p_req, 0.0, cfg.hvac_p_max)
        # /P0.1 action semantics: HVAC action is a storage-call ratio around
        # the neutral baseline, not a direct [0,1] HVAC power ratio.
        try:
            p_base = env.ges.comfort_neutral_baseline_power(env, tt, np.asarray(tmin), np.asarray(tmax))
            hvac_min = 0.15 if 6 <= tt < 8 else (0.13 if d["work"][tt] > 0.5 else 0.0)
            p_lo = _hvac._project_hvac_physical_ratio(env, tt, np.zeros(cfg.n_buildings) + hvac_min, True, True, hvac_min) * cfg.hvac_p_max
            p_hi = _hvac._project_hvac_physical_ratio(env, tt, np.ones(cfg.n_buildings), True, True, hvac_min) * cfg.hvac_p_max
            p_base = np.clip(p_base, p_lo, p_hi)
            p_req = np.clip(p_req, p_lo, p_hi)
            for ci in range(n_cl):
                mask = (env.cl == ci) if hasattr(env, "cl") else np.array([ci])
                if np.sum(mask) <= 0:
                    continue
                base_kw = float(np.sum(p_base[mask])); req_kw = float(np.sum(p_req[mask]))
                hi_kw = float(np.sum(p_hi[mask])); lo_kw = float(np.sum(p_lo[mask]))
                if req_kw >= base_kw:
                    a[ci] = np.clip((req_kw - base_kw) / max(hi_kw - base_kw, 1e-6), 0.0, 1.0)
                else:
                    a[ci] = -np.clip((base_kw - req_kw) / max(base_kw - lo_kw, 1e-6), 0.0, 1.0)
        except Exception:
            hvac_ratio_b = np.clip(p_req / np.maximum(cfg.hvac_p_max, 1e-6), 0.0, 1.0)
            for ci in range(n_cl):
                mask = (env.cl == ci) if hasattr(env, "cl") else np.array([ci])
                hvac_ratio = float(np.mean(hvac_ratio_b[mask])) if np.sum(mask) > 0 else float(hvac_ratio_b[ci % len(hvac_ratio_b)])
                a[ci] = _ratio_to_action(hvac_ratio)

    # BES: simple arbitrage and carbon response.  Do not force daily recovery here;
    # Q_BES_terminal handles that in env.
    bes_idx = n_cl
    soc_gap = (cfg.bes_soc_ref - env.soc) / max(cfg.bes_capacity, 1.0)
    bes_req_now = 0.0
    if bool(cfg.bes_recoverability_lite):
        _, _, bes_req_now = _bes._bes_recoverability_limits(env, t)
    if bes_req_now > 1e-6:
        a[bes_idx] = np.clip(max(0.35, bes_req_now / max(cfg.bes_p_max, 1e-6)), 0.0, 0.95)
    high_carbon = csig.high_carbon
    if bes_req_now <= 1e-6:
        if csig.high_renewable or csig.charge_score >= csig.discharge_score + 0.10:
            # Absorb PV/WT surplus first, then use low-price/low-carbon charging.
            a[bes_idx] = np.clip(0.20 + 0.52 * csig.charge_score + 0.22 * csig.renewable_score + 0.8 * soc_gap, 0.0, 0.90)
        elif csig.discharge_score >= 0.55 and csig.low_renewable and env.soc > cfg.bes_soc_min + 0.30 * cfg.bes_capacity:
            a[bes_idx] = -0.70 * csig.discharge_score
        else:
            a[bes_idx] = np.clip(0.45 * soc_gap, -0.20, 0.20)

    # EV: delegate to the explicit controller.
    ev_start = n_cl + 1
    ctrl = getattr(env, "ev_ctrl", None) or EVController(cfg)
    ev_a, _, _ = ctrl.teacher_actions(env, t, price=price, mu=mu, signal=csig)
    for i, val in enumerate(ev_a):
        j = ev_start + i
        if j < cfg.action_dim:
            a[j] = val

    # Subsidy: activate only when V2G is socially useful; do not keep a permanent
    # positive subsidy action.
    sub_idx = ev_start + env.ev.n_types
    if sub_idx < cfg.action_dim:
        a[sub_idx] = 0.55 if (price >= price_high and high_carbon and np.any(ev_a < -1e-4)) else 0.0

    return np.clip(a, -1.0, 1.0).astype(np.float32)
