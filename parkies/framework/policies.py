# -*- coding: utf-8 -*-
"""实验框架：非学习基线策略（规则 / 滚动启发式 / 纯 Lyapunov）。"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from parkies.framework.pure_lyap import lyap_action
from parkies.model.config import CampusConfig
from parkies.model.env import ParkIESEnv

def action_layout(cfg: CampusConfig, env: Optional[ParkIESEnv] = None) -> Dict[str, int]:
    n_cl = cfg.n_clusters if (env is None or getattr(env, "use_clusters", True)) else cfg.n_buildings
    ev_start = n_cl + 1
    if env is not None and hasattr(env, "ev"):
        ev_n = getattr(env.ev, "n_types", 0)
    else:
        ev_n = len(cfg.ev_types or ()) if bool(cfg.ev_enabled) else 0
    return dict(n_cl=n_cl, bes_idx=n_cl, ev_start=ev_start, ev_n=ev_n, subsidy_idx=ev_start + ev_n)

def apply_action_experiment_constraints(a: np.ndarray, env: ParkIESEnv) -> np.ndarray:
    """Mask/transform actions for resource, V2G and safety ablation experiments."""
    a = np.asarray(a, dtype=float).copy()
    cfg = env.cfg
    if cfg.aggregate_resource_action:
        if not cfg.exp_hvac_flexible:
            a[:2] = 0.
        if not cfg.exp_bes_flexible:
            a[2:4] = 0.
        if not cfg.exp_ev_flexible:
            a[4:] = 0.
        if not cfg.exp_v2g_enabled:
            a[5:] = 0.
        return np.clip(a, -1., 1.)
    lay = action_layout(cfg, env)
    if not bool(cfg.exp_hvac_flexible):
        a[:lay["n_cl"]] = 0.0
    if not bool(cfg.exp_bes_flexible):
        a[lay["bes_idx"]] = 0.0
    if not bool(cfg.exp_ev_flexible):
        # Rigid EV charging baseline: no V2G/flex action. Safety/projector may still force urgent service.
        a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]] = 0.0
    if not bool(cfg.exp_v2g_enabled):
        evs = slice(lay["ev_start"], lay["ev_start"] + lay["ev_n"])
        a[evs] = np.maximum(a[evs], 0.0)
    return np.clip(a, -1.0, 1.0)

def rule_policy(state: np.ndarray, env: ParkIESEnv, t: int) -> np.ndarray:
    cfg = env.cfg
    lay = action_layout(cfg, env)
    a = np.zeros(cfg.action_dim, dtype=float)
    pr = float(env.data["price"][min(t, cfg.horizon - 1)])
    if env.data["work"][min(t, cfg.horizon - 1)] > 0.5:
        a[:lay["n_cl"]] = 0.3
    if pr > 0.9:
        a[lay["bes_idx"]] = -0.5
    elif pr < 0.5:
        a[lay["bes_idx"]] = 0.4
    if pr < 0.5:
        a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]] = 0.3
    elif pr > 1.0:
        a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]] = -0.2
    return np.clip(a, -1, 1)

def mpc_policy(state: np.ndarray, env: ParkIESEnv, t: int) -> np.ndarray:
    """Lightweight receding-horizon heuristic baseline, not an optimizer-heavy MPC."""
    cfg = env.cfg
    lay = action_layout(cfg, env)
    a = rule_policy(state, env, t)
    price = env.data["price"]
    pr = float(price[min(t, cfg.horizon - 1)])
    fut = price[min(t + 1, cfg.horizon - 1): min(t + 1 + round(4 / cfg.dt), cfg.experiment.forecast_stop(t))]
    avg_future = float(np.mean(fut)) if len(fut) else pr
    if pr < 0.85 * avg_future:
        a[lay["bes_idx"]] = 0.55
        a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]] = np.maximum(a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]], 0.25)
    elif pr > 1.15 * avg_future:
        a[lay["bes_idx"]] = -0.55
        a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]] = np.minimum(a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]], -0.15)
    mu = env.carbon.mu_grid(env.data["pv"][t], env.wt_power[t], env.data["base"][:, t].sum() + 1)
    if mu > 0.62:
        a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]] = np.minimum(a[lay["ev_start"]:lay["ev_start"] + lay["ev_n"]], -0.10)
    return np.clip(a, -1, 1)

def purelyap_policy(state: np.ndarray, env: ParkIESEnv, t: int) -> np.ndarray:
    return lyap_action(env, env.cfg, t)
