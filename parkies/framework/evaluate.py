# -*- coding: utf-8 -*-
"""实验框架：轨迹 rollout 与论文口径指标汇总。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from parkies.core.numeric import vec_str
from parkies.framework.policies import (
    apply_action_experiment_constraints,
    mpc_policy,
    purelyap_policy,
    rule_policy,
)
from parkies.framework.setup import make_env
from parkies.metrics.compute import compute_paper_metrics as compute_metrics
from parkies.model.env import ParkIESEnv


def action_row(info, t, dt, raw, action, *, actor):
    """学习策略评估和非学习基线使用一致的时间与动作列。"""
    row = dict(info, t=t, dt_hours=dt, hour=t * dt)
    row["actor_raw_action" if actor else "policy_raw_action"] = vec_str(raw)
    row["env_input_action"] = vec_str(action)
    row["action"] = row["env_input_action"]
    return row


def _rollout(env, decide, *, actor, include_actions):
    """只在测量决策延迟时计入推理和动作约束，环境状态推进单独执行。"""
    state = env.reset()
    traj = []
    for t in range(env.cfg.horizon):
        start = time.perf_counter()
        raw = decide(state, env, t)
        action = apply_action_experiment_constraints(raw, env)
        elapsed = (time.perf_counter() - start) * 1000.
        state, _, done, info = env.step(action)
        row = action_row(info, t, env.cfg.dt, raw, action, actor=actor)
        row["decision_time_ms"] = elapsed
        if include_actions:
            row.update({f"a{j}": float(v) for j, v in enumerate(np.asarray(action).reshape(-1))})
        traj.append(row)
        if done:
            break
    return traj


def rollout_agent(env: ParkIESEnv, agent: Any, include_actions: bool = False) -> List[Dict[str, Any]]:
    return _rollout(env, lambda s, e, t: agent.act(s, explore=False), actor=True, include_actions=include_actions)


def rollout_policy(env: ParkIESEnv, policy_fn: Callable, include_actions: bool = False) -> List[Dict[str, Any]]:
    return _rollout(env, lambda s, e, t: np.asarray(policy_fn(s, e, t), dtype=float),
                    actor=False, include_actions=include_actions)


def evaluate_baseline_policy(
    policy_name: str,
    seed: int,
    out_dir: Path,
    cfg_overrides: Optional[Dict[str, Any]] = None,
    include_trace: bool = False,
    ly_safety_layer: bool = True,
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    policy_name_l = policy_name.lower()
    policies = {"rule": rule_policy, "mpc": mpc_policy, "simple-mpc": mpc_policy, "simple_mpc": mpc_policy, "purelyap": purelyap_policy}
    if policy_name_l not in policies:
        raise ValueError(f"Unknown baseline policy: {policy_name}")
    # Physical hard limits remain in the environment.  The optional ly_safety_layer
    # switch controls the proposed advanced projection layer, so E1 can compare
    # raw policy baselines against the full RPCD-LyDDPG mechanism.
    cfg, env = make_env(seed, lyapunov_enabled=(policy_name_l == "purelyap"), ly_safety_layer=ly_safety_layer, overrides=cfg_overrides)
    traj = rollout_policy(env, policies[policy_name_l], include_actions=include_trace)
    m = compute_metrics(traj, cfg, env)
    m.update(method=policy_name, algo="policy", seed=seed, episodes=0, time=0.0, checkpoint="")
    return m, traj if include_trace else None
