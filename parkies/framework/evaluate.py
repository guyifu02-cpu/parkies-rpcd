# -*- coding: utf-8 -*-
"""实验框架：轨迹 rollout 与论文口径指标汇总。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from parkies.framework.io import METRIC_KEYS, _vec_str
from parkies.framework.policies import (
    apply_action_experiment_constraints,
    mpc_policy,
    purelyap_policy,
    rule_policy,
)
from parkies.framework.setup import make_env
from parkies.metrics.compute import compute_paper_metrics
from parkies.model.config import CampusConfig
from parkies.model.env import ParkIESEnv
from parkies.core.diagnostics import note_failure

from .supervision import actor_targets


def _target_log_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "CoordActorTarget": _vec_str(payload.get("coord_actor_target", [])),
        "SafeActorTarget": _vec_str(payload.get("safe_actor_target", [])),
        "SafeActorTargetMask": _vec_str(payload.get("safe_actor_target_mask", []), ndigits=3),
        "CoordActorTargetMSEToActor": float(payload.get("coord_actor_target_mse", 0.0) or 0.0),
        "SafeActorTargetMSEToActor": float(payload.get("safe_actor_target_mse", 0.0) or 0.0),
    }

def action_row(info, t, dt, raw, action, *, actor):
    """学习策略评估和非学习基线使用一致的时间与动作列。"""
    row = dict(info, t=t, dt_hours=dt, hour=t * dt)
    row["actor_raw_action" if actor else "policy_raw_action"] = _vec_str(raw)
    row["env_input_action"] = _vec_str(action)
    row["action"] = ",".join(f"{float(v):.8g}" for v in np.asarray(action).reshape(-1))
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
        if actor:
            try:
                payload = actor_targets(raw, row)
                row.update(_target_log_fields(payload))
            except Exception:
                note_failure(env, "framework.evaluate.rollout_agent")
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


def _add_legacy_aliases(m: Dict[str, Any]) -> None:
    """旧脚本仍在用的三个派生字段。"""
    # Legacy fields that some scripts still expect but are not core paper metrics.
    m["bes_net"] = float(m.get("BES_Charge", 0.0) - m.get("BES_Discharge", 0.0))
    m["ev_net"] = float(m.get("EV_Charge", 0.0) - m.get("EV_V2G_Discharge", 0.0))
    m["total_queue_backlog"] = float(m.get("QueueBacklogFinal", m.get("QueueBacklog", 0.0)))


def _round_scalars(m: Dict[str, Any]) -> Dict[str, Any]:
    """标量统一保留 6 位小数；字符串/向量列原样保留，便于稳定写 CSV。"""
    out: Dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, (float, int, np.floating, np.integer)):
            out[k] = round(float(v), 6)
        else:
            out[k] = v
    return out


def compute_metrics(traj: Sequence[Dict[str, Any]], cfg: CampusConfig, env: ParkIESEnv) -> Dict[str, Any]:
    """按论文口径汇总，补充旧别名后仅保留主表需要的列。"""
    if not traj:
        return {k: 0 for k in METRIC_KEYS}

    m = compute_paper_metrics(traj, cfg=cfg, env=env, include_aliases=True)
    _add_legacy_aliases(m)
    m = _compact_metrics(m)
    return _round_scalars(m)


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

# 期望输出里保留的字段（身份/分组/别名），其余诊断字段被精简
_ALIAS_KEEP = {
    "net_cost", "carbon_excess", "bes_dev", "ev_term", "peak",
    "cv", "bes_net", "ev_net", "total_queue_backlog", "decision_time_ms",
    "comfort_violation", "comfort_violation_step", "curtailment_rate",
    "ev_throughput", "carbon_trade", "carbon_tax", "mu_grid",
}


_IDENTITY_KEYS = {
    "method", "algo", "seed", "config", "scenario_name", "scenario_type",
    "scenario_group", "stress_level", "pressure_type", "parameter_name",
    "parameter_value", "scale_type", "scale_value", "case_id", "order",
    "appendix_group", "spec_group", "spec_name", "description",
    "literature_tag", "expected_mechanism", "boundary_case", "boundary_desc",
    "grid_cap", "Feasible", "ReliabilityScore", "cost_scale", "carbon_weight",
    "ev_weight", "queue_weight",
}


def _compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    """只保留论文主表字段 + 身份字段 + 仍在用的旧别名。"""
    from parkies.metrics.schema import COMPACT_METRIC_KEYS
    keep = set(COMPACT_METRIC_KEYS) | _IDENTITY_KEYS | _ALIAS_KEEP
    return {k: v for k, v in m.items() if k in keep}
