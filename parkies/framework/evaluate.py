# -*- coding: utf-8 -*-
"""实验框架：轨迹 rollout 与论文口径指标汇总。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from parkies.framework.io import METRIC_KEYS, _parse_float_list, _safe_mean, _vec_str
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

def _phase3_actor_capacity_vector(info: Dict[str, Any], dim: int = 6) -> List[float]:
    """Return aggregate actor decoding capacities.

    For aggregate-resource actions the actor emits dimensionless budgets while
    GSAOM reports physical kW dispatches in the canonical order:
    [HVAC_ch, HVAC_dis, BES_ch, BES_dis, EV_flex/charge, EV_v2g].
    These capacities are the inverse map needed before applying safe-BC.
    """
    cap_vec = _parse_float_list(info.get("GSAOMActorCapacityVector", None))
    if cap_vec:
        caps = [float(v) for v in cap_vec[:dim]]
        while len(caps) < dim:
            caps.append(0.0)
        return caps[:dim]
    keys = [
        "ges_hvac_ch_max", "ges_hvac_dis_max", "ges_bes_ch_max",
        "ges_bes_dis_max", "ges_ev_flex_ch_max", "ges_ev_dis_max",
    ]
    caps = []
    for k in keys[:dim]:
        try:
            caps.append(float(info.get(k, 0.0) or 0.0))
        except Exception:
            caps.append(0.0)
    while len(caps) < dim:
        caps.append(0.0)
    return caps[:dim]

def _phase3_physical_to_actor_target(actor_action: Any, physical_action: Any, info: Dict[str, Any]) -> tuple[list[float], list[float], float]:
    """Map a physical GSAOM action back to actor-space budget targets.

    This is Phase3.1b audit-only logic.  It does not change actions or losses.
    The EV charge dimension is treated as optional EV_flex above must-charge,
    because must-charge is injected by the coordinator/GSAOM and should not be
    imitated as an actor EV_flex budget.
    """
    actor = np.asarray(actor_action, dtype=float).reshape(-1)
    dim = int(actor.size)
    phys = np.asarray(physical_action if physical_action is not None else [], dtype=float).reshape(-1)
    target = np.asarray(actor, dtype=float).copy()
    mask = np.zeros(dim, dtype=float)
    if dim <= 0 or phys.size <= 0:
        return target.tolist(), mask.tolist(), 0.0
    caps = np.asarray(_phase3_actor_capacity_vector(info, dim=dim), dtype=float)
    must = 0.0
    try:
        must = float(info.get("ges_ev_must_ch", 0.0) or 0.0)
    except Exception:
        must = 0.0
    for j in range(min(dim, phys.size, caps.size)):
        cap = float(caps[j])
        if cap <= 1e-6:
            continue
        val = float(phys[j])
        if j == 4:  # EV charge target should imitate optional flex above must-charge.
            val = max(val - must, 0.0)
        target[j] = float(np.clip(val / cap, 0.0, 1.0))
        mask[j] = 1.0
    denom = float(np.sum(mask))
    mse = float(np.sum(((target - actor) ** 2) * mask) / max(denom, 1.0)) if denom > 0 else 0.0
    return target.tolist(), mask.tolist(), mse

def _phase3_safe_replay_payload(actor_action: Any, env_input_action: Any, info: Dict[str, Any]) -> Dict[str, Any]:
    """Build Phase3.1/3.1b audit-only replay metadata.

    Phase3.1 stores physical raw/coord/safe actions.
    Phase3.1b additionally stores actor-space safe targets so that Phase3.2 can
    add safe-action BC without mixing physical kW and normalized actor actions.
    """
    def _v(*keys):
        for k in keys:
            vals = _parse_float_list(info.get(k, None))
            if vals:
                return vals
        return []

    coord = _v("GSAOMInputCoordAction", "coord_action")
    safe = _v("GSAOMOutputSafeAction", "executed_action")
    delta = _v("GSAOMDeltaAction")
    if not delta and coord and safe and len(coord) == len(safe):
        delta = [float(safe[i]) - float(coord[i]) for i in range(len(coord))]

    coord_actor_target, target_mask, coord_mse = _phase3_physical_to_actor_target(actor_action, coord, info)
    safe_actor_target, safe_mask, safe_mse = _phase3_physical_to_actor_target(actor_action, safe, info)
    # Use the safe mask as the canonical mask.  It is capacity-based and should be
    # identical to coord mask in aggregate mode, but keeping the safe version is safer.

    return {
        "actor_action": np.asarray(actor_action, dtype=float).reshape(-1).tolist(),
        "env_input_action": np.asarray(env_input_action, dtype=float).reshape(-1).tolist(),
        # physical aggregate action space: [HVAC_ch, HVAC_dis, BES_ch, BES_dis, EV_flex/charge, EV_v2g]
        "raw_action": _v("decoded_actor_action", "raw_action"),
        "coord_action": coord,
        "safe_action": safe,
        "delta_action": delta,
        "coord_actor_target": coord_actor_target,
        "safe_actor_target": safe_actor_target,
        "safe_actor_target_mask": safe_mask,
        "coord_actor_target_mse": float(coord_mse),
        "safe_actor_target_mse": float(safe_mse),
        "correction_norm": float(info.get("GSAOMCorrectionMagnitude", info.get("CoordToSafeCorrection", info.get("ActionCorrectionMagnitude", 0.0))) or 0.0),
        "raw_final_violation_fom": float(info.get("RawFinalViolationFOM", info.get("RawViolationFOM", 0.0)) or 0.0),
        "coord_final_violation_fom": float(info.get("CoordFinalViolationFOM", info.get("CoordViolationFOM", 0.0)) or 0.0),
        "executed_final_violation_fom": float(info.get("ExecutedFinalViolationFOM", info.get("ExecutedViolationFOM", 0.0)) or 0.0),
        "raw_path_violation_fom": float(info.get("RawPathViolationFOM", info.get("RawViolationFOM", 0.0)) or 0.0),
        "coord_path_violation_fom": float(info.get("CoordPathViolationFOM", info.get("CoordViolationFOM", 0.0)) or 0.0),
        "executed_path_violation_fom": float(info.get("ExecutedPathViolationFOM", info.get("ExecutedViolationFOM", 0.0)) or 0.0),
    }

def _phase3_target_log_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "CoordActorTarget": _vec_str(payload.get("coord_actor_target", [])),
        "SafeActorTarget": _vec_str(payload.get("safe_actor_target", [])),
        "SafeActorTargetMask": _vec_str(payload.get("safe_actor_target_mask", []), ndigits=3),
        "CoordActorTargetMSEToActor": float(payload.get("coord_actor_target_mse", 0.0) or 0.0),
        "SafeActorTargetMSEToActor": float(payload.get("safe_actor_target_mse", 0.0) or 0.0),
    }

def _phase1_resource_correction(decoded_action: Any, coord_action: Any) -> Dict[str, float]:
    """Return L1 raw-to-coordinate correction by aggregate resource.

    Aggregate action order: [HVAC_ch, HVAC_dis, BES_ch, BES_dis, EV_flex, EV_v2g].
    """
    raw = _parse_float_list(decoded_action)
    coord = _parse_float_list(coord_action)
    if len(raw) < 6 or len(coord) < 6:
        return {
            "HVAC_RawToCoordCorrection": 0.0,
            "BES_RawToCoordCorrection": 0.0,
            "EV_RawToCoordCorrection": 0.0,
        }
    diff = np.abs(np.asarray(coord[:6], dtype=float) - np.asarray(raw[:6], dtype=float))
    return {
        "HVAC_RawToCoordCorrection": float(np.sum(diff[0:2])),
        "BES_RawToCoordCorrection": float(np.sum(diff[2:4])),
        "EV_RawToCoordCorrection": float(np.sum(diff[4:6])),
    }

def rollout_agent(env: ParkIESEnv, agent: Any,
                  include_actions: bool = False) -> List[Dict[str, Any]]:
    """用训练好的智能体跑一条确定性轨迹，并记录逐步在线决策耗时。

    decision_time_ms 只包住动作推理，不含 env.step()、指标聚合与日志。
    """
    s = env.reset()
    traj: List[Dict[str, Any]] = []
    for t in range(env.cfg.horizon):
        t0 = time.perf_counter()
        a_actor_raw = agent.act(s, explore=False)
        a = apply_action_experiment_constraints(a_actor_raw, env)
        decision_ms = (time.perf_counter() - t0) * 1000.0
        ns, r, done, info = env.step(a)
        row = dict(info)
        row["t"] = t
        row["decision_time_ms"] = float(decision_ms)
        row["actor_raw_action"] = _vec_str(a_actor_raw)
        row["env_input_action"] = _vec_str(a)
        row["action"] = ",".join(f"{float(v):.8g}" for v in np.asarray(a).reshape(-1).tolist())
        # Validation audit: actor-space target corresponding to GSAOM safe action.
        try:
            _target_payload = _phase3_safe_replay_payload(a_actor_raw, a, row)
            row.update(_phase3_target_log_fields(_target_payload))
        except Exception:
            note_failure(env, "framework.evaluate.rollout_agent")
            pass
        if include_actions:
            for j, val in enumerate(np.asarray(a).reshape(-1).tolist()):
                row[f"a{j}"] = float(val)
        traj.append(row)
        s = ns
        if done:
            break
    return traj

def rollout_policy(env: ParkIESEnv, policy_fn: Callable[[np.ndarray, ParkIESEnv, int], np.ndarray], include_actions: bool = False) -> List[Dict[str, Any]]:
    """Evaluate a rule/MPC/PureLyap policy and store per-step online decision latency."""
    s = env.reset()
    traj: List[Dict[str, Any]] = []
    for t in range(env.cfg.horizon):
        t0 = time.perf_counter()
        a_policy_raw = np.asarray(policy_fn(s, env, t), dtype=float)
        a = apply_action_experiment_constraints(a_policy_raw, env)
        decision_ms = (time.perf_counter() - t0) * 1000.0
        ns, r, done, info = env.step(a)
        row = dict(info)
        row["t"] = t
        row["decision_time_ms"] = float(decision_ms)
        row["policy_raw_action"] = _vec_str(a_policy_raw)
        row["env_input_action"] = _vec_str(a)
        row["action"] = ",".join(f"{float(v):.8g}" for v in np.asarray(a).reshape(-1).tolist())
        if include_actions:
            for j, val in enumerate(np.asarray(a).reshape(-1).tolist()):
                row[f"a{j}"] = float(val)
        traj.append(row)
        s = ns
        if done:
            break
    return traj

def _diag_float(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    """安全地从轨迹行里取浮点数，缺列/非法值返回 default。"""
    try:
        v = row.get(key, default)
        if v is None or v == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)



def _add_legacy_aliases(m: Dict[str, Any]) -> None:
    """旧脚本仍在用的三个派生字段。"""
    # Legacy fields that some scripts still expect but are not core paper metrics.
    m["bes_net"] = float(m.get("BES_Charge", 0.0) - m.get("BES_Discharge", 0.0))
    m["ev_net"] = float(m.get("EV_Charge", 0.0) - m.get("EV_V2G_Discharge", 0.0))
    m["total_queue_backlog"] = float(m.get("QueueBacklogFinal", m.get("QueueBacklog", 0.0)))


def _add_correction_metrics(m: Dict[str, Any], traj: Sequence[Dict[str, Any]]) -> None:
    """raw→coord 动作修正量 + 碳超额步级代理。"""
    _raw_to_coord_vals = [_diag_float(row, "RawToCoordCorrection") for row in traj]
    _hvac_raw_to_coord_vals = []
    _bes_raw_to_coord_vals = []
    _ev_raw_to_coord_vals = []
    for row in traj:
        _rc = _phase1_resource_correction(row.get("decoded_actor_action", ""), row.get("coord_action", ""))
        _hvac_raw_to_coord_vals.append(_rc["HVAC_RawToCoordCorrection"])
        _bes_raw_to_coord_vals.append(_rc["BES_RawToCoordCorrection"])
        _ev_raw_to_coord_vals.append(_rc["EV_RawToCoordCorrection"])
    _carbon_step_excess_vals = []
    for row in traj:
        if "carbon_excess_step_proxy" in row:
            _carbon_step_excess_vals.append(max(_diag_float(row, "carbon_excess_step_proxy"), 0.0))
        else:
            _carbon_step_excess_vals.append(max(_diag_float(row, "cum_emission") - _diag_float(row, "cum_carbon_quota"), 0.0))
    m["MeanRawToCoordCorrection"] = _safe_mean(_raw_to_coord_vals)
    m["MaxRawToCoordCorrection"] = float(np.max(_raw_to_coord_vals)) if _raw_to_coord_vals else 0.0
    m["HVAC_RawToCoordCorrection"] = _safe_mean(_hvac_raw_to_coord_vals)
    m["HVAC_RawToCoordCorrectionMax"] = float(np.max(_hvac_raw_to_coord_vals)) if _hvac_raw_to_coord_vals else 0.0
    m["BES_RawToCoordCorrection"] = _safe_mean(_bes_raw_to_coord_vals)
    m["EV_RawToCoordCorrection"] = _safe_mean(_ev_raw_to_coord_vals)
    m["HVAC_CorrectionShare"] = float(m["HVAC_RawToCoordCorrection"] / max(m["MeanRawToCoordCorrection"], 1e-9))
    m["CarbonExcessFromStepDiag"] = float(_carbon_step_excess_vals[-1]) if _carbon_step_excess_vals else 0.0
    m["MaxCarbonExcessFromStepDiag"] = float(np.max(_carbon_step_excess_vals)) if _carbon_step_excess_vals else 0.0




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
    """论文口径指标汇总（E1/E2/E4/E11/E14 共用）。

    主指标由 :func:`compute_paper_metrics` 计算，其余是逐层的诊断指标，
    按指标族拆到 ``_add_*`` 系列函数中：
    动作修正 / 碳守卫 / EV 守卫 / 设备守卫 / 三层安全审计 / GSAOM 报文 /
    演员空间目标 / 激活标志 / EV 审计。
    """
    # 小写别名白名单：只保留仍在使用的旧字段，其余不再生成
    _ALIAS_KEEP = {
        "net_cost", "carbon_excess", "bes_dev", "ev_term", "peak",
        "cv", "bes_net", "ev_net", "total_queue_backlog", "decision_time_ms",
        "comfort_violation", "comfort_violation_step", "curtailment_rate",
        "ev_throughput", "carbon_trade", "carbon_tax", "mu_grid",
    }
    if not traj:
        return {k: 0 for k in METRIC_KEYS}

    m = compute_paper_metrics(traj, cfg=cfg, env=env, include_aliases=True)
    _add_legacy_aliases(m)
    _add_correction_metrics(m, traj)
    m = {k: v for k, v in m.items()
         if not (k.islower() and k in m and k not in _ALIAS_KEEP
                 and k not in METRIC_KEYS)}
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