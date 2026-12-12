# -*- coding: utf-8 -*-
"""实验框架：检查点保存/加载与可行性优先的验证评分。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from parkies.framework.evaluate import compute_metrics, rollout_agent
from parkies.framework.io import _metric_value
from parkies.framework.setup import make_env
from parkies.metrics.schema import FeasibilityThresholds
from parkies.core.diagnostics import note_failure

def save_checkpoint(agent: Any, path: Path, episode: int,
                    metrics: Dict[str, Any]) -> None:
    """保存检查点；网络权重的组织方式由 agent 自己决定。"""
    agent.save(path, episode=episode, metrics=metrics)


def load_checkpoint(agent: Any, path: Path) -> Dict[str, Any]:
    """加载检查点，返回其中的训练上下文（algo/episode/metrics）。"""
    return agent.load(path)

def v72_validation_score(metrics: Dict[str, Any]) -> float:
    """Constraint-first validation score used by the verified v7.2a baseline.

    This is intentionally separate from PaperScore, which is only a diagnostic
    table scalar.  Using this score for checkpoint selection reproduces the
    previous seed-42/5-seed v7.2a behavior.
    """
    ev_target = 100.0
    peak_target = 2200.0
    cv_target = 1.0
    bes_target = 20.0
    return (float(metrics.get("net_cost", metrics.get("NetCost", 0.0)))
            + 0.035 * float(metrics.get("co2", metrics.get("CO2", 0.0)))
            + 220.0 * max(0.0, float(metrics.get("cv", metrics.get("ComfortViolation", 0.0))) - cv_target)
            + 3.5 * max(0.0, float(metrics.get("ev_term", metrics.get("EV_TerminalGap", 0.0))) - ev_target)
            + 5.0 * max(0.0, float(metrics.get("bes_dev", metrics.get("BES_FinalSOCDev", 0.0))) - bes_target)
            + 0.70 * max(0.0, float(metrics.get("peak", metrics.get("PeakGrid", 0.0))) - peak_target)
            + 100.0 * float(metrics.get("curtailment_rate", metrics.get("CurtailmentRate", 0.0)))
            # V2G is a light checkpoint preference only.
            # It prevents selecting a no-V2G checkpoint when cost/constraints are close,
            # while still penalizing over-discharge/cycling.
            + 0.18 * max(0.0, 300.0 - float(metrics.get("ev_dis", metrics.get("EV_V2G_Discharge", 0.0))))
            + 0.08 * max(0.0, float(metrics.get("ev_dis", metrics.get("EV_V2G_Discharge", 0.0))) - 1000.0)
            + 0.02 * max(0.0, float(metrics.get("ev_throughput", metrics.get("EV_Throughput", 0.0))) - 2600.0))

def checkpoint_feasibility_metrics(
    metrics: Dict[str, Any],
    thresholds: Optional[FeasibilityThresholds] = None,
    per_seed: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """检查点专用的严格可行性诊断。

    阈值与 metrics.schema.FeasibilityThresholds 共用同一份定义：检查点选择不得
    挑出成本低但违反碳配额 / EV 截止 / BES 终端恢复 / 舒适的策略。

    传入 per_seed（多个验证种子的指标）时，可行性按“逐种子判定再聚合”计算：
    CarbonExcess 是有符号量（CO2 - 配额），若先跨种子取平均，
    +200 / -200 / 0 会相互抵消，把碳违约误判成可行。
    """
    th = thresholds or FeasibilityThresholds()
    if per_seed:
        flags = [checkpoint_feasibility_metrics(v, th) for v in per_seed]
        return {k: float(np.mean([float(f[k]) for f in flags]))
                for k in ("CheckpointComfortSuccess", "CheckpointEVSuccess",
                          "CheckpointBESSuccess", "CheckpointCarbonSuccess",
                          "CheckpointOverallFeasible", "CheckpointViolationFOM")}
    cv = _metric_value(metrics, "ComfortViolation", default=0.0)
    ev_gap = _metric_value(metrics, "EV_TerminalGap", default=0.0)
    bes_dev = _metric_value(metrics, "BES_FinalSOCDev", default=0.0)
    carbon_excess = _metric_value(metrics, "CarbonExcess", default=0.0)
    quota = _metric_value(metrics, "CarbonQuota", default=0.0)

    comfort_ok = 1.0 if cv <= th.comfort_violation else 0.0
    ev_ok = 1.0 if ev_gap <= th.ev_terminal_gap else 0.0
    # BES 终端恢复容差：场景级容差（行内 BESRecoveryTolerance）优先于全局阈值，
    # 与指标层 feasibility_flags 保持同一口径。
    bes_tol = _metric_value(metrics, "BESRecoveryTolerance", default=0.0)
    bes_tol = bes_tol if bes_tol > 0.0 else th.bes_final_soc_dev
    bes_ok = 1.0 if bes_dev <= bes_tol else 0.0
    carbon_ok = 1.0 if (quota <= 0.0 or carbon_excess <= th.carbon_excess) else 0.0
    overall = float(comfort_ok * ev_ok * bes_ok * carbon_ok)

    violation_fom = (
        max(0.0, cv - th.comfort_violation) / max(th.cv_scale, 1e-9)
        + max(0.0, ev_gap - th.ev_terminal_gap) / max(th.ev_scale, 1e-9)
        + max(0.0, bes_dev - bes_tol) / max(th.bes_scale, 1e-9)
        + max(0.0, carbon_excess - th.carbon_excess) / max(th.carbon_scale, 1e-9)
    )
    return dict(
        CheckpointComfortSuccess=comfort_ok,
        CheckpointEVSuccess=ev_ok,
        CheckpointBESSuccess=bes_ok,
        CheckpointCarbonSuccess=carbon_ok,
        CheckpointOverallFeasible=overall,
        CheckpointViolationFOM=violation_fom,
    )

def feasibility_first_checkpoint_score(metrics: Dict[str, Any],
                                       thresholds: Optional[FeasibilityThresholds] = None,
                                       per_seed: Optional[List[Dict[str, Any]]] = None) -> float:
    """Feasibility-first checkpoint score; lower is better.

    Selection order encoded by the score:
    1) feasible checkpoints dominate infeasible checkpoints;
    2) among infeasible checkpoints, lower violation magnitude dominates;
    3) among feasible checkpoints, lower PaperScore/NetCost/CO2 dominates.

    This keeps all learning algorithms under the same selection rule while
    preventing DDPG/TD3/SAC/RPCD checkpoints with hidden violations from being
    selected only because they have attractive cost or reward.
    """
    f = checkpoint_feasibility_metrics(metrics, thresholds, per_seed)
    strict_success_rate = (
        f["CheckpointComfortSuccess"]
        + f["CheckpointEVSuccess"]
        + f["CheckpointBESSuccess"]
        + f["CheckpointCarbonSuccess"]
    ) / 4.0
    overall = f["CheckpointOverallFeasible"]
    violation = f["CheckpointViolationFOM"]

    net_cost = _metric_value(metrics, "NetCost", default=0.0)
    co2 = _metric_value(metrics, "CO2", default=0.0)
    paper_score = _metric_value(metrics, "PaperScore", "paper_score", "score", default=v72_validation_score(metrics))
    carbon_excess = _metric_value(metrics, "CarbonExcess", default=0.0)
    gsaom_corr = _metric_value(metrics, "MeanGSAOMCorrectionMagnitude", default=0.0)
    gsaom_proj = _metric_value(metrics, "GSAOMProjectionActiveRatio", default=0.0)
    raw_fom = _metric_value(metrics, "MeanRawFinalViolationFOM", default=0.0)

    # Huge feasibility terms implement lexicographic priority in scalar form.
    infeasible_penalty = 1.0e9 * (1.0 - overall) + 1.0e8 * (1.0 - strict_success_rate)
    violation_penalty = 1.0e6 * violation

    # For feasible candidates, PaperScore is the primary compact diagnostic;
    # NetCost and CO2 break ties without overwhelming feasibility.
    feasible_quality = paper_score + 1.0e-3 * net_cost + 1.0e-3 * co2
    # After strict feasibility, prefer policies that rely less on
    # GSAOM.  This does not allow an infeasible checkpoint to beat a feasible
    # one; it only breaks ties among feasible/similarly feasible candidates.
    correction_dependence_penalty = (
        0.50 * max(0.0, gsaom_corr)
        + 100.0 * max(0.0, gsaom_proj)
        + 50.0 * max(0.0, raw_fom)
    )
    # Prefer carbon margin very lightly after feasibility and quality.
    carbon_margin_bonus = -1.0e-3 * max(0.0, -carbon_excess)
    return float(infeasible_penalty + violation_penalty + correction_dependence_penalty + feasible_quality + carbon_margin_bonus)

def score_of(metrics: Dict[str, Any],
             thresholds: Optional[FeasibilityThresholds] = None,
             per_seed: Optional[List[Dict[str, Any]]] = None) -> float:
    """Public checkpoint-selection score used by all trained algorithms."""
    return feasibility_first_checkpoint_score(metrics, thresholds, per_seed)

def validate_agent_v72(agent: Any, seed: int, lyapunov_enabled: bool,
                       ly_safety_layer: bool,
                       cfg_overrides: Optional[Dict[str, Any]] = None
                       ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """在固定的 3 个验证种子上评估，作为检查点选择依据。

    返回 (聚合指标, 逐种子指标)：
    - 成本类数值指标跨种子取平均（同量纲、可加）；
    - 可行性判定逐种子进行后再聚合（见 checkpoint_feasibility_metrics 的
      per_seed 分支），避免有符号量跨种子抵消。
    """
    vals: List[Dict[str, Any]] = []
    for vs in (1001, 1002, 1003):
        eval_cfg, eval_env = make_env(seed + vs, lyapunov_enabled=lyapunov_enabled,
                                      ly_safety_layer=ly_safety_layer,
                                      overrides=cfg_overrides)
        vals.append(compute_metrics(rollout_agent(eval_env, agent), eval_cfg, eval_env))
    keys = sorted(set().union(*(v.keys() for v in vals)))
    out: Dict[str, Any] = {}
    for k in keys:
        nums = []
        for v in vals:
            try:
                nums.append(float(v[k]))
            except Exception:
                note_failure(None, "framework.checkpoint.validate_agent_v72")
                pass
        if nums:
            out[k] = round(float(np.mean(nums)), 6)
    out["v72_score"] = v72_validation_score(out)
    out.update(checkpoint_feasibility_metrics(out, None, vals))
    out["CheckpointScore"] = feasibility_first_checkpoint_score(out, None, vals)
    out["score"] = out["CheckpointScore"]
    out["SelectionProtocol"] = "feasibility_first_v1"
    out["PaperScore"] = out.get("PaperScore", 0.0)
    return out, vals

def final_same_seed_metrics(agent: Any, seed: int, lyapunov_enabled: bool,
                            ly_safety_layer: bool,
                            cfg_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """在训练同一种子上做确定性 rollout，得到最终报告指标。"""
    cfg, env = make_env(seed, lyapunov_enabled=lyapunov_enabled,
                        ly_safety_layer=ly_safety_layer, overrides=cfg_overrides)
    return compute_metrics(rollout_agent(env, agent), cfg, env)

