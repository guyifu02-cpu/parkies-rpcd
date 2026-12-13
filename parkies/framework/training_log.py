"""训练探索、确定性验证、最终报告分别记录。这里只做指标转换。"""
from __future__ import annotations

from parkies.metrics.compute.safety import violation_fom
from parkies.metrics.schema import FeasibilityThresholds

from .checkpoint import checkpoint_feasibility_metrics, feasibility_first_checkpoint_score
from .evaluate import compute_metrics


def episode_row(method, seed, episode, env, traj):
    """图 4-5 只画每回合的净成本和约束违约。"""
    m = compute_metrics(traj, env.cfg, env)
    # 只入表的两个量：净成本与归一化违约总量（其余可行标志不进曲线表）。
    return dict(method=method, seed=seed, episode=episode, NetCost=m["NetCost"],
                CheckpointViolationFOM=violation_fom(m, FeasibilityThresholds()))


def _agent_settings(agent):
    cfg = agent.cfg
    return dict(SafeBCEnabled=float(getattr(cfg, "safe_bc_enabled", False)),
                SafeBCLambda=float(getattr(cfg, "safe_bc_lambda", 0.)),
                SafeBCStartEpisode=float(getattr(cfg, "safe_bc_start_ep", 0)),
                SafeBCWarmupSteps=float(getattr(cfg, "safe_bc_warmup_steps", 0)))


def validation_row(method, label, seed, agent, selection, protocol):
    return dict(selection, method=label, algo=method, seed=seed, episode=selection["CheckpointEpisode"],
                LogType="checkpoint_eval", validation_protocol=protocol, **_agent_settings(agent))


def final_report(method, label, seed, episodes, elapsed, agent, metrics, checkpoints, log_path):
    feas = checkpoint_feasibility_metrics(metrics)
    metrics.update(feas)
    metrics["FinalCheckpointScore"] = feasibility_first_checkpoint_score(metrics, feasibility=feas)
    metrics.update(checkpoints.summary(log_path))
    best = checkpoints.best.metrics or metrics
    for key in ("CheckpointEpisode", "CheckpointOverallFeasible", "CheckpointViolationFOM",
                "SameSeedCheckpointScore", "ValidationCheckpointScore"):
        fallback = "FinalCheckpointScore" if key == "SameSeedCheckpointScore" else key
        metrics["Selected" + key] = best.get(key, metrics.get(fallback, 0.))
    metrics["SelectionProtocol"] = ("feasibility_first_v1" if checkpoints.mode == "validation_3seed"
                                    else "feasibility_first_v2_same_seed_guard")
    metrics.update(method=label, algo=method, seed=seed, episodes=episodes, time=round(elapsed, 3),
                   checkpoint=checkpoints.best.saved_path, **_agent_settings(agent),
                   AgentUpdateSteps=float(agent.update_steps))
    return metrics
