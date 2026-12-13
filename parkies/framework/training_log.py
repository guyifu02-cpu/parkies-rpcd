"""训练探索、确定性验证、最终报告分别记录。这里只做指标转换。"""
from __future__ import annotations

from .checkpoint import checkpoint_feasibility_metrics, feasibility_first_checkpoint_score
from .evaluate import compute_metrics


def episode_row(method, label, seed, episode, env, traj, reward):
    header = dict(method=method, config=label, algo=method, seed=seed, episode=episode,
                  LogType="train_episode", TrainEpisodeReward=round(reward, 8))
    try:
        metrics = compute_metrics(traj, env.cfg, env)
        flags = checkpoint_feasibility_metrics(metrics)
    except Exception as exc:
        return dict(header, TrainLogError=str(exc))
    violation = round(float(flags["CheckpointViolationFOM"]), 8)
    feasible = float(flags["CheckpointOverallFeasible"])
    unsafe = float(feasible < .5)
    metrics.update(header, Reward=round(reward, 8), TrainViolationFOM=violation, ViolationFOM=violation,
                   TrainUnsafeFlag=unsafe, UnsafeEpisodeFlag=unsafe, TrainFeasibleFlag=feasible,
                   OverallFeasible=feasible, TrainSurvivedSteps=len(traj), SurvivedSteps=len(traj))
    for key, alias, label in (("ComfortViolation", "cv", "TrainComfortViolation"),
                              ("BES_FinalSOCDev", "bes_dev", "TrainBESFinalSOCDev"),
                              ("EV_TerminalGap", "ev_term", "TrainEVTerminalGap"),
                              ("CarbonExcess", "carbon_excess", "TrainCarbonExcess")):
        metrics[label] = metrics.get(key, metrics.get(alias, 0.))
    metrics.update(flags)
    return metrics


_AGENT_COLUMNS = {
    "SafeBCEnabled": "safe_bc_enabled",
    "SafeBCLambda": "safe_bc_lambda",
    "SafeBCRatioTarget": "safe_bc_ratio_target",
    "SafeBCLambdaMax": "safe_bc_lambda_max",
    "CriticRelabelSafeAction": "critic_relabel_safe_action",
    "CriticRelabelTarget": "critic_relabel_target",
    "SafeBCCoordWeight": "safe_bc_coord_weight",
    "SafeBCGSAOMWeight": "safe_bc_gsaom_weight",
    "SafeBCRawToCoordWeight": "safe_bc_raw_to_coord_weight",
    "SafeBCRawToCoordScale": "safe_bc_raw_to_coord_scale",
    "SafeBCPhysicalDeltaWeight": "safe_bc_physical_delta_weight",
    "SafeBCPhysicalDeltaScale": "safe_bc_physical_delta_scale",
    "SafeBCStartEpisode": "safe_bc_start_ep",
    "SafeBCWarmupSteps": "safe_bc_warmup_steps",
    "SafeBCMode": "safe_bc_mode",
    "SafeBCFullWeight": "safe_bc_full_weight",
    "SafeBCDeltaWeight": "safe_bc_delta_weight",
    "SafeBCCorrectionWeight": "safe_bc_correction_weight",
    "SafeBCViolationWeight": "safe_bc_violation_weight",
    "SafeBCRecentWindow": "safe_bc_recent_window",
    "SafeBCRecentMinWeight": "safe_bc_recent_min_weight",
    "SafeBCZeroMargin": "safe_bc_zero_margin",
}


def _agent_settings(agent, *, summary=False):
    cfg = getattr(agent, "cfg", None)
    labels = ("SafeBCEnabled", "SafeBCLambda", "SafeBCStartEpisode", "SafeBCWarmupSteps") if summary else _AGENT_COLUMNS
    result = {}
    for label in labels:
        key = _AGENT_COLUMNS[label]
        if key in ("safe_bc_mode", "critic_relabel_target"):
            result[label] = str(getattr(cfg, key, ""))
        else:
            result[label] = float(getattr(cfg, key, 0.) or 0.)
    return result


def validation_row(method, label, seed, agent, selection, protocol):
    return dict(selection, method=label, algo=method, seed=seed, episode=selection["CheckpointEpisode"],
                LogType="checkpoint_eval", validation_protocol=protocol, **_agent_settings(agent, summary=True))


def final_report(method, label, seed, episodes, elapsed, agent, metrics, checkpoints, log_path):
    metrics.update(checkpoint_feasibility_metrics(metrics))
    metrics["FinalCheckpointScore"] = feasibility_first_checkpoint_score(metrics)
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
