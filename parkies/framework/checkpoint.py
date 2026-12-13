# -*- coding: utf-8 -*-
"""实验框架：检查点保存/加载与可行性优先的验证评分。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from parkies.core.diagnostics import note_failure
from parkies.framework.evaluate import compute_metrics, rollout_agent
from parkies.core.numeric import first_num as _metric_value
from parkies.framework.setup import make_env
from parkies.metrics.schema import FeasibilityThresholds
from parkies.core.numeric import to_float_or_none
from parkies.metrics.compute.constraints import feasibility_flags
from parkies.metrics.compute.safety import violation_fom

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
    flags = feasibility_flags(metrics, th)
    return dict(
        CheckpointComfortSuccess=flags["ComfortSuccess"],
        CheckpointEVSuccess=flags["EVSuccess"],
        CheckpointBESSuccess=flags["BESSuccess"],
        CheckpointCarbonSuccess=flags["CarbonSuccess"] if flags["CarbonApplicable"] else 1.0,
        CheckpointOverallFeasible=flags["OverallFeasible"],
        CheckpointViolationFOM=violation_fom(metrics, th),
    )

def feasibility_first_checkpoint_score(metrics: Dict[str, Any],
                                       thresholds: Optional[FeasibilityThresholds] = None,
                                       per_seed: Optional[List[Dict[str, Any]]] = None,
                                       *,
                                       feasibility: Optional[Dict[str, float]] = None) -> float:
    """Feasibility-first checkpoint score; lower is better.

    Selection order encoded by the score:
    1) feasible checkpoints dominate infeasible checkpoints;
    2) among infeasible checkpoints, lower violation magnitude dominates;
    3) among feasible checkpoints, lower PaperScore/NetCost/CO2 dominates.

    This keeps all learning algorithms under the same selection rule while
    preventing DDPG/TD3/SAC/RPCD checkpoints with hidden violations from being
    selected only because they have attractive cost or reward.
    """
    # 调用方已经算过同一份可行性时直接复用，避免逐种子判定被重算一遍。
    f = feasibility if feasibility is not None else checkpoint_feasibility_metrics(metrics, thresholds, per_seed)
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
    paper_score = _metric_value(metrics, "PaperScore", "paper_score", "score", default=float("nan"))
    if not np.isfinite(paper_score):
        paper_score = v72_validation_score(metrics)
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
             per_seed: Optional[List[Dict[str, Any]]] = None,
             *,
             feasibility: Optional[Dict[str, float]] = None) -> float:
    """Public checkpoint-selection score used by all trained algorithms."""
    return feasibility_first_checkpoint_score(metrics, thresholds, per_seed, feasibility=feasibility)

def validate_agent_v72(agent: Any, seed: int, lyapunov_enabled: bool,
                       ly_safety_layer: bool,
                       cfg_overrides: Optional[Dict[str, Any]] = None, *,
                       validation_scenes: tuple[int, int, int] | None = None,
                       ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """在固定的 3 个验证种子上评估，作为检查点选择依据。

    返回 (聚合指标, 逐种子指标)：
    - 成本类数值指标跨种子取平均（同量纲、可加）；
    - 可行性判定逐种子进行后再聚合（见 checkpoint_feasibility_metrics 的
      per_seed 分支），避免有符号量跨种子抵消。
    """
    vals: List[Dict[str, Any]] = []
    if validation_scenes is None:
        cases = [(seed + offset, cfg_overrides) for offset in (1001, 1002, 1003)]
    else:
        if len(validation_scenes) != 3 or len(set(validation_scenes)) != 3:
            raise ValueError("Expected three distinct validation scenes")
        cases = [(v, dict(cfg_overrides or {}, scenario_seed=v)) for v in validation_scenes]
    for env_seed, overrides in cases:
        eval_cfg, eval_env = make_env(env_seed, lyapunov_enabled, ly_safety_layer, overrides)
        vals.append(compute_metrics(rollout_agent(eval_env, agent), eval_cfg, eval_env))
    return validation_summary(vals), vals


def validation_summary(vals):
    """学习策略和固定预算共用先逐日判断可行性再汇总的评分。"""
    keys = sorted(set().union(*(v.keys() for v in vals)))
    out: Dict[str, Any] = {}
    for k in keys:
        nums = [x for row in vals if (x := to_float_or_none(row.get(k))) is not None
                and np.isfinite(x)]
        if nums:
            out[k] = round(float(np.mean(nums)), 6)
    out["v72_score"] = v72_validation_score(out)
    feas = checkpoint_feasibility_metrics(out, None, vals)
    out.update(feas)
    out["CheckpointScore"] = feasibility_first_checkpoint_score(out, None, vals, feasibility=feas)
    out["score"] = out["CheckpointScore"]
    out["SelectionProtocol"] = "feasibility_first_v1"
    out["PaperScore"] = out.get("PaperScore", 0.0)
    return out


def final_same_seed_metrics(agent: Any, seed: int, lyapunov_enabled: bool,
                            ly_safety_layer: bool,
                            cfg_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """在训练同一种子上做确定性 rollout，得到最终报告指标。"""
    cfg, env = make_env(seed, lyapunov_enabled=lyapunov_enabled,
                        ly_safety_layer=ly_safety_layer, overrides=cfg_overrides)
    return compute_metrics(rollout_agent(env, agent), cfg, env)



_PROTOCOLS = {
    "validation_3seed": "feasibility_first_3seed",
    "same_seed": "same_seed_feasibility_first",
    "same_seed_then_validation": "same_seed_feasibility_first_plus_3seed_tiebreak",
}


@dataclass
class _Best:
    path: Path
    score: float = float("inf")
    metrics: dict | None = None
    saved_path: str = ""

    def consider(self, agent, score, metrics, save):
        if score < self.score:
            self.score, self.metrics = score, dict(metrics)
            if save:
                save_checkpoint(agent, self.path, metrics["CheckpointEpisode"], metrics)
                self.saved_path = str(self.path)

    def reported_score(self):
        return round(float(self.score), 6) if np.isfinite(self.score) else 0.


def _select(mode, validation, val_score, same, same_score):
    """仅对第三种协议加验证分平局项，保留同种子可行性优先级。"""
    source, score = (validation, val_score) if mode == "validation_3seed" else (same, same_score)
    if mode == "same_seed_then_validation":
        score += 1.e-6 * val_score
    return dict(source, SelectionScore=float(score), SameSeedCheckpointScore=float(same_score),
                ValidationCheckpointScore=float(val_score), CheckpointSelectionMode=mode,
                ValCheckpointOverallFeasible=float(validation["CheckpointOverallFeasible"]),
                ValCheckpointViolationFOM=float(validation["CheckpointViolationFOM"]),
                ValNetCost=_metric_value(validation, "NetCost", default=0.),
                ValCO2=_metric_value(validation, "CO2", default=0.),
                ValCarbonExcess=_metric_value(validation, "CarbonExcess", default=0.))


class CheckpointSelection:
    """独立追踪验证集、同种子和所选协议的最优策略。只加载本次写出的文件。"""

    def __init__(self, out_dir, label, method, seed, mode, save):
        self.mode = (mode or "validation_3seed").lower().strip()
        if self.mode not in _PROTOCOLS:
            raise ValueError(f"Unknown checkpoint_selection_mode={mode!r}")
        self.save = save
        directory = Path(out_dir) / "checkpoints"
        name = label if label == method else f"{label}_{method}"
        suffix = f"{name}_s{seed}.pth"
        self.same = _Best(directory / f"best_same_seed_{suffix}")
        self.validation = _Best(directory / f"best_validation_{suffix}")
        self.best = _Best(directory / f"best_{suffix}")
        self.last_path = directory / f"last_{suffix}"
        self.last_saved = ""
        self.last = None

    def consider(self, agent, episode, validation, per_seed, same):
        validation = dict(validation, CheckpointEpisode=episode)
        same_feas = checkpoint_feasibility_metrics(same)
        same = dict(same, **same_feas, CheckpointEpisode=episode)
        val_score = score_of(validation, per_seed=per_seed)
        same_score = feasibility_first_checkpoint_score(same, feasibility=same_feas)
        if self.save:
            self.same.consider(agent, same_score, dict(same, CheckpointSelectionMode="same_seed"), True)
            self.validation.consider(agent, val_score, dict(validation, CheckpointSelectionMode="validation_3seed"), True)
        selected = _select(self.mode, validation, val_score, same, same_score)
        self.best.consider(agent, selected["SelectionScore"], selected, self.save)
        self.last = selected
        return selected, _PROTOCOLS[self.mode]

    def finish(self, agent) -> bool:
        """落盘最后一个检查点并恢复最优权重。

        返回 True 表示 agent 被换成了更早回合的权重（最终指标必须重新 rollout）；
        返回 False 表示恢复的就是刚评估过的那份权重，指标可以直接复用。
        """
        if not (self.save and self.last is not None):
            return False
        try:
            save_checkpoint(agent, self.last_path, self.last["CheckpointEpisode"],
                            dict(self.last, CheckpointSelectionMode="last"))
            self.last_saved = str(self.last_path)
        except Exception:
            note_failure(None, "save_last_checkpoint")
        if not self.best.saved_path:
            return False
        best_episode = (self.best.metrics or {}).get("CheckpointEpisode")
        replaced = best_episode != self.last["CheckpointEpisode"]
        load_checkpoint(agent, self.best.path)
        return replaced

    def summary(self, log_path):
        return dict(BestValidationScore=self.best.reported_score(), CheckpointSelectionMode=self.mode,
                    BestSameSeedCheckpointScore=self.same.reported_score(),
                    BestValidationOnlyCheckpointScore=self.validation.reported_score(),
                    BestSameSeedCheckpointPath=self.same.saved_path,
                    BestValidationCheckpointPath=self.validation.saved_path,
                    LastCheckpointPath=self.last_saved, TrainEpisodeLogPath=str(log_path))
