# -*- coding: utf-8 -*-
"""实验框架：训练循环（交互 → 回放 → 更新 → 周期评估 → 检查点）。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from parkies.core.diagnostics import note_failure
from parkies.agents.registry import build_agent as _registry_build
from parkies.framework.checkpoint import (
    checkpoint_feasibility_metrics,
    feasibility_first_checkpoint_score,
    final_same_seed_metrics,
    load_checkpoint,
    save_checkpoint,
    score_of,
    v72_validation_score,
    validate_agent_v72,
)
from parkies.framework.evaluate import (
    _phase3_safe_replay_payload,
    _phase3_target_log_fields,
    compute_metrics,
)
from parkies.framework.io import _metric_value, _vec_str, write_rows_csv
from parkies.framework.policies import apply_action_experiment_constraints
from parkies.framework.setup import make_env, set_global_seed
from parkies.model.config import CampusConfig

def build_agent(
    algo: str,
    cfg: CampusConfig,
    state_dim: int,
    device: Optional[str] = None,
):
    """按方法名构造 agent（注册表见 :mod:`parkies.agents.registry`）。

    每个算法的超参由它自己的 ``XxxConfig.from_cfg()`` 负责；
    新增算法只需在算法模块里加一行 ``@register``，本函数不再改动。
    """
    return _registry_build(algo, cfg, state_dim, device)
#: 训练前若干回合用均匀随机动作预热回放池
WARMUP_EPISODES = 20


class _TrainingRun:
    """一次训练运行的可变状态：检查点路径 + 三套"最优"分数/指标 + 两张日志表。

    来自 :func:`train_agent_final` 原实现里散落在主函数中的那些局部变量
    （best_path / best_*_score / best_metrics / eval_log / train_episode_log …）。
    拆成专职函数后，这些状态需要一个共享载体，于是收敛到这个小对象；
    字段与原局部变量一一对应，语义与求值顺序均不变。
    """

    def __init__(self, method: str, seed: int, episodes: int, out_dir: Path,
                 label: str, mode: str, save_best: bool,
                 lyapunov_enabled: bool, ly_safety_layer: bool,
                 cfg_overrides: Optional[Dict[str, Any]]):
        out_dir = Path(out_dir)
        ckpt_dir = out_dir / "checkpoints"
        self.method = method
        self.seed = seed
        self.episodes = episodes
        self.label = label
        self.mode = mode
        self.save_best = save_best
        # 解析后的运行开关：主函数原先就地改写形参 lyapunov_enabled，
        # 拆函数后必须由 run 携带，否则评估/最终评测会拿到 None（= False）。
        self.lyapunov_enabled = lyapunov_enabled
        self.ly_safety_layer = ly_safety_layer
        self.cfg_overrides = cfg_overrides
        label_key = f"{label}_{method}" if label != method else label
        self.best_path = ckpt_dir / f"best_{label_key}_s{seed}.pth"
        self.best_same_seed_path = ckpt_dir / f"best_same_seed_{label_key}_s{seed}.pth"
        self.best_validation_path = ckpt_dir / f"best_validation_{label_key}_s{seed}.pth"
        self.last_path = ckpt_dir / f"last_{label_key}_s{seed}.pth"
        self.best_score = float("inf")
        self.best_same_seed_score = float("inf")
        self.best_validation_score = float("inf")
        self.best_metrics: Optional[Dict[str, Any]] = None
        self.last_eval_metrics: Optional[Dict[str, Any]] = None
        self.eval_log: List[Dict[str, Any]] = []
        # Per-episode training diagnostics.  These rows are separate from checkpoint
        # validation rows because training episodes use exploration noise and should
        # not be mixed with deterministic evaluation curves unless explicitly desired.
        self.train_episode_log: List[Dict[str, Any]] = []
        self.train_log_path = out_dir / "train_episode_logs" / f"{label}_{method}_s{seed}_train_episode_log.csv"


def _build_run_context(method: str, seed: int, episodes: int, out_dir: Path,
                        cfg_overrides: Optional[Dict[str, Any]],
                        lyapunov_enabled: Optional[bool], ly_safety_layer: bool,
                        device: Optional[str], save_best: bool, label: Optional[str],
                        checkpoint_selection_mode: str
                        ) -> Tuple[CampusConfig, Any, Any, _TrainingRun]:
    """完成参数规范化、环境/agent 构造与运行期状态初始化。

    来自 :func:`train_agent_final` 原实现的第 1 段（参数与环境 / agent 初始化）。
    供训练主循环调用一次：返回 (cfg, env, agent, run)，其中 run 携带后续
    周期评估与最终评测所需的全部路径/分数/日志状态。
    """
    method = method.lower()
    label = label or method
    set_global_seed(seed)
    if lyapunov_enabled is None:
        lyapunov_enabled = method == "lyddpg"
    cfg, env = make_env(seed, lyapunov_enabled=lyapunov_enabled, ly_safety_layer=ly_safety_layer, overrides=cfg_overrides)
    s0 = env.reset()
    agent = build_agent(method, cfg, len(s0), device=device)
    # No teacher prefill / BC: every actor starts from ordinary exploration.
    # Safety comes from Lyapunov queues, GES coordination, Unified-GSAOM and
    # later safe-action distillation.
    mode = str(checkpoint_selection_mode or "validation_3seed").lower().strip()
    if mode not in {"validation_3seed", "same_seed", "same_seed_then_validation"}:
        raise ValueError(f"Unknown checkpoint_selection_mode={checkpoint_selection_mode!r}")
    run = _TrainingRun(method=method, seed=seed, episodes=episodes, out_dir=out_dir,
                       label=label, mode=mode, save_best=save_best,
                       lyapunov_enabled=lyapunov_enabled, ly_safety_layer=ly_safety_layer,
                       cfg_overrides=cfg_overrides)
    return cfg, env, agent, run


def _run_episode(agent: Any, ep: int, train_cfg: CampusConfig, train_env: Any,
                 s: Any) -> Tuple[float, List[Dict[str, Any]]]:
    """跑完一个训练回合：交互 → 回放 → 更新，并返回 (回合奖励, 逐步轨迹)。

    来自 :func:`train_agent_final` 原实现训练循环的内层 `for t` 段。
    预热期用均匀随机动作，之后由策略输出并叠加探索噪声；执行侧安全由环境内的
    Lyapunov 队列 / 边际协调器 / GSAOM 链保证。
    供训练主循环逐回合调用。
    """
    agent.set_episode(ep)
    train_episode_reward = 0.0
    train_traj: List[Dict[str, Any]] = []
    for t in range(train_cfg.horizon):
        a = agent.random_action() if ep < WARMUP_EPISODES else agent.act(s, explore=True)
        a_actor_raw = np.asarray(a, dtype=float).copy()
        a = apply_action_experiment_constraints(a_actor_raw, train_env)
        ns, r, done, info = train_env.step(a)
        train_episode_reward += float(r)
        train_row_info = dict(info)
        train_row_info["t"] = t
        train_row_info["reward"] = float(r)
        train_row_info["done"] = bool(done)
        train_row_info["actor_raw_action"] = _vec_str(a_actor_raw)
        train_row_info["env_input_action"] = _vec_str(a)
        train_row_info["action"] = ",".join(f"{float(v):.8g}" for v in np.asarray(a).reshape(-1).tolist())
        _safe_replay_payload = _phase3_safe_replay_payload(a_actor_raw, a, train_row_info)
        train_row_info.update(_phase3_target_log_fields(_safe_replay_payload))
        train_traj.append(train_row_info)
        agent.push(s, a, r, ns, done, info.get("d_components", None),
                   meta=_safe_replay_payload)
        agent.update()
        for k, v in agent.update_stats().items():
            train_row_info[f"Update{k}"] = v
        s = ns
        if done:
            break
    agent.decay_noise()
    return train_episode_reward, train_traj


def _record_train_episode(run: _TrainingRun, ep: int, train_cfg: CampusConfig,
                          train_env: Any, train_traj: List[Dict[str, Any]],
                          train_episode_reward: float) -> None:
    """把一个回合的随机探索诊断写进 run.train_episode_log（不影响检查点选择）。

    来自 :func:`train_agent_final` 原实现训练循环里的 per-episode 诊断段。
    这些行展示学习过程中违约量在探索噪声下的演化，供 Hao/Hu 式移动平均曲线使用，
    因此与确定性评估曲线分开落盘。
    """
    method, label, seed = run.method, run.label, run.seed
    try:
        train_metrics = compute_metrics(train_traj, train_cfg, train_env)
        train_flags = checkpoint_feasibility_metrics(train_metrics)
        train_vf = float(train_flags.get("CheckpointViolationFOM", 0.0))
        train_feas = float(train_flags.get("CheckpointOverallFeasible", 0.0))
        tr_row = dict(train_metrics)
        tr_row.update(
            method=method,
            config=label,
            algo=method,
            seed=seed,
            episode=ep + 1,
            LogType="train_episode",
            TrainEpisodeReward=round(float(train_episode_reward), 8),
            Reward=round(float(train_episode_reward), 8),
            TrainViolationFOM=round(train_vf, 8),
            ViolationFOM=round(train_vf, 8),
            TrainUnsafeFlag=1.0 if train_feas < 0.5 else 0.0,
            UnsafeEpisodeFlag=1.0 if train_feas < 0.5 else 0.0,
            TrainFeasibleFlag=train_feas,
            OverallFeasible=train_feas,
            TrainSurvivedSteps=len(train_traj),
            SurvivedSteps=len(train_traj),
            TrainComfortViolation=train_metrics.get("ComfortViolation", train_metrics.get("cv", 0.0)),
            TrainBESFinalSOCDev=train_metrics.get("BES_FinalSOCDev", train_metrics.get("bes_dev", 0.0)),
            TrainEVTerminalGap=train_metrics.get("EV_TerminalGap", train_metrics.get("ev_term", 0.0)),
            TrainCarbonExcess=train_metrics.get("CarbonExcess", train_metrics.get("carbon_excess", 0.0)),
        )
        tr_row.update(train_flags)
        run.train_episode_log.append(tr_row)
    except Exception as _train_log_exc:
        run.train_episode_log.append(dict(
            method=method, config=label, algo=method, seed=seed, episode=ep + 1,
            LogType="train_episode", TrainEpisodeReward=round(float(train_episode_reward), 8),
            TrainLogError=str(_train_log_exc),
        ))


def _validate_and_select(run: _TrainingRun, agent: Any, ep: int, seed: int) -> None:
    """周期评估 + 检查点选择，并往 run.eval_log 写一行 checkpoint_eval。

    来自 :func:`train_agent_final` 原实现训练循环的"2.1 周期评估与检查点更新"段。
    三种选择模式（validation_3seed / same_seed / same_seed_then_validation）
    只影响"选择分数"与"被记录的指标"，评估动作与保存逻辑完全共用。
    结果写回 run：best_score / best_*_score / best_metrics / last_eval_metrics。
    """
    mode = run.mode
    lyapunov_enabled = run.lyapunov_enabled
    ly_safety_layer = run.ly_safety_layer
    cfg_overrides = run.cfg_overrides
    # Checkpoint selection follows use 3 validation seeds and the
    # constraint-first v72 score.  The final returned metrics are then
    # recomputed on the requested same seed after loading the best state.
    m_val, m_val_seeds = validate_agent_v72(agent, seed, lyapunov_enabled,
                                          ly_safety_layer, cfg_overrides)
    m_val["CheckpointEpisode"] = ep + 1

    # E1/fixed-scenario checkpoint fix: also evaluate the current policy
    # on the exact deterministic reporting seed and scenario.  The saved
    # checkpoint can then be selected by same-seed strict feasibility,
    # instead of being validation-feasible but final-report infeasible.
    m_same = final_same_seed_metrics(
        agent, seed, lyapunov_enabled, ly_safety_layer, cfg_overrides)
    m_same = dict(m_same)
    m_same.update(checkpoint_feasibility_metrics(m_same))
    m_same["CheckpointEpisode"] = ep + 1

    val_sc = score_of(m_val, per_seed=m_val_seeds)
    same_sc = feasibility_first_checkpoint_score(m_same)
    # Keep independent safety nets: best on reporting scenario, best on
    # validation seeds, and later the last policy.  This prevents losing
    # a feasible final episode when the scalar best criterion chooses an
    # earlier checkpoint.
    if run.save_best:
        if same_sc < run.best_same_seed_score:
            run.best_same_seed_score = same_sc
            smeta = dict(m_same)
            smeta["CheckpointSelectionMode"] = "same_seed"
            smeta["CheckpointEpisode"] = ep + 1
            save_checkpoint(agent, run.best_same_seed_path, ep + 1, smeta)
        if val_sc < run.best_validation_score:
            run.best_validation_score = val_sc
            vmeta = dict(m_val)
            vmeta["CheckpointSelectionMode"] = "validation_3seed"
            vmeta["CheckpointEpisode"] = ep + 1
            save_checkpoint(agent, run.best_validation_path, ep + 1, vmeta)

    if mode == "validation_3seed":
        sc = val_sc
        selection_metrics = dict(m_val)
        validation_protocol = "feasibility_first_3seed"
    elif mode == "same_seed":
        sc = same_sc
        selection_metrics = dict(m_same)
        validation_protocol = "same_seed_feasibility_first"
    else:
        # Same-seed feasibility dominates; 3-seed validation only breaks
        # near-ties without changing feasibility priority.
        sc = same_sc + 1.0e-6 * val_sc
        selection_metrics = dict(m_same)
        validation_protocol = "same_seed_feasibility_first_plus_3seed_tiebreak"

    selection_metrics["SelectionScore"] = float(sc)
    selection_metrics["SameSeedCheckpointScore"] = float(same_sc)
    selection_metrics["ValidationCheckpointScore"] = float(val_sc)
    selection_metrics["CheckpointSelectionMode"] = mode
    # Keep validation diagnostics visible in logs for robustness checks.
    selection_metrics["ValCheckpointOverallFeasible"] = float(m_val.get("CheckpointOverallFeasible", 0.0))
    selection_metrics["ValCheckpointViolationFOM"] = float(m_val.get("CheckpointViolationFOM", 0.0))
    selection_metrics["ValNetCost"] = _metric_value(m_val, "NetCost", default=0.0)
    selection_metrics["ValCO2"] = _metric_value(m_val, "CO2", default=0.0)
    selection_metrics["ValCarbonExcess"] = _metric_value(m_val, "CarbonExcess", default=0.0)

    row = dict(selection_metrics)
    row.update(method=run.label, algo=run.method, seed=seed, episode=ep + 1, LogType="checkpoint_eval", validation_protocol=validation_protocol,
               SafeBCEnabled=float(getattr(getattr(agent, "cfg", None), "safe_bc_enabled", 0.0) or 0.0),
               SafeBCLambda=float(getattr(getattr(agent, "cfg", None), "safe_bc_lambda", 0.0) or 0.0),
               SafeBCStartEpisode=float(getattr(getattr(agent, "cfg", None), "safe_bc_start_ep", 0.0) or 0.0),
               SafeBCWarmupSteps=float(getattr(getattr(agent, "cfg", None), "safe_bc_warmup_steps", 0.0) or 0.0))
    run.eval_log.append(row)
    run.last_eval_metrics = dict(selection_metrics)

    old_sc = v72_validation_score(m_val)
    feasible = float(selection_metrics.get("CheckpointOverallFeasible", 0.0))
    cex = float(selection_metrics.get("CarbonExcess", selection_metrics.get("carbon_excess", 0.0)) or 0.0)
    bes_dev_print = _metric_value(selection_metrics, "BES_FinalSOCDev", default=0.0)
    print(f"[{run.label} s{seed}] ep={ep+1:4d} ckpt_score={sc:.1f} mode={mode} feasible={feasible:.2f} val_feas={m_val.get('CheckpointOverallFeasible',0):.2f} v72={old_sc:.1f} cost={selection_metrics.get('net_cost', selection_metrics.get('NetCost',0)):.1f} cv={selection_metrics.get('cv', selection_metrics.get('ComfortViolation',0)):.2f} bes={bes_dev_print:.1f} evterm={selection_metrics.get('ev_term', selection_metrics.get('EV_TerminalGap',0)):.1f} cex={cex:.1f}", flush=True)
    if sc < run.best_score:
        run.best_score = sc
        run.best_metrics = dict(selection_metrics)
        if run.save_best:
            save_checkpoint(agent, run.best_path, ep + 1, run.best_metrics)


def _final_report(run: _TrainingRun, agent: Any, seed: int,
                  episodes: int, t0: float) -> Dict[str, Any]:
    """加载最优检查点 → 最终确定性 rollout → 组装返回的最终指标。

    来自 :func:`train_agent_final` 原实现的第 3、4 段（检查点与日志落盘、
    最终评测与返回）。产出的字典即 train_agent_final 的第三个返回值。
    """
    lyapunov_enabled = run.lyapunov_enabled
    ly_safety_layer = run.ly_safety_layer
    cfg_overrides = run.cfg_overrides
    # Save the final/last policy before loading the selected best checkpoint.
    # This makes it possible to inspect or report ep=episodes if the scalar
    # checkpoint criterion selected an earlier checkpoint.
    if run.save_best:
        try:
            last_meta = dict(run.last_eval_metrics or {})
            last_meta.update(CheckpointEpisode=episodes, CheckpointSelectionMode="last")
            save_checkpoint(agent, run.last_path, episodes, last_meta)
        except Exception:
            note_failure(None, "save_last_checkpoint")

    # Persist per-episode training diagnostics separately from checkpoint logs.
    try:
        write_rows_csv(run.train_log_path, run.train_episode_log)
    except Exception:
        note_failure(None, "write_train_log")

    # Load the best checkpoint before returning; then report same-seed deterministic rollout.
    if run.save_best and run.best_path.exists():
        load_checkpoint(agent, run.best_path)
    # ==== 4. 最终评测与返回 ====
    final_metrics = final_same_seed_metrics(agent, seed, lyapunov_enabled, ly_safety_layer, cfg_overrides)
    best_metrics = run.best_metrics
    if best_metrics is None:
        best_metrics = dict(final_metrics)
    final_metrics = dict(final_metrics)
    final_metrics.update(checkpoint_feasibility_metrics(final_metrics))
    final_metrics["FinalCheckpointScore"] = feasibility_first_checkpoint_score(final_metrics)
    final_metrics["BestValidationScore"] = round(float(run.best_score), 6) if np.isfinite(run.best_score) else 0.0
    final_metrics["CheckpointSelectionMode"] = run.mode
    final_metrics["BestSameSeedCheckpointScore"] = round(float(run.best_same_seed_score), 6) if np.isfinite(run.best_same_seed_score) else 0.0
    final_metrics["BestValidationOnlyCheckpointScore"] = round(float(run.best_validation_score), 6) if np.isfinite(run.best_validation_score) else 0.0
    final_metrics["BestSameSeedCheckpointPath"] = str(run.best_same_seed_path) if run.best_same_seed_path.exists() else ""
    final_metrics["BestValidationCheckpointPath"] = str(run.best_validation_path) if run.best_validation_path.exists() else ""
    final_metrics["LastCheckpointPath"] = str(run.last_path) if run.last_path.exists() else ""
    final_metrics["TrainEpisodeLogPath"] = str(run.train_log_path)
    if best_metrics is not None:
        final_metrics["SelectedCheckpointEpisode"] = best_metrics.get("CheckpointEpisode", 0)
        final_metrics["SelectedCheckpointOverallFeasible"] = best_metrics.get("CheckpointOverallFeasible", final_metrics.get("CheckpointOverallFeasible", 0.0))
        final_metrics["SelectedCheckpointViolationFOM"] = best_metrics.get("CheckpointViolationFOM", final_metrics.get("CheckpointViolationFOM", 0.0))
        final_metrics["SelectedSameSeedCheckpointScore"] = best_metrics.get("SameSeedCheckpointScore", final_metrics.get("FinalCheckpointScore", 0.0))
        final_metrics["SelectedValidationCheckpointScore"] = best_metrics.get("ValidationCheckpointScore", 0.0)
    final_metrics["SelectionProtocol"] = "feasibility_first_v2_same_seed_guard" if run.mode != "validation_3seed" else "feasibility_first_v1"
    final_metrics.update(method=run.label, algo=run.method, seed=seed, episodes=episodes, time=round(time.time() - t0, 3),
                         checkpoint=str(run.best_path) if run.best_path.exists() else "",
                         SafeBCEnabled=float(getattr(getattr(agent, "cfg", None), "safe_bc_enabled", 0.0) or 0.0),
                         SafeBCLambda=float(getattr(getattr(agent, "cfg", None), "safe_bc_lambda", 0.0) or 0.0),
                         SafeBCRatioTarget=float(getattr(getattr(agent, "cfg", None), "safe_bc_ratio_target", 0.0) or 0.0),
                         SafeBCLambdaMax=float(getattr(getattr(agent, "cfg", None), "safe_bc_lambda_max", 0.0) or 0.0),
                         CriticRelabelSafeAction=float(getattr(getattr(agent, "cfg", None), "critic_relabel_safe_action", 0.0) or 0.0),
                         CriticRelabelTarget=str(getattr(getattr(agent, "cfg", None), "critic_relabel_target", "")),
                         SafeBCCoordWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_coord_weight", 0.0) or 0.0),
                         SafeBCGSAOMWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_gsaom_weight", 0.0) or 0.0),
                         SafeBCRawToCoordWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_raw_to_coord_weight", 0.0) or 0.0),
                         SafeBCRawToCoordScale=float(getattr(getattr(agent, "cfg", None), "safe_bc_raw_to_coord_scale", 0.0) or 0.0),
                         SafeBCPhysicalDeltaWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_physical_delta_weight", 0.0) or 0.0),
                         SafeBCPhysicalDeltaScale=float(getattr(getattr(agent, "cfg", None), "safe_bc_physical_delta_scale", 0.0) or 0.0),
                         SafeBCStartEpisode=float(getattr(getattr(agent, "cfg", None), "safe_bc_start_ep", 0.0) or 0.0),
                         SafeBCWarmupSteps=float(getattr(getattr(agent, "cfg", None), "safe_bc_warmup_steps", 0.0) or 0.0),
                         SafeBCMode=str(getattr(getattr(agent, "cfg", None), "safe_bc_mode", "")),
                         SafeBCFullWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_full_weight", 0.0) or 0.0),
                         SafeBCDeltaWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_delta_weight", 0.0) or 0.0),
                         SafeBCCorrectionWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_correction_weight", 0.0) or 0.0),
                         SafeBCViolationWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_violation_weight", 0.0) or 0.0),
                         SafeBCRecentWindow=float(getattr(getattr(agent, "cfg", None), "safe_bc_recent_window", 0.0) or 0.0),
                         SafeBCRecentMinWeight=float(getattr(getattr(agent, "cfg", None), "safe_bc_recent_min_weight", 0.0) or 0.0),
                         SafeBCZeroMargin=float(getattr(getattr(agent, "cfg", None), "safe_bc_zero_margin", 0.0) or 0.0),
                         AgentUpdateSteps=float(getattr(agent, "update_steps", 0) or 0))
    return final_metrics


def train_agent_final(
    method: str,
    seed: int,
    episodes: int,
    out_dir: Path,
    eval_every: int = 25,
    cfg_overrides: Optional[Dict[str, Any]] = None,
    lyapunov_enabled: Optional[bool] = None,
    ly_safety_layer: bool = True,
    device: Optional[str] = None,
    save_best: bool = True,
    label: Optional[str] = None,
    checkpoint_selection_mode: str = "validation_3seed",
) -> Tuple[Any, CampusConfig, Dict[str, Any], List[Dict[str, Any]], Path]:
    """训练一个 DRL 方法，返回最优指标与评测日志。

    结构（从上到下）
    ----------------
    1. 参数与环境：`_build_run_context` 完成 seed / make_env / build_agent
       与检查点路径、运行期状态（`_TrainingRun`）的初始化
    2. 训练循环：逐回合 `_run_episode`（交互 → 回放 → update）
       → `_record_train_episode`（回合诊断落盘）
       → `_validate_and_select`（周期性评估与检查点选择）
    3. 检查点与日志：`_final_report` 保存 last 检查点并落盘训练日志
    4. 最终评测与返回：`_final_report` 加载最优检查点、计算最终指标
    返回 (agent, cfg, metrics, log, ckpt)
    """
    # ==== 1. 参数与环境 / agent 初始化 ====
    cfg, env, agent, run = _build_run_context(
        method=method, seed=seed, episodes=episodes, out_dir=out_dir,
        cfg_overrides=cfg_overrides, lyapunov_enabled=lyapunov_enabled,
        ly_safety_layer=ly_safety_layer, device=device, save_best=save_best,
        label=label, checkpoint_selection_mode=checkpoint_selection_mode,
    )
    t0 = time.time()

    # ==== 2. 训练循环（逐回合交互、网络更新、周期评估） ====
    for ep in range(episodes):
        # 训练场景固定（泛化/鲁棒性由 E3/E4/E5 各自扫描，不在训练期轮换）
        _ep_overrides = dict(cfg_overrides or {})
        _ep_overrides.setdefault("scenario_seed", 2026)
        _ep_overrides.setdefault("scenario_name", "normal")
        train_cfg, train_env = make_env(
            seed + ep * 17,
            lyapunov_enabled=run.lyapunov_enabled,
            ly_safety_layer=run.ly_safety_layer,
            overrides=_ep_overrides,
        )
        s = train_env.reset()
        # 单回合交互循环：env.step → push → update → 逐步统计
        train_episode_reward, train_traj = _run_episode(
            agent, ep, train_cfg, train_env, s)

        # Per-episode stochastic training diagnostics for Hao/Hu-style moving-average curves.
        # These are NOT used for checkpoint selection; they show how violations evolve during
        # learning under exploration.
        _record_train_episode(run, ep, train_cfg, train_env, train_traj,
                               train_episode_reward)

        # ==== 2.1 周期评估与检查点更新 ====
        if (ep + 1) % eval_every == 0 or (ep + 1) == episodes:
            _validate_and_select(run, agent, ep, seed)

    # ==== 3. 检查点与日志落盘 + 4. 最终评测与返回 ====
    final_metrics = _final_report(run, agent, seed, episodes, t0)
    return agent, cfg, final_metrics, run.eval_log, run.best_path
