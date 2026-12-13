"""一次训练的环境交互、网络更新与验证节奏。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from parkies.agents.registry import build_agent
from parkies.model.config import CampusConfig
from parkies.metrics.schema import CURVE_COLUMNS
from .checkpoint import CheckpointSelection, final_same_seed_metrics, validate_agent_v72
from .supervision import replay_payload
from .io import write_rows_csv
from .policies import apply_action_experiment_constraints
from .setup import make_env, set_global_seed
from .training_log import episode_row, final_report, validation_row

WARMUP_EPISODES = 20


def _run_episode(agent, episode, env):
    """每一步先执行环境，再入池并更新。回合汇总直接读取环境诊断。"""
    state = env.reset()
    agent.set_episode(episode)
    trajectory = []
    for _ in range(env.cfg.horizon):
        raw = agent.random_action() if episode < WARMUP_EPISODES else agent.act(state, explore=True)
        raw = np.asarray(raw, dtype=float)
        action = apply_action_experiment_constraints(raw, env)
        next_state, reward, done, info = env.step(action)
        meta = replay_payload(raw, info) if agent.uses_supervision else None
        agent.push(state, action, reward, next_state, done, info.get("d_components"), meta=meta)
        agent.update()
        trajectory.append(info)
        state = next_state
        if done:
            break
    agent.decay_noise()
    return trajectory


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
    record_curve: bool = True,
    validation_scenes: tuple[int, int, int] | None = None,
) -> Tuple[Any, CampusConfig, Dict[str, Any], List[Dict[str, Any]], Path]:
    """训练后恢复所选策略，以指定种子复评。返回值与历史实验入口兼容。"""
    if episodes < 1 or eval_every < 1:
        raise ValueError("episodes and eval_every must be positive")
    method = method.lower()
    label = label or method
    set_global_seed(seed)
    ly = method == "lyddpg" if lyapunov_enabled is None else lyapunov_enabled
    settings = (ly, ly_safety_layer, cfg_overrides)
    checkpoints = CheckpointSelection(out_dir, label, method, seed, checkpoint_selection_mode, save_best)
    log_path = Path(out_dir) / "train_episode_logs" / f"{label}_{method}_s{seed}_train_episode_log.csv"
    cfg, env = make_env(seed, *settings)
    agent = build_agent(method, cfg, cfg.state_dim, device=device)
    start = time.time()
    train_log, eval_log = [], []
    same: Optional[Dict[str, Any]] = None
    for ep in range(episodes):
        if ep:
            _, env = make_env(seed + ep * 17, *settings)
        trajectory = _run_episode(agent, ep, env)
        if record_curve:
            train_log.append(episode_row(method, seed, ep + 1, env, trajectory))
        if (ep + 1) % eval_every == 0 or ep + 1 == episodes:
            validation, per_seed = validate_agent_v72(agent, seed, *settings, validation_scenes=validation_scenes)
            same = final_same_seed_metrics(agent, seed, *settings)
            selected, protocol = checkpoints.consider(agent, ep + 1, validation, per_seed, same)
            eval_log.append(validation_row(method, label, seed, agent, selected, protocol))
            print(f"[{label} s{seed}] ep={ep+1:4d} score={selected['SelectionScore']:.1f} "
                  f"mode={checkpoints.mode} feasible={selected['CheckpointOverallFeasible']:.2f} "
                  f"cost={selected.get('NetCost', 0):.1f}", flush=True)

    replaced = checkpoints.finish(agent)
    if record_curve:
        write_rows_csv(log_path, train_log, CURVE_COLUMNS)
    # 最优检查点就是刚评估过的那一份时，恢复权重不改变策略，同种子指标直接复用。
    metrics = dict(same) if same is not None and not replaced else final_same_seed_metrics(agent, seed, *settings)
    result = final_report(method, label, seed, episodes, time.time() - start, agent, metrics, checkpoints, log_path)
    return agent, cfg, result, eval_log, checkpoints.best.path
