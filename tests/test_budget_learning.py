"""聚合预算的探索与纯 RL 更新契约。

Safe-BC 辅助学习目标已删除：Actor 只由 critic 的 RL 梯度更新；物理可行由环境侧
GSAOM 安全投影逐步保证。本文件锁死这两条契约，并确认安全克隆模块与其开关已移除。
"""
import dataclasses
import importlib.util

import numpy as np

from parkies.agents.ddpg import DDPGConfig
from parkies.agents.registry import build_agent
from parkies.framework.setup import make_cfg, make_env


def test_paper_noise_schedule_does_not_change_baseline():
    cfg = make_cfg(2024)
    proposed = DDPGConfig.from_cfg(cfg, proposed=True)
    plain = DDPGConfig.from_cfg(cfg, proposed=False)
    assert (proposed.noise_std_init, proposed.noise_std_min) == (.35, .04)
    assert (plain.noise_std_init, plain.noise_std_min) == (.14, .035)
    assert proposed.aggregate_budgets and not plain.aggregate_budgets


def test_actor_update_is_pure_rl_without_safe_bc():
    cfg, env = make_env(2024, overrides={"exp_batch_size": 2})
    agent = build_agent("lyddpg", cfg, cfg.state_dim)
    state = env.reset()
    for _ in range(2):
        agent.push(np.zeros(cfg.state_dim), np.zeros(cfg.action_dim), 1., np.ones(cfg.state_dim), False)
    log = agent.update()
    # 没有任何辅助损失键：ActorLoss 就是 -Q 的 RL 目标。
    assert set(log) == {"ActorLoss", "CriticLoss", "ActorGradNorm", "UpdateSteps"}
    assert not any(key.startswith("SafeBC") for key in log)


def test_safe_bc_modules_and_fields_are_gone():
    assert importlib.util.find_spec("parkies.agents.safe_bc") is None
    assert importlib.util.find_spec("parkies.framework.supervision") is None
    names = {field.name for field in dataclasses.fields(DDPGConfig)}
    for key in ("safe_bc_enabled", "safe_bc_lambda", "safe_bc_start_ep", "safe_bc_warmup_steps"):
        assert key not in names
