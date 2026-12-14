# -*- coding: utf-8 -*-
"""残差强化学习的契约钉。

分工：物理模型与安全层负责可行；规则基线（参考净量）负责保供与基本套利；
强化学习只学习对参考净量的修正量。

参考净量放在观测末尾，组合只发生在 actor 模块内部，
所以 act、critic 目标与 actor 损失用的是同一个动作。
"""
from __future__ import annotations

import numpy as np
import torch

from parkies.agents.networks import BudgetActor
from parkies.framework.setup import make_env
from parkies.model.reference import reference_net


def _env(**overrides):
    cfg, env = make_env(2024, overrides=overrides or None)
    return cfg, env


def test_reference_net_is_appended_to_the_observation():
    cfg, env = _env()
    obs = env.reset()
    ref = reference_net(env)
    assert ref.shape == (3,)
    # 观测末尾就是参考净量。
    np.testing.assert_allclose(obs[-3:], ref, atol=1e-6)


def test_observation_grows_exactly_by_the_reference_width():
    cfg_off, _ = _env(residual_rl=False)
    cfg_on, _ = _env(residual_rl=True)
    assert cfg_on.state_dim == cfg_off.state_dim + 3


def test_reference_follows_the_price_rule():
    cfg, env = _env()
    env.reset()
    t = min(env.t, cfg.horizon - 1)
    price = float(env.data["price"][t])
    ref = reference_net(env)
    if price < 0.5:
        assert ref[1] > 0 and ref[2] > 0
    elif price > 1.0:
        assert ref[1] < 0 and ref[2] < 0
    else:
        assert ref[1] == 0


def test_actor_combines_reference_and_correction_in_one_place():
    torch.manual_seed(0)
    actor = BudgetActor(8, 6, 16, ref_dim=3, residual_scale=0.5)
    x = torch.randn(4, 8)
    x[:, -3:] = torch.tensor([0.3, -0.5, 0.2])
    raw = actor.net(x)
    expected = BudgetActor.decode(torch.clamp(x[:, -3:] + 0.5 * raw, -1.0, 1.0))
    torch.testing.assert_close(actor(x), expected)


def test_residual_is_bounded_by_the_scale():
    torch.manual_seed(0)
    actor = BudgetActor(8, 6, 16, ref_dim=3, residual_scale=0.5)
    x = torch.randn(2, 8)
    x[:, -3:] = torch.tensor([0.5, -0.5, 0.0])
    out = actor(x).detach()
    # 修正量被尺度限制在 [-0.5, 0.5]，组合后再截断到 [-1, 1]。
    for row in range(out.shape[0]):
        for j in range(3):
            assert -1.0 <= float(out[row, 2 * j]) <= 1.0
            assert -1.0 <= float(out[row, 2 * j + 1]) <= 1.0
            # 同一自由度不可能同时给出正负两路。
            assert float(out[row, 2 * j]) * float(out[row, 2 * j + 1]) == 0.0


def test_agent_declares_reference_width_only_when_residual_is_on():
    from parkies.agents.ddpg import DDPGConfig

    cfg, _ = _env(residual_rl=True)
    acfg = DDPGConfig.from_cfg(cfg, proposed=True)
    assert acfg.residual_rl is True
    assert acfg.ref_dim == 3
    cfg_off, _ = _env(residual_rl=False)
    assert DDPGConfig.from_cfg(cfg_off, proposed=True).ref_dim == 0
