"""回放、纯 RL 更新与策略选择的独立数值测试。"""
import random

import numpy as np
import pytest
import torch

from parkies.agents.registry import build_agent
from parkies.agents.replay import ReplayBuffer
from parkies.framework.checkpoint import CheckpointSelection, _select
from parkies.framework.setup import make_env


def test_training_sample_matches_audit():
    buf = ReplayBuffer(4)
    for i in range(6):
        buf.push([i], [0., i], i, [i + 1], False, [i, 1] if i % 2 else None)
    rng = random.getstate()
    *expected, drift = buf.sample(4)
    random.setstate(rng)
    arrays = buf.training_batch(4)
    for actual, original in zip(arrays, expected, strict=True):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(drift[:, 1], arrays[0][:, 0] % 2)
    # 回放池只存转移（含可选审计漂移），不再接收 Safe-BC 监督 meta。
    assert len(arrays) == 5
    with pytest.raises(TypeError):
        buf.push([0], [0.], 0., [0], False, meta={})


@pytest.mark.parametrize("mode,cost,score", [
    ("validation_3seed", 10, 12), ("same_seed", 4, 5), ("same_seed_then_validation", 4, 5.000012)])
def test_checkpoint_score(mode, cost, score):
    val = dict(CheckpointOverallFeasible=1., CheckpointViolationFOM=0., NetCost=10)
    selected = _select(mode, val, 12, dict(NetCost=4), 5)
    assert selected["NetCost"] == cost
    assert selected["SelectionScore"] == pytest.approx(score, abs=1e-10)


def test_no_save_ignores_stale_policy(tmp_path):
    selection = CheckpointSelection(tmp_path, "a", "td3", 1, "same_seed", False)
    selection.best.path.parent.mkdir()
    selection.best.path.write_bytes(b"old")
    selection.best.consider(None, 1., dict(CheckpointEpisode=2), False)
    selection.finish(None)
    assert not selection.best.saved_path and selection.best.path.read_bytes() == b"old"


@pytest.mark.parametrize("method", ["ddpg", "lyddpg", "td3", "sac"])
def test_update_stats_are_a_copy(method):
    cfg, _ = make_env(2024, overrides={"exp_batch_size": 2})
    agent = build_agent(method, cfg, cfg.state_dim)
    assert agent.update() is None
    for _ in range(2):
        agent.push(np.zeros(cfg.state_dim), np.zeros(cfg.action_dim), 1., np.ones(cfg.state_dim), False)
    log = agent.update()
    assert log == agent.update_stats()
    assert not any(key.startswith("SafeBC") for key in log)
    log.clear()
    assert agent.update_stats()


@pytest.mark.parametrize("ev", [True, False])
def test_net_actor_exploration_and_recovery(ev):
    cfg, env = make_env(2024, overrides=dict(ev_enabled=ev))
    agent = build_agent("lyddpg", cfg, cfg.state_dim)
    assert agent.actor.net[-2].out_features == (3 if ev else 2)
    state = env.reset()
    for action in (agent.random_action(), agent.act(state), agent.act(state, explore=True)):
        assert action.shape == (cfg.action_dim,)
        assert np.all((action >= 0) & (action <= 1))
        assert action[0] * action[1] == action[2] * action[3] == 0
        if ev:
            # EV 合并成一个有符号净量：车队层面不能同时充放电。
            assert action[4] * action[5] == 0


@pytest.mark.parametrize("key", ["safe_bc_mode", "safe_bc_enabled", "safe_bc_lambda",
                                 "safe_bc_start_ep", "safe_bc_warmup_steps",
                                 "ev_v2g_recovery_debt_enabled", "v2g_profit_budget_frac"])
def test_removed_teacher_options_are_rejected(key):
    with pytest.raises((ValueError, KeyError)):
        make_env(2024, overrides={key: 1})


def test_actor_gradient_and_symmetric_net_actions():
    from parkies.agents.networks import BudgetActor
    latent = torch.tensor([[.6, -.3, -.6]], requires_grad=True)
    actions = BudgetActor.decode(latent)
    torch.testing.assert_close(actions, torch.tensor([[.6, 0., 0., .3, 0., .6]]))
    actions.sum().backward()
    torch.testing.assert_close(latent.grad, torch.tensor([[1., -1., -1.]]))


def test_legacy_actor_rejected_before_loading(tmp_path):
    cfg, env = make_env(2024)
    old = build_agent("ddpg", cfg, cfg.state_dim)
    path = tmp_path / "legacy.pth"
    old.save(path)
    agent = build_agent("lyddpg", cfg, cfg.state_dim)
    state = env.reset()
    before = agent.act(state)
    with pytest.raises(ValueError, match="Retrain"):
        agent.load(path)
    np.testing.assert_array_equal(before, agent.act(state))
