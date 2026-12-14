"""回放、监督目标与策略选择的独立数值测试。"""
import random

import numpy as np
import pytest
import torch

from parkies.agents.safe_bc import masked_loss
from parkies.agents.registry import build_agent
from parkies.agents.replay import ReplayBuffer
from parkies.framework.checkpoint import CheckpointSelection, _select
from parkies.framework.setup import make_env
from parkies.framework.supervision import replay_payload


@pytest.mark.parametrize("mode", ["plain", "targets"])
def test_training_sample_matches_audit(mode):
    buf = ReplayBuffer(4)
    for i in range(6):
        buf.push([i], [0., i], i, [i + 1], False, [i, 1] if i % 2 else None,
                 meta=dict(safe_actor_target=[i, 0.], correction_norm=i))
    rng = random.getstate()
    *expected, drift, full = buf.sample(4)
    random.setstate(rng)
    arrays, meta = buf.training_batch(4, targets=mode == "targets")
    for actual, original in zip(arrays, expected, strict=True):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(drift[:, 1], arrays[0][:, 0] % 2)
    assert len(meta) == {"plain": 0, "targets": 2}[mode]
    for key, pair in meta.items():
        for a, b in zip(pair, full[key]):
            np.testing.assert_array_equal(a, b)


def test_ev_target_only_learns_flexible_charge():
    info = dict(GSAOMActorCapacityVector="10,0,5,4,20,2", ges_ev_must_ch=12,
                coord_action=[3, 0, 5, 0, 20, 0], executed_action=[2, 0, 5, 0, 11, 3])
    row = replay_payload([.5] * 6, info)
    assert row["safe_actor_target"] == [.2, .5, 1., 0., 0., 1.]
    assert row["safe_actor_target_mask"] == [1., 0., 1., 1., 1., 1.]


def test_masked_loss_and_gradient():
    pred = torch.tensor([[.5, .7], [.8, .9]], requires_grad=True)
    rows = [[1.], [0.]]
    target = ([[.2, .1], [.4, .3]], rows)
    meta = dict(safe_actor_target=target,
                safe_actor_target_mask=([[1., 0.], [1., 1.]], rows))
    loss = masked_loss(pred, meta)
    assert loss.item() == pytest.approx(.09)
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[.6, 0.], [0., 0.]]))
    for mask in (None, ([[1.]], rows), (torch.zeros_like(pred), rows)):
        assert masked_loss(pred, dict(meta, safe_actor_target_mask=mask)) is None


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


def test_removed_teacher_options_are_rejected():
    for key in ("safe_bc_mode", "ev_v2g_recovery_debt_enabled", "v2g_profit_budget_frac"):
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


def test_distillation_warmup_and_disable():
    for enabled in (True, False):
        cfg, env = make_env(42, overrides=dict(exp_batch_size=1, safe_bc_start_ep=1,
                                               safe_bc_warmup_steps=2, safe_bc_enabled=enabled))
        agent = build_agent("lyddpg", cfg, cfg.state_dim)
        s = env.reset()
        agent.push(s, agent.act(s), 0., s, False, meta=dict(
            safe_actor_target=np.zeros(cfg.action_dim), safe_actor_target_mask=np.ones(cfg.action_dim)))
        assert agent.update()["SafeBCApplied"] == 0
        agent.set_episode(1)
        assert agent.update()["SafeBCApplied"] == enabled
