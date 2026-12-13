"""回放、监督目标与策略选择的独立数值测试。"""
import random

import numpy as np
import pytest
import torch

from parkies.agents.ddpg import DDPGAgent, DDPGConfig
from parkies.agents.registry import build_agent
from parkies.agents.replay import ReplayBuffer
from parkies.framework.checkpoint import CheckpointSelection, _select
from parkies.framework.setup import make_env
from parkies.framework.supervision import replay_payload


@pytest.mark.parametrize("mode", ["plain", "targets", "distill"])
def test_training_sample_matches_audit(mode):
    buf = ReplayBuffer(4)
    for i in range(6):
        buf.push([i], [0., i], i, [i + 1], False, [i, 1] if i % 2 else None,
                 meta=dict(safe_actor_target=[i, 0.], correction_norm=i))
    rng = random.getstate()
    *expected, drift, full = buf.sample(4)
    random.setstate(rng)
    arrays, meta = buf.training_batch(4, targets=mode == "targets", distill=mode == "distill")
    for actual, original in zip(arrays, expected, strict=True):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(drift[:, 1], arrays[0][:, 0] % 2)
    assert len(meta) == {"plain": 0, "targets": 3, "distill": 11}[mode]
    for key, pair in meta.items():
        for a, b in zip(pair, full[key]):
            np.testing.assert_array_equal(a, b)


def test_ev_target_only_learns_flexible_charge():
    info = dict(GSAOMActorCapacityVector="10,0,5,4,20,2", ges_ev_must_ch=12,
                coord_action=[3, 0, 5, 0, 20, 0], executed_action=[2, 0, 5, 0, 11, 3])
    row = replay_payload([.5] * 6, [0.] * 6, info)
    assert row["coord_actor_target"] == [.3, .5, 1., 0., .4, 0.]
    assert row["safe_actor_target"] == [.2, .5, 1., 0., 0., 1.]
    assert row["safe_actor_target_mask"] == [1., 0., 1., 1., 1., 1.]
    assert row["delta_action"] == [-1, 0, 0, 0, -9, 3]


def test_masked_loss_and_gradient():
    agent = DDPGAgent(3, 2, DDPGConfig(safe_bc_enabled=True, safe_bc_mode="full",
                                      safe_bc_start_ep=0, safe_bc_warmup_steps=0))
    pred = torch.tensor([[.5, .7], [.8, .9]], requires_grad=True)
    rows = [[1.], [0.]]
    target = ([[.2, .1], [.4, .3]], rows)
    meta = dict(coord_actor_target=target, safe_actor_target=target,
                safe_actor_target_mask=([[1., 0.], [1., 1.]], rows))
    loss = agent._safe_bc_loss(pred, meta)["loss"]
    assert loss.item() == pytest.approx(.09)
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[.6, 0.], [0., 0.]]))
    for mask in (None, ([[1.]], rows), (torch.zeros_like(pred), rows)):
        assert agent._safe_bc_loss(pred, dict(meta, safe_actor_target_mask=mask)) is None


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
