"""策略学习、保存及逐日安全判定。"""
import numpy as np
import pytest
import torch

from v2.agents.ddpg import DDPG


def test_ddpg_updates_and_round_trip(tmp_path):
    obs = np.array([.3, .1, .4])
    agent = DDPG(len(obs), 42)
    before = agent.act(obs)
    np.testing.assert_array_equal(before, DDPG(len(obs), 42).act(obs))
    for k in range(34):
        action = agent.act(obs, explore=True)
        assert action.shape == (3,) and np.all(np.abs(action) <= 1)
        agent.learn(obs, action, 1., obs, k % 2, gamma=.98)
    after = agent.act(obs)
    assert not np.array_equal(before, after)
    assert all(torch.isfinite(p).all() for p in agent.critic.parameters())
    path = tmp_path / "actor.pt"
    agent.validation = {"safe": False}
    agent.save(path)
    loaded = DDPG(3, 4).load(path)
    assert loaded.validation == agent.validation
    np.testing.assert_array_equal(after, loaded.act(obs))


@pytest.mark.parametrize("key", ["comfort", "bes_gap", "ev_gap", "grid_excess", "carbon_excess"])
def test_single_unsafe_day_rejects_policy(key):
    from v2.train import validate

    class FakeEnv:
        def reset(self, seed):
            self.day = seed
            return [0.]

        def step(self, action):
            info = dict(cost=5., comfort=0., bes_gap=0., ev_gap=0., grid_excess=0., carbon_excess=-1.)
            if self.day == 1002:
                info[key] = 1.
            return [0.], 0., True, info

    result = validate(DDPG(1, 5), FakeEnv(), 2)
    assert not result["safe"] and result["feasible_days"] == 2
