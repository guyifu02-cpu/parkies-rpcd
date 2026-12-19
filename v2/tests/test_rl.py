"""策略学习、保存及逐日安全判定。"""
import numpy as np
import pytest
import torch

from v2.agents.ddpg import DDPG
from v2.agents.sac import SAC
from v2.agents.td3 import TD3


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


@pytest.mark.parametrize("kind", [TD3, SAC], ids=lambda k: k.__name__)
def test_agent_updates_and_round_trip(kind, tmp_path):
    obs = np.array([.3, .1, .4])
    agent = kind(len(obs), 42)
    before = [p.detach().clone() for p in agent.actor.parameters()]
    action = agent.act(obs)
    assert action.shape == (3,) and np.isfinite(action).all()
    assert np.all(np.abs(action) <= 1)
    for k in range(34):
        explored = agent.act(obs, explore=True)
        assert explored.shape == (3,) and np.isfinite(explored).all()
        assert np.all(np.abs(explored) <= 1)
        agent.learn(obs, explored, 1., obs, k % 2, gamma=.98)
    assert any(not torch.equal(p, q) for p, q in zip(before, agent.actor.parameters()))
    assert all(torch.isfinite(p).all() for p in agent.actor.parameters())
    path = tmp_path / "agent.pt"
    agent.validation = {"safe": False}
    agent.save(path)
    loaded = kind(3, 4).load(path)
    assert loaded.validation == agent.validation
    np.testing.assert_array_equal(agent.act(obs), loaded.act(obs))


def test_td3_delays_policy_updates():
    obs = np.array([.3, .1, .4])
    agent = TD3(len(obs), 3)
    for k in range(64):
        agent.learn(obs, np.zeros(3), 1., obs, 0, gamma=.98)
    assert agent.updates == 64 - 31
    assert agent.actor_updates == agent.updates // 2


def test_sac_samples_stochastically_and_evaluates_deterministically():
    obs = np.array([.3, .1, .4])
    agent = SAC(len(obs), 5)
    np.testing.assert_array_equal(agent.act(obs), agent.act(obs))
    samples = [agent.act(obs, explore=True) for _ in range(8)]
    assert any(not np.allclose(samples[0], s) for s in samples[1:])
    assert torch.isfinite(agent.alpha).all() and agent.alpha.item() > 0


@pytest.mark.parametrize("kind", [TD3, SAC], ids=lambda k: k.__name__)
def test_twin_critics_are_separate_networks(kind):
    agent = kind(3, 1)
    first = list(agent.critic1.parameters())
    second = list(agent.critic2.parameters())
    assert all(a is not b for a, b in zip(first, second))


@pytest.mark.parametrize("kind", [DDPG, TD3, SAC], ids=lambda k: k.__name__)
def test_agents_reject_non_finite_experience(kind):
    agent = kind(3, 1)
    with pytest.raises(ValueError):
        agent.learn(np.array([np.nan, 0., 0.]), np.zeros(3), 1., np.zeros(3), 0, gamma=.98)


@pytest.mark.parametrize("kind", [DDPG, TD3, SAC], ids=lambda k: k.__name__)
def test_updates_keep_parameters_finite(kind):
    """两次价值更新后参数仍有限，用合成观测，不构成训练。"""
    obs = np.array([.3, .1, .4])
    agent = kind(len(obs), 17)
    rng = np.random.default_rng(0)
    for k in range(64):
        state = rng.normal(0, .5, len(obs))
        agent.learn(state, agent.act(state, explore=True), float(rng.normal()),
                    state, 0, gamma=.98)
    modules = [agent.actor]
    if kind is not DDPG:
        modules += [agent.critic1, agent.critic2]
    assert all(torch.isfinite(p).all() for m in modules for p in m.parameters())


@pytest.mark.parametrize("kind", [DDPG, TD3, SAC], ids=lambda k: k.__name__)
def test_agent_actions_fit_the_environment(kind):
    from v2.config import Config
    from v2.env import CampusEnv

    env = CampusEnv(Config())
    obs = env.reset(2001)
    agent = kind(len(obs), 9)
    for _ in range(4):
        action = agent.act(obs, explore=True)
        obs, reward, done, info = env.step(action)
        assert np.isfinite(reward)
        if done:
            break
