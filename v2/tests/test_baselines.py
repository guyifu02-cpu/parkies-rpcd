"""规则、滚动时域与 Lyapunov 基线的接口、跨天隔离与逐日评估。"""
import numpy as np
import pytest

from v2.agents.ddpg import DDPG
from v2.agents.sac import SAC
from v2.agents.td3 import TD3
from v2.baselines import MPC, OBS_SIZE, Rule
from v2.config import Case, Config
from v2.env import CampusEnv
from v2.evaluate import rollout

VALIDATION = (1001, 1002, 1003)
TEST_DAYS = tuple(range(2001, 2011))
LEARNED = (DDPG, TD3, SAC)
POLICIES = (Rule, MPC)


def _obs(time=0., price_signal=.4, carbon_signal=.5, queues=(0., 0., 0., 0.),
         hvac=(0., 0., 0.)):
    """按 v2/env.py 的观测顺序拼一条合成观测，价与碳用 RPCD 信号值。"""
    obs = np.zeros(OBS_SIZE, np.float32)
    obs[0] = time
    obs[6] = price_signal
    obs[7] = carbon_signal
    obs[9:13] = queues
    obs[13:16] = hvac
    return obs


@pytest.mark.parametrize("kind", LEARNED + POLICIES, ids=lambda k: k.__name__)
def test_all_methods_share_the_action_interface(kind):
    env = CampusEnv(Config())
    obs = env.reset(2001)
    policy = kind(len(obs), 42) if kind in LEARNED else kind()
    action = policy.act(obs)
    assert isinstance(action, np.ndarray)
    assert action.shape == (3,) and np.isfinite(action).all()
    assert (np.abs(action) <= 1).all()


@pytest.mark.parametrize("kind", POLICIES, ids=lambda k: k.__name__)
def test_baselines_are_deterministic(kind):
    obs = _obs(price_signal=.6, carbon_signal=.7, queues=(.2, .3, .4, .1))
    np.testing.assert_array_equal(kind().act(obs), kind().act(obs))


def test_rule_charges_when_cheap_and_discharges_when_expensive():
    cheap = Rule().act(_obs(price_signal=.05))
    dear = Rule().act(_obs(price_signal=.95))
    assert cheap[1] > 0 > dear[1]
    assert cheap[2] > 0 > dear[2]


def test_mpc_direction_follows_the_window():
    charging = MPC()
    charging.act(_obs(time=0., price_signal=.95))
    assert charging.act(_obs(time=1 / 96, price_signal=.05))[1] > 0
    discharging = MPC()
    discharging.act(_obs(time=0., price_signal=.05))
    assert discharging.act(_obs(time=1 / 96, price_signal=.95))[1] < 0


def test_baselines_reset_between_days():
    obs = _obs(time=0., price_signal=.5)
    policy = MPC()
    policy.act(obs)
    policy.act(obs)
    np.testing.assert_array_equal(policy.act(obs), MPC().act(obs))


@pytest.mark.parametrize("kind", POLICIES, ids=lambda k: k.__name__)
def test_baseline_rejects_invalid_observations(kind):
    with pytest.raises(ValueError):
        kind().act(np.zeros(10))
    with pytest.raises(ValueError):
        kind().act(np.full(OBS_SIZE, np.nan))


@pytest.mark.parametrize("kind", POLICIES, ids=lambda k: k.__name__)
def test_baselines_run_on_the_same_days_as_the_learned_agents(kind):
    env = CampusEnv(Config())
    policy = kind()
    rows = [rollout(env, policy.act, day) for day in VALIDATION + TEST_DAYS[:1]]
    assert len(rows) == len(VALIDATION) + 1
    assert all(np.isfinite(row["cost"]) for row in rows)
    assert all(row["comfort"] < 1e-6 for row in rows)
    assert all(row["bes_gap"] < 1e-6 for row in rows)
    assert all(row["ev_gap"] < 1e-6 for row in rows)


def test_baseline_case_can_violate_soft_constraints():
    """基线关闭安全层时，舒适/BES/EV 不再是硬边界，违约必须可见。"""
    env = CampusEnv(Config(), Case(use_coordination=False, use_safety=False))
    rows = [rollout(env, Rule().act, 2001), rollout(env, MPC().act, 2001)]
    assert any(row["ev_gap"] > 1e-6 for row in rows)
    assert any(row["bes_gap"] > 1e-6 for row in rows)
    assert env.bounds[:, 0].min() < env.feasible_bounds[:, 0].min() or \
        env.bounds[:, 2].max() > env.feasible_bounds[:, 2].max()


@pytest.mark.parametrize("kind", POLICIES, ids=lambda k: k.__name__)
def test_baseline_result_does_not_depend_on_the_day_order(kind):
    env = CampusEnv(Config())
    policy = kind()
    policy.act(_obs(time=0., price_signal=.3))
    first = rollout(env, policy.act, 1001)
    second = rollout(env, policy.act, 1002)
    again = rollout(env, policy.act, 1002)
    assert again["cost"] == second["cost"]
    assert first["cost"] > 0
