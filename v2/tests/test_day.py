import numpy as np
import pytest

from v2.config import Config
from v2.env import CampusEnv
from v2.evaluate import rollout


# 本分支只做 15 分钟调度，Config 只接受 dt=0.25（horizon=96），小时路径已删除。
@pytest.mark.parametrize("dt", [.25])
@pytest.mark.parametrize("mode", ["random", "absorb", "release", "neutral"])
def test_dispatch_day(dt, mode):
    cfg = Config(dt)
    env = CampusEnv(cfg)
    rng = np.random.default_rng(91)
    obs = env.reset(2001)
    shape = obs.shape
    for t in range(cfg.horizon):
        action = rng.uniform(-1, 1, 3) if mode == "random" else [dict(absorb=1, release=-1, neutral=0)[mode]] * 3
        low, _, high = env.bounds.T
        obs, reward, done, info = env.step(action)
        assert obs.shape == shape and np.isfinite(obs).all() and np.isfinite(reward)
        assert done == (t == cfg.horizon - 1)
        power = info["power"]
        assert (low <= power + 1e-7).all() and (power <= high + 1e-7).all()
        assert info["grid"] - info["reverse"] - info["curtail"] == pytest.approx(
            env.net[t] + power.sum(), abs=1e-7)
        assert 0 <= info["curtail"] <= env.day.pv[t] + env.day.wind[t]
        for key in ("comfort", "bes_gap", "ev_gap"):
            assert info[key] < 1e-6
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0])


def test_impossible_limits_are_not_hidden():
    env = CampusEnv(Config(quota=0., grid_limit=0.))
    row = rollout(env, lambda obs: np.zeros(3), 2001)
    assert row["carbon_excess"] > 0 and row["grid_excess"] > 0
    assert not row["safe"]


def test_reset_reproducible_and_bad_action_rejected():
    env = CampusEnv()
    a = env.reset(2001)
    with pytest.raises(ValueError):
        env.step([np.nan, 0, 0])
    assert env.t == 0
    env.step([0, 0, 0])
    np.testing.assert_array_equal(env.reset(2001), a)
    assert not np.array_equal(env.reset(2002), a)
