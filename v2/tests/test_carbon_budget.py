"""碳预算边界：预留未来必要排放，而不是按中性计划滚动分摊。"""
from dataclasses import replace

import numpy as np
import pytest

from v2.config import Config
from v2.data import scenario
from v2.env import CampusEnv


def base_emission(env):
    """基础电负荷（扣除可利用新能源）的排放。"""
    net = env.day.load - env.day.pv - env.day.wind
    return np.maximum(net, 0.) * env.day.mu * env.cfg.dt


def test_rolling_plan_allocation_is_removed():
    """旧的 plan/remaining 滚动分摊口径必须删干净，不能留两套账。"""
    env = CampusEnv()
    env.reset(2001)
    assert not hasattr(env, "plan")
    assert not hasattr(env, "remaining")


def test_cap_reserves_future_necessary_emissions():
    env = CampusEnv()
    env.reset(2001)
    future = float(env.necessary[1:].sum())
    assert future > 0.
    limit = (env.cfg.quota - future) / (env.day.mu[0] * env.cfg.dt)
    assert env.cap == pytest.approx(min(env.cfg.grid_limit, limit) - env.net[0])


def test_terminal_slot_settles_the_whole_remaining_budget():
    """最后一个时段不再预留，剩余配额一次性结清。"""
    env = CampusEnv()
    env.reset(2001)
    env.t = env.cfg.horizon - 1
    env._observe()
    assert float(env.necessary[env.t + 1:].sum()) == 0.
    limit = (env.cfg.quota - env.emitted) / (env.day.mu[env.t] * env.cfg.dt)
    assert env.cap == pytest.approx(min(env.cfg.grid_limit, limit) - env.net[env.t])


def test_quota_below_future_necessity_forbids_grid_import():
    """配额不够覆盖未来必要排放时，本时段不允许再从电网取电。"""
    env = CampusEnv(Config(quota=3000.))
    env.reset(2001)
    assert float(env.necessary[1:].sum()) > 3000.
    assert env.cap == pytest.approx(-env.net[0])


def test_necessary_emissions_cover_base_load_and_device_duty():
    env = CampusEnv()
    env.reset(2001)
    base = base_emission(env)
    assert (env.necessary >= base - 1e-9).all()
    assert float(env.necessary.sum()) > float(base.sum())


def test_renewables_lower_necessary_emissions():
    env = CampusEnv()
    day = scenario(2001, .25)
    env.reset(day=day)
    base = float(env.necessary.sum())
    sunny = replace(day, pv=np.minimum(day.pv * 2., day.load))
    env.reset(day=sunny)
    assert float(env.necessary.sum()) < base


def test_reserve_shrinks_as_the_day_progresses():
    """预留量随时间推移释放，已用配额同时从可用额度中扣除。"""
    env = CampusEnv()
    env.reset(2001)
    rows = []
    for _ in range(env.cfg.horizon):
        future = float(env.necessary[env.t + 1:].sum())
        rows.append((env.cfg.quota - env.emitted - future, future, env.emitted))
        env.step([0., 0., 0.])
    available = [r[0] for r in rows]
    reserves = [r[1] for r in rows]
    assert available[0] > 0. and reserves[0] > 0.
    assert reserves[-1] == 0.                        # 末时段不再预留
    assert available[-1] == pytest.approx(env.cfg.quota - rows[-1][2], abs=1e-6)
    assert min(available) <= available[0]


def test_carbon_queue_pressure_normalized_by_horizon():
    """碳队列压力的分母按 horizon 归一化，不是写死的一天 24 小时。"""
    env = CampusEnv()
    env.reset(2001)
    assert env.cfg.horizon == 96
    share = env.necessary_plan[0] / float(env.necessary_plan.sum())
    env.step([0., 0., 0.])
    expected = (env.emitted - share * env.cfg.quota) / (
        max(env.cfg.quota / env.cfg.horizon, 1.) * env.cfg.dt)
    assert env.q[3] == pytest.approx(max(0., expected * env.cfg.dt))


def test_emission_ledger_matches_the_daily_total():
    env = CampusEnv()
    env.reset(2001)
    total = 0.
    for _ in range(env.cfg.horizon):
        obs, reward, done, info = env.step([1., 1., 1.])
        total += info["emission"]
    assert env.emitted == pytest.approx(total)
    assert env.emitted > env.cfg.quota * 0.5
