"""第四章时间网格与 A3 物理输入的不变量。"""
import csv

import numpy as np
import pytest

from experiments import EXPERIMENTS, run_case, time_overrides
from main import _parse
from parkies.agents.ddpg import DDPGConfig
from parkies.agents.td3_agent import TD3Config
from parkies.agents.sac_agent import SACConfig
from parkies.framework.evaluate import rollout_policy
from parkies.framework.policies import rule_policy
from parkies.framework.setup import make_env, make_cfg
from parkies.metrics.trajectory_export import summarize_trajectory, trajectory_rows
from parkies.model.config.protocol import queue_coefficients
from parkies.model.coordination.v2g import Market
from parkies.model.resources.hvac import free_temperature


def _env(minutes, **overrides):
    return make_env(2024, overrides={**time_overrides(minutes), **overrides})[1]


def _a3(minutes, group):
    exp = EXPERIMENTS["A3"]
    return [_env(minutes, **{**exp.base(None), **case.overrides}) for case in exp.resolve_cases()
            if case.group.startswith(group + "_")]


@pytest.mark.parametrize("minutes", [15, 60])
def test_dwell_keeps_energy_and_departures(minutes):
    variants = _a3(minutes, "A3-6")
    nominal = variants[1]
    hours = []
    for env in variants:
        assert not np.any(env.ev_drive_by_type[env.ev_avail])
        assert env.ev_avail[0, 0] and env.ev_avail[0, -1]
        np.testing.assert_allclose(env.ev_drive_by_type.sum(axis=1), [1800, 900, 1140, 512])
        ends = env.ev_avail & ~np.roll(env.ev_avail, -1, axis=1)
        np.testing.assert_array_equal(ends.sum(axis=1), [2, 1, 2, 1])
        assert env.ev.soc_init == nominal.ev.soc_init
        hours.append(env.ev_avail.sum(axis=1) * env.cfg.dt)
    np.testing.assert_array_equal(hours[1], [19, 2, 11, 14])
    diff = np.diff(hours, axis=0)
    assert (diff <= 0).all() and (diff.sum(axis=1) < 0).all()
    if minutes == 15:
        assert (diff < 0).all()


@pytest.mark.parametrize("minutes", [15, 60])
def test_heterogeneity_only_changes_intended_inputs(minutes):
    h0, h1, h2, h3, h4 = _a3(minutes, "A3-1")
    assert len(set(h0.ev.soc_init)) == 1 and len(set(h1.ev.soc_init)) == 4
    assert sum(h0.ev.soc_init) == pytest.approx(sum(h1.ev.soc_init))
    for env in (h0, h1, h3):
        np.testing.assert_array_equal(env.ev_avail, h0.ev_avail)
        assert np.all(env.ev_avail == env.ev_avail[0])
    for a, b in ((h0, h2), (h3, h4)):
        assert a.cfg.ev_types == b.cfg.ev_types
        assert not np.array_equal(a.ev_avail, b.ev_avail)
        np.testing.assert_allclose(a.ev_drive_by_type.sum(axis=1), b.ev_drive_by_type.sum(axis=1))
    np.testing.assert_array_equal(h2.ev_avail, h4.ev_avail)


def test_a3_dry_run_has_separate_design_and_actual_inputs(tmp_path):
    for interval in ("60", "15"):
        args = _parse(["--out", str(tmp_path), "--step-minutes", interval, "--dry-run"])
        assert run_case("A3", args) == 0
    paths = list(tmp_path.rglob("A3_mobility.csv"))
    assert len(paths) == 2
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 34 * 4
        assert all(float(r["dt"]) == (.25 if "intraday_15min" in path.parts else 1) for r in rows)


def test_valid_grid_and_cli():
    assert make_env(42, overrides={"dt": .25})[0].horizon == 96
    assert _parse([]).step_minutes == 60
    with pytest.raises(ValueError, match="horizon"):
        make_env(42, overrides={"dt": .25, "horizon": 24})
    with pytest.raises(ValueError):
        _env(15, ev_mobility_profile="legacy")
    with pytest.raises(SystemExit):
        _parse(["--step-minutes", "30"])


def test_hourly_drivers_repeat_as_power_and_trips_as_energy():
    def scene(minutes):
        return _env(minutes, ev_mobility_profile="typed", exp_price_shift_hours=2)
    h, q = scene(60), scene(15)
    for x, y in [*((h.data[k], q.data[k]) for k in h.data),
                 (h.wt_power, q.wt_power), (h.mu_grid_profile, q.mu_grid_profile), (h.ev_avail, q.ev_avail)]:
        np.testing.assert_array_equal(np.repeat(x, 4, axis=-1), y)
    np.testing.assert_allclose(h.ev_drive_by_type, q.ev_drive_by_type.reshape(4, 24, 4).sum(axis=-1))
    assert q._grid_import_cap(83) == h._grid_import_cap(20)
    assert q._grid_import_cap(84) == h._grid_import_cap(21)
    for hour in (0, 6, 12, 18, 23):
        q.t, h.t = 4 * hour, hour
        np.testing.assert_allclose(q._state()[:2], h._state()[:2])
        assert q.ev_ctrl.state(q, q.t, 0).remaining_now == h.ev_ctrl.state(h, h.t, 0).remaining_now


@pytest.mark.parametrize("heating", [False, True])
def test_thermal_four_quarters_equal_one_hour(heating):
    def advance(minutes):
        env = _env(minutes, thermal_chi=1. if heating else -1.)
        temp = env.temp
        for _ in range(60 // minutes):
            temp = free_temperature(env.step_building, temp, 32., .7) + env.cfg.thermal_chi * env.step_hvac.hvac_b * 30.
        return temp
    np.testing.assert_allclose(advance(15), advance(60), rtol=1e-13)


def test_four_hour_window_ignores_later_exogenous_samples():
    a, b = _env(15), _env(15)
    assert a.cfg.experiment.forecast_stop(0) == 16
    assert a.cfg.experiment.forecast_stop(92) == 96
    for x in (*b.data.values(), b.wt_power, b.mu_grid_profile):
        x[..., 16:] += 100
    np.testing.assert_array_equal(a._state(), b._state())
    action = np.full(a.cfg.action_dim, .5)
    _, r1, _, info1 = a.step(action)
    _, r2, _, info2 = b.step(action)
    assert r1 == r2
    for name in ("ev_ch", "ev_dis", "grid_buy", "mu_grid", "EV_V2GFutureOpp"):
        assert info1[name] == info2[name]
    def recovery(env):
        return Market(env.cfg, 0, env.data["price"], env.mu_grid_profile, .5, .5, 0., 1.).recovery_price
    assert recovery(a) == recovery(b)
    b.data["price"][1:16] += 1
    assert recovery(a) != recovery(b)


@pytest.mark.parametrize("decay", [1., .68, .9, .88, 0.])
def test_queue_decay_and_pressure_hold_for_an_hour(decay):
    d, weight = queue_coefficients(decay, .25)
    q = 22.
    for _ in range(4):
        q = d * q + weight * 5.
    assert q == pytest.approx(decay * 22. + 5.)


@pytest.mark.parametrize("kind", [DDPGConfig, TD3Config, SACConfig])
def test_discount_preserves_hourly_value(kind):
    cfg = make_cfg(8, overrides={"dt": .25, "exp_gamma": .93})
    assert kind.from_cfg(cfg).gamma ** 4 == pytest.approx(.93)


def test_intraday_rollout_energy_cost_carbon_and_events():
    env = _env(15)
    traj = rollout_policy(env, rule_policy)
    assert len(traj) == 96 and traj[-1]["hour"] == 23.75
    assert trajectory_rows(traj, env.cfg)[-1]["Hour"] == 23.75
    assert env.cum_carbon_quota == pytest.approx(env.cfg.carbon_daily_quota)
    assert env.ev_departure_events_by_type == [3, 1, 3, 2]
    assert env.cum_emission == pytest.approx(sum(r["mu_grid"] * r["grid_buy"] * .25 for r in traj), rel=1e-3)
    m = summarize_trajectory(traj, env.cfg)
    assert m["renewable_available"] == pytest.approx(sum(r["ren_available"] for r in traj) * .25)
    assert m["grid_energy"] == pytest.approx(sum(r["grid_buy"] for r in traj) * .25)
    for r in traj:
        assert r["ele_cost"] == pytest.approx(.25 * r["price"] * r["grid_buy"], abs=.03)
        assert r["curtail_cost"] == pytest.approx(.25 * env.cfg.renewable_curtail_penalty * r["ren_curtail"], abs=.02)
    for r in traj[:4]:
        r["comfort_violation"] = 2.
    for r in traj[4:]:
        r["comfort_violation"] = 0.
    m = summarize_trajectory(traj, env.cfg)
    assert m["comfort_violation_hours"] == 1 and m["comfort_violation"] == 2
