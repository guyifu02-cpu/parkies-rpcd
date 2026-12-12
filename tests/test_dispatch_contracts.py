"""Cross-module contracts for dispatch, experiment controls and persistence."""
from pathlib import Path

import numpy as np
import pytest
import torch

from parkies.agents.registry import build_agent
from parkies.framework.policies import apply_action_experiment_constraints
from parkies.framework.setup import make_cfg, make_env
from parkies.model.config import CampusConfig
from parkies.model.constraints.safety import gsaom_failure_counts
from parkies.model.coordination.marginal import _estimate_ev_step_power_by_type
from parkies.model.coordination.signals import components, normalize


def vehicle(ref=0.15):
    typ = ("logistic", 1, 100, 20, 20, .18, ref, .10, .95, 1.8, .3, -1.2, .6, .6)
    _, env = make_env(2024, overrides={"ev_types": (typ,)})
    env.ev_drive_by_type[:] = 0
    env.ev_drive_by_type[0, 0] = 4
    env.ev_avail[:] = False
    env.ev_avail[0, 0] = True
    return env


@pytest.mark.parametrize("ref,expected", [(.15, 19.), (.25, 29.)])
def test_ev_target_includes_each_trip_once(ref, expected):
    env = vehicle(ref)
    state = env.ev_ctrl.state(env, 0, 0)
    assert state.target == pytest.approx(expected)
    action, _ = env.gsaom.project_ev(0, [0.])
    assert action[0] * state.p_ch * env.ev.eta_ch == pytest.approx(expected - 18.)
    env.step(np.zeros(6))
    assert env.soc_ev[0] == pytest.approx(expected - 4.)
    assert env.queues.ev_deadline[0] == pytest.approx(0.)


def test_discharge_estimate_matches_actual_power_and_does_not_mutate():
    env = vehicle()
    before = list(env.ev.soc)
    ch, dis = _estimate_ev_step_power_by_type(env, 0, [-1.], 1.12, .5)
    assert env.ev.soc == before
    _, _, _, actual_ch, actual_dis = env.ev.step([-1.], 0., 1.12, [4.], 1., .5)
    np.testing.assert_allclose(ch, actual_ch)
    np.testing.assert_allclose(dis, actual_dis)


@pytest.mark.parametrize("early", [True, False])
def test_trip_events(early):
    _, base = make_env(2024)
    _, env = make_env(2024, overrides=dict(
        ev_stochastic=True, ev_arrival_sigma=0., ev_no_trip_prob=float(not early),
        ev_early_return_prob=float(early)), allow_constant_overrides=True)
    if early:
        assert np.all(env.ev_avail.sum(axis=1) == base.ev_avail.sum(axis=1) + 1)
        assert np.all(env.ev_drive_by_type.sum(axis=1) > 0)
        assert not np.any(env.ev_drive_by_type[env.ev_avail & ~base.ev_avail])
    else:
        assert env.ev_avail.all()
        assert not env.ev_drive_by_type.any()
    np.testing.assert_allclose(env.ev_drive, env.ev_drive_by_type.sum(axis=0))


def test_price_is_independent_of_carbon_and_load():
    _, env = make_env(42)
    values = []
    for mu, load in ((.2, 0.), (.95, 5000.)):
        sig = env.carbon_load.signal(env, 0, price=.38, mu=mu, base_load=load,
                                     hvac_load=0., renewable=10.)
        assert sig.price < sig.price_low
        assert sig.P == components(sig, 0.).P == normalize(sig)["price_norm"] == 0.
        values.append(sig.discharge_score)
    assert values[0] != values[1]


def test_configuration_is_checked_before_expansion():
    cfg = make_cfg(1, overrides={"n_buildings": 12})
    np.testing.assert_array_equal(cfg.hvac_p_max, [85, 95, 75] * 4)
    with pytest.raises(ValueError, match="hvac_p_max"):
        CampusConfig(hvac_p_max=())
    for key in ("ev_enbaled", "exp_typo", "action_dim", "state_dim"):
        with pytest.raises(ValueError, match=key):
            make_cfg(1, overrides={key: 1})


@pytest.mark.parametrize("action", [[0], [0]*2, [0]*9, [np.inf]*6, [np.nan]*6])
def test_invalid_actions_do_not_advance_state(action):
    cfg, env = make_env(1)
    with pytest.raises(ValueError):
        env.step(action)
    assert env.t == 0
    assert np.isfinite(env.step(np.zeros(cfg.action_dim))[1])


@pytest.mark.parametrize("resource", ["ev", "bes", "hvac", "carbon"])
def test_failed_guard_blocks_transition(monkeypatch, resource):
    _, env = make_env(2024)
    def fail(*args, **kwargs):
        raise RuntimeError("guard failed")
    before = list(env.ev.soc)
    monkeypatch.setattr(env.gsaom, "project_" + resource, fail)
    with pytest.raises(RuntimeError, match=resource):
        env.step(np.ones(6))
    assert env.t == 0 and env.ev.soc == before
    assert gsaom_failure_counts(env)[resource] == 1


def test_ablation_masks_and_safety_switch():
    _, env = make_env(2024, overrides=dict(exp_bes_flexible=False, exp_v2g_enabled=False))
    a = apply_action_experiment_constraints(np.ones(6), env)
    np.testing.assert_array_equal(a, [1, 1, 0, 0, 1, 0])
    for _ in range(24):
        info = env.step(a)[-1]
        assert info["ev_dis"] == info["bes_ch"] == info["bes_dis"] == 0.
    _, env = make_env(2024, ly_safety_layer=False)
    assert not env._gsaom_is_active()
    assert not env.gsaom.project_ev(0, [0.]*4)[1]["GSAOMEVGuardActive"]


def test_sac_temperature_roundtrip(tmp_path: Path):
    cfg, _ = make_env(1, False, False)
    a = build_agent("sac", cfg, cfg.state_dim)
    with torch.no_grad():
        a.log_alpha.fill_(np.log(.037))
    a.save(tmp_path / "policy.pth")
    b = build_agent("sac", cfg, cfg.state_dim)
    b.load(tmp_path / "policy.pth")
    assert b.alpha.item() == pytest.approx(.037)
    assert b.opt_alpha.param_groups[0]["params"][0] is b.log_alpha


@pytest.mark.parametrize("algo", ["ddpg", "lyddpg", "td3", "sac"])
def test_training_snapshot_reproduces_next_update(tmp_path, algo):
    cfg, env = make_env(42, overrides={"exp_batch_size": 4})
    a = build_agent(algo, cfg, cfg.state_dim, device="cpu")
    a.set_episode(7)
    state = env.reset()
    for i in range(8):
        action = np.full(cfg.action_dim, i / 10., dtype=np.float32)
        obs, reward, done, _ = env.step(action)
        a.push(state, action, reward, obs, done)
        state = obs
    assert a.update() is not None
    path = tmp_path / "resume.pt"
    a.save_training(path)
    expected_action = a.act(state, explore=True)
    expected = a.update()
    b = build_agent(algo, cfg, cfg.state_dim, device="cpu")
    b.load_training(path)
    assert b.current_ep == 7 and b.update_steps == 1
    assert len(b.buf) == b.buf.push_count == 8
    np.testing.assert_array_equal(b.act(state, explore=True), expected_action)
    assert b.update() == expected
    np.testing.assert_array_equal(a.act(state), b.act(state))
    a.save(path)
    with pytest.raises(ValueError, match="training snapshot"):
        b.load_training(path)


def test_e4_carbon_stress_is_applied_once():
    from specs.e_series import safe_robustness_specs
    _, nominal = make_env(42)
    cases = [c for c in safe_robustness_specs() if c.group == "carbon_factor_up"]
    assert len(cases) == 3
    for case in cases:
        _, stressed = make_env(42, overrides=case.overrides)
        np.testing.assert_allclose(stressed.mu_grid_profile,
                                   nominal.mu_grid_profile * (1. + case.flags["stress_level"]))


def test_queue_only_ablation_executes_actor_intent():
    from specs.e_series import safe_mechanism_ablation_specs
    case = next(c for c in safe_mechanism_ablation_specs() if c.label == "M1_AddQueues")
    def step(action):
        _, env = make_env(42, True, False, overrides=case.overrides)
        return env.step(np.asarray(action))[-1]
    off = step([0.] * 6)
    on = step([0., 0., 1., 0., 0., 0.])
    assert on["bes_ch"] > off["bes_ch"]


def test_mobility_is_keyed_by_vehicle_type():
    cfg, env = make_env(42)
    _, shuffled = make_env(42, overrides={"ev_types": tuple(reversed(cfg.ev_types))})
    np.testing.assert_array_equal(env.ev_avail, shuffled.ev_avail[::-1])
    np.testing.assert_allclose(env.ev_drive_by_type, shuffled.ev_drive_by_type[::-1])


def test_flat_price_and_clipped_actions():
    cfg, env = make_env(42, overrides={"exp_flat_price": True})
    signal = env.carbon_load.signal(env, 0, price=env.data["price"][0], mu=.6,
                                    base_load=1., hvac_load=0., renewable=0.)
    assert signal.P == .5
    env.step(np.full(cfg.action_dim, 5.))
    np.testing.assert_array_equal(env.prev_action, np.ones(cfg.action_dim))


def test_nonfinite_guard_result_is_rejected(monkeypatch):
    _, env = make_env(42)
    monkeypatch.setattr(env.gsaom, "project_ev", lambda *a, **k: ([np.nan] * env.ev.n_types, {}))
    with pytest.raises(RuntimeError, match="invalid EV projection"):
        env.step(np.zeros(6))
    assert env.t == 0 and gsaom_failure_counts(env)["ev"] == 1


def test_denied_transition_does_not_enter_replay():
    cfg, env = make_env(42)
    agent = build_agent("lyddpg", cfg, cfg.state_dim)
    state = env.reset()
    with pytest.raises(ValueError):
        agent.push(state, np.full(cfg.action_dim, np.inf), 0., state, False)
    assert len(agent.buf) == agent.buf.push_count == 0


def test_numeric_aliases_skip_invalid_values():
    from parkies.core.constraint_spec import _num as constraint_num
    from parkies.metrics.compute._helpers import _num as metric_num
    from parkies.framework.io import _metric_value
    for num in (constraint_num, metric_num, _metric_value):
        assert num({"a": np.nan, "b": np.inf, "c": "2.5"}, "a", "b", "c") == 2.5


@pytest.mark.parametrize("ly", [False, True])
def test_full_day_energy_and_state_contract(ly):
    cfg, env = make_env(2024, ly, ly, overrides={"n_buildings": 12})
    rng = np.random.default_rng(2024)
    for t in range(24):
        state, reward, done, info = env.step(rng.uniform(-1., 1., cfg.action_dim))
        assert done == (t == 23)
        assert len(state) == cfg.state_dim and np.isfinite(state).all() and np.isfinite(reward)
        assert cfg.bes_soc_min <= env.soc <= cfg.bes_soc_max
        assert (np.asarray(env.soc_ev) >= env.ev.soc_min).all()
        assert (np.asarray(env.soc_ev) <= env.ev.soc_max).all()
        assert info["bes_ch"] * info["bes_dis"] == 0.
    assert not gsaom_failure_counts(env)


@pytest.mark.parametrize("baseline,rc", [({}, 1), ({"probe": 0}, 1), ({"probe": 1}, 0)])
def test_regression_gate_checks_missing_and_changed_probes(monkeypatch, tmp_path, baseline, rc):
    import json
    import sys
    from tools import regression
    golden = tmp_path / "expected.json"
    golden.write_text(json.dumps(baseline))
    monkeypatch.setattr(regression, "GOLDEN", golden)
    monkeypatch.setattr(regression, "PROBES", {"probe": lambda: 1})
    monkeypatch.setattr(sys, "argv", ["regression", "verify"])
    assert regression.main() == rc


@pytest.mark.parametrize("offered_kw", [0., 20., 100.])
def test_bes_carbon_protection_includes_existing_charge(offered_kw):
    cfg, env = make_env(2024)
    env.soc = cfg.bes_soc_ref - 50. * cfg.eta_ch * cfg.dt
    charge, discharge, diag = env.gsaom.project_bes(cfg.horizon - 1, offered_kw, 0.)
    assert discharge == 0. and charge >= 50. - 1e-8
    assert env._gsaom_bes_required_charge_kw == pytest.approx(50.)
    assert diag["BESGuardChargeAddKW"] == pytest.approx(max(0., 50. - offered_kw))
