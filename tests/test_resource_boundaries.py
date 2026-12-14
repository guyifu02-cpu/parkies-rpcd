"""分域配置、无环境资源计算与稳定的调度顺序。"""

import ast
from copy import copy
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from parkies.core.constraint_spec import measure_comfort, step_comfort_violation
from parkies.framework.setup import make_cfg, make_env
from parkies.model.config import (
    BESConfig,
    BuildingConfig,
    CampusConfig,
    DOMAINS,
    EVConfig,
    FIELD_DOMAIN,
    HVACConfig,
)
from parkies.model.config.meta import all_fields
from parkies.model.coordination.marginal import allocate
from parkies.model.coordination.marginal import resource_budgets, CandidateCollector
from parkies.model.coordination.ev_bids import add_candidates
from parkies.model.resources import bes, ev, hvac
from parkies.model.resources.ev_state import MobilityProfile, RecoveryWindow, VehicleState, project_ratio
from tools import check_phase_flow as flow


def test_domain_fields_have_one_owner_and_legacy_writes_share_storage():
    template = EVConfig(ev_enabled=True, ev_critical_window=3.0)
    cfg = CampusConfig(ev=template)
    assert len(fields(cfg)) == len(DOMAINS) == 10
    assert set(cfg.flat_values()) == set(FIELD_DOMAIN) == set(all_fields())
    for field, domain in FIELD_DOMAIN.items():
        assert getattr(cfg, field) is getattr(getattr(cfg, domain), field)
    cfg.ev.ev_critical_window = 2.0
    assert cfg.ev_critical_window == 2.0
    cfg.ev_critical_window = 1.0
    assert cfg.ev.ev_critical_window == 1.0
    assert template.ev_critical_window == 3.0
    other = copy(cfg)
    other.ev.ev_critical_window = 4.0
    assert cfg.ev_critical_window == 1.0
    assert cfg.hvac.hvac_b is other.hvac.hvac_b


def test_override_protocol_independent_of_spelling():
    a = make_cfg(7, overrides={"building": {"n_buildings": 12}, "ev": {"ev_enabled": False}},
                 allow_constant_overrides=True)
    b = make_cfg(7, overrides={"n_buildings": 12, "ev_enabled": False},
                 allow_constant_overrides=True)
    assert a.action_dim == b.action_dim == 4
    np.testing.assert_array_equal(a.hvac.hvac_b, b.hvac_b)
    assert len(a.hvac.hvac_b) == 12
    for overrides in (
        {"ev": {"n_buildings": 10}},
        {"experiment": {"action_dim": 17}},
        {"ev": {"ev_enabled": True}, "ev_enabled": False},
        {"ev_enabled": False, "ev": {"ev_enabled": True}},
        {"ev": {"ev_critical_window": 18.0}},
    ):
        with pytest.raises(ValueError):
            make_cfg(7, overrides=overrides)


def test_ev_state_without_campus_distinguishes_trip_and_departure():
    v = VehicleState(0, "test", 100.0, 20.0, 10.0, 30.0, 10.0, 60.0, 95.0)
    cfg = EVConfig(ev_enabled=True, ev_recover_headroom_util=1.0)
    window = RecoveryWindow(1.0, 0.9, np.array([40.0, 0.0, 20.0]), np.array([10.0, 0.0, 20.0]))
    available = np.array([True, True, False, True])
    drive = np.array([3.0, 1.0, 0.0, 2.0])
    before = ev.EVController.compute_state(v, MobilityProfile(available, drive), window, cfg)
    after = ev.EVController.compute_state(v, MobilityProfile(available, drive, True), window, cfg)
    assert before.future_recover == 22.5
    # 离站前可恢复能量只取当前窗口、按共享电网余量折算，并扣 recover_margin(0.5 kWh)。
    assert before.deadline_recover == pytest.approx(4.0)
    assert before.future_drive == 6.0 and after.future_drive == 3.0
    assert before.target == 64.0 and after.target == 61.0
    assert before.need == pytest.approx(34.0)
    assert before.deadline_deficit == pytest.approx(30.0)
    assert before.laxity == pytest.approx(before.deadline_recover - before.need)
    assert before.recoverability_pressure == pytest.approx(before.deadline_deficit / before.cap)
    assert before.v2g_safe_floor == pytest.approx(60.0)
    assert before.v2g_margin == 0.0
    assert project_ratio(before, -1.0, "full", cfg, 1.0, 0.9, 0.9) == pytest.approx(1.0)
    cfg.ev_grid_headroom_recover = False
    free = ev.EVController.compute_state(v, MobilityProfile(available, drive), RecoveryWindow(1.0, 0.9), cfg)
    assert free.future_recover == 36.0
    assert free.deadline_recover == pytest.approx(17.5)
    # 总开关关闭时只保护物理下限，这是原始基线协议。
    baseline_cfg = EVConfig(ev_enabled=True, ev_deadline_recoverability_guard=False)
    baseline = ev.EVController.compute_state(v, MobilityProfile(available, drive), window, baseline_cfg)
    assert baseline.v2g_safe_floor == pytest.approx(13.0)
    assert baseline.deadline_deficit == 0.0
    assert baseline.urgent_kw == 0.0
    assert baseline.need == pytest.approx(34.0)


def test_recovery_forecast_is_shared_only_inside_one_snapshot(monkeypatch):
    cfg, env = make_env(2024)
    env.ev_avail[:] = True
    calls = []

    def predict(env, t):
        calls.append(t)
        return 400.0

    monkeypatch.setattr(ev, "_ev_grid_headroom", predict)
    initial = env.ev_ctrl.all_states(env, 0)
    assert len(initial) > 1
    assert calls == list(range(1, cfg.horizon))
    env.soc_ev[0] += 1.0
    env.ev_avail[:, 1] = False
    calls.clear()
    updated = env.ev_ctrl.all_states(env, 0, after_step=True)
    assert calls == list(range(2, cfg.horizon))
    assert updated[0].soc == initial[0].soc + 1.0
    # 下一时段已离站：本次离站前的可恢复窗口为空，不再计离站后的再接入。
    assert updated[0].deadline_recover == 0.0


def test_bes_transition_and_terminal_band_without_campus():
    cfg = BESConfig(eta_ch=0.8, eta_dis=0.9)
    assert bes.recovery_limits(cfg, 460.0, 0, 1.0) == (500.0, 0.0, 50.0)
    clipped, deviation = bes.transition(cfg, 840.0, 50.0, 0.0, 1.0)
    assert clipped == cfg.bes_soc_max
    assert deviation == 380.0


@pytest.mark.parametrize("cooling, outdoor", [(True, 32.0), (False, 16.0)])
def test_hvac_thermal_sign_and_comfort_without_campus(cooling, outdoor):
    building = BuildingConfig(thermal_a=(0.5,), internal_gain_b=(0.0,))
    hvac_cfg = HVACConfig(hvac_b=(0.1,), hvac_p_max=(100.0,))
    pred = hvac.free_temperature(building, np.array([24.0]), outdoor, np.array([0.0]))
    lo, hi = hvac.comfort_ratio_bounds(hvac_cfg, cooling, pred, np.array([22.0]), np.array([26.0]))
    np.testing.assert_allclose([lo, hi], [[0.2], [0.6]])
    phase, lower, upper = hvac.adjusted_comfort_band(hvac_cfg, cooling, 0.2, 22.0, 26.0)
    assert phase == "precool"
    assert (lower, upper) == ((21.2, 26.0) if cooling else (22.0, 26.8))


def test_comfort_total_uses_same_per_building_measure():
    cfg = CampusConfig()
    temp = cfg.temp_init + 4.0
    assert measure_comfort(temp, cfg) == step_comfort_violation(temp, cfg.temp_min_work, cfg.temp_max_work).sum()


def test_same_value_first_direction_wins_without_double_spending():
    cfg = CampusConfig()
    states = [SimpleNamespace(available=True, p_ch=10.0, p_dis=10.0)]
    candidates = [dict(kind="ev", idx=0, dir=d, pmax=5.0, priority=1.0, group=d) for d in ("dis", "ch")]
    diag = dict(coord_ev_v2g_kw=0.0, EV_V2GBudgetUsed=0.0, mv_discharge_kw=0.0)
    _, _, _, actions, net, left, _ = allocate(
        candidates,
        env=None,
        cfg=cfg,
        envlp=None,
        ev_states=states,
        t=0,
        hp=np.zeros(1),
        bc=0.0,
        bd=0.0,
        ev_actions=[0.0],
        ch=np.zeros(1),
        dis=np.zeros(1),
        must=np.zeros(1),
        p_net=50.0,
        group_left={"ch": 10.0, "dis": 10.0},
        diag=diag,
    )
    assert actions == [-0.5] and net == 45.0
    assert left == {"ch": 10.0, "dis": 5.0}


def test_v2g_budget_has_no_floor_and_respects_ablation():
    cfg = CampusConfig()
    envlp = SimpleNamespace(hvac_ch_max_by_building=[0], hvac_dis_max_by_building=[0],
                            bes_ch_max=0, bes_dis_max=0, ev_flex_ch_max=50, ev_dis_max=40)
    assert resource_budgets(cfg, {}, envlp)["ev_v2g"] == 0
    assert resource_budgets(cfg, {"ev_v2g": .25}, envlp)["ev_v2g"] == 10
    cfg.exp_v2g_enabled = False
    assert resource_budgets(cfg, {"ev_v2g": 1}, envlp)["ev_v2g"] == 0


def test_v2g_prioritizes_slack_and_protects_mandatory_charging():
    states = [SimpleNamespace(available=True, cap=100, v2g_margin=v, need=0.0) for v in (10, 40, 50)]
    envelope = SimpleNamespace(ev_flex_ch_max=30, ev_dis_max=30, ev_flex_ch_max_by_type=[10]*3,
                               ev_dis_max_by_type=[10]*3)
    candidates = CandidateCollector()
    add_candidates(candidates, envelope, {"ev_flex": 0., "ev_v2g": 6.}, states, [0, 0, 1])
    ranked = sorted(candidates.items, key=lambda c: -c["priority"])
    assert [c["idx"] for c in ranked] == [1, 0]
    assert all(c["pmax"] == 6 and c["dir"] == "dis" for c in ranked)


def test_phase_checker_tracks_extracted_functions_and_consumption():
    phases, writes, reads = flow.analyze(ast.parse(flow.TARGET.read_text(encoding="utf-8")))
    assert len(phases) == 13
    assert "res.soc_new" in writes[3] and "costs.reward" in writes[12]
    assert "audit.coord_diag" in reads[13]
    assert not set.union(*writes.values()) - set.union(*reads.values())


def test_recovery_guard_preserves_full_and_lite_epsilon():
    cfg = BESConfig(eta_ch=1.0)
    soc = cfg.bes_soc_ref - 5e-10
    full = bes.guard_recovery(cfg, soc, 0, 1.0, "full", -1.0, 0.0, 100.0)
    lite = bes.guard_recovery(cfg, soc, 0, 1.0, "lite", -1.0, 0.0, 100.0)
    assert 0.0 < full[0] == full[-1] < 1e-9
    assert lite[0] == lite[1] == full[1] == 0.0
    assert full[2:] == lite[2:]


def test_schedule_uses_half_open_hours_and_temperature_margin():
    cfg = HVACConfig()
    band = ([23.0], [26.0])
    assert hvac.operating_schedule(cfg, 7, 0, 18.0, -1.0, *band) == (True, False, 0.15)
    assert hvac.operating_schedule(cfg, 8, 1, 18.0, -1.0, *band) == (True, True, 0.0)
    assert hvac.operating_schedule(cfg, 8, 1, 32.0, -1.0, *band) == (True, True, 0.13)
    assert hvac.operating_schedule(cfg, 8, 1, 32.0, 1.0, *band) == (True, True, 0.0)


def test_deprecated_multiplier_does_not_silently_act_like_a_tunable_weight():
    with pytest.raises(ValueError, match="ev_price_signal_mult"):
        make_cfg(7, overrides={"ev_price_signal_mult": 3.0})


def test_duplicate_groups_keep_distinct_experiment_labels():
    from parkies.framework.grid import Case
    from tools.find_duplicate_specs import duplicates, overrides_of

    cases = [Case("base"), Case("repeat", {"config": "label"}), Case("no-guard", flags={"safety": False})]
    assert duplicates(cases, lambda i, case: overrides_of(case)) == [["base", "repeat"]]
