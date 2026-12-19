"""标定自检：论文参数 -> V2 参数、碳阶梯结算、HVAC 等价与设备边界不变量。

本文件只做单元级/单步级验证与一次 rollouts 的有限性/可行性检查，不运行训练或论文实验。
数值来源：parkies/model/config/plant.py、specs/ev.py、parkies/model/resources/{hvac,mobility}.py。
"""
import numpy as np
import pytest

from v2.config import Config
from v2.env import CampusEnv
from v2.evaluate import rollout
from v2.models.bes import BES
from v2.models.ev import FLEET, EVFleet
from v2.models.grid import carbon_bill, settle
from v2.models.hvac import HVAC, HVACConfig

# 论文 BuildingConfig / HVACConfig 原始标定值（簇 0..2）
THERMAL_A = (0.90, 0.88, 0.91)
THERMAL_B = (0.032, 0.030, 0.034)
INTERNAL_B = (0.012, 0.015, 0.010)
P_MAX = (85.0, 95.0, 75.0)
TEMP_INIT = (25.2, 25.6, 24.9)


def test_config_matches_paper_calibration():
    c = Config()
    assert c.dt == .25 and c.horizon == 96
    assert c.grid_limit == 2200.0          # grid_contract_cap
    assert c.quota == 12000.0              # carbon_daily_quota
    assert c.cost_scale == 120.0           # carbon_cost_scale
    assert (c.carbon_l1, c.carbon_l2) == (2000.0, 5000.0)
    assert (c.carbon_lambda1, c.carbon_lambda2, c.carbon_lambda3) == (40.0, 80.0, 150.0)
    assert c.carbon_price == pytest.approx(0.04)   # 第一档兼容读法，元/kg
    with pytest.raises(ValueError):
        Config(dt=1.0)
    with pytest.raises(ValueError):
        Config(carbon_l1=6000.0, carbon_l2=5000.0)
    with pytest.raises(ValueError):
        Config(carbon_lambda2=30.0, carbon_lambda3=20.0)


@pytest.mark.parametrize("excess, expected", [
    (0.0, 0.0),
    (1000.0, 40.0),
    (2000.0, 80.0),
    (5000.0, 320.0),
    (6000.0, 470.0),   # 论文修订清单：excess=6000 kg -> 470 元
    (12000.0, 1370.0),
])
def test_carbon_ladder_bill_follows_the_paper_tiers(excess, expected):
    assert carbon_bill(excess, Config()) == pytest.approx(expected)


def test_carbon_bill_is_continuous_and_piecewise_linear():
    c = Config()
    edges = np.array([0., c.carbon_l1, c.carbon_l2])
    for point in edges:
        left = carbon_bill(point - 1e-7, c)
        right = carbon_bill(point + 1e-7, c)
        assert left == pytest.approx(right, abs=1e-5)
    # 斜率 0 -> 0.04 -> 0.08 -> 0.15 元/kg
    assert carbon_bill(1000., c) - carbon_bill(0., c) == pytest.approx(40.)
    assert carbon_bill(3000., c) - carbon_bill(2000., c) == pytest.approx(80.)
    assert carbon_bill(6000., c) - carbon_bill(5000., c) == pytest.approx(150.)


def test_settle_charges_only_the_incremental_excess_without_double_counting():
    c = Config()
    # net=4000 kW, mu=1 kg/kWh, dt=0.25 h -> 每步 1000 kg。
    total = 0.
    cumulative = 0.
    for _ in range(20):                       # 全天 20000 kg，超配额 8000 kg
        info = settle(c, 4000., (0., 0., 0.), 0., 1., cumulative, 0.)
        total += info["carbon_cost"]
        cumulative += info["emission"]
    assert cumulative == pytest.approx(20000.)
    assert total == pytest.approx(carbon_bill(8000., c))
    assert total == pytest.approx(770.)        # 80 + 240 + 450 元
    # 配额内不收取碳费
    inside = settle(c, 4000., (0., 0., 0.), 0., 1., 11000., 0.)
    assert inside["carbon_excess"] == 0. and inside["carbon_cost"] == 0.
    # 跨档时只补差额：从超额 4900 -> 5100
    step = settle(c, 800., (0., 0., 0.), 0., 1., 12000. + 4900., 0.)
    assert step["carbon_cost"] == pytest.approx(carbon_bill(5100., c) - carbon_bill(4900., c))


def test_bes_defaults_match_paper_and_stay_inside_soc_band():
    bes = BES(.25, 96)
    assert (bes.capacity, bes.rating, bes.eta) == (1000., 300., .95)
    assert (bes.energy_min, bes.energy_max) == (150., 850.)
    assert (bes.energy, bes.target) == (500., 500.)
    assert bes.bounds(0) == pytest.approx((-300., 0., 300.))
    for mode in ("min", "neutral", "max"):
        store = BES(.25, 96)
        for t in range(store.horizon):
            lo, mid, hi = store.bounds(t)
            assert lo <= mid <= hi
            assert -300. - 1e-9 <= lo and hi <= 300. + 1e-9
            power = {"min": lo, "neutral": mid, "max": hi}[mode]
            assert store.step(t, power) == pytest.approx(0., abs=1e-8)
            assert 150. - 1e-7 <= store.energy <= 850. + 1e-7


def test_ev_fleet_matches_paper_specs_and_connection_windows():
    ev = EVFleet(.25, 96)
    assert ev.eta == .92                    # ev_eta_ch = ev_eta_dis
    assert len(ev.cohorts) == 3             # 观测固定 3 组（baselines.OBS_SIZE=35）
    # 论文四车型：容量 6000/2400/4000/1600 kWh，充 840/1200/1200/440 kW，
    # 放 600/800/800/300 kW；taxi 与 bus 合并为第 2 组。
    assert sum(c.capacity for c in ev.cohorts) == pytest.approx(120 * 50 + 40 * 60 + 20 * 200 + 20 * 80)
    assert sum(c.charge_power for c in ev.cohorts) == pytest.approx(120 * 7 + 40 * 30 + 20 * 60 + 20 * 22)
    assert sum(c.discharge_power for c in ev.cohorts) == pytest.approx(120 * 5 + 40 * 20 + 20 * 40 + 20 * 15)
    assert sum(c.initial * c.capacity for c in ev.cohorts) == pytest.approx(
        120 * 50 * .70 + 40 * 60 * .50 + 20 * 200 * .80 + 20 * 80 * .60)
    assert sum(c.target * c.capacity for c in ev.cohorts) == pytest.approx(
        120 * 50 * .80 + 40 * 60 * .85 + 20 * 200 * .90 + 20 * 80 * .50)
    assert [(c.arrival, c.departure) for c in FLEET] == [(9, 17), (10, 14), (18, 24)]
    assert [(c.charge_power, c.discharge_power) for c in FLEET] == [
        (840., 600.), (2400., 1600.), (440., 300.)]
    assert [round(c.initial, 6) for c in FLEET] == [.70, .6875, .60]
    assert [round(c.target, 6) for c in FLEET] == [.80, .88125, .50]


def test_ev_bounds_respect_directional_ratings_and_meet_departure_targets():
    ev = EVFleet(.25, 96)
    # 三个接入窗口都从 9 时之后开始：日内前段不接入。
    assert ev.bounds(0) == (0., 0., 0.)
    max_charge = sum(c.charge_power for c in ev.cohorts)
    max_discharge = sum(c.discharge_power for c in ev.cohorts)
    for t in range(ev.horizon):
        lo, mid, hi = ev.bounds(t)
        assert np.isfinite([lo, mid, hi]).all() and lo <= mid <= hi
        assert -max_discharge - 1e-9 <= lo and hi <= max_charge + 1e-9
    for mode in ("min", "neutral", "max"):
        fleet = EVFleet(.25, 96)
        for t in range(fleet.horizon):
            lo, mid, hi = fleet.bounds(t)
            power = {"min": lo, "neutral": mid, "max": hi}[mode]
            assert fleet.step(t, power) == pytest.approx(0., abs=1e-8)
        for i, c in enumerate(fleet.cohorts):
            assert fleet.energy[i] >= c.target * c.capacity - 1e-6


@pytest.mark.parametrize("dt", [.25, 1.0])
def test_hvac_parameters_match_paper_constants(dt):
    hours = np.arange(0., 24., dt)
    h = HVAC(dt, np.full(len(hours), 30.), HVACConfig())
    a = np.asarray(THERMAL_A)
    hb = np.asarray(THERMAL_B)
    ib = np.asarray(INTERNAL_B)
    gain = (1 - a ** dt) / (1 - a)
    np.testing.assert_allclose(h.a, a ** dt, rtol=0, atol=1e-15)
    np.testing.assert_allclose(h.b, gain * hb, rtol=0, atol=1e-15)
    np.testing.assert_allclose(h.internal_gain, gain * ib, rtol=0, atol=1e-15)
    np.testing.assert_allclose(h.capacity, P_MAX)
    np.testing.assert_allclose(h.temp, TEMP_INIT)
    np.testing.assert_allclose(h.occupied, [(23.0, 26.0), (22.8, 25.8), (23.0, 26.2)])
    np.testing.assert_allclose(h.vacant, [(21.5, 28.0)] * 3)


def _paper_thermal_trajectory(dt, outdoor, initial, power_by_cluster):
    """论文热模型逐楼群轨迹：free_temperature + chi * hvac_b_step * P，chi=-1。"""
    a = np.asarray(THERMAL_A)[None, :]
    hb = np.asarray(THERMAL_B)[None, :]
    ib = np.asarray(INTERNAL_B)[None, :]
    a_dt = a ** dt
    gain = (1 - a_dt) / (1 - a)
    b_int = gain * ib
    b_h = gain * hb
    hours = np.arange(len(outdoor)) * dt
    internal = np.where((hours >= 8) & (hours < 18), 1.0, 0.25)
    temp = np.asarray(initial, dtype=float)[None, :].copy()
    traj = []
    for t in range(len(outdoor)):
        temp = (a_dt * temp + (1 - a_dt) * outdoor[t] + b_int * internal[t]
                - b_h * power_by_cluster[t])
        traj.append(temp[0].copy())
    return np.asarray(traj)


@pytest.mark.parametrize("dt", [.25, 1.0])
def test_hvac_trajectory_matches_paper_model(dt):
    hours = np.arange(0., 24., dt)
    outdoor = 29 + 7 * np.cos((hours - 15) * np.pi / 12)
    h = HVAC(dt, outdoor, HVACConfig())
    v2_traj, powers = [], []
    for t in range(len(hours)):
        lo, neutral, hi = h._limits(t)
        alpha = .8 * np.sin(2 * np.pi * (t + 1) / len(hours))
        room = hi - neutral if alpha >= 0 else neutral - lo
        p = neutral + alpha * room
        powers.append(p.copy())
        h.step(t, float(p.sum()))       # step 按同一 alpha 还原三楼群各自功率
        v2_traj.append(h.temp.copy())
    paper_traj = _paper_thermal_trajectory(dt, outdoor, TEMP_INIT, np.asarray(powers))
    deviation = float(np.max(np.abs(np.asarray(v2_traj) - paper_traj)))
    assert deviation < 1e-9, deviation


def test_one_neutral_rollout_is_finite_and_feasible():
    env = CampusEnv(Config())
    row = rollout(env, lambda obs: np.zeros(3), 2001)
    assert np.isfinite(row["cost"])
    assert row["comfort"] < 1e-6 and row["bes_gap"] < 1e-6 and row["ev_gap"] < 1e-6
    assert row["grid_excess"] < 1e-6 and row["carbon_excess"] < 1e-6
    assert row["safe"]


def test_default_models_are_used_by_the_environment():
    env = CampusEnv(Config())
    env.reset(2001)
    assert env.cfg.grid_limit == 2200.0 and env.cfg.quota == 12000.0
    assert env.bes.capacity == 1000.0 and env.bes.rating == 300.0
    assert env.bes.energy_min == 150.0 and env.bes.energy_max == 850.0
    assert env.ev.eta == .92 and len(env.ev.cohorts) == 3
    assert len(env.hvac.capacity) == 3 and env.obs_size == 35
