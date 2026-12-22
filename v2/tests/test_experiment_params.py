"""实验参数与实验登记：Case 默认值、设备参数传递、场景族与登记表一致性。

只做纯单元级读取和少量 env.reset / 模型构造；不训练、不运行论文实验、不写出文件。
"""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from v2.analysis.figures import FIGURES, FIGURES_BY_CODE
from v2.config import Case, Config
from v2.env import CampusEnv
from v2.experiments import (
    BEHAVIOR_SEEDS,
    EXPERIMENTS,
    EXPERIMENTS_BY_KEY,
    METHOD_NAMES,
    METHOD_SPECS,
    METHODS,
    RUNNERS,
    SCENARIOS,
    _BEHAVIOR,
    _behavior_case,
    _case,
    _hvac_shift,
    _ready,
)
from v2.models.ev import FLEET, EVFleet, build_cohorts
from v2.models.hvac import HVACConfig, build_config

# 18 个实验 key 与 13 个场景族的登记规模
EXPERIMENT_KEYS = {
    "E1", "E2", "E3", "E4", "E5", "E6", "E6b", "A5", "A6b",
    "E8", "E7", "A4b", "E9", "A1", "A2", "A3", "A3b", "E10",
}
SCENARIO_COUNTS = {
    "generalization": 12,
    "perturbation": 23,
    "pressure": 21,
    "mechanism": 4,
    "resource": 7,
    "signal": 5,
    "design_space": 16,
    "queue_weights": 20,
    "hvac_bands": 4,
    "bes_sensitivity": 9,
    "ev_mix": 5,
    "ev_penetration": 4,
    "behavior": 61,
}

# 论文四车型：电池容量 / 充电功率 / 放电功率（私家车、出租车、公交车、物流车）
_TYPE_CAPACITY = (50.0, 60.0, 200.0, 80.0)
_TYPE_CHARGE = (7.0, 30.0, 60.0, 22.0)
_TYPE_DISCHARGE = (5.0, 20.0, 40.0, 15.0)


def _cohort_signature(cohorts):
    # 车队的可比数值签名，便于比较行为随机化结果
    return tuple(
        (c.arrival, c.departure, c.capacity, c.rating, c.initial, c.target,
         c.charge_power, c.discharge_power, c.soc_min, c.soc_max)
        for c in cohorts
    )


# =========================================================================
# 1. Case 默认值与 BES 容量缩放
# =========================================================================
def test_default_case_reproduces_the_paper_baseline():
    case = Case()
    assert (case.bes_capacity, case.bes_rating, case.bes_eta) == (1000.0, 300.0, 0.95)
    assert case.ev_counts == (120, 40, 20, 20)
    assert case.ev_target_delta == (0.0, 0.0, 0.0, 0.0)
    assert case.ev_v2g_scale == 1.0
    assert (case.hvac_band_scale, case.hvac_band_shift) == (1.0, 0.0)
    assert case.queue_weights == (1.0, 1.0, 1.0, 1.0)
    assert case.use_coordination and case.use_safety
    assert case.behavior_seed is None and case.behavior_scale == 0.0

    env = CampusEnv(Config(), case)
    obs = env.reset(2001)
    assert env.obs_size == len(obs) == 35
    bes = env.bes
    assert (bes.capacity, bes.rating) == (1000.0, 300.0)
    assert (bes.energy_min, bes.energy_max) == (150.0, 850.0)
    assert (bes.initial, bes.target, bes.energy) == (500.0, 500.0, 500.0)
    assert env.ev.cohorts == FLEET
    np.testing.assert_allclose(env.hvac.occupied, HVACConfig().occupied)
    np.testing.assert_allclose(env.hvac.vacant, HVACConfig().vacant)


@pytest.mark.parametrize("capacity, rating, energy_min, energy_max, initial", [
    (1000.0, 300.0, 150.0, 850.0, 500.0),
    (500.0, 150.0, 75.0, 425.0, 250.0),
    (1500.0, 450.0, 225.0, 1275.0, 750.0),
])
def test_bes_energy_limits_scale_with_capacity(capacity, rating, energy_min, energy_max,
                                               initial):
    env = CampusEnv(Config(), Case(bes_capacity=capacity, bes_rating=rating))
    env.reset(2001)
    bes = env.bes
    assert (bes.capacity, bes.rating) == (capacity, rating)
    assert (bes.energy_min, bes.energy_max, bes.initial, bes.target) == pytest.approx(
        (energy_min, energy_max, initial, initial))
    assert bes.energy == pytest.approx(initial)
    assert bes.feasible_bounds(0) == pytest.approx((-rating, 0.0, rating))
    assert bes.feasible_bounds(bes.horizon - 1) == pytest.approx((0.0, 0.0, 0.0))


# =========================================================================
# 2. build_cohorts：默认 FLEET、渗透率、V2G、目标 SOC 与行为随机化
# =========================================================================
def test_build_cohorts_defaults_reproduce_fleet():
    cohorts = build_cohorts()
    assert len(cohorts) == 3
    assert cohorts == FLEET
    EVFleet(Config().dt, Config().horizon, cohorts=cohorts)
    assert [c.arrival for c in cohorts] == [9, 10, 18]
    assert [c.departure for c in cohorts] == [17, 14, 24]
    assert [c.capacity for c in cohorts] == [6000.0, 6400.0, 1600.0]
    assert [c.charge_power for c in cohorts] == [840.0, 2400.0, 440.0]
    assert [c.discharge_power for c in cohorts] == [600.0, 1600.0, 300.0]
    assert [round(c.initial, 6) for c in cohorts] == [0.70, 0.6875, 0.60]
    assert [round(c.target, 6) for c in cohorts] == [0.80, 0.88125, 0.50]


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0, 1.25])
def test_ev_penetration_scenarios_scale_counts_into_cohorts(scale):
    matches = [item for item in SCENARIOS["ev_penetration"] if item.level == scale]
    assert len(matches) == 1
    counts = matches[0].case["ev_counts"]
    assert counts == tuple(int(round(n * scale)) for n in Case().ev_counts)

    cohorts = build_cohorts(counts=counts)
    groups = ((0,), (1, 2), (3,))
    for cohort, types in zip(cohorts, groups):
        assert cohort.capacity == pytest.approx(
            sum(counts[i] * _TYPE_CAPACITY[i] for i in types))
        assert cohort.charge_power == pytest.approx(
            sum(counts[i] * _TYPE_CHARGE[i] for i in types))
        assert cohort.discharge_power == pytest.approx(
            sum(counts[i] * _TYPE_DISCHARGE[i] for i in types))
    assert sum(c.capacity for c in cohorts) == pytest.approx(
        sum(counts[i] * _TYPE_CAPACITY[i] for i in range(4)))


@pytest.mark.parametrize("scale", [0.3, 0.5, 1.0])
def test_v2g_scale_only_scales_discharge_power(scale):
    cohorts = build_cohorts(v2g_scale=scale)
    for got, base in zip(cohorts, FLEET):
        assert (got.arrival, got.departure) == (base.arrival, base.departure)
        assert got.capacity == base.capacity and got.rating == base.rating
        assert got.initial == base.initial and got.target == base.target
        assert got.charge_power == base.charge_power
        assert got.discharge_power == pytest.approx(base.discharge_power * scale)


def test_target_delta_shifts_and_clamps_targets():
    base = build_cohorts()
    shifted = build_cohorts(target_delta=(0.10, 0.10, 0.10, 0.10))
    assert [c.target for c in shifted] == pytest.approx([0.90, 0.90, 0.60])
    assert [c.initial for c in shifted] == [c.initial for c in base]

    clamped = build_cohorts(target_delta=(0.20, 0.20, 0.20, 0.20))
    assert [c.target for c in clamped] == pytest.approx([0.95, 0.90, 0.70])

    logistic_only = build_cohorts(target_delta=(0.0, 0.0, 0.0, 0.20))
    assert [c.target for c in logistic_only] == pytest.approx([0.80, 0.88125, 0.70])
    for cohorts in (shifted, clamped, logistic_only):
        for cohort in cohorts:
            assert cohort.soc_min <= cohort.target <= cohort.soc_max


def test_behavior_seed_controls_randomization():
    baseline = build_cohorts()
    seeded = build_cohorts(behavior_seed=7, behavior_scale=0.35)
    assert seeded == build_cohorts(behavior_seed=7, behavior_scale=0.35)
    assert seeded != baseline
    assert build_cohorts(behavior_seed=7, behavior_scale=0.0) == FLEET
    assert build_cohorts(behavior_seed=None, behavior_scale=0.35) == FLEET

    other = build_cohorts(behavior_seed=8, behavior_scale=0.35)
    assert other != seeded and other != baseline
    assert _cohort_signature(other) != _cohort_signature(seeded)


@pytest.mark.parametrize("scale", [0.35, 1.0])
def test_behavior_cohorts_remain_valid_for_every_seed(scale):
    for seed in BEHAVIOR_SEEDS:
        cohorts = build_cohorts(behavior_seed=seed, behavior_scale=scale)
        fleet = EVFleet(Config().dt, Config().horizon, cohorts=cohorts)
        assert len(fleet.cohorts) == 3 and len(fleet.features(0)) == 9
        for cohort in cohorts:
            # 窗口平移后仍落在日界内，且落在 0.25 h 网格上（EVFleet 会先校验）
            assert 0.0 <= cohort.arrival < cohort.departure <= 24.0
            assert cohort.arrival % 0.25 == 0.0 and cohort.departure % 0.25 == 0.0
            assert cohort.soc_min <= cohort.initial <= cohort.soc_max
            assert cohort.soc_min <= cohort.target <= cohort.soc_max
            assert cohort.capacity > 0 and cohort.charge_power > 0
            assert cohort.discharge_power > 0


# =========================================================================
# 3. HVAC 舒适带：build_config 与 Case -> env.hvac 的传递
# =========================================================================
def test_build_config_defaults_to_hvac_config():
    default, base = build_config(), HVACConfig()
    for field in ("capacity", "cop", "time_constant", "conductance", "internal_gain",
                  "internal_work", "internal_off", "initial"):
        assert getattr(default, field) == getattr(base, field)
    # 宽度缩放 1.0 只引入浮点尾差，舒适带数值应与默认配置一致
    np.testing.assert_allclose(default.occupied, base.occupied)
    np.testing.assert_allclose(default.vacant, base.vacant)


@pytest.mark.parametrize("scale, shift", [
    (1.0, 0.0), (1.2, 0.0), (0.8, 0.5), (1.4, -0.4),
])
def test_build_config_scales_and_shifts_the_default_bands(scale, shift):
    base = HVACConfig()
    cfg = build_config(scale, shift)
    for field in ("capacity", "cop", "time_constant", "conductance", "internal_gain",
                  "internal_work", "internal_off", "initial"):
        assert getattr(cfg, field) == getattr(base, field)
    for before, after in ((base.occupied, cfg.occupied), (base.vacant, cfg.vacant)):
        for (low, high), (new_low, new_high) in zip(before, after):
            center = 0.5 * (low + high) + shift
            half = 0.5 * (high - low) * scale
            assert new_low == pytest.approx(center - half)
            assert new_high == pytest.approx(center + half)


@pytest.mark.parametrize("scale, shift", [
    (1.0, 0.0), (1.2, 0.0), (0.8, 0.5), (1.4, -0.4), (1.6, 0.2),
])
def test_case_hvac_band_reaches_the_environment(scale, shift):
    env = CampusEnv(Config(), Case(hvac_band_scale=scale, hvac_band_shift=shift))
    env.reset(2001)
    expected = build_config(scale, shift)
    assert env.hvac_cfg == expected
    np.testing.assert_allclose(env.hvac.occupied, expected.occupied)
    np.testing.assert_allclose(env.hvac.vacant, expected.vacant)

    hours = np.arange(env.cfg.horizon) * env.cfg.dt
    work = (hours >= 8) & (hours < 18)
    assert work[32] and not work[31] and not work[72]     # 08:00 起工作，18:00 起非工作
    work_low = min(low for low, _ in expected.occupied)
    work_high = max(high for _, high in expected.occupied)
    off_low = min(low for low, _ in expected.vacant)
    off_high = max(high for _, high in expected.vacant)
    np.testing.assert_allclose(
        env.hvac.band[work], np.tile((work_low, work_high), (int(work.sum()), 1)))
    np.testing.assert_allclose(
        env.hvac.band[~work], np.tile((off_low, off_high), (int((~work).sum()), 1)))


# =========================================================================
# 4. 实验登记表、场景族与图/表交叉引用
# =========================================================================
def test_experiment_registry_has_the_18_expected_keys():
    keys = tuple(exp.key for exp in EXPERIMENTS)
    assert len(keys) == len(set(keys)) == 18
    assert set(keys) == EXPERIMENT_KEYS
    assert set(EXPERIMENTS_BY_KEY) == EXPERIMENT_KEYS
    assert set(RUNNERS) == EXPERIMENT_KEYS
    position = {key: index for index, key in enumerate(keys)}
    for exp in EXPERIMENTS:
        assert EXPERIMENTS_BY_KEY[exp.key] is exp
        for dep in exp.depends:
            assert dep in EXPERIMENTS_BY_KEY
            assert position[dep] < position[exp.key], (dep, exp.key)


def test_method_registry_contains_the_six_methods():
    assert len(METHODS) == len(METHOD_NAMES) == 6
    assert METHOD_NAMES == ("RPCD-LyDDPG", "DDPG", "TD3", "SAC", "Rule", "MPC")
    assert tuple(name for name, _, _ in METHODS) == METHOD_NAMES
    assert len(set(METHOD_NAMES)) == 6
    assert set(METHOD_SPECS) == set(METHOD_NAMES)
    assert dict(Counter(kind for _, _, kind in METHODS)) == {"learned": 4, "policy": 2}
    assert all(METHOD_SPECS[name].name == name for name in METHOD_NAMES)


@pytest.mark.parametrize("family, count", list(SCENARIO_COUNTS.items()))
def test_scenario_family_sizes(family, count):
    assert len(SCENARIOS[family]) == count


def test_scenario_registry_and_case_overrides_are_valid():
    assert set(SCENARIOS) == set(SCENARIO_COUNTS)
    for family, items in SCENARIOS.items():
        pairs = [(item.name, item.level) for item in items]
        assert len(pairs) == len(set(pairs)), family
        for item in items:
            assert isinstance(item.case, dict) and isinstance(item.cfg, dict)
            _case(**item.case)          # 未知 Case 字段会在此报错


def test_case_helper_rejects_unknown_fields():
    assert _case() == {}
    assert _case(bes_capacity=500.0, ev_counts=(1, 2, 3, 4)) == {
        "bes_capacity": 500.0, "ev_counts": (1, 2, 3, 4)}
    with pytest.raises(ValueError, match="no_such"):
        _case(no_such=1)
    with pytest.raises(ValueError, match="typo"):
        _case(bes_capacity=500.0, typo=1)


def test_behavior_scenarios_randomize_only_their_groups():
    items = SCENARIOS["behavior"]
    assert items is _BEHAVIOR
    assert len(items) == 1 + 3 * len(BEHAVIOR_SEEDS) == 61
    deterministic = items[0]
    assert deterministic.name == "deterministic" and deterministic.level == 0
    assert deterministic.case == {"behavior_seed": None, "behavior_scale": 0.0}

    for group in ("EV", "HVAC", "joint"):
        group_items = [item for item in items if item.name == group]
        assert len(group_items) == 20
        assert tuple(item.level for item in group_items) == BEHAVIOR_SEEDS
        for item in group_items:
            case = item.case
            assert case == _behavior_case(group, item.level)
            if group in ("EV", "joint"):        # EV 随机只在 EV / joint
                assert case.get("behavior_seed") == item.level
                assert case.get("behavior_scale", 0.0) > 0.0
            else:
                assert "behavior_seed" not in case
                assert "behavior_scale" not in case
            if group in ("HVAC", "joint"):      # HVAC 平移只在 HVAC / joint
                assert case["hvac_band_shift"] == pytest.approx(_hvac_shift(item.level))
                assert abs(case["hvac_band_shift"]) <= 0.6
            else:
                assert "hvac_band_shift" not in case
            assert set(case) <= {"behavior_seed", "behavior_scale", "hvac_band_shift"}


def test_static_consistency_of_experiments_and_figures():
    methods = set(METHOD_NAMES)
    tables = {table for exp in EXPERIMENTS for table in exp.tables}
    assert tables
    for exp in EXPERIMENTS:
        assert exp.methods and set(exp.methods) <= methods, exp.key
        assert exp.seeds and exp.episodes > 0, exp.key
        assert exp.tables and exp.figures, exp.key
        for code in exp.figures:
            assert code in FIGURES_BY_CODE, (exp.key, code)

    for spec in FIGURES:
        assert spec.tables, spec.code
        assert set(spec.tables) <= tables, spec.code
        assert spec.experiments, spec.code
        for key in spec.experiments:
            assert key in EXPERIMENTS_BY_KEY, (spec.code, key)
        produced = {table for key in spec.experiments
                    for table in EXPERIMENTS_BY_KEY[key].tables}
        assert set(spec.tables) <= produced, spec.code

    figure_codes = {code for exp in EXPERIMENTS for code in exp.figures}
    assert figure_codes == set(FIGURES_BY_CODE)


# =========================================================================
# 5. 敏感性 / 压力场景的参数映射
# =========================================================================
def test_bes_sensitivity_cases_match_their_levels():
    items = SCENARIOS["bes_sensitivity"]
    capacity = [item for item in items if item.name == "capacity"]
    efficiency = [item for item in items if item.name == "efficiency"]
    assert [item.level for item in capacity] == [0.5, 0.75, 1.0, 1.25, 1.5]
    assert [item.level for item in efficiency] == [0.88, 0.92, 0.95, 0.98]
    for item in capacity:
        assert item.case["bes_capacity"] == pytest.approx(1000.0 * item.level)
        assert item.case["bes_rating"] == pytest.approx(300.0 * item.level)
    for item in efficiency:
        assert item.case["bes_eta"] ** 2 == pytest.approx(item.level)


def test_hvac_band_and_queue_weight_scenarios_encode_their_levels():
    bands = SCENARIOS["hvac_bands"]
    assert [item.level for item in bands] == [1.0, 1.2, 1.4, 1.6]
    for item in bands:
        assert item.case["hvac_band_scale"] == pytest.approx(item.level)
    assert bands[0].case.get("hvac_band_shift", 0.0) == pytest.approx(0.0)

    weights = SCENARIOS["queue_weights"]
    assert len(weights) == 20
    order = ("hvac", "bes", "ev", "carbon")
    for item in weights:
        family = item.name[len("queue_"):]
        index = order.index(family)
        assert item.level in (0.6, 0.8, 1.0, 1.2, 1.4)
        values = item.case["queue_weights"]
        assert len(values) == 4
        assert values[index] == pytest.approx(item.level)
        assert all(value == 1.0 for i, value in enumerate(values) if i != index)


def test_pressure_scenarios_cover_all_four_constraint_families():
    items = SCENARIOS["pressure"]
    assert dict(Counter(item.name for item in items)) == {
        "carbon_quota": 6, "ev_target": 5, "bes_reference": 5, "comfort_band": 5}
    by_name = {}
    for item in items:
        by_name.setdefault(item.name, []).append(item)

    assert [item.level for item in by_name["carbon_quota"]] == [
        0.5, 0.7, 0.85, 1.0, 1.15, 1.3]
    for item in by_name["carbon_quota"]:
        assert item.cfg["quota"] == pytest.approx(Config().quota * item.level)

    assert [item.level for item in by_name["ev_target"]] == [0.0, 0.05, 0.10, 0.20, 0.30]
    for item in by_name["ev_target"]:
        assert item.case["ev_target_delta"] == pytest.approx((item.level,) * 4)

    assert [item.level for item in by_name["bes_reference"]] == [
        0.5, 0.75, 1.0, 1.25, 1.5]
    for item in by_name["bes_reference"]:
        assert item.case["bes_capacity"] == pytest.approx(1000.0 * item.level)
        assert item.case["bes_rating"] == pytest.approx(300.0 * item.level)

    assert [item.level for item in by_name["comfort_band"]] == [1.0, 0.9, 0.8, 0.7, 0.6]
    for item in by_name["comfort_band"]:
        assert item.case["hvac_band_scale"] == pytest.approx(item.level)


def test_ready_requires_dependency_fingerprint_to_match(tmp_path, monkeypatch):
    """依赖表换了规格后，依赖它的实验不能被旧 manifest 跳过。"""
    from v2.analysis import paths

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path)
    (tmp_path / "pressure.csv").write_text("", encoding="utf-8")
    (tmp_path / "carbon_policy.csv").write_text("", encoding="utf-8")
    dep = SimpleNamespace(key="E5", tables=("pressure",), fingerprint=lambda: "dep-new")
    exp = SimpleNamespace(key="A6b", depends=("E5",), tables=("carbon_policy",),
                          fingerprint=lambda: "ab")
    effective = {"E5": dep}
    manifest = {"E5": {"fingerprint": "dep-old"}, "A6b": {"fingerprint": "ab"}}
    assert not _ready(exp, manifest, effective)
    manifest["E5"]["fingerprint"] = "dep-new"
    assert _ready(exp, manifest, effective)
