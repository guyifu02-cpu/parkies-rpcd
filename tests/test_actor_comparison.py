"""学习预算贡献验证的场景隔离、配对和指标契约。"""
import csv

import numpy as np
import pytest

from parkies.framework.checkpoint import validate_agent_v72
from tools import verify_actor as protocol


def test_disjoint_scenes_and_candidate_budget():
    scenes = (protocol.TRAIN_SCENE, *protocol.VALIDATION, *protocol.TEST)
    assert len(scenes) == len(set(scenes)) == 14
    for seed in scenes:
        case = protocol.scene(seed)
        assert case["scenario_seed"] == seed and case["horizon"] == 24 and case["dt"] == 1.
    actions = np.array(list(protocol.fixed_candidates()))
    assert len(np.unique(actions, axis=0)) == protocol.EPISODES // protocol.EVAL_MAIN == 30
    assert actions.shape == (30, 6) and np.all((actions >= 0) & (actions <= 1))
    assert np.any((actions == .5).all(axis=1)) and np.any((actions == 0).all(axis=1))
    with pytest.raises(ValueError, match="distinct"):
        validate_agent_v72(None, 42, True, True, validation_scenes=(1, 1, 2))


def test_aggregate_pairs_by_day_not_input_order(tmp_path):
    rows = []
    for name, seeds in (("zero", [""]), ("fixed", [""]), ("learned", protocol.SEEDS_FIVE)):
        for seed in seeds:
            for day in protocol.TEST:
                rows.append(dict(policy=name, scenario=day, train_seed=seed,
                                 **dict.fromkeys(protocol.METRICS, day + (name == "learned"))))
    np.random.default_rng(12).shuffle(rows)
    protocol.summarize(tmp_path, rows)
    with (tmp_path / "paired.csv").open(encoding="utf-8-sig") as f:
        results = list(csv.DictReader(f))
    assert len(results) == 2 * len(protocol.METRICS)
    for row in results:
        assert float(row["lower95"]) == float(row["difference"]) == float(row["upper95"]) == 1
        assert int(row["higher_count"]) == 50
    with pytest.raises(ValueError):
        protocol.summarize(tmp_path, rows[:-1] + [rows[0]])


def test_validation_scores_each_day_before_averaging():
    days = [dict(CarbonQuota=100., CarbonExcess=excess, CO2=100. + excess) for excess in (-20., 0., 20.)]
    result = protocol.validation_summary(days)
    assert result["CarbonExcess"] == 0.
    assert result["CheckpointOverallFeasible"] == pytest.approx(2 / 3)


def test_fixed_selection_never_reads_test_days(monkeypatch, tmp_path):
    seen = []

    def evaluate(policy, day):
        seen.append(day)
        return dict(NetCost=float(np.linalg.norm(policy(None) - .5)), CO2=10., CarbonQuota=100.)

    monkeypatch.setattr(protocol, "evaluate", evaluate)
    best = protocol.select_fixed(tmp_path)
    assert all(best[k] == .5 for k in protocol.CHANNELS)
    assert set(seen) == set(protocol.VALIDATION)
