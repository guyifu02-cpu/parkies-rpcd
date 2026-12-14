"""第四章图表与运行输出的对应关系。"""
from collections import Counter
import csv

import pytest

from experiments import EXPERIMENTS, run_case
from main import _parse
from parkies.metrics.schema import COLUMNS, CURVE_COLUMNS
from parkies.metrics.compute import compute_paper_metrics
from specs.methods import MAIN_METHODS


def test_thesis_scope():
    assert set(EXPERIMENTS) == set(COLUMNS) | {"E2"}
    for name in ("E1", "E3", "E4", "E8"):
        assert EXPERIMENTS[name].methods == tuple(MAIN_METHODS)
    # E9 原 20 组 = bes/ev/carbon/comfort 四类队列 × 5 档；comfort 队列已删除，剩 15 组。
    sizes = {"E3": 12, "E4": 23, "E5": 32, "E6": 7, "E6b": 4, "E9": 15,
             "A1": 4, "A2": 9, "A3": 9, "A4b": 16, "A5": 5, "A6b": 12}
    for name, size in sizes.items():
        assert len(EXPERIMENTS[name].resolve_cases()) == size
    assert {c.overrides["omit_signal"] for c in EXPERIMENTS["A5"].resolve_cases()} == set("RPCD") | {""}
    for c in EXPERIMENTS["A2"].resolve_cases():
        if c.label.startswith("BEff"):
            assert c.overrides["eta_ch"] * c.overrides["eta_dis"] == pytest.approx(float(c.label[4:].replace("p", ".")))


def test_table_4_10_paired_behavior():
    cases = EXPERIMENTS["E10"].resolve_cases()
    assert Counter(c.group for c in cases) == {"deterministic": 1, "EV": 20, "HVAC": 20, "joint": 20}
    for group in ("EV", "HVAC", "joint"):
        rows = [c.overrides for c in cases if c.group == group]
        assert [r["behavior_seed"] for r in rows] == list(range(1, 21))
        for ov in rows:
            assert ov["ev_stochastic"] == (group != "HVAC")
            assert (ov["hvac_pref_sigma"] > 0) == (group != "EV")
            assert ov["ev_no_trip_prob"] == ov["ev_early_return_prob"] == 0


@pytest.mark.parametrize("name,method", [("E1", "Rule"), ("E2", "DDPG"), ("E7", "RPCD-LyDDPG")])
def test_only_paper_csv(tmp_path, name, method):
    args = _parse(["--out", str(tmp_path), "--episodes", "1", "--seeds", "2024", "--methods", method])
    run_case(name, args)
    path, = tmp_path.rglob("*.csv")
    with path.open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        assert tuple(reader.fieldnames) == (CURVE_COLUMNS if name == "E2" else ("method", "seed", *COLUMNS[name]))
        assert len(list(reader)) == (24 if name == "E7" else 1)


def test_empty_day_cannot_pass():
    with pytest.raises(ValueError, match="Empty trajectory"):
        compute_paper_metrics([])
