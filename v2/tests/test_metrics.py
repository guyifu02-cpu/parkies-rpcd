"""第四章指标口径测试。全部用合成轨迹或单日执行，不训练。"""
import numpy as np
import pytest

from v2.analysis import paths
from v2.analysis.metrics import (DAY_COLUMNS, day_row, feasibility_flags, group_mean,
                                  paper_score, read_table, to_float, violation_fom,
                                  write_table)
from v2.config import Config
from v2.env import CampusEnv
from v2.evaluate import rollout, trajectory


def _fake_trajectory(cost=5200., emission=4800., comfort=0., bes=0., ev=0., steps=4,
                      quota=5100.):
    """合成一天的执行轨迹，字段与 evaluate.trajectory 一致。"""
    records = []
    emitted = 0.
    for index in range(steps):
        emitted += emission / steps
        records.append(dict(
            t=index, hour=index * 0.25, decision_ms=0.05,
            grid=600., curtail=0., emission=emission / steps, wear=1., carbon_cost=0.,
            carbon_excess=0., grid_excess=0., cost=cost / steps, comfort=comfort / steps,
            bes_gap=bes / steps, ev_gap=ev / steps, drift=0., correction=0.,
            power=[120., 0., 0.], coordinated=[120., 0., 0.], request=[120., 0., 0.],
            price=0.68, mu=0.6, pv=300., wt=100., base_load=500., cum_emission=emitted,
            queue=[0.1, 0.2, 0.3, 0.05], carbon_margin=5100. - emitted, grid_margin=400.,
            comfort_margin=0.4, bes_margin=0.1, ev_margin=0.05, bes_energy=400.))
    totals = dict(cost=cost, comfort=comfort, bes_gap=bes, ev_gap=ev, grid_excess=0.,
                  carbon_excess=max(0., emission - quota))
    return dict(day=2001, steps=records, totals=totals)


def test_day_row_keeps_paper_column_names():
    cfg = Config()
    row = day_row(_fake_trajectory(), cfg, method="RPCD-LyDDPG", day=2001)
    for name in ("NetCost", "CO2", "CarbonQuota", "CarbonExcess", "ComfortViolation",
                 "BES_FinalSOCDev", "EV_TerminalGap", "OverallFeasible", "PaperScore",
                 "QueueBacklog", "ComfortMargin"):
        assert name in row
    assert row["NetCost"] == pytest.approx(5200.)
    assert row["CO2"] == pytest.approx(4800.)
    assert row["OverallFeasible"] == 1.
    assert row["PeakGrid"] == pytest.approx(600.)


def test_violation_makes_the_day_infeasible():
    cfg = Config()
    row = day_row(_fake_trajectory(comfort=0.8, ev=3.), cfg)
    assert row["OverallFeasible"] == 0.
    assert row["ComfortSuccess"] == 0. and row["EVSuccess"] == 0.
    assert row["ViolationFOM"] > 0.
    assert row["PaperScore"] > row["NetCost"]


def test_carbon_excess_uses_the_daily_quota():
    cfg = Config()
    row = day_row(_fake_trajectory(emission=cfg.quota + 500., quota=cfg.quota), cfg)
    assert row["CarbonExcess"] == pytest.approx(500.)
    assert row["CarbonSuccess"] == 0.
    assert row["OverallFeasible"] == 0.


def test_scores_use_the_documented_formulas():
    row = dict(NetCost=1000., ComfortViolation=2., EV_TerminalGap=3., BES_FinalSOCDev=4.,
               CarbonExcess=0., PeakGrid=100., CurtailmentRate=0.1, QueueBacklog=5.)
    assert paper_score(row) == pytest.approx(1000. + 240. + 3. + 6. + 5. + 300. + 100.)
    assert violation_fom(row) == pytest.approx(2. / 5. + 4. / 200. + 3. / 200.)


def test_feasibility_flags_cover_four_constraints():
    row = dict(ComfortViolation=0., BES_FinalSOCDev=0., EV_TerminalGap=0., CarbonExcess=0.,
               GridExcess=0.)
    flags = feasibility_flags(row)
    assert set(flags) == {"ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess",
                          "GridSuccess", "OverallFeasible"}
    assert flags["OverallFeasible"] == 1.
    row["CarbonExcess"] = 1.
    assert feasibility_flags(row)["OverallFeasible"] == 0.


def test_group_mean_reports_mean_and_feasible_rate():
    cfg = Config()
    rows = [day_row(_fake_trajectory(cost=1000.), cfg, method="A", day=2001),
            day_row(_fake_trajectory(cost=3000., comfort=1.), cfg, method="A", day=2002),
            day_row(_fake_trajectory(cost=2000.), cfg, method="B", day=2001)]
    summary = group_mean(rows, ("method",), ("NetCost", "OverallFeasible"))
    assert len(summary) == 2
    first = [r for r in summary if r["method"] == "A"][0]
    assert first["NetCost"] == pytest.approx(2000.)
    assert first["OverallFeasible"] == pytest.approx(0.5)


def test_table_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path)
    cfg = Config()
    rows = [day_row(_fake_trajectory(), cfg, method="A", day=2001)]
    write_table("probe", rows, DAY_COLUMNS)
    back = to_float(read_table("probe"), "NetCost", "OverallFeasible")
    assert len(back) == 1
    assert back[0]["NetCost"] == pytest.approx(5200.)
    assert back[0]["OverallFeasible"] == pytest.approx(1.)


def test_trajectory_and_rollout_agree_on_one_day():
    """新增的轨迹接口不能改变 rollout 的口径。"""
    env = CampusEnv(Config())
    traj = trajectory(env, lambda obs: np.zeros(3), 2001)
    totals = rollout(env, lambda obs: np.zeros(3), 2001)
    for key in ("cost", "comfort", "bes_gap", "ev_gap", "grid_excess", "carbon_excess"):
        assert traj["totals"][key] == pytest.approx(totals[key])
    assert traj["totals"]["safe"] == totals["safe"]
    assert len(traj["steps"]) == Config().horizon
