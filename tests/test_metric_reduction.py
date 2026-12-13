"""第四章单日指标的精度、时间和场景阈值口径。"""
import math
from types import SimpleNamespace

import pytest

from parkies.metrics.compute import compute_paper_metrics, feasibility_flags, violation_fom


def test_carbon_roundoff_is_distinct_from_true_excess():
    quota = 11500.
    row = {"cum_carbon_quota": quota, "cum_emission": quota + 8 * math.ulp(quota)}
    metrics = compute_paper_metrics([row])
    assert metrics["CarbonExcess"] == 0 and metrics["CarbonSuccess"] == 1
    row["cum_emission"] += .001
    metrics = compute_paper_metrics([row])
    assert metrics["CarbonExcess"] == .001 and metrics["CarbonSuccess"] == 0


def test_thresholds_and_legacy_aliases_match_violation_magnitude():
    row = dict(bes_dev=50., bes_recovery_tolerance=40., co2=9001., carbon_quota=9000.)
    flags = feasibility_flags(row)
    assert flags["BESSuccess"] == flags["CarbonSuccess"] == 0
    assert violation_fom(row) == pytest.approx(10 / 200 + 1 / 1000)
    row.update(bes_recovery_tolerance=50., carbon_quota=9001.)
    assert feasibility_flags(row)["OverallFeasible"] == 1 and violation_fom(row) == 0


def test_time_weighting_and_queue_aggregation():
    # 低碳时段与高碳时段各一个，HVAC 记录能量，其他设备记录功率。
    low = dict(mu_grid=.2, hvac_virtual_charge=3., ev_ch=4., bes_ch=2.,
               q_hvac=[1., 3.], q_ev_deadline=[4., 2.], q_soc=1., q_carbon=2.)
    high = dict(mu_grid=.7, hvac_virtual_discharge=2., ev_ch=2., bes_ch=4.,
                q_hvac=[5., 3.], q_ev_deadline=[1., 1.], q_soc=3., q_carbon=4.)
    cfg = SimpleNamespace(dt=.25, bes_recovery_tolerance=0.)
    metrics = compute_paper_metrics([low, high], cfg)
    assert metrics["HVACVirtualThroughput"] == 5.
    assert metrics["HVAC_CarbonResponseScore"] == 1.
    assert metrics["EV_Throughput"] == metrics["BES_Throughput"] == 1.5
    assert metrics["LowCarbonChargeRatio"] == .5
    assert metrics["QueueBacklog"] == 10.
    assert metrics["Q_HVAC_Max"] == 4. and metrics["Q_EV_Max"] == 3.
