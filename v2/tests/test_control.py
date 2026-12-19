import numpy as np
import pytest

from v2.control.coordination import coordinate
from v2.control.lyapunov import update
from v2.control.rpcd import signals
from v2.control.safety import project

BOUNDS = np.array([[30., 60., 100.], [-50., 0., 50.], [5., 5., 55.]])


def test_rpcd_and_queue_time_resolution():
    np.testing.assert_allclose(signals(-200, .75, .9, 2), [.5, .5, 1., 1.])
    initial = np.array([.8, 1., 2., .5])
    pressure = np.array([0., 1., .5, -.8])
    expected, drift = update(initial, pressure, 1.)
    q, total = initial, 0.
    for _ in range(4):
        q, delta = update(q, pressure, .25)
        total += delta
    np.testing.assert_allclose(q, expected)
    assert q[-1] == 0 and total == pytest.approx(drift)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_full_reach_at_neutral_and_both_limits(index):
    req, coord = coordinate([index - 1] * 3, BOUNDS, np.zeros(4), np.zeros(4), np.inf)
    np.testing.assert_allclose(req, BOUNDS[:, index])
    np.testing.assert_allclose(coord, req)


def test_deadline_priority_only_redistributes_discretionary_charge():
    req, coord = coordinate([0, 1, 1], BOUNDS, [0, 1, 1, 1], np.zeros(4), 115)
    np.testing.assert_allclose(req, [60., 50., 55.])
    np.testing.assert_allclose(coord, [60., 0., 55.])
    _, tight = coordinate([0, 1, 1], BOUNDS, [0, 1, 1, 1], np.zeros(4), 35)
    np.testing.assert_allclose(tight, [60., 0., 5.])
    executed, residual = project(tight, BOUNDS, 35)
    np.testing.assert_allclose(executed, [45, -15, 5])
    assert residual == 0.


def test_projection_with_negative_cap_and_infeasibility():
    feasible, gap = project([60., 0., 5.], BOUNDS, -10.)
    np.testing.assert_allclose(feasible, [30., -45., 5.])
    assert gap == 0
    blocked, gap = project(feasible, BOUNDS, -25.)
    np.testing.assert_allclose(blocked, BOUNDS[:, 0])
    assert gap == 10.


def test_projection_uses_original_request_for_clipped_channels():
    executed, _ = project([200., 10., 20.], BOUNDS, 120.)
    np.testing.assert_allclose(executed, [100., 5., 15.])
    with pytest.raises(ValueError):
        project(executed, BOUNDS, np.nan)
