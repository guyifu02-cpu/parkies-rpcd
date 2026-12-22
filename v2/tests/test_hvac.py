import numpy as np
import pytest

from v2.models.hvac import HVAC


@pytest.mark.parametrize("dt", [1., .25])
@pytest.mark.parametrize("fraction", [0., .3, 1.])
def test_reachable_band_preserves_comfort_and_power(dt, fraction):
    hours = np.arange(0., 24., dt)
    h = HVAC(dt, 29 + 7 * np.cos((hours - 15) * np.pi / 12))
    assert len(h.features(0)) == 3
    for t in range(len(hours)):
        lo, mid, hi = h.feasible_bounds(t)
        assert 0 <= lo <= mid <= hi <= 300.
        power = lo + fraction * (hi - lo)
        free = h.a * h.temp + h.gain[t]
        assert h.step(t, power) == 0.
        allocated = (free - h.temp) / h.b
        assert allocated.sum() == pytest.approx(power)
        assert np.all(allocated >= -1e-9)
        assert np.all(allocated <= h.capacity + 1e-9)
        assert 0 <= h.pressure(t) <= 1 + 1e-9


def test_anticipates_start_of_work_and_reports_physical_infeasibility():
    h = HVAC(1., np.full(24, 25.))
    assert np.all(h.lo[7] > 20.)
    cold = HVAC(1., np.full(24, -40.))
    assert cold.step(0, 0.) > 0
    assert np.all(cold.temp < 20.)
    with pytest.raises(ValueError):
        cold.step(1, -1.)
