import numpy as np
import pytest

from v2.models.bes import BES, energy_change
from v2.models.ev import Cohort, EVFleet


@pytest.mark.parametrize('dt', [1., .25])
@pytest.mark.parametrize('resource', [BES, EVFleet])
@pytest.mark.parametrize('mode', ['min', 'neutral', 'max', 'random'])
def test_extreme_dispatch_recovers(dt, resource, mode):
    rng = np.random.default_rng(2026)
    store = resource(dt, int(24 / dt))
    for t in range(store.horizon):
        lo, mid, hi = store.feasible_bounds(t)
        assert lo <= mid <= hi and store.pressure(t) >= 0
        power = {'min': lo, 'neutral': mid, 'max': hi, 'random': rng.uniform(lo, hi)}[mode]
        previous = np.copy(store.energy)
        assert store.step(t, power) == pytest.approx(0., abs=1e-8)
        delta = store.energy - previous
        assert np.sum(delta) == pytest.approx(energy_change(power, dt, store.eta), abs=1e-8)
        assert np.all(delta * power >= -1e-8)
    assert len(store.features(store.horizon)) == len(store.features(0))


def test_ev_unreachable_and_disconnected():
    fleet = EVFleet(1., 24, [Cohort(1, 3, 100, 10, .2, .9)])
    assert fleet.bounds(0) == (0., 0., 0.)
    assert fleet.feasible_bounds(1) == (10., 10., 10.)
    assert fleet.bounds(1) == pytest.approx((-4.6, 0., 10.))
    with pytest.raises(ValueError):
        fleet.step(1, 11.)
    assert fleet.step(1, 10.) == 0.
    assert fleet.step(2, 10.) == pytest.approx(70 - 20 * fleet.eta)
    assert fleet.step(3, 0.) == 0.
