"""策略给定预算，协调器在共享的净负荷和设备约束下分配。"""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from parkies.model.config import CampusConfig
from parkies.model.coordination.marginal import _build_candidates, allocate


def test_unilateral_bes_request_is_not_vetoed_by_negative_margin():
    cfg = CampusConfig()
    envelope = SimpleNamespace(bes_ch_max=100., ev_flex_ch_max=0., ev_dis_max=0.)
    sig = SimpleNamespace(lowcarbon=0., renewable=0., qB=0., qC=1., mu_norm=1., surplus=0.)
    budgets = dict(hvac_ch=0., hvac_dis=0., bes_ch=1., bes_dis=0., ev_flex=0., ev_v2g=0.)
    request, = _build_candidates(cfg, cfg.bes_soc_ref, sig, envelope, {"bes_ch": .01}, budgets, [], [])
    assert request["dir"] == "ch" and request["mv"] < 0
    assert request["pmax"] == 1.


@pytest.mark.parametrize("ev_priority, expected", [(2., (4., 6.)), (.5, (6., 4.))])
def test_ranked_discharge_does_not_exceed_net_load_or_skip_later_charge(ev_priority, expected):
    bids = [
        dict(kind="bes", idx=0, dir="dis", group="bes_dis", mv=1., pmax=6.),
        dict(kind="ev", idx=0, dir="dis", group="ev_v2g", mv=ev_priority, pmax=6.),
        dict(kind="ev", idx=1, dir="ch", group="ev_flex", mv=.1, pmax=2.),
    ]
    state = SimpleNamespace(available=True, p_ch=10., p_dis=10.)
    _, _, bd, ev, net, _, _ = allocate(
        bids, env=None, envlp=None, ev_states=[state, state], t=0, signal=None, hp=np.zeros(1),
        bc=0., bd=0., ev_actions=[0., 0.], ch=np.zeros(2), dis=np.zeros(2), must=np.zeros(2),
        p_net=10., group_left={"bes_dis": 6., "ev_v2g": 6., "ev_flex": 2.}, diag=defaultdict(float),
    )
    assert (bd, -ev[0] * 10.) == pytest.approx(expected)
    assert net == 2. and ev[1] == .2
