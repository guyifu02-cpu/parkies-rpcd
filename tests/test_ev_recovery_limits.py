"""快照重用时，离站时间、强制充电与放电余量的口径必须一致。"""
import numpy as np
import pytest

from parkies.framework.setup import make_env
from parkies.model.resources.ev_state import connected_slots


@pytest.mark.parametrize("dt", [1., .25])
def test_ev_snapshot_uses_only_contiguous_window(dt):
    cfg, env = make_env(2024, overrides={"dt": dt})
    env.reset()
    for t in (0, round(8 / dt), cfg.horizon - 1):
        states = env.ev_ctrl.all_states(env, t)
        required = env.ev_ctrl.must_charge_power_by_type(env, t, states=states)
        for i, st in enumerate(states):
            plugged = env.ev_avail[i, t:]
            stops = np.flatnonzero(~plugged)
            assert st.connected_slots == (stops[0] if len(stops) else len(plugged))
            # 强制充电量只有一个来源：统一边界的截止缺口。
            assert required[i] == pytest.approx(st.urgent_kw)
            assert st.flexible_soc == max(0., st.soc - st.v2g_safe_floor)
            assert st.v2g_margin == max(0., st.soc - st.v2g_safe_floor)
            assert st.deadline_deficit == pytest.approx(max(0., st.v2g_safe_floor - st.soc))
            assert st.urgent_deficit == pytest.approx(st.deadline_deficit)
            assert st.laxity == pytest.approx(st.deadline_recover - st.need)
            assert st.recoverability_pressure == pytest.approx(st.deadline_deficit / st.cap)
            if st.available:
                # 本次离站前可恢复能量只来自当前连续接入窗口，不跨离站后的再接入。
                raw_window = max(0, st.connected_slots - 1) * st.p_ch * env.ev.eta_ch * dt
                assert 0.0 <= st.deadline_recover <= raw_window + 1e-9


def test_return_after_departure_not_in_current_window():
    assert connected_slots([False, True]) == 0
    assert connected_slots([True, True, False, True]) == 2
