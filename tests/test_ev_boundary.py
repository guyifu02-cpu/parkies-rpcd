"""统一 EV 动态可行能量边界的回归测试。

服务保障只有一条边界：

    E_low = max(E_min, E_dep - R),
    E_min = soc_min + ev_hard_soc_margin * cap,
    E_dep = min(soc_max, max(soc_ref + 离站前行程, 备用下限)),
    R     = eta_ch * sum_{t+1}^{t_dep-1} Pbar_ch * dt - recover_margin * cap。

V2G 余量、截止缺口与紧急充电功率必须全部由 E_low 派生，不允许再有
参考 SOC 松弛、软截止 sigmoid、备用裕度等叠加规则。
"""
import numpy as np
import pytest

from parkies.model.config import DEFAULTS, EVConfig
from parkies.model.config.meta import FAMILIES
from parkies.model.resources.ev_state import (
    MobilityProfile,
    RecoveryWindow,
    VehicleState,
    compute_state,
    project_ratio,
)

# 统一后不再有独立含义的叠加层参数：不得以任何形式复活。
REMOVED_LAYERED_PARAMS = (
    "ev_v2g_ref_relax", "ev_v2g_ref_relax_min", "ev_v2g_deadline_aware",
    "ev_late_service_slack", "ev_soft_deadline_thr", "ev_soft_deadline_sharpness",
    "ev_urgent_charge_cap", "ev_deadline_current_window", "ev_reserve_margin",
    "gsaom_ev_guard_charge_margin_kwh",
)


def test_removed_layered_parameters_are_gone():
    """参数净减少的回归钉：删掉的旋钮不得重新登记或换个名字复活。"""
    registered = set().union(*(set(names) for names in FAMILIES.values()))
    for name in REMOVED_LAYERED_PARAMS:
        assert name not in DEFAULTS, f"{name} 仍是 CampusConfig 字段"
        assert name not in registered, f"{name} 仍登记在 meta.FAMILIES"


def _vehicle(cap=100.0, p_ch=20.0, p_dis=10.0, soc=30.0, soc_min=10.0,
             soc_ref=60.0, soc_max=95.0):
    return VehicleState(0, "test", cap, p_ch, p_dis, soc, soc_min, soc_ref, soc_max)


def _window(eta=0.9, total=None, headroom=None, dt=1.0):
    return RecoveryWindow(float(dt), float(eta), total, headroom)


def test_single_boundary_matches_formula():
    """E_low 及其派生量与唯一公式逐项一致。"""
    cfg = EVConfig(ev_enabled=True, ev_recover_headroom_util=1.0)
    total = np.array([40.0, 0.0, 20.0])
    headroom = np.array([10.0, 0.0, 20.0])
    window = _window(0.9, total, headroom)
    available = np.array([True, True, False, True])
    drive = np.array([3.0, 1.0, 0.0, 2.0])
    cap, eta, dt = 100.0, 0.9, 1.0
    st = compute_state(_vehicle(), MobilityProfile(available, drive), window, cfg)

    hard = float(cfg.ev_hard_soc_margin) * cap
    e_min = 10.0 + hard
    # p_ch=20 kW 在余量共享后只有 min(20, 10*0.5) = 5 kW 可用，窗口内 1 个时段。
    raw_recover = 5.0 * eta * dt
    recover = max(0.0, raw_recover - window.recover_margin * cap)
    e_dep = 64.0  # soc_ref(60) + 离站前行程(3+1)，且高于备用下限
    e_low = max(e_min, e_dep - recover)

    assert st.target == pytest.approx(e_dep)
    assert st.deadline_recover == pytest.approx(recover)
    assert st.v2g_safe_floor == pytest.approx(e_low)
    assert st.need == pytest.approx(max(0.0, e_dep - 30.0))
    assert st.laxity == pytest.approx(st.deadline_recover - st.need)
    assert st.deadline_deficit == pytest.approx(max(0.0, e_low - 30.0))
    assert st.urgent_deficit == pytest.approx(st.deadline_deficit)
    assert st.recoverability_pressure == pytest.approx(st.deadline_deficit / cap)
    assert st.v2g_margin == pytest.approx(max(0.0, 30.0 - e_low))
    assert st.urgent_kw == pytest.approx(min(st.p_ch, st.deadline_deficit / (eta * dt)))


def test_guard_off_protects_only_physical_floor():
    """总开关关闭时只保护物理下限（原始基线协议），但保留 need 诊断。"""
    cfg = EVConfig(ev_enabled=True, ev_deadline_recoverability_guard=False)
    window = _window(0.9, np.array([40.0, 0.0, 20.0]), np.array([10.0, 0.0, 20.0]))
    st = compute_state(_vehicle(), MobilityProfile(
        np.array([True, True, False, True]), np.array([3.0, 1.0, 0.0, 2.0])), window, cfg)
    assert st.v2g_safe_floor == pytest.approx(13.0)
    assert st.v2g_margin == pytest.approx(17.0)
    assert st.deadline_deficit == 0.0
    assert st.urgent_kw == 0.0
    assert st.need == pytest.approx(34.0)
    assert st.deadline_recover >= 0.0


def test_recovery_horizon_stops_at_next_departure():
    """已接入车辆只计本次离站前的窗口；离站后的再接入不得提前透支。"""
    cfg = EVConfig(ev_enabled=True, ev_recover_headroom_util=1.0)
    total = np.array([40.0, 40.0, 40.0])
    headroom = np.array([1000.0, 1000.0, 1000.0])
    # 下一时段就离站，之后才再接入：本次离站前可恢复能量必须为 0。
    st = compute_state(_vehicle(), MobilityProfile(
        np.array([True, False, True, True]), np.zeros(4)), _window(0.9, total, headroom), cfg)
    assert st.connected_slots == 1
    assert st.deadline_recover == 0.0
    assert st.future_recover > 0.0
    assert st.deadline_deficit > 0.0

    # 尚未接入：只取下一次接入窗口直到该窗口离站（2 个时段），不跨到更后面的窗口。
    st_next = compute_state(_vehicle(), MobilityProfile(
        np.array([False, False, True, True]), np.zeros(4)), _window(0.9, total, headroom), cfg)
    assert st_next.deadline_recover == pytest.approx(2.0 * 20.0 * 0.9 - 0.5)


def test_projection_has_no_soft_deadline_gate():
    """缺口一出现就按缺口满功率充电，不再有临界窗口之外的软 sigmoid 门。"""
    cfg = EVConfig(ev_enabled=True, ev_recover_headroom_util=1.0, ev_critical_window=0.5)
    total = np.array([40.0, 40.0, 40.0])
    headroom = np.array([1000.0, 1000.0, 1000.0])
    window = _window(0.9, total, headroom)
    # 离站还有 2 个时段（remaining_future=2 > ev_critical_window=0.5），仍有 4.5 kWh 缺口。
    st = compute_state(_vehicle(soc=20.0), MobilityProfile(
        np.array([True, True, True, False]), np.zeros(4)), window, cfg)
    assert st.remaining_future == pytest.approx(2.0)
    assert st.deadline_deficit == pytest.approx(4.5)
    projected = project_ratio(st, -0.5, "lite", cfg, 1.0, 0.9, 0.9)
    assert projected == pytest.approx(4.5 / (0.9 * 1.0 * st.p_ch))
    assert projected > 0.0

    # 没有缺口时 V2G 只由 v2g_margin 限制。
    st_safe = compute_state(_vehicle(soc=st.v2g_safe_floor + 100.0), MobilityProfile(
        np.array([True, True, True, False]), np.zeros(4)), window, cfg)
    assert st_safe.v2g_margin == pytest.approx(100.0)
    expected = -min(1.0, 100.0 * 0.9 / (st_safe.p_dis * 1.0))
    assert project_ratio(st_safe, -1.0, "lite", cfg, 1.0, 0.9, 0.9) == pytest.approx(expected)
