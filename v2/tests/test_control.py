"""v2/tests/test_control.py
协调器与安全层单元测试：解码、方向仲裁、容量仲裁、KKT 投影。
"""
import numpy as np
import pytest

from v2.control.coordination import coordinate, decode, marginal_values
from v2.control.lyapunov import update
from v2.control.rpcd import signals
from v2.control.safety import project

BOUNDS = np.array([[30., 60., 100.], [-50., 0., 50.], [5., 5., 55.]])


def _no_hedge(power, neutral):
    """不得同时存在“高于中性值的充电”与“低于中性值的放电”。"""
    p = np.asarray(power, float)
    n = np.asarray(neutral, float)
    charging = p > n + 1e-9
    discharging = p < n - 1e-9
    assert not (charging.any() and discharging.any())


# =========================================================================
# 1. RPCD 信号与队列时间分辨率
# =========================================================================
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


# =========================================================================
# 2. 解码：env 基线路径与协调器共用同一套公式
# =========================================================================
def test_decode_matches_coordinate_request():
    for action in ([1., -1., 0.], [0., 0., 0.], [-1., 1., .5]):
        req, _ = coordinate(action, BOUNDS, np.zeros(4), np.zeros(4), np.inf)
        np.testing.assert_allclose(decode(action, BOUNDS), req)
    with pytest.raises(ValueError):
        decode([1., 0.], BOUNDS)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_full_reach_at_neutral_and_both_limits(index):
    req, coord = coordinate([index - 1] * 3, BOUNDS, np.zeros(4), np.zeros(4), np.inf)
    np.testing.assert_allclose(req, BOUNDS[:, index])
    np.testing.assert_allclose(coord, req)


# =========================================================================
# 3. 容量冲突：只削高于中性值的部分
# =========================================================================
def test_capacity_conflict_cuts_discretionary_charge_only():
    req, coord = coordinate([0, 1, 1], BOUNDS, [0, 1, 1, 1], np.zeros(4), 115)
    np.testing.assert_allclose(req, [60., 50., 55.])
    np.testing.assert_allclose(coord, [60., 0., 55.])
    _, tight = coordinate([0, 1, 1], BOUNDS, [0, 1, 1, 1], np.zeros(4), 35)
    np.testing.assert_allclose(tight, [60., 0., 5.])
    executed, residual = project(tight, BOUNDS, 35)
    np.testing.assert_allclose(executed, [45, -15, 5])
    assert residual == 0.


# =========================================================================
# 4. 安全投影
# =========================================================================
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


# =========================================================================
# 5. 边际价值与削减顺序
# =========================================================================
def test_marginal_value_matches_the_paper_formula():
    s = np.array([.2, .8, .6, .4])
    q = np.array([.5, .3, .2, .1])
    m = marginal_values(s, q)
    assert m.shape == (6,)
    # M_{HVAC,充} = w·ξ + v·Q̂ - c
    assert m[0] == pytest.approx(.15 * .2 - .12 * .8 - .18 * .6 + .60 * .5 - .50 * .1)
    # 碳预算队列越高，充电越不值钱、放电越值钱。
    assert marginal_values(s, np.array([.5, .3, .2, 2.]))[0] < m[0]
    assert marginal_values(s, np.array([.5, .3, .2, 2.]))[1] > m[1]
    with pytest.raises(ValueError):
        marginal_values(np.zeros(3), q)


def test_cut_order_follows_marginal_value_not_queue_size():
    """EV 队列远大于 HVAC，但高电价高碳使 HVAC 增冷的边际价值更低，先被削减。"""
    s = [0., 1., 1., 0.]
    q = np.array([.1, .1, 2., 0.])
    m = marginal_values(s, q)
    assert m[0] < m[4]                      # HVAC 充的边际价值低于 EV 充
    req, coord = coordinate([1., 0., 1.], BOUNDS, s, q, 130.)
    np.testing.assert_allclose(req, [100., 0., 55.])
    np.testing.assert_allclose(coord, [75., 0., 55.])
    # 队列大小给出的排序相反：EV 队列 2.0 大于 HVAC 的 0.1。
    assert q[2] > q[0] and coord[0] < req[0] and coord[2] == req[2]


def test_coordinator_keeps_actor_budget_above_neutral():
    """容量冲突只削减高于中性值的部分，不把 Actor 的请求清零。"""
    req, coord = coordinate([1., 1., 1.], BOUNDS, [0., 1., 1., 1.], np.zeros(4), 100.)
    assert (coord >= BOUNDS[:, 1] - 1e-9).all()
    assert (coord <= req + 1e-9).all()
    assert coord.sum() < req.sum()


# =========================================================================
# 6. 方向冲突：弱侧可调量全部削回中性，对冲被彻底消除
# =========================================================================
def test_direction_conflict_resolved_by_marginal_value():
    """同时充放形成对冲时，比较两侧最弱边际价值后把弱侧削回中性。"""
    req, coord = coordinate([1., -1., 0.], BOUNDS, [0., 0., 0., 0.], np.zeros(4), np.inf)
    np.testing.assert_allclose(req, [100., -50., 5.])
    # 放电侧边际价值较低（BES 放 -0.04 < HVAC 充 0.00），整侧削回中性 0。
    assert coord[1] > req[1]
    np.testing.assert_allclose(coord, [100., 0., 5.])
    # 对冲被真正消除：不再有设备高于中性值充电、另一设备低于中性值放电。
    _no_hedge(coord, BOUNDS[:, 1])
    # 碳预算队列抬高后，放电更有价值，改为削减充电侧。
    _, tight = coordinate([1., -1., 0.], BOUNDS, [0., 0., 0., 0.],
                          np.array([0., 0., 0., 2.]), np.inf)
    np.testing.assert_allclose(tight, [60., -50., 5.])
    _no_hedge(tight, BOUNDS[:, 1])


def test_direction_conflict_cuts_whole_weak_side():
    """弱侧可调量大于强侧时仍整侧削回，充电与放电不再并存。"""
    req, coord = coordinate([1., -1., 0.], BOUNDS, [0., 0., 0., 0.], np.zeros(4), np.inf)
    assert req[1] < BOUNDS[1, 1]                     # BES 请求放电
    assert coord[1] == pytest.approx(BOUNDS[1, 1])   # 削回中性
    assert (coord > BOUNDS[:, 1] + 1e-9).sum() <= 1   # 只剩充电一侧
    assert (coord < BOUNDS[:, 1] - 1e-9).sum() == 0   # 没有放电一侧
