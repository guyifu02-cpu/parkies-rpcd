"""v2/control/coordination.py
边际协调器：三维净动作 → HVAC / BES / EV 物理请求。
解码公式：P_req = 中性值 + a * 方向余量（a >= 0 取上余量，a < 0 取下余量）。
边际价值：M_{i,d} = W_{i,d}·ξ + V_{i,d}·Q - c_{i,d}
ξ 为 RPCD 四信号（R 富余、P 电价、C 碳强度、D 离站压力），Q 为四个 Lyapunov 队列。
"""
import numpy as np

# 边际价值权重：行序 HVAC充、HVAC放、BES充、BES放、EV充、EV放
# 列对应 ξ = [R, P, C, D]
MARGINAL_W = np.array([
    [0.15, -0.12, -0.18, 0.00],
    [-0.10, 0.12, 0.18, 0.00],
    [0.30, -0.30, -0.40, 0.00],
    [-0.20, 0.20, 0.28, 0.00],
    [0.30, -0.32, -0.42, 0.30],
    [-0.20, 0.22, 0.30, -0.30],
])
# 列对应 Q = [HVAC, BES, EV, 碳]
MARGINAL_V = np.array([
    [0.60, 0.00, 0.00, -0.50],
    [-0.60, 0.00, 0.00, 0.50],
    [0.00, 0.40, 0.00, -0.50],
    [0.00, -0.40, 0.00, 0.50],
    [0.00, 0.00, 0.50, -0.50],
    [0.00, 0.00, -0.50, 0.50],
])
# 直接边际成本（元/kWh）：HVAC 无磨损，BES 0.04，EV 充 0.03 / 放 0.12
MARGINAL_COST = np.array([0.00, 0.00, 0.04, 0.04, 0.03, 0.12])


# %% 1. 边际价值
def marginal_values(signals, queues):
    """六个 (设备, 方向) 的边际价值 M。"""
    s = np.asarray(signals, float)
    q = np.asarray(queues, float)
    if s.shape != (4,) or q.shape != (4,) or not np.isfinite([s, q]).all():
        raise ValueError("Expected four finite signal and queue values")
    return MARGINAL_W @ s + MARGINAL_V @ q - MARGINAL_COST


# %% 2. 动作解码（协调器与 env 共用同一套公式）
def decode(action, bounds):
    """把三维动作解码成物理请求功率（kW），返回长度 3 的数组。

    action: 形状 (3,)，取值 [-1, 1]
    bounds: 形状 (3, 3)，每行一个设备的 (low, mid, high)
    """
    a = np.asarray(action, float)
    box = np.asarray(bounds, float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite actions")
    if box.shape != (3, 3) or not np.isfinite(box).all() or (np.diff(box, axis=1) < 0).any():
        raise ValueError("Expected three devices with low <= mid <= high")
    low, neutral, high = box.T
    return neutral + a * np.where(a >= 0, high - neutral, neutral - low)


# %% 3. 协调：解码 → 方向仲裁 → 容量仲裁
def coordinate(action, bounds, signals, queues, cap):
    """返回 (请求功率, 协调后功率)，均为长度 3 的数组。"""
    # 1) 校验动作
    a = np.asarray(action, float)
    if a.shape != (3,) or not np.isfinite(a).all() or (abs(a) > 1).any():
        raise ValueError("Expected three actions in [-1, 1]")

    # 2) 解码
    requested = decode(a, bounds)

    # 3) 方向冲突仲裁
    _, neutral, _ = np.asarray(bounds, float).T
    marginal = marginal_values(signals, queues)
    coordinated = _resolve_direction(requested.copy(), neutral, marginal)

    # 4) 容量冲突：只削高于 neutral 的部分
    excess = coordinated.sum() - cap
    if excess > 0:
        coordinated = _shed(coordinated, neutral, +1, marginal[0::2], excess)
    return requested, coordinated


def _resolve_direction(power, neutral, marginal):
    """方向仲裁：弱侧的可调量全部削回中性，充电与放电不再并存。"""
    # 1) 两侧基准：充电侧回到 max(中性,0)，放电侧回到 min(中性,0)
    charge_floor = np.maximum(neutral, 0.)
    discharge_floor = np.minimum(neutral, 0.)
    charge_room = np.maximum(power - charge_floor, 0.)
    discharge_room = np.maximum(discharge_floor - power, 0.)
    if charge_room.sum() <= 0 or discharge_room.sum() <= 0:
        return power

    # 2) 两侧最弱边际价值
    charge_value, discharge_value = marginal[0::2], marginal[1::2]
    weak_charge = charge_value[np.argmin(np.where(charge_room > 0, charge_value, np.inf))]
    weak_discharge = discharge_value[np.argmin(np.where(discharge_room > 0, discharge_value, np.inf))]

    # 3) 弱侧整体回到中性，强侧方向不动
    out = power.copy()
    if weak_charge <= weak_discharge:
        out[charge_room > 0] = charge_floor[charge_room > 0]
    else:
        out[discharge_room > 0] = discharge_floor[discharge_room > 0]
    return out


def _shed(power, floor, sign, values, volume):
    """朝 floor 削减至多 volume kW，按边际价值升序分配。"""
    out = power.copy()
    room = np.maximum(sign * (out - floor), 0.)
    for i in np.argsort(values, kind="stable"):
        cut = min(volume, room[i])
        out[i] -= sign * cut
        volume -= cut
        if volume <= 0:
            break
    return out
