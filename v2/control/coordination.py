"""三维净动作到 HVAC、BES、EV 物理请求的解码与冲突仲裁。

协调器不代替 Actor 完成经济调度：Actor 决定每个设备的方向与总量，协调器只在
共享资源冲突时按边际价值决定削减顺序，削减对象是请求相对中性值的可调部分，
既不把 Actor 的预算清零，也不改动 Actor 给出的方向。

共享资源冲突有两类：
  * 容量冲突：请求总功率超过共享进线容量；
  * 方向冲突：同时请求充电与放电，内部对冲白白损失效率。

统一边际价值表达式：

    M_{i,d} = w_{i,d}^T ξ_t + v_{i,d}^T Q̂_t - c_{i,d}

ξ_t 是 RPCD 四信号（新能源富余、电价、碳强度、EV 离站压力），Q̂_t 是四个
Lyapunov 队列（HVAC、BES、EV、碳预算），i 为设备，d 为充/放方向，c_{i,d} 是该
方向的直接边际成本。矩阵一次算出六个 (设备, 方向) 的评分，削减时按评分升序。
"""
import numpy as np

# 边际价值权重。行序为 HVAC充、HVAC放、BES充、BES放、EV充、EV放。
# MARGINAL_W 的列对应 ξ_t 的四个信号，MARGINAL_V 的列对应 Q̂_t 的四个队列。
MARGINAL_W = np.array([
    [0.15, -0.12, -0.18, 0.00],   # HVAC 充：舒适优先于价格与碳，价格碳权重最小
    [-0.10, 0.12, 0.18, 0.00],    # HVAC 放：减制冷可避开高价与高碳时段
    [0.30, -0.30, -0.40, 0.00],   # BES 充：完全可移，对价格与碳最敏感
    [-0.20, 0.20, 0.28, 0.00],    # BES 放：把存电用在高价高碳时段
    [0.30, -0.32, -0.42, 0.30],   # EV 充：可移但有离站截止压力
    [-0.20, 0.22, 0.30, -0.30],   # EV 放：与离站补能需求相反
])
MARGINAL_V = np.array([
    [0.60, 0.00, 0.00, -0.50],    # HVAC 充：舒适队列
    [-0.60, 0.00, 0.00, 0.50],    # HVAC 放
    [0.00, 0.40, 0.00, -0.50],    # BES 充：储能队列
    [0.00, -0.40, 0.00, 0.50],    # BES 放
    [0.00, 0.00, 0.50, -0.50],    # EV 充：补能队列
    [0.00, 0.00, -0.50, 0.50],    # EV 放
])
# 直接边际成本（元/kWh），取自 v2/config.py 的 Config 默认值；HVAC 无额外磨损。
MARGINAL_COST = np.array([0.00, 0.00, 0.04, 0.04, 0.03, 0.12])


def marginal_values(signals, queues):
    """一次算出六个 (设备, 方向) 的边际价值 M_{i,d}。"""
    s = np.asarray(signals, float)
    q = np.asarray(queues, float)
    if s.shape != (4,) or q.shape != (4,) or not np.isfinite([s, q]).all():
        raise ValueError("Expected four finite signal and queue values")
    return MARGINAL_W @ s + MARGINAL_V @ q - MARGINAL_COST


def coordinate(action, bounds, signals, queues, cap):
    """bounds 每行为最小、中性、最大功率。cap 为扣除基础净负荷后的功率上限。"""
    a = np.asarray(action, float)
    if a.shape != (3,) or not np.isfinite(a).all() or (abs(a) > 1).any():
        raise ValueError("Expected three actions in [-1, 1]")
    low, neutral, high = np.asarray(bounds, float).T
    requested = neutral + a * np.where(a >= 0, high - neutral, neutral - low)
    marginal = marginal_values(signals, queues)
    coordinated = _resolve_direction(requested.copy(), neutral, marginal)
    # 容量冲突：只削减高于中性值的可调部分，不触碰 Actor 的基线需求。
    excess = coordinated.sum() - cap
    if excess > 0:
        coordinated = _shed(coordinated, neutral, +1, marginal[0::2], excess)
    return requested, coordinated


def _resolve_direction(power, neutral, marginal):
    """消除充放对冲：两侧最弱边际价值较低的一侧让路。

    HVAC 只取电不放电，放电侧只由 BES 与 EV 参与；充电侧可含 HVAC 的额外制冷。
    """
    charge_room = np.maximum(power - np.maximum(neutral, 0.), 0.)
    discharge_room = np.maximum(np.minimum(neutral, 0.) - power, 0.)
    if charge_room.sum() <= 0 or discharge_room.sum() <= 0:
        return power
    charge_value, discharge_value = marginal[0::2], marginal[1::2]
    weak_charge = charge_value[np.argmin(np.where(charge_room > 0, charge_value, np.inf))]
    weak_discharge = discharge_value[np.argmin(np.where(discharge_room > 0, discharge_value, np.inf))]
    # 对冲量取两侧可调量的较小值：削掉这么多，两侧就不再同时存在可调功率。
    volume = min(charge_room.sum(), discharge_room.sum())
    if weak_charge <= weak_discharge:
        return _shed(power, np.maximum(neutral, 0.), +1, charge_value, volume)
    return _shed(power, np.minimum(neutral, 0.), -1, discharge_value, volume)


def _shed(power, floor, sign, values, volume):
    """把功率朝 floor 削减至多 volume kW，按边际价值升序分配。

    容量冲突与方向冲突用的是同一个削减操作：sign=+1 削减充电侧，-1 削减放电侧。
    """
    out = power.copy()
    room = np.maximum(sign * (out - floor), 0.)
    for i in np.argsort(values, kind="stable"):
        cut = min(volume, room[i])
        out[i] -= sign * cut
        volume -= cut
        if volume <= 0:
            break
    return out
