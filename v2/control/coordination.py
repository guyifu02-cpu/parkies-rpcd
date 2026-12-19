"""三维净动作到 HVAC、BES、EV 物理请求的解码与冲突仲裁。"""
import numpy as np


def coordinate(action, bounds, signals, queues, cap):
    """bounds 每行为最小、中性、最大功率。cap 为扣除基础净负荷后的功率上限。"""
    a = np.asarray(action, float)
    if a.shape != (3,) or not np.isfinite(a).all() or (abs(a) > 1).any():
        raise ValueError("Expected three actions in [-1, 1]")
    low, neutral, high = np.asarray(bounds, float).T
    requested = neutral + a * np.where(a >= 0, high - neutral, neutral - low)
    coordinated = requested.copy()
    excess = requested.sum() - cap
    if excess > 0:
        # 仅在竞争容量时排序。电价与碳压力降低可延期充电的优先级，
        # 新能源富余增加其价值。EV 还要考虑截止压力。
        renewable, price, carbon, deadline = signals
        q_h, q_b, q_e, q_c = queues
        shift = renewable - price - carbon - q_c
        priority = [q_h, q_b + shift, q_e + deadline + shift]
        for i in np.argsort(priority, kind="stable"):
            cut = min(excess, max(requested[i] - neutral[i], 0.))
            coordinated[i] -= cut
            excess -= cut
            if excess <= 0:
                break
    return requested, coordinated
