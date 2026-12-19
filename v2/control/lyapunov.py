"""HVAC、BES、EV、碳预算四个无量纲队列。"""
import numpy as np


def update(q, pressure, dt):
    """pressure 是每小时归一化压力，dt 为小时，返回新队列与实际一步漂移。

    前三项以 4 h 为时间常数，按步内恒定输入积分，减弱已解除压力的影响。
    碳输入为有符号超额率，不衰减。队列反映压力，实际碳配额由排放账本结算。
    """
    q, pressure = np.asarray(q, float), np.asarray(pressure, float)
    if q.shape != (4,) or pressure.shape != (4,) or not np.isfinite([q, pressure]).all():
        raise ValueError("Expected four finite queue and pressure values")
    if not np.isfinite(dt) or dt <= 0 or (q < 0).any():
        raise ValueError("Expected positive hours and nonnegative queues")
    decay = np.exp(-dt / 4)
    new = np.empty(4)
    new[:3] = decay * q[:3] + 4 * (1 - decay) * pressure[:3]
    new[3] = q[3] + dt * pressure[3]
    new = new.clip(min=0.)
    return new, float((new @ new - q @ q) / 2)
