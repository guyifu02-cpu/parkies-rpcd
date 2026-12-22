"""v2/control/lyapunov.py
四个 Lyapunov 虚拟队列：HVAC、BES、EV、碳预算。
    Q(t+1) = max(0, Q(t) + dt * w * 压力)   前三项以 4 h 衰减，碳队列不衰减
一步漂移：ΔL = (||Q(t+1)||² - ||Q(t)||²) / 2
"""
import numpy as np


def update(q, pressure, dt, weights=None):
    # 1) 校验
    q = np.asarray(q, float)
    pressure = np.asarray(pressure, float)
    if q.shape != (4,) or pressure.shape != (4,) or not np.isfinite([q, pressure]).all():
        raise ValueError("Expected four finite queue and pressure values")
    if not np.isfinite(dt) or dt <= 0 or (q < 0).any():
        raise ValueError("Expected positive hours and nonnegative queues")

    # 2) 逐队列权重（默认全 1）
    if weights is not None:
        w = np.asarray(weights, float)
        if w.shape != (4,) or not np.isfinite(w).all():
            raise ValueError("Expected four finite queue weights")
        pressure = pressure * w

    # 3) 队列更新
    decay = np.exp(-dt / 4)
    new = np.empty(4)
    new[:3] = decay * q[:3] + 4 * (1 - decay) * pressure[:3]
    new[3] = q[3] + dt * pressure[3]
    new = new.clip(min=0.)

    # 4) 一步漂移
    return new, float((new @ new - q @ q) / 2)
