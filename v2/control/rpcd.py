"""v2/control/rpcd.py
RPCD 四信号（均归一化到 [0, 1]）：
    R 可再生富余   -net_load / 400
    P 电价         (price - 0.3) / 0.9
    C 碳强度       (mu - 0.3) / 0.6
    D 离站压力     deadline（EV 队列给出的 0~1 压力）
"""
import numpy as np

RENEWABLE_SCALE = 400.
PRICE_BASE, PRICE_SCALE = .3, .9
MU_BASE, MU_SCALE = .3, .6


def signals(net_load, price, mu, deadline):
    rpcd = np.array([-net_load / RENEWABLE_SCALE,
                     (price - PRICE_BASE) / PRICE_SCALE,
                     (mu - MU_BASE) / MU_SCALE, deadline])
    if not np.isfinite(rpcd).all():
        raise ValueError("RPCD inputs must be finite")
    return rpcd.clip(0., 1.)
