"""园区调度信息，输入均取自当前时刻。"""
import numpy as np


def signals(net_load, price, mu, deadline):
    """风光富余功率按 400 kW 归一化，电价为元/kWh，碳强度为 kg/kWh。"""
    rpcd = np.array([-net_load / 400, (price - .3) / .9, (mu - .3) / .6, deadline])
    if not np.isfinite(rpcd).all():
        raise ValueError("RPCD inputs must be finite")
    return rpcd.clip(0., 1.)
