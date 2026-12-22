"""v2/models/carbon.py
未来必要排放估算（用于碳配额预留）：
    B_available = B_remain - Ê_{t+1:T}
逐时段必要购电 = 基础电负荷 + HVAC 必要 + EV 必要 + BES 必要 - 风光出力。
影子设备沿最小必要功率推进，随实际设备状态滚动刷新。
"""
import numpy as np


def necessary_emissions(day, dt, horizon, devices, start=0):
    hvac, bes, ev = devices
    renewable = np.asarray(day.pv, float) + np.asarray(day.wind, float)
    load = np.asarray(day.load, float)
    mu = np.asarray(day.mu, float)
    emissions = np.zeros(horizon)

    for s in range(start, horizon):
        # 1) 本时段最小必要功率
        P_hvac, _, _ = hvac.feasible_bounds(s)
        _, P_bes, _ = bes.feasible_bounds(s)
        P_ev, _, _ = ev.feasible_bounds(s)

        # 2) 只计从电网取电的部分（必要放电不抵扣，偏保守）
        P_dev = max(P_hvac, 0.) + max(P_ev, 0.) + max(P_bes, 0.)
        P_grid = max(load[s] - renewable[s] + P_dev, 0.)
        emissions[s] = P_grid * mu[s] * dt

        # 3) 影子设备沿最小必要功率推进一步
        hvac.step(s, P_hvac)
        bes.step(s, P_bes)
        ev.step(s, P_ev)
    return emissions
