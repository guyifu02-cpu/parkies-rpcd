"""未来必要排放估算。

论文第 4.2 节的安全边界要求把"未来刚性需求"的排放先从剩余配额中预留出来：

    B_t^available = B_t^remain - Ê_{t+1:T}^necessary
    μ_t · P_t^grid · Δt ≤ B_t^available

必要排放是各时段不可避免的电网购电量乘以该时段的电网碳强度，逐时段由四部分构成：

  1. 基础电负荷：负荷扣除该时段可利用的新能源出力，刚性不可移；
  2. HVAC 必要舒适功率：使各楼群温度仍可达舒适带的最小功率；
  3. EV 必要补能：离站前必须达到目标电量所需的最小充电功率；
  4. BES 必要终端恢复：日末回到目标电量所需的最小充电功率。

新能源出力先抵扣基础电负荷再抵扣设备需求，因此新能源越多、必要排放越少。
必要功率由影子设备沿最小可行轨迹推进得到，随实际设备状态滚动刷新。
"""
import numpy as np


def necessary_emissions(day, dt, horizon, devices, start=0):
    """按最小必要功率推进影子设备，返回逐时段必要排放（kg CO2）。

    devices 为 (hvac, bes, ev) 影子设备实例，其状态应与实际设备在 start 时刻一致；
    函数就地推进这些影子实例。返回长度为 horizon 的数组，start 之前的时段记 0。
    """
    hvac, bes, ev = devices
    renewable = np.asarray(day.pv, float) + np.asarray(day.wind, float)
    load = np.asarray(day.load, float)
    mu = np.asarray(day.mu, float)
    emissions = np.zeros(horizon)
    for s in range(start, horizon):
        h_low, _, _ = hvac.bounds(s)
        b_low, b_mid, _ = bes.bounds(s)
        e_low, _, _ = ev.bounds(s)
        # 只把会从电网取电的必要功率计入；必要的放电不抵扣未来排放，偏保守。
        demand = max(h_low, 0.) + max(e_low, 0.) + max(b_mid, 0.)
        grid = max(load[s] - renewable[s] + demand, 0.)
        emissions[s] = grid * mu[s] * dt
        # 影子设备沿最小必要功率推进，得到下一时段的必要功率。
        hvac.step(s, h_low)
        bes.step(s, b_mid)
        ev.step(s, e_low)
    return emissions
