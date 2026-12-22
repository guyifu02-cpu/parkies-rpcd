"""v2/control/safety.py
安全投影：把协调后的功率投影到
    {P_low <= P <= P_high} ∩ {P_HVAC + P_BES + P_EV <= cap}
KKT 解为 clip(P - λ, P_low, P_high)，总功率对 λ 单调不增，用二分求 λ。
存在可再生富余（net + sum(P) < 0）时，只回收自愿放电，设备强制放电保留。
"""
import numpy as np


# %% 1. 安全投影
def project(coordinated, bounds, cap, *, net=None):
    """返回 (投影后功率, 进线缺口)。"""
    # 1) 校验输入
    power = np.asarray(coordinated, float)
    box = np.asarray(bounds, float)
    if box.shape != (3, 3) or power.shape != (3,):
        raise ValueError("Expected three devices and three bounds per device")
    if not np.isfinite(power).all() or not np.isfinite(box).all() or (np.diff(box) < 0).any():
        raise ValueError("Invalid powers or device bounds")
    if np.isnan(cap) or cap == -np.inf:
        raise ValueError("Invalid power cap")

    low, _, high = box.T

    # 2) 设备下限之和已超过上限：必然超限，给下限并记录缺口
    if low.sum() > cap:
        return low.copy(), float(low.sum() - cap)

    # 3) 先按设备区间裁剪
    result = power.clip(low, high)

    # 4) 总功率超上限时按 KKT 投影 clip(power - λ, low, high)
    if result.sum() > cap:
        left, right = 0., max(power - low)
        for _ in range(50):
            mid = (left + right) / 2
            if (power - mid).clip(low, high).sum() > cap:
                left = mid
            else:
                right = mid
        result = (power - right).clip(low, high)

    # 5) 禁止反送：只收回为弃电而主动放电的部分
    if net is not None and net + result.sum() < 0:
        relief = np.maximum(0., np.minimum(high, 0.) - result)
        if relief.sum() > 0:
            result += relief * min(1., (-net - result.sum()) / relief.sum())
    return result, 0.
