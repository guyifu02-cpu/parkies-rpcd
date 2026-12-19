"""设备可行区间与共享进线约束的欧氏投影。"""
import numpy as np


def project(coordinated, bounds, cap, *, net=None):
    """返回执行功率和不可避免的超限量（kW）。区间已包含设备恢复要求。"""
    power = np.asarray(coordinated, float)
    box = np.asarray(bounds, float)
    if box.shape != (3, 3) or power.shape != (3,):
        raise ValueError("Expected three devices and three bounds per device")
    if not np.isfinite(power).all() or not np.isfinite(box).all() or (np.diff(box) < 0).any():
        raise ValueError("Invalid powers or device bounds")
    if np.isnan(cap) or cap == -np.inf:
        raise ValueError("Invalid power cap")
    low, _, high = box.T
    if low.sum() > cap:
        return low.copy(), float(low.sum() - cap)
    result = power.clip(low, high)
    if result.sum() > cap:
        # KKT 解为 clip(power - λ, low, high)，总功率对 λ 单调不增。
        left, right = 0., max(power - low)
        for _ in range(50):
            mid = (left + right) / 2
            if (power - mid).clip(low, high).sum() > cap:
                left = mid
            else:
                right = mid
        result = (power - right).clip(low, high)
    # 禁止反送时，不为弃电而主动放电。终端恢复要求的强制放电仍保留。
    if net is not None and net + result.sum() < 0:
        relief = np.maximum(0., np.minimum(high, 0.) - result)
        if relief.sum() > 0:
            result += relief * min(1., (-net - result.sum()) / relief.sum())
    return result, 0.
