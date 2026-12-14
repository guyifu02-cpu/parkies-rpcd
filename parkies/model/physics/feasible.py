# -*- coding: utf-8 -*-
"""统一物理可行域：包络、协调器、安全层共用的唯一可行域入口。

同一物理边界只在“一份”计算里定义：

* HVAC：物理舒适比例带 ``[lo, hi]``、设备比例投影实际能到达的像
  ``[low, high]``、以及唯一一次数值投影 ``clip(clip(r, hvac_min, 1), lo, hi)``；
* BES：终端可恢复带 ``(low, high, future_charge, future_discharge)``，
  包络与安全层只是取用不同的裕度参数（``bes_recoverability_margin`` 与
  ``gsaom_bes_guard_margin_kwh``），公式本身仍只有 ``resources.bes`` 一份；
* EV：由统一动态能量边界 ``E_low`` 派生的逐车型强制充电功率与 V2G 可放功率。

底层器件公式仍由 ``resources``（hvac / bes / ev_state）提供；本模块只负责
把同一份物理边界组合成调度真正使用的可行域，让三层调用同一结果，不再
各自重算热平衡、反复裁剪或重复读取边界。
"""
from __future__ import annotations

import numpy as np

from parkies.model.resources import bes as _bes
from parkies.model.resources import hvac as _hvac


# ======================================================================
# HVAC：物理比例带 → 投影像 → 唯一投影
# ======================================================================
def hvac_ratio_band(env, t: int, comfort_on: bool):
    """物理舒适带：楼栋 HVAC 功率比例的可行区间 ``[lo, hi]``。

    关闭舒适投影时 ``resources.hvac.physical_ratio_bounds`` 返回标量
    ``(0.0, 1.0)``；其余情况返回楼栋数组。两种形式都可直接用于 ``np.clip``。
    """
    return _hvac.physical_ratio_bounds(env, int(t), bool(comfort_on))


def hvac_ratio_image(env, t: int, comfort_on: bool, hvac_min: float, band=None):
    """物理投影实际能到达的像 ``[low, high]``。

    ``P(r) = clip(clip(r, hvac_min, 1), lo, hi)`` 的像为
    ``[clip(hvac_min, lo, hi), clip(1, lo, hi)]``。包络用这个像导出 HVAC
    充/放余量，所以协调器在余量内分配后的功率仍落在像内，不需要再裁剪。
    """
    n = int(env.cfg.n_buildings)
    if band is None:
        band = hvac_ratio_band(env, t, comfort_on)
    lo, hi = band
    hmin = float(np.clip(float(hvac_min), 0.0, 1.0))
    low = np.clip(np.full(n, hmin), lo, hi)
    high = np.clip(np.ones(n), lo, hi)
    return low, high


def hvac_ratio_limits(env, t: int, enabled: bool, comfort_on: bool, hvac_min: float, band=None):
    """包络用：返回 ``(low, high, band)``；HVAC 关闭时全零且 ``band=None``。

    与 ``resources.hvac.ratio_limits`` 逐位一致，同时把原始物理带 ``band``
    带出，供协调器/安全层复用，不再重算热平衡与舒适带。
    """
    n = int(env.cfg.n_buildings)
    if not bool(enabled):
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float), None
    if band is None:
        band = hvac_ratio_band(env, t, comfort_on)
    low, high = hvac_ratio_image(env, t, comfort_on, hvac_min, band)
    # 统一以楼栋数组存储物理带（关闭舒适投影时底层返回标量 (0, 1)）。
    lo_b, hi_b = band
    band_arr = (
        np.broadcast_to(np.asarray(lo_b, dtype=float), (n,)),
        np.broadcast_to(np.asarray(hi_b, dtype=float), (n,)),
    )
    return low, high, band_arr


def project_hvac_ratio(env, t: int, hr_b, hvac_enabled: bool = True,
                       comfort_on: bool = True, hvac_min: float = 0.0, band=None):
    """唯一的 HVAC 数值投影：先限制设备出力，再施加物理舒适带。

    与 ``resources.hvac._project_hvac_physical_ratio`` 逐位一致；传入 ``band``
    时不再重算 ``physical_ratio_bounds``。
    """
    n = int(env.cfg.n_buildings)
    if not bool(hvac_enabled):
        return np.zeros(n, dtype=float)
    if band is None:
        band = hvac_ratio_band(env, t, comfort_on)
    lo, hi = band
    ratio = np.asarray(hr_b, dtype=float).reshape(-1)
    if ratio.size != n:
        ratio = np.resize(ratio, n)
    ratio = np.clip(ratio, max(float(hvac_min), 0.0), 1.0)
    return np.clip(ratio, lo, hi)


def hvac_projection_is_identity(env, t: int, hr_b, hvac_enabled: bool,
                                comfort_on: bool, hvac_min: float, band=None) -> bool:
    """投影是否为恒等映射（输入已在投影像内且满足设备比例区间）。

    ``P`` 只做 clip、不产生新数值；像内输入经 ``P`` 后逐位不变，因此安全层
    可以据此跳过重复裁剪，只保留守卫判定。
    """
    if not bool(hvac_enabled):
        return False
    if band is None:
        band = hvac_ratio_band(env, t, comfort_on)
    lo, hi = band
    ratio = np.asarray(hr_b, dtype=float).reshape(-1)
    n = int(env.cfg.n_buildings)
    if ratio.size != n:
        ratio = np.resize(ratio, n)
    hmin = max(float(hvac_min), 0.0)
    return bool(np.all(ratio >= hmin) and np.all(ratio <= 1.0)
                and np.all(ratio >= lo) and np.all(ratio <= hi))


# ======================================================================
# BES：终端可恢复带（公式唯一来源在 resources.bes.terminal_band）
# ======================================================================
def bes_terminal_band(env, t: int, margin: float):
    """BES 终端可恢复带 ``(low, high, future_charge, future_discharge)``。"""
    return _bes.recovery_band(env.cfg, int(t), float(margin))


def bes_recoverable_band(env, t: int):
    """包络口径的终端带（裕度 = ``bes_recoverability_margin``）。"""
    return bes_terminal_band(env, t, env.cfg.bes_recoverability_margin)


def bes_guard_band(env, t: int):
    """安全层口径的终端带（裕度 = ``gsaom_bes_guard_margin_kwh``）。"""
    return bes_terminal_band(env, t, env.cfg.gsaom_bes_guard_margin_kwh)


def bes_recoverable_floor(env, t: int) -> float:
    """包络/顶峰支撑使用的可恢复 SOC 下限（委托 ``resources.bes`` 的唯一实现）。"""
    return float(_bes._bes_recoverability_limits(env, int(t))[0])


# ======================================================================
# EV：统一 E_low 边界 → 逐车型充/放功率
# ======================================================================
def ev_power_bounds(states, eta_dis: float, dt: float):
    """由统一 ``EVControlState`` 派生逐车型 (强制充电 kW, V2G 可放 kW)。

    * 强制充电：``urgent_kw = min(p_ch, deadline_deficit / (eta_ch · dt))``；
    * V2G 可放：``v2g_margin · eta_dis / dt``。

    包络（must / flex / dis 上限）与安全层 EV 守卫读取同一份换算，不再各自
    重写 ``E_low`` 余量到功率的公式。
    """
    eta_dis = float(eta_dis)
    dt = max(float(dt), 1e-9)
    charge = np.asarray([float(st.urgent_kw) for st in states], dtype=float)
    v2g = np.asarray(
        [max(0.0, float(st.v2g_margin)) * eta_dis / dt for st in states],
        dtype=float,
    )
    return charge, v2g
