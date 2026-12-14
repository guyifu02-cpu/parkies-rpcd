"""楼栋热储能、舒适边界、功率投影与簇级协调。"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Tuple

import numpy as np

from parkies.model.config import BuildingConfig, HVACConfig


def _hvac_neutral_baseline_sum(env, t: int) -> float:
    """Neutral HVAC power used only for RPCD net-renewable adequacy.

    It estimates the HVAC demand needed to keep buildings near the middle of
    their comfort bands.  This avoids treating high PV as surplus when the
    base + expected HVAC demand is already high.
    """
    try:
        tmin, tmax = env.ges.comfort_bounds(env, t)
        p_base = env.ges.comfort_neutral_baseline_power(env, t, tmin, tmax)
        return float(np.sum(p_base))
    except Exception:
        return 0.0


# ======================================================================
# HVAC 聚合（原 ges.GeneralizedStorageMetrics，已并入本模块）
# ======================================================================

def operating_schedule(cfg: HVACConfig, hour, work, outdoor, chi, tmin, tmax):
    """按钟点选择第一个匹配段，未覆盖时使用工作日默认值。"""
    for start, stop, enabled, comfort, minimum in cfg.hvac_schedule:
        if start <= hour < stop:
            break
    else:
        enabled = comfort = True
        minimum = cfg.hvac_min_ratio_work + cfg.hvac_min_work_extra * work
    margin = cfg.hvac_free_cooling_margin
    if comfort and ((chi < 0 and outdoor < tmin[0] - margin)
                    or (chi > 0 and outdoor > tmax[0] + margin)):
        minimum = 0.0
    return enabled, comfort, minimum


# 舒适带只取决于当日工况表 data["work"]，按 episode 内容签名缓存，
# 避免每步为 10 栋楼重复做 numpy 标量索引。
_WORK_MASK_CACHE: dict = {"key": None, "value": None}


def _work_mask(env: Any):
    """各时段是否工作（``data["work"] > 0.5``），按内容签名缓存。

    返回 None 表示工况表不可用，调用方回退到原始表达式，异常行为不变。
    """
    data = getattr(env, "data", None)
    raw = None
    if isinstance(data, dict):
        try:
            raw = data.get("work")
        except Exception:
            raw = None
    arr = None
    key = None
    try:
        arr = np.asarray(raw, dtype=float)
        key = (arr.shape, arr.tobytes())
    except Exception:
        arr = None
    cache = _WORK_MASK_CACHE
    if arr is not None and cache["key"] == key:
        return cache["value"]
    if arr is None:
        cache["key"] = None
        cache["value"] = None
        return None
    value = arr > 0.5
    cache["key"] = key
    cache["value"] = value
    return value


def comfort_bounds(env: Any, t: int) -> Tuple[np.ndarray, np.ndarray]:
    d = env.data
    mask = _work_mask(env)
    if mask is not None:
        work = bool(mask[min(t, env.cfg.horizon - 1)])
    else:
        work = bool(d["work"][min(t, env.cfg.horizon - 1)] > 0.5)
    if work:
        return env.cfg.temp_min_work.copy(), env.cfg.temp_max_work.copy()
    return env.cfg.temp_min_off.copy(), env.cfg.temp_max_off.copy()

def hvac_esoc(cfg, temp: np.ndarray, tmin: np.ndarray, tmax: np.ndarray, *, clip: bool = True) -> np.ndarray:
    """Equivalent SOC of HVAC/building thermal storage.

    Cooling mode: lower indoor temperature means more stored cooling energy.
    Heating mode: higher indoor temperature means more stored heating energy.
    """
    temp = np.asarray(temp, dtype=float)
    span = np.maximum(np.asarray(tmax, dtype=float) - np.asarray(tmin, dtype=float), 1e-6)
    if float(cfg.thermal_chi) < 0:
        esoc = (np.asarray(tmax, dtype=float) - temp) / span
    else:
        esoc = (temp - np.asarray(tmin, dtype=float)) / span
    return np.clip(esoc, 0.0, 1.0) if clip else esoc


def interior_ratio(env, t, ratio, hvac_min, gain, *, clip_esoc):
    """按簇调整功率。调度使用原始 ESOC，末端投影使用物理区间内的 ESOC。"""
    cfg = env.cfg
    work = env.data["work"][t] > 0.5 or 6 <= t * cfg.dt < 8
    if work:
        tmin, tmax = cfg.temp_min_work, cfg.temp_max_work
        lower, upper = cfg.hvac_esoc_min_work, cfg.hvac_esoc_max_work
    else:
        tmin, tmax = cfg.temp_min_off, cfg.temp_max_off
        lower, upper = cfg.hvac_esoc_min_off, cfg.hvac_esoc_max_off
    esoc = hvac_esoc(cfg, env.temp, tmin, tmax, clip=clip_esoc)
    result = np.asarray(ratio, dtype=float).copy()
    for cluster in np.unique(env.cl):
        mask = env.cl == cluster
        avg = float(np.mean(esoc[mask]))
        if avg > upper:
            result[mask] = np.minimum(result[mask], hvac_min + gain * max(0., upper - lower))
        elif avg < lower:
            result[mask] = np.maximum(result[mask], hvac_min + gain)
    return result, esoc


def cluster_reduce(env: Any, values: np.ndarray, how: str = "mean") -> np.ndarray:
    """楼栋 -> 簇 的聚合统一入口（how="mean" 或 "sum"）。"""
    values = np.asarray(values, dtype=float)
    n_cl = env.cfg.n_clusters if getattr(env, "use_clusters", False) else env.cfg.n_buildings
    out = np.zeros(n_cl, dtype=float)
    reduce_fn = np.sum if how == "sum" else np.mean
    for ci in range(n_cl):
        mask = (env.cl == ci)
        if np.sum(mask) > 0:
            out[ci] = float(reduce_fn(values[mask]))
        else:
            out[ci] = float(values[ci % len(values)]) if len(values) else 0.0
    return out


def cluster_mean(env: Any, values: np.ndarray) -> np.ndarray:
    return cluster_reduce(env, values, "mean")

def thermal_parameters(building: BuildingConfig, hvac: HVACConfig, dt):
    """对恒定输入的一阶热平衡做精确离散化，保留配置中的小时模板。"""
    if dt == 1:
        return building, hvac
    a = np.asarray(building.thermal_a, dtype=float)
    if np.any((a < 0) | (a > 1)):
        raise ValueError("thermal_a must be in [0, 1]")
    step_a = a ** dt
    gain = np.divide(1 - step_a, 1 - a, out=np.full_like(a, dt), where=a != 1)
    return (replace(building, thermal_a=step_a, internal_gain_b=gain * building.internal_gain_b),
            replace(hvac, hvac_b=gain * hvac.hvac_b))


def free_temperature(cfg: BuildingConfig, temp, outdoor, internal):
    """无暖通功率时的下一步室温，供基线、投影与实际热平衡共用。"""
    inertia = np.asarray(cfg.thermal_a)
    return inertia * temp + (1.0 - inertia) * outdoor + np.asarray(cfg.internal_gain_b) * internal


def adjusted_comfort_band(cfg: HVACConfig, cooling: bool, price, tmin, tmax):
    """预冷或预热放宽储能一侧的温度约束，释放期则放宽相反一侧。"""
    if price < 0.45:
        phase, width = "precool", cfg.gta_precool_temp
    elif price > 0.95:
        phase, width = "release", cfg.gta_release_temp
    else:
        return "normal", tmin, tmax
    if cooling == (phase == "precool"):
        return phase, tmin - width, tmax
    return phase, tmin, tmax + width


def comfort_neutral_baseline_power(env: Any, t: int, tmin: np.ndarray, tmax: np.ndarray) -> np.ndarray:
    """Baseline HVAC power that approximately keeps next temperature near comfort middle.

    This is used only for metrics/teacher interpretation. It is not a hard
    tracking target.  Positive deviation from this baseline means HVAC virtual
    storage charging; negative deviation means HVAC virtual discharge/release.
    """
    cfg = env.cfg
    d = env.data
    tt = min(t, cfg.horizon - 1)
    target = 0.5 * (np.asarray(tmin, dtype=float) + np.asarray(tmax, dtype=float))
    pred_no = free_temperature(env.step_building, env.temp, d["tout"][tt], d["internal"][:, tt])
    denom = float(cfg.thermal_chi) * env.step_hvac.hvac_b
    # T_next = pred_no + chi*b*P => P = (target - pred_no)/(chi*b)
    p = (target - pred_no) / np.where(np.abs(denom) < 1e-9, np.sign(denom) * 1e-9 + 1e-9, denom)
    return np.clip(p, 0.0, cfg.hvac_p_max)


#: 导入时的中性基线实现。被替换（monkeypatch）时向量化路径不适用，
#: 调用方回退到逐点计算，数值与原实现保持一致。
_COMFORT_NEUTRAL_IMPL = comfort_neutral_baseline_power


def comfort_neutral_baseline_power_series(env: Any, ks) -> np.ndarray:
    """多时段 HVAC 中性基线功率（按楼栋求和），一次 numpy 计算。

    与逐个时段调用 :func:`comfort_neutral_baseline_power` 再求和逐位一致：
    目标温度、预测温度、归一化系数与裁剪的运算顺序完全相同，只是把
    ``N`` 个时段 × ``n_buildings`` 栋楼合成一次 ``(N, n_buildings)`` 运算。
    """
    if comfort_neutral_baseline_power is not _COMFORT_NEUTRAL_IMPL:
        raise RuntimeError("comfort_neutral_baseline_power has been replaced")
    cfg = env.cfg
    d = env.data
    k_arr = np.asarray(ks, dtype=int).reshape(-1)
    if k_arr.size == 0:
        return np.zeros(0, dtype=float)
    tt = np.minimum(k_arr, cfg.horizon - 1)
    mask = _work_mask(env)
    if mask is None:
        raise RuntimeError("work schedule is unavailable")
    flags = mask[tt]
    # 舒适带只有「工作/离岗」两种，各自取一次（与逐点调用 env.ges 相同）。
    target = np.zeros((k_arr.size, int(cfg.n_buildings)), dtype=float)
    rows = np.flatnonzero(flags)
    if rows.size:
        tmin, tmax = env.ges.comfort_bounds(env, int(k_arr[int(rows[0])]))
        target[rows] = 0.5 * (np.asarray(tmin, dtype=float) + np.asarray(tmax, dtype=float))
    rows = np.flatnonzero(~flags)
    if rows.size:
        tmin, tmax = env.ges.comfort_bounds(env, int(k_arr[int(rows[0])]))
        target[rows] = 0.5 * (np.asarray(tmin, dtype=float) + np.asarray(tmax, dtype=float))
    bld = env.step_building
    inertia = np.asarray(bld.thermal_a, dtype=float)
    gain = np.asarray(bld.internal_gain_b, dtype=float)
    temp = np.asarray(env.temp, dtype=float)
    outdoor = np.asarray(d["tout"], dtype=float)[tt]
    internal = np.asarray(d["internal"], dtype=float).T[tt]
    # free_temperature 对温度是仿射的；这里保留与 free_temperature 相同的
    # 逐项运算顺序，因此每个元素与逐点调用逐位一致。
    pred_no = (inertia[None, :] * temp[None, :]
               + (1.0 - inertia)[None, :] * outdoor[:, None]
               + gain[None, :] * internal)
    # denom 是逐楼栋向量（hvac_b 逐楼），归一化与兜底与逐点实现完全一致。
    denom = float(cfg.thermal_chi) * env.step_hvac.hvac_b
    denom = np.where(np.abs(denom) < 1e-9, np.sign(denom) * 1e-9 + 1e-9, denom)
    p = (target - pred_no) / denom
    return np.sum(np.clip(p, 0.0, cfg.hvac_p_max), axis=1)


def hvac_esoc_cluster(env: Any, t: int | None = None) -> np.ndarray:
    """Cluster-level HVAC ESOC at the current temperature."""
    tt = env.t if t is None else int(t)
    tmin, tmax = comfort_bounds(env, max(0, min(tt, env.cfg.horizon - 1)))
    return cluster_mean(env, hvac_esoc(env.cfg, env.temp, tmin, tmax))

def state_features(env: Any, t: int) -> list[float]:
    tmin, tmax = comfort_bounds(env, t)
    esoc_b = hvac_esoc(env.cfg, env.temp, tmin, tmax)
    return list(cluster_mean(env, esoc_b))


def add_candidates(cand, envlp, hvac_ch_budget: float, hvac_dis_budget: float) -> None:
    """按热储能余量给楼簇排序；方向和幅度都来自 Actor 预算。

    紧迫度只用包络里的物理量：簇内热储能低于/高于固定日程参考点的幅度。
    电价、碳价、队列影子价不参与排序——经济取舍由 Actor 通过预算与奖励学习。
    排序键 = 紧迫度 × 剩余预算份额，份额 = 本方向预算 ÷ 本方向包络总容量。
    """
    if max(hvac_ch_budget, hvac_dis_budget) <= 0:
        return
    n_cl = len(envlp.hvac_ch_max_by_cluster)
    cap_ch = float(np.sum(envlp.hvac_ch_max_by_cluster))
    cap_dis = float(np.sum(envlp.hvac_dis_max_by_cluster))
    share_ch = float(hvac_ch_budget) / max(cap_ch, 1e-9) if hvac_ch_budget > 0 else 0.0
    share_dis = float(hvac_dis_budget) / max(cap_dis, 1e-9) if hvac_dis_budget > 0 else 0.0
    for ci in range(n_cl):
        esoc = float(envlp.hvac_esoc_by_cluster[ci]) if ci < len(envlp.hvac_esoc_by_cluster) else 0.5
        target = (float(envlp.hvac_esoc_target_by_cluster[ci])
                  if ci < len(envlp.hvac_esoc_target_by_cluster) else 0.5)
        priority_ch = max(0.0, target - esoc) * share_ch if hvac_ch_budget > 0 else -np.inf
        priority_dis = max(0.0, esoc - target) * share_dis if hvac_dis_budget > 0 else -np.inf
        if priority_ch >= priority_dis:
            cand.add("hvac", ci, "ch", priority_ch,
                     min(float(envlp.hvac_ch_max_by_cluster[ci]), float(hvac_ch_budget)), "hvac_ch")
        else:
            cand.add("hvac", ci, "dis", priority_dis,
                     min(float(envlp.hvac_dis_max_by_cluster[ci]), float(hvac_dis_budget)), "hvac_dis")


# ======================================================================
# 自 env.ParkIESEnv 逐字迁出
# ======================================================================

def _hvac_actor_intent_to_ratio(env, t: int, hvac_action, hvac_enabled: bool = True,
                                comfort_on: bool = True, hvac_min: float = 0.0):
    """Map actor HVAC intent to building-level HVAC ratios.

    Unlike the old direct [-1,1] -> [0,1] power mapping, this treats the
    action as a generalized-storage call around the neutral comfort baseline:
    positive means virtual charging/pre-cooling; negative means release.
    The actual kW are bounded by the real-time HVAC envelope and allocated
    inside each cluster using ESOC-consistency weights.

    """
    cfg = env.cfg
    n_b = int(cfg.n_buildings)
    n_cl = cfg.n_clusters if env.use_clusters else n_b
    if not hvac_enabled:
        return np.zeros(n_b, dtype=float)
    hvac_action = np.asarray(hvac_action, dtype=float).reshape(-1)
    if hvac_action.size < n_cl:
        hvac_action = np.resize(hvac_action, n_cl)
    # Strict raw-DRL baselines do not use the generalized-storage HVAC
    # action around a comfort-neutral expert baseline.  Each cluster action
    # is mapped directly from [-1, 1] to the physical HVAC ratio range
    # [hvac_min, 1], then only physical clipping is applied.
    if (bool(cfg.baseline_strict_physical_only)
            and bool(cfg.baseline_direct_physical_hvac_action)):
        hr_direct = np.zeros(n_b, dtype=float) + float(hvac_min)
        for ci in range(n_cl):
            mask = (env.cl == ci)
            if np.sum(mask) == 0:
                continue
            act = float(np.clip(hvac_action[ci], -1.0, 1.0))
            ratio = float(hvac_min) + 0.5 * (act + 1.0) * (1.0 - float(hvac_min))
            hr_direct[mask] = ratio
        return _project_hvac_physical_ratio(
            env, t, hr_direct, hvac_enabled, bool(comfort_on), float(hvac_min))
    try:
        tmin, tmax = env.ges.comfort_bounds(env, t)
        base = env.ges.comfort_neutral_baseline_power(env, t, tmin, tmax)
    except Exception:
        base = np.zeros(n_b, dtype=float)
    pmax = np.maximum(cfg.hvac_p_max, 1e-6)
    low, high = ratio_limits(env, t, hvac_enabled, comfort_on, hvac_min)
    lo, hi = low * pmax, high * pmax
    hp = np.clip(base, lo, hi)
    for ci in range(n_cl):
        mask = (env.cl == ci)
        if np.sum(mask) == 0:
            continue
        act = float(np.clip(hvac_action[ci], -1.0, 1.0))
        if abs(act) <= 1e-9:
            continue
        if act > 0.0:
            potential = np.zeros(n_b, dtype=float)
            potential[mask] = np.maximum(hi[mask] - hp[mask], 0.0)
            hp, _ = _apply_hvac_weighted_delta(env, hp, potential, act * float(np.sum(potential)), "charge", t)
        else:
            potential = np.zeros(n_b, dtype=float)
            potential[mask] = np.maximum(hp[mask] - lo[mask], 0.0)
            hp, _ = _apply_hvac_weighted_delta(env, hp, potential, abs(act) * float(np.sum(potential)), "discharge", t)
    return np.clip(hp / pmax, 0.0, 1.0)


def comfort_ratio_bounds(cfg: HVACConfig, cooling: bool, pred_no, tmin, tmax):
    """按楼栋独立求物理功率比边界。不可达时将上下界合并到中点。"""
    gain = np.maximum(cfg.hvac_b, 1e-6)
    if cooling:
        lower, upper = pred_no - tmax, pred_no - tmin
    else:
        lower, upper = tmin - pred_no, tmax - pred_no
    hp_lower = np.maximum(0.0, lower / gain)
    hp_upper = np.minimum(cfg.hvac_p_max, np.maximum(0.0, upper / gain))
    pmax = np.maximum(cfg.hvac_p_max, 1e-6)
    lo = np.clip(hp_lower / pmax, 0.0, 1.0)
    hi = np.clip(hp_upper / pmax, 0.0, 1.0)
    bad = lo > hi
    if np.any(bad):
        mid = 0.5 * (lo[bad] + hi[bad])
        lo[bad] = hi[bad] = mid
    return lo, hi


def physical_ratio_bounds(env, t: int, comfort_on: bool):
    cfg = env.cfg
    raw = cfg.baseline_strict_physical_only and cfg.baseline_disable_comfort_projection
    if raw or not cfg.ly_safety_layer or not comfort_on:
        return 0.0, 1.0
    k = min(int(t), cfg.horizon - 1)
    pred = free_temperature(env.step_building, env.temp, env.data["tout"][k], env.data["internal"][:, k])
    tmin, tmax = comfort_bounds(env, k)
    return comfort_ratio_bounds(env.step_hvac, cfg.thermal_chi < 0, pred, tmin, tmax)


def ratio_limits(env, t, enabled, comfort_on, hvac_min):
    """只预测一次热平衡，返回最小和最大请求分别投影后的楼栋比例。"""
    n = env.cfg.n_buildings
    if not enabled:
        return np.zeros(n), np.zeros(n)
    lo, hi = physical_ratio_bounds(env, t, comfort_on)
    low = np.clip(np.full(n, np.clip(float(hvac_min), 0., 1.)), lo, hi)
    high = np.clip(np.ones(n), lo, hi)
    return low, high


def _project_hvac_physical_ratio(env, t: int, hr_b, hvac_enabled: bool = True,
                                 comfort_on: bool = True, hvac_min: float = 0.0):
    """先限制设备出力，再按实验配置施加舒适投影。"""
    n = env.cfg.n_buildings
    if not hvac_enabled:
        return np.zeros(n, dtype=float)
    ratio = np.asarray(hr_b, dtype=float).reshape(-1)
    if ratio.size != n:
        ratio = np.resize(ratio, n)
    ratio = np.clip(ratio, max(float(hvac_min), 0.0), 1.0)
    lo, hi = physical_ratio_bounds(env, t, comfort_on)
    return np.clip(ratio, lo, hi)


def _apply_hvac_weighted_delta(env, hp, potential, amount: float, mode: str, t: int):
    """Apply a cluster/fairness-weighted HVAC power change.

    `potential` is the building-level available increase/decrease in kW.
    Positive mode="charge" adds HVAC power; mode="discharge" reduces HVAC
    power.  The total applied change is capped by `amount` and the envelope.

    """
    hp = np.asarray(hp, dtype=float).copy()
    potential = np.maximum(np.asarray(potential, dtype=float), 0.0)
    amount = float(max(amount, 0.0))
    avail = float(np.sum(potential))
    if amount <= 1e-9 or avail <= 1e-9:
        return hp, 0.0
    weights = _hvac_esoc_consistency_weights(env, t, mode)
    weighted = potential * weights
    if float(np.sum(weighted)) <= 1e-9:
        weighted = potential
    delta = weighted / max(float(np.sum(weighted)), 1e-9) * min(amount, avail)
    # Numerical guard: no building can receive more than its potential.
    overflow_iter = 0
    while np.any(delta > potential + 1e-8) and overflow_iter < 4:
        over = delta > potential
        excess = float(np.sum(delta[over] - potential[over]))
        delta[over] = potential[over]
        room = np.maximum(potential - delta, 0.0)
        if excess <= 1e-9 or float(np.sum(room)) <= 1e-9:
            break
        delta += room / max(float(np.sum(room)), 1e-9) * excess
        overflow_iter += 1
    delta = np.minimum(delta, potential)
    if str(mode).lower().startswith("ch"):
        hp = hp + delta
    else:
        hp = np.maximum(hp - delta, 0.0)
    return hp, float(np.sum(delta))


def _hvac_esoc_consistency_weights(env, t: int, mode: str):
    """Building-level weights for fair HVAC cluster allocation.

    Charging (pre-cooling) is biased to buildings with lower ESOC; releasing
    thermal storage is biased to buildings with higher ESOC.  This implements
    the ESOC-consistency principle from HVAC generalized-storage literature.
    """
    cfg = env.cfg
    try:
        tmin, tmax = env.ges.comfort_bounds(env, t)
        esoc_b = env.ges.hvac_esoc(env.temp, tmin, tmax)
        target_c = env.ges.hvac_esoc_targets(env, t)
    except Exception:
        return np.ones(cfg.n_buildings, dtype=float)
    w = np.ones(cfg.n_buildings, dtype=float) * 0.05
    for ci in range(cfg.n_clusters if env.use_clusters else cfg.n_buildings):
        mask = (env.cl == ci)
        if np.sum(mask) == 0:
            continue
        target = float(target_c[ci]) if ci < len(target_c) else 0.5
        if str(mode).lower().startswith("ch"):
            # Low ESOC buildings should receive more pre-cooling until the
            # cluster becomes consistent with the target.
            w[mask] += np.maximum(target - esoc_b[mask], 0.0)
            w[mask] += 0.25 * np.maximum(float(np.mean(esoc_b[mask])) - esoc_b[mask], 0.0)
        else:
            # High ESOC buildings can release more cooling without harming
            # comfort/fairness.
            w[mask] += np.maximum(esoc_b[mask] - target, 0.0)
            w[mask] += 0.25 * np.maximum(esoc_b[mask] - float(np.mean(esoc_b[mask])), 0.0)
    return np.maximum(w, 1e-6)
