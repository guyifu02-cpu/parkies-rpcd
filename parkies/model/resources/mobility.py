"""按日构造连接窗口和行驶电量。时刻用小时，行程能量按车型容量折算。"""
import numpy as np

# 跨午夜的停靠段只登记一次，结束时刻可超过 24。行程的第三项为每小时耗电比例。
_SCHEDULES = {
    "private": (((9, 17), (20, 31)), ((7, 9, .080), (17, 19, .070))),
    "taxi": (((11, 13),), ((8, 11, .045), (14, 18, .060))),
    "bus": (((10, 14), (22, 29)), ((6, 9, .035), (16, 20, .045))),
    "logistic": (((18, 32),), ((7, 11, .060), (15, 17, .040))),
}
_DWELL = {"typed": 1., "long_plus20": 1.2, "short_minus20": .8,
          "uniform": 1., "commute": 1., "typed_uniform_energy": 1., "legacy": 1.}


def _plugged(windows, scale, slots):
    """固定到站时刻，移动离站点。至少留一小时离场，避免相邻窗口合并。"""
    result = np.zeros(24 * slots, dtype=bool)
    for i, (start, stop) in enumerate(windows):
        next_start = windows[i + 1][0] if i + 1 < len(windows) else windows[0][0] + 24
        duration = min(round((stop - start) * slots * scale), (next_start - start - 1) * slots)
        result[(start * slots + np.arange(duration)) % result.size] = True
    return result


def _daily_fraction(trips):
    return sum((end - start) * rate for start, end, rate in trips)


def _vehicle_day(name, cap, mode, slots):
    typ = next((key for key in _SCHEDULES if key in name.lower()), "logistic")
    windows, trips = _SCHEDULES[typ]
    fraction = _daily_fraction(trips)
    if mode in ("uniform", "commute"):
        windows, trips = _SCHEDULES["private"]
    if mode in ("uniform", "typed_uniform_energy"):
        fraction = _daily_fraction(_SCHEDULES["private"][1])
    plugged = _plugged(windows, _DWELL[mode], slots)
    energy = np.zeros_like(plugged, dtype=float)
    for start, end, rate in trips:
        if mode == "legacy":
            # 仅为复现旧小时基线保留物流车 07–08 时的重叠。
            energy[start:end] = rate * cap
            continue
        # 离站推迟时允许行程顺延，至下一次返场或下一段行程为止。
        starts = [a for a, _ in windows if a > start] + [a for a, _, _ in trips if a > start]
        candidates = np.arange(start * slots, min(starts, default=24) * slots)
        indices = candidates[~plugged[candidates]][:(end - start) * slots]
        if not indices.size:
            raise ValueError(f"{name}: no unplugged time for trip {start}-{end}")
        # 延长接入只压缩行驶时间，行程总电量保持不变。
        energy[indices] = rate * cap * (end - start) / indices.size
    if mode != "legacy":
        energy *= fraction / _daily_fraction(trips)
    return plugged, energy


def mobility_profiles(cfg, fleet):
    """场景先确定全日计划，再应用可选的出行扰动。"""
    mode = cfg.ev_mobility_profile
    if mode == "auto":
        mode = "legacy" if cfg.dt == 1 else "typed"
    if mode not in _DWELL or (mode == "legacy" and cfg.dt != 1):
        raise ValueError(f"Invalid ev_mobility_profile {mode!r} for dt={cfg.dt}")
    slots = round(1 / cfg.dt)
    drive = np.zeros((fleet.n_types, cfg.horizon))
    available = np.zeros_like(drive, dtype=bool)
    for i, typ in enumerate(fleet.types):
        plugged, energy = _vehicle_day(str(typ[0]), fleet.cap_by_type[i], mode, slots)
        available[i], drive[i] = plugged[:cfg.horizon], energy[:cfg.horizon]
    if not cfg.ev_stochastic or not fleet.n_types:
        return available, drive
    seed = cfg.behavior_seed if cfg.behavior_seed is not None else cfg.scenario_seed
    rng = np.random.default_rng(int(cfg.seed if seed is None else seed) * 7919 + 13)
    for i in range(fleet.n_types):
        shift = int(round(rng.normal(0., cfg.ev_arrival_sigma) * slots))
        if shift:
            available[i] = np.roll(available[i], shift)
            drive[i] = np.roll(drive[i], shift)
        event = rng.random()
        if event < cfg.ev_no_trip_prob:
            available[i] = True
            drive[i] = 0.
        elif event < cfg.ev_no_trip_prob + cfg.ev_early_return_prob:
            advance_last_return(available[i], drive[i], slots)
        sigma = cfg.ev_mileage_sigma
        if sigma > 0:
            drive[i] *= np.clip(1. + rng.normal(0., sigma), max(0., 1. - 3. * sigma), 1. + 3. * sigma)

    fleet.soc_init = [
        float(np.clip(soc * (1. + rng.normal(0., cfg.ev_soc_sigma)), low, high))
        for soc, low, high in zip(fleet.soc_init, fleet.soc_min, fleet.soc_max)
    ]
    return available, drive


def advance_last_return(available: np.ndarray, drive: np.ndarray, slots=1) -> None:
    """将最后一次返场提前一小时，仅缩短对应的出行段。"""
    returns = np.flatnonzero(~available & np.roll(available, -1))
    if returns.size:
        slot = int(returns[-1])
        for offset in range(slots):
            k = (slot - offset) % available.size
            if available[k]:
                break
            available[k] = True
            drive[k] = 0.0
