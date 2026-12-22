"""v2/evaluate.py
策略评估：只汇总实际执行轨迹，逐日判定，不做跨日抵消。
    rollout(env, policy, day)      只返回当日汇总
    trajectory(env, policy, day)   返回逐步骤轨迹 + 汇总（口径与 rollout 一致）
约定：env.reset(day) 实际把 day 作为场景种子传给 scenario()。
"""
import math
import time

_TOTAL_KEYS = ("cost", "comfort", "bes_gap", "ev_gap")


def _totals_safe(totals):
    # 日达标：舒适、BES、EV、电网上限、碳超额都不超过 1e-6
    totals["safe"] = all(v <= 1e-6 for k, v in totals.items() if k != "cost")
    return totals


def rollout(env, policy, day):
    # 1) 重置环境
    obs = env.reset(day)
    totals = {key: 0. for key in _TOTAL_KEYS}
    grid_peak_excess = 0.

    # 2) 逐步执行并累计
    while True:
        obs, _, done, info = env.step(policy(obs))
        for key in totals:
            totals[key] += float(info[key])
        grid_peak_excess = max(grid_peak_excess, float(info["grid_excess"]))
        if done:
            break

    # 3) 收尾：电网取峰值超限，碳取日末超额，判定 safe
    totals["grid_excess"] = grid_peak_excess
    totals["carbon_excess"] = float(info["carbon_excess"])
    if not all(map(math.isfinite, totals.values())):
        raise ValueError("Non-finite daily result")
    return _totals_safe(totals)


def _margins(env, t):
    """三类可即时读取的余量（舒适 / BES / EV）；碳余量在 day_row 与 E7 单独算。"""
    # 1) 舒适余量：最不利楼群温度到舒适带并集边界的距离 / 半带宽
    low, high = (float(v) for v in env.hvac.band[t])
    half = max((high - low) / 2., 1e-9)
    comfort = min(min(float(v) - low, high - float(v)) for v in env.hvac.temp) / half

    # 2) BES 终端余量：(目标 - 当前电量) / 容量
    bes = (float(env.bes.target) - float(env.bes.energy)) / float(env.bes.capacity)

    # 3) EV 余量：接入中各组 (目标电量 - 当前电量) / 容量 的最小值
    values = []
    for index, cohort in enumerate(env.ev.cohorts):
        if cohort.arrival <= t * env.cfg.dt < cohort.departure:
            values.append((cohort.target * cohort.capacity - float(env.ev.energy[index]))
                          / cohort.capacity)
    return dict(comfort_margin=comfort, bes_margin=bes,
                ev_margin=min(values) if values else float("nan"))


def trajectory(env, policy, day):
    """逐日执行并保留时间序列，汇总口径与 rollout 完全一致。"""
    # 1) 重置
    obs = env.reset(day)
    dt = env.cfg.dt
    steps = []
    totals = {key: 0. for key in _TOTAL_KEYS}
    grid_peak_excess = 0.
    emitted = 0.

    # 2) 逐步执行，记录每步功率、碳、队列与余量
    while True:
        start = time.perf_counter()
        action = policy(obs)
        decision_ms = (time.perf_counter() - start) * 1e3
        obs, _, done, info = env.step(action)

        for key in totals:
            totals[key] += float(info[key])
        grid_peak_excess = max(grid_peak_excess, float(info["grid_excess"]))
        emitted += float(info["emission"])

        t = env.t - 1
        steps.append(dict(
            t=t, hour=t * dt, decision_ms=decision_ms,
            grid=float(info["grid"]), curtail=float(info["curtail"]),
            emission=float(info["emission"]), wear=float(info["wear"]),
            carbon_cost=float(info["carbon_cost"]), cost=float(info["cost"]),
            power=[float(v) for v in info["power"]],
            price=float(env.day.price[t]), mu=float(env.day.mu[t]),
            pv=float(env.day.pv[t]), wt=float(env.day.wind[t]),
            base_load=float(env.net[t]), cum_emission=emitted,
            queue=[float(v) for v in env.q],
            **_margins(env, t)))
        if done:
            break

    # 3) 收尾
    totals["grid_excess"] = grid_peak_excess
    totals["carbon_excess"] = float(info["carbon_excess"])
    if not all(map(math.isfinite, totals.values())):
        raise ValueError("Non-finite daily result")
    return dict(day=day, steps=steps, totals=_totals_safe(totals))
