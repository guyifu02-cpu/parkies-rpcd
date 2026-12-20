"""只汇总实际执行轨迹，禁止跨日抵消约束违约。"""
import math
import time


def rollout(env, policy, day):
    obs = env.reset(day)
    totals = dict(cost=0., comfort=0., bes_gap=0., ev_gap=0.)
    grid_peak_excess = 0.
    while True:
        obs, _, done, info = env.step(policy(obs))
        for key in totals:
            totals[key] += float(info[key])
        grid_peak_excess = max(grid_peak_excess, float(info["grid_excess"]))
        if done:
            break
    totals["grid_excess"] = grid_peak_excess
    totals["carbon_excess"] = float(info["carbon_excess"])
    if not all(map(math.isfinite, totals.values())):
        raise ValueError("Non-finite daily result")
    totals["safe"] = all(v <= 1e-6 for k, v in totals.items() if k != "cost")
    return totals


def _margins(env, t):
    """四类长时约束的即时余量。模型接口缺失时留空，不影响主流程。"""
    out = {}
    cfg = env.cfg
    hvac = getattr(env, "hvac", None)
    band = getattr(hvac, "band", None)
    if band is not None and t < len(band):
        low, high = float(band[t][0]), float(band[t][1])
        half = max((high - low) / 2., 1e-9)
        out["comfort_margin"] = min(min(float(v) - low, high - float(v))
                                     for v in hvac.temp) / half
    bes = getattr(env, "bes", None)
    if bes is not None:
        out["bes_margin"] = (float(bes.target) - float(bes.energy)) / float(bes.capacity)
        out["bes_energy"] = float(bes.energy)
    ev = getattr(env, "ev", None)
    if ev is not None:
        values = []
        for index, cohort in enumerate(ev.cohorts):
            if cohort.arrival <= t * cfg.dt < cohort.departure:
                values.append((cohort.target * cohort.capacity - float(ev.energy[index]))
                              / cohort.capacity)
        out["ev_margin"] = min(values) if values else float("nan")
    return out


def trajectory(env, policy, day):
    """逐日执行并保留时间序列。汇总口径与 rollout 完全一致。

    返回 dict(day, steps, totals)。steps 每项含逐步功率、碳、违约、队列与余量，
    供指标层与绘图层使用；totals 与 rollout 的返回值同构。
    """
    obs = env.reset(day)
    dt = env.cfg.dt
    steps = []
    totals = dict(cost=0., comfort=0., bes_gap=0., ev_gap=0.)
    grid_peak_excess = 0.
    emitted = 0.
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
            carbon_cost=float(info["carbon_cost"]), carbon_excess=float(info["carbon_excess"]),
            grid_excess=float(info["grid_excess"]), cost=float(info["cost"]),
            comfort=float(info["comfort"]), bes_gap=float(info["bes_gap"]),
            ev_gap=float(info["ev_gap"]), drift=float(info["drift"]),
            correction=float(info["correction"]),
            power=[float(v) for v in info["power"]],
            coordinated=[float(v) for v in info["coordinated"]],
            request=[float(v) for v in info["request"]],
            price=float(env.day.price[t]), mu=float(env.day.mu[t]),
            pv=float(env.day.pv[t]), wt=float(env.day.wind[t]),
            base_load=float(env.net[t]), cum_emission=emitted,
            queue=[float(v) for v in env.q],
            carbon_margin=float(env.cfg.quota) - emitted,
            grid_margin=float(env.cfg.grid_limit) - float(info["grid"]),
            **_margins(env, t)))
        if done:
            break
    totals["grid_excess"] = grid_peak_excess
    totals["carbon_excess"] = float(info["carbon_excess"])
    if not all(map(math.isfinite, totals.values())):
        raise ValueError("Non-finite daily result")
    totals["safe"] = all(v <= 1e-6 for k, v in totals.items() if k != "cost")
    return dict(day=day, steps=steps, totals=totals)


def evaluate_methods(env, methods, days):
    """多方法统一评估：同一批测试日、同一口径，逐方法逐日返回轨迹。

    methods 为 {方法名: 策略}；策略签名与 rollout 一致（obs -> action）。
    """
    results = []
    for name, policy in methods.items():
        for day in days:
            traj = trajectory(env, policy, day)
            results.append(dict(method=name, day=traj["day"],
                                steps=traj["steps"], totals=traj["totals"]))
    return results
