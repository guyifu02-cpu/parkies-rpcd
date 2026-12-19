"""只汇总实际执行轨迹，禁止跨日抵消约束违约。"""
import math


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
