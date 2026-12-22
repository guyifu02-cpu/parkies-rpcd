"""v2/analysis/demo.py
合成演示数据：按实验登记的真实场景名/档位写出与实验表同构的 CSV。
只用于 `--demo` 与测试出图链路，不是论文结果。
"""
from __future__ import annotations

import numpy as np

from .metrics import DAY_COLUMNS, TRACE_COLUMNS, TYPICAL_COLUMNS, write_table
from ..experiments import (CONVERGENCE_COLUMNS, DECISION_COLUMNS, EXPERIMENTS_BY_KEY,
                           LEARNED_NAMES, METHOD_NAMES, SCENARIOS, SEEDS_MAIN, TEST_DAYS)

DAYS = list(TEST_DAYS)
BASE_COST = {name: 5340. + 55. * index for index, name in enumerate(METHOD_NAMES)}
_QUEUE_SENS = {"queue_hvac": .05, "queue_bes": .12, "queue_ev": .20, "queue_carbon": .08}
_MIX = ((825., 5340., 4700., 780.), (850., 5310., 4680., 720.),
        (905., 5400., 4760., 860.), (770., 5290., 4660., 690.),
        (800., 5330., 4700., 800.))


def _row(method="RPCD-LyDDPG", seed=42, day=2001, scenario="", level="",
         cost=5000., co2=4800., **extra):
    # 与 DAY_COLUMNS 同构的一行；需要改的指标用 extra 覆盖
    row = {key: 0.0 for key in DAY_COLUMNS}
    row.update(
        method=method, seed=seed, scenario=scenario, level=level, day=day,
        NetCost=cost, CO2=co2, CarbonQuota=5100., CarbonExcess=max(0., co2 - 5100.),
        PeakGrid=780., CurtailmentRate=.07,
        ComfortViolation=0., BES_FinalSOCDev=0., EV_TerminalGap=0., GridExcess=0.,
        ComfortSuccess=1., BESSuccess=1., EVSuccess=1., CarbonSuccess=1., GridSuccess=1.,
        OverallFeasible=1., QueueBacklog=.8, Q_HVAC_Max=.21, Q_Carbon_Max=.51,
        CostGrid=cost * .93, CostCarbon=8., CostWear=90., CostCurtail=12.,
        BES_Throughput=600., EV_Throughput=800.,
        PaperScore=cost + 380., ViolationFOM=0., ComfortMargin=.42,
    )
    row.update(extra)
    return row


def demo_tables(seed: int = 7) -> list:
    # 写出合成演示表，结构与真实实验表一致；返回写出的表名
    rng = np.random.default_rng(seed)
    written = []

    def noise(scale):
        return float(rng.normal(0., scale))

    def add(name, rows, columns=DAY_COLUMNS):
        write_table(name, rows, columns)
        written.append(name)

    def family(name, source, *, methods=("RPCD-LyDDPG",), days=DAYS,
               cost, co2=4700., fields=None):
        rows = []
        for scenario in SCENARIOS[source]:
            for day in days:
                for method in methods:
                    row = _row(method=method, day=day, scenario=scenario.name,
                               level=scenario.level, cost=float(cost(scenario, method)),
                               co2=float(co2(scenario, method) if callable(co2) else co2))
                    if fields:
                        row.update(fields(scenario, method))
                    rows.append(row)
        add(name, rows)

    # 1) main_performance
    add("main_performance", [
        _row(method=m, seed=s, day=d, scenario="baseline",
             cost=BASE_COST[m] + noise(45.), co2=4700. + noise(60.))
        for m in METHOD_NAMES for s in SEEDS_MAIN[:2] for d in DAYS])

    # 2) convergence（4 个学习方法 × 2 个种子）
    rows = []
    for index, method in enumerate(LEARNED_NAMES):
        for seed_id in SEEDS_MAIN[:2]:
            for episode in range(10, 121, 10):
                feasible = 3 if episode >= 60 else (2 if episode >= 30 else 1)
                rows.append(dict(
                    method=method, seed=seed_id, episode=episode,
                    NetCost=5620. + 35. * index - 280. * np.exp(-(episode - 10) / 45.)
                    + noise(12.), FeasibleDays=feasible, Safe=int(feasible == 3),
                    ViolationFOM=0., CheckpointViolationFOM=0.))
    add("convergence", rows, CONVERGENCE_COLUMNS)

    # 3) generalization
    family("generalization", "generalization", methods=METHOD_NAMES, days=DAYS[:2],
           cost=lambda sc, m: BASE_COST[m] + noise(60.), co2=lambda sc, m: 4700. + noise(60.))

    # 4) robustness
    def robust_fields(sc, m):
        ok = 1.0 if (m == "RPCD-LyDDPG" or sc.level < .15) else 0.0
        return dict(OverallFeasible=ok, ComfortSuccess=ok, BESSuccess=ok,
                    EVSuccess=ok, CarbonSuccess=ok, GridSuccess=ok)

    family("robustness", "perturbation", methods=METHOD_NAMES, days=DAYS[:3],
           cost=lambda sc, m: BASE_COST[m] * (1. + .25 * sc.level) + noise(40.),
           co2=lambda sc, m: 4700. * (1. + .3 * sc.level), fields=robust_fields)

    # 5) pressure（四类压力：对应越限、可行标志与成本）
    rows = []
    for sc in SCENARIOS["pressure"]:
        level = float(sc.level)
        if sc.name == "carbon_quota":
            field, bad, cost = "CarbonExcess", max(0., 4000. * (.8 - level)), 5340. * (1. + .5 * (level - 1.))
        elif sc.name == "ev_target":
            field, bad, cost = "EV_TerminalGap", max(0., 260. * (level - .05)), 5340. + 400. * level
        elif sc.name == "bes_reference":
            field, bad, cost = "BES_FinalSOCDev", max(0., 90. * (.75 - level)), 5340. + 240. * (level - 1.) ** 2
        else:
            field, bad, cost = "ComfortViolation", max(0., .4 * (.75 - level)), 5340. + 300. * (1. - level)
        flags = {"OverallFeasible": 1.0 if bad <= 1e-9 else 0.0}
        for day in DAYS:
            rows.append(_row(day=day, scenario=sc.name, level=level, cost=float(cost),
                             CO2=4700., **{field: bad}, **flags))
    add("pressure", rows)

    # 6) mechanism_ablation（M0-M3）
    mech_cost = (5520., 5410., 5380., 5340.)
    mech_fom = (.22, .10, .04, 0.)
    family("mechanism_ablation", "mechanism",
           cost=lambda sc, m: mech_cost[int(sc.level)] + noise(40.),
           fields=lambda sc, m: dict(ViolationFOM=mech_fom[int(sc.level)]))

    # 7) resource_ablation（R0-R6）
    res_cost = (5740., 5530., 5610., 5480., 5400., 5370., 5340.)
    family("resource_ablation", "resource",
           cost=lambda sc, m: res_cost[int(sc.level)],
           fields=lambda sc, m: dict(CostGrid=res_cost[int(sc.level)] - 110.,
                                      CostCarbon=15., CostWear=80., CostCurtail=15.))

    # 8) signal_ablation（S0-S4）
    sig_cost = (5340., 5405., 5470., 5430., 5370.)
    sig_co2 = (4700., 4760., 4820., 4890., 4730.)
    family("signal_ablation", "signal",
           cost=lambda sc, m: sig_cost[int(sc.level)] + noise(30.),
           co2=lambda sc, m: sig_co2[int(sc.level)])

    # 9) carbon_policy（E5 配额档 + A6b 碳队列权重）
    rows = []
    for sc in SCENARIOS["pressure"]:
        if sc.name != "carbon_quota":
            continue
        ratio = float(sc.level)
        co2 = 5100. * ratio * .92
        for day in DAYS:
            rows.append(_row(day=day, scenario="quota", level=ratio,
                             cost=5340. * (1. + .5 * (ratio - 1.)) + noise(40.),
                             co2=co2, CarbonQuota=5100. * ratio,
                             CarbonExcess=max(0., co2 - 5100. * ratio),
                             Q_Carbon_Max=.35 + .12 * ratio))
    for weight in EXPERIMENTS_BY_KEY["A6b"].params["queue_levels"]:
        for day in DAYS:
            rows.append(_row(day=day, scenario="queue", level=weight,
                             cost=5340. - 20. * weight + noise(40.),
                             co2=4700. - 90. * weight, Q_Carbon_Max=.35 + .08 * weight))
    add("carbon_policy", rows)

    # 10) decision_time
    rows = [dict(method=method, day=day, t=step,
                 decision_ms=(.42 if i == 0 else .02 + .002 * i) * float(rng.uniform(.85, 1.15)))
            for i, method in enumerate(METHOD_NAMES) for day in DAYS[:3] for step in range(96)]
    add("decision_time", rows, DECISION_COLUMNS)

    # 11) typical_day（单日 96 步）
    hour = np.arange(96) * .25
    pv = 700. * np.maximum(0., np.sin(np.pi * (hour - 6.) / 12.))
    wind = 95. + 18. * np.sin(np.pi * hour / 12.)
    load = 460. + np.where((hour >= 8) & (hour < 18), 260., 0.)
    hvac = 120. + 60. * np.sin(np.pi * (hour - 8.) / 12.)
    bes = np.where(((hour >= 1) & (hour <= 6)) | ((hour >= 22) & (hour <= 23)), 80., -60.)
    ev = np.where((hour >= 7) & (hour < 16), 120., 0.)
    grid = np.maximum(0., load - pv - wind + hvac + bes + ev)
    emitted = np.cumsum(grid * .5 * .25)
    quota_cum = 5100. * (np.arange(96) + 1) / 96.
    connected = (hour >= 7) & (hour < 16)
    rows = [dict(
        t=i, hour=float(hour[i]), pv=float(pv[i]), wt=float(wind[i]),
        grid_buy=float(grid[i]), base_load=float(load[i] - pv[i] - wind[i]),
        hvac_total=float(hvac[i]), bes_ch=float(bes[i]), ev_ch=float(ev[i]),
        ren_curtail=0., cum_emission=float(emitted[i]), cum_carbon_quota=float(quota_cum[i]),
        carbon_left=float(5100. - emitted[i]), budget_left=float(max(0., 5100. - quota_cum[i])),
        comfort_margin=float(.35 + .12 * np.sin(np.pi * hour[i] / 12.)),
        bes_margin=float(.10 + .05 * np.cos(np.pi * hour[i] / 12.)),
        ev_margin=float(.08) if connected[i] else float("nan"),
        grid_margin=float(1050. - grid[i]), carbon_margin=float(5100. - emitted[i]),
        net_cost=float(grid[i] * .7 * .25)) for i in range(96)]
    add("typical_day", rows, TRACE_COLUMNS + TYPICAL_COLUMNS)

    # 12) design_space（16 个设计点）
    family("design_space", "design_space", days=DAYS,
           cost=lambda sc, m: 5340. - 30. * (int(sc.level) % 5) + noise(40.),
           co2=lambda sc, m: 4700. - 25. * (int(sc.level) % 5) + noise(50.),
           fields=lambda sc, m: dict(PeakGrid=780. + 12. * (int(sc.level) % 5) + noise(12.)))

    # 13) queue_weights（四族 × 5 档）
    rows = []
    for sc in SCENARIOS["queue_weights"]:
        weight, sens = float(sc.level), _QUEUE_SENS[sc.name]
        for day in DAYS:
            cost = 5340. + 900. * sens * (weight - 1.) + noise(40.)
            rows.append(_row(day=day, scenario=sc.name, level=weight, cost=cost,
                             co2=4700. + 40. * (weight - 1.), PaperScore=cost + 380.,
                             QueueBacklog=.8 + .4 * sens * (weight - 1.)))
    add("queue_weights", rows)

    # 14) hvac_variants（C0-C3）
    family("hvac_variants", "hvac_bands",
           cost=lambda sc, m: 5490. - 180. * (sc.level - 1.) + noise(40.),
           fields=lambda sc, m: dict(
               Q_HVAC_Max=.18 + .12 * (sc.level - 1.) + noise(.01),
               ComfortMargin=.22 + .08 * (sc.level - 1.) + noise(.01)))

    # 15) bes_sensitivity（容量 / 效率）
    rows = []
    for sc in SCENARIOS["bes_sensitivity"]:
        level = float(sc.level)
        for day in DAYS:
            if sc.name == "capacity":
                rows.append(_row(day=day, scenario=sc.name, level=level,
                                 cost=5560. - 220. * (level - .5) + noise(40.),
                                 PeakGrid=880. - 90. * (level - .5) + noise(12.),
                                 BES_Throughput=600. * level))
            else:
                rows.append(_row(day=day, scenario=sc.name, level=level,
                                 cost=5470. - 440. * (level - .88) + noise(40.),
                                 co2=4890. - 500. * (level - .88) + noise(50.)))
    add("bes_sensitivity", rows)

    # 16) ev_mix（T0-T4）
    rows = []
    for sc, (peak, cost, co2, throughput) in zip(SCENARIOS["ev_mix"], _MIX):
        rows.extend(_row(day=day, scenario=sc.name, level=sc.level,
                         cost=cost + noise(40.), co2=co2 + noise(50.),
                         PeakGrid=peak + noise(12.), EV_Throughput=throughput)
                    for day in DAYS)
    add("ev_mix", rows)

    # 17) ev_penetration（P0.50-P1.25）
    rows = []
    for sc in SCENARIOS["ev_penetration"]:
        rate = float(sc.level)
        ok = 0.0 if rate > 1.0 else 1.0
        rows.extend(_row(day=day, scenario=sc.name, level=rate,
                         cost=5340. + 120. * rate + noise(40.),
                         QueueBacklog=20. + 100. * rate + noise(2.), OverallFeasible=ok,
                         ComfortSuccess=ok, BESSuccess=ok, EVSuccess=ok,
                         CarbonSuccess=ok, GridSuccess=ok) for day in DAYS)
    add("ev_penetration", rows)

    # 18) uncertainty（确定性 + EV/HVAC/联合各 20 组）
    family("uncertainty", "behavior", days=DAYS,
           cost=lambda sc, m: (5340. + noise(40.))
           * (1. + {"EV": .003, "HVAC": -.001, "joint": .005}.get(sc.name, 0.)),
           co2=lambda sc, m: (4700. + noise(50.))
           * (1. + {"EV": .002, "HVAC": -.0005, "joint": .003}.get(sc.name, 0.)))
    return written
