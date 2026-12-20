"""第四章论文指标：从执行轨迹汇总净成本、碳、可行性与队列口径。

列名沿用旧版 parkies/metrics/schema.py 的口径（NetCost / CO2 / ComfortViolation /
BES_FinalSOCDev / EV_TerminalGap / CarbonExcess / OverallFeasible / PaperScore /
DecisionTime_ms 等），只读旧文件、不改旧文件。
"""
from __future__ import annotations

import csv
import math

from . import paths

# ---------------- 列名（与旧版口径一致） ----------------
GAPS = ("ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "CarbonExcess")
SUCCESS = ("ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess", "OverallFeasible")

#: 逐日一行的全部列。前 5 列是分组键，后面是指标。
DAY_COLUMNS = (
    "method", "seed", "scenario", "level", "day",
    "NetCost", "CO2", "CarbonQuota", "CarbonExcess", "PeakGrid",
    "RenewableUtil", "CurtailmentRate",
    "ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "GridExcess",
    "ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess", "GridSuccess",
    "OverallFeasible",
    "QueueBacklog", "ActionCorrectionMagnitude",
    "Q_HVAC_Max", "Q_BES_Max", "Q_EV_Max", "Q_Carbon_Max", "Q_Carbon_Mean",
    "CostGrid", "CostCarbon", "CostWear", "CostCurtail",
    "BES_FinalSOC", "BES_Throughput", "EV_Throughput", "EV_V2G_Discharge",
    "LowCarbonChargeRatio", "PaperScore", "ViolationFOM", "DecisionTime_ms",
    "CarbonMargin", "GridMargin", "ComfortMargin", "BESMargin", "EVMargin",
)

#: 训练曲线列
CURVE_COLUMNS = ("method", "seed", "episode", "NetCost", "CheckpointViolationFOM")

#: 典型日轨迹列（与旧版 TRACE_COLUMNS 同名同序）
TRACE_COLUMNS = ("t", "hour", "pv", "wt", "grid_buy", "bes_dis", "ev_dis", "base_load",
                 "hvac_total", "bes_ch", "ev_ch", "ren_curtail", "cum_emission",
                 "cum_carbon_quota")

#: 可行性判定容差。V2 全部按数值容差判定，不做跨日抵消。
TOL = 1e-6

#: 归一化尺度（与旧版 FeasibilityThresholds 一致）
SCALES = dict(comfort=5.0, bes=200.0, ev=200.0, carbon=1000.0)


def _mean(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else 0.


def feasibility_flags(row) -> dict:
    """四类长时约束 + 进线的可行标志。OverallFeasible 为唯一"是否可行"口径。"""
    comfort = float(row["ComfortViolation"]) <= TOL
    bes = float(row["BES_FinalSOCDev"]) <= TOL
    ev = float(row["EV_TerminalGap"]) <= TOL
    carbon = float(row["CarbonExcess"]) <= TOL
    grid = float(row["GridExcess"]) <= TOL
    return dict(
        ComfortSuccess=float(comfort),
        BESSuccess=float(bes),
        EVSuccess=float(ev),
        CarbonSuccess=float(carbon),
        GridSuccess=float(grid),
        OverallFeasible=float(comfort and bes and ev and carbon and grid),
    )


def violation_fom(row) -> float:
    """归一化约束违反量：只反映量级，不决定成功标志。"""
    values = (row["ComfortViolation"], row["BES_FinalSOCDev"],
              row["EV_TerminalGap"], row["CarbonExcess"])
    scales = (SCALES["comfort"], SCALES["bes"], SCALES["ev"], SCALES["carbon"])
    return float(sum(max(0., float(v) - TOL) / s for v, s in zip(values, scales)))


def paper_score(row) -> float:
    """综合评价量。权重沿用旧版口径。"""
    return float(
        row["NetCost"] + 120. * row["ComfortViolation"] + row["EV_TerminalGap"]
        + 1.5 * row["BES_FinalSOCDev"] + .05 * row["PeakGrid"]
        + 3000. * row["CurtailmentRate"] + 20. * row["QueueBacklog"])


def day_row(traj, cfg, **extra) -> dict:
    """把一天的执行轨迹汇总成一行论文指标。"""
    steps = traj["steps"]
    totals = traj["totals"]
    cost = float(totals["cost"])
    co2 = sum(s["emission"] for s in steps)
    quota = float(cfg.quota)
    peak = max((s["grid"] for s in steps), default=0.)
    renewable = sum(s["pv"] + s["wt"] for s in steps)
    curtail = sum(s["curtail"] for s in steps)
    wear = sum(s["wear"] for s in steps)
    cost_carbon = sum(s["carbon_cost"] for s in steps)
    cost_grid = sum(s["grid"] * s["price"] * cfg.dt for s in steps)
    cost_curtail = sum(s["curtail"] * cfg.curtail_price * cfg.dt for s in steps)

    queue = [s["queue"] for s in steps]
    q_max = [max((q[i] for q in queue), default=0.) for i in range(4)]
    q_carbon_mean = _mean([q[3] for q in queue])
    backlog = _mean([sum(q) for q in queue])
    correction = _mean([sum((p - c) ** 2 for p, c in zip(s["power"], s["coordinated"]))
                        for s in steps])

    bes_throughput = sum(abs(s["power"][1]) for s in steps) * cfg.dt
    ev_throughput = sum(abs(s["power"][2]) for s in steps) * cfg.dt
    ev_v2g = sum(max(-s["power"][2], 0.) for s in steps) * cfg.dt
    low_carbon = sum(s["power"][1] * cfg.dt for s in steps
                      if s["power"][1] > 0 and s["mu"] <= _median(s["mu"] for s in steps))
    total_charge = sum(max(s["power"][1], 0.) for s in steps) * cfg.dt
    decision = _mean([s["decision_ms"] for s in steps[1:]])

    row = dict(
        NetCost=cost,
        CO2=co2,
        CarbonQuota=quota,
        CarbonExcess=max(0., co2 - quota),
        PeakGrid=peak,
        RenewableUtil=1. - (curtail / renewable if renewable > 0 else 0.),
        CurtailmentRate=curtail / renewable if renewable > 0 else 0.,
        ComfortViolation=float(totals["comfort"]),
        BES_FinalSOCDev=float(totals["bes_gap"]),
        EV_TerminalGap=float(totals["ev_gap"]),
        GridExcess=float(totals["grid_excess"]),
        QueueBacklog=backlog,
        ActionCorrectionMagnitude=correction,
        Q_HVAC_Max=q_max[0], Q_BES_Max=q_max[1], Q_EV_Max=q_max[2], Q_Carbon_Max=q_max[3],
        Q_Carbon_Mean=q_carbon_mean,
        CostGrid=cost_grid, CostCarbon=cost_carbon, CostWear=wear, CostCurtail=cost_curtail,
        BES_FinalSOC=float(steps[-1]["bes_energy"]) if steps else 0.,
        BES_Throughput=bes_throughput, EV_Throughput=ev_throughput, EV_V2G_Discharge=ev_v2g,
        LowCarbonChargeRatio=low_carbon / total_charge if total_charge > 0 else 0.,
        DecisionTime_ms=decision,
        CarbonMargin=_min_margin(steps, "carbon_margin", quota),
        GridMargin=_min_margin(steps, "grid_margin", float(cfg.grid_limit)),
        ComfortMargin=_min_margin(steps, "comfort_margin", 1.),
        BESMargin=_min_margin(steps, "bes_margin", 1.),
        EVMargin=_min_margin(steps, "ev_margin", 1.),
    )
    row.update(feasibility_flags(row))
    row["PaperScore"] = paper_score(row)
    row["ViolationFOM"] = violation_fom(row)
    row.setdefault("seed", "")
    row.setdefault("scenario", "")
    row.setdefault("level", "")
    row.setdefault("method", "")
    row.setdefault("day", traj.get("day", ""))
    row.update(extra)
    return row


def _median(values):
    values = sorted(values)
    if not values:
        return 0.
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return .5 * (values[mid - 1] + values[mid])


def _min_margin(steps, key, scale):
    """某类约束在当天的最小余量（归一化）。缺该量时返回空值。"""
    values = [s[key] / scale for s in steps if key in s and s[key] is not None
              and not (isinstance(s[key], float) and math.isnan(s[key]))]
    return min(values) if values else float("nan")


def aggregate(rows, keys=("method",)) -> list:
    """按分组键汇总多天：均值 + 可行天数。"""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    out = []
    for key, items in groups.items():
        mean = {k: _mean([float(i[k]) for i in items])
                for k in ("NetCost", "CO2", "CarbonExcess", "PeakGrid", "CurtailmentRate",
                         "ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap",
                         "QueueBacklog", "PaperScore", "ViolationFOM", "DecisionTime_ms",
                         "CostGrid", "CostCarbon", "CostWear", "CostCurtail")}
        feasible = sum(float(i["OverallFeasible"]) for i in items)
        record = dict(zip(keys, key))
        record.update(mean)
        record["Days"] = len(items)
        record["FeasibleDays"] = feasible
        record["FeasibleRate"] = feasible / len(items)
        out.append(record)
    return out


def write_table(name: str, rows: list, columns=None) -> str:
    """写出实验表（CSV）。返回文件路径。"""
    path = paths.data_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns) if columns else list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return str(path)


def read_table(name: str) -> list:
    """读回实验表。数值列仍是字符串，绘图时用 to_float 转换。"""
    path = paths.data_path(name)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def to_float(rows, *keys) -> list:
    """把若干列转成 float，缺失或空串记为 nan。"""
    out = []
    for row in rows:
        item = dict(row)
        for key in keys:
            value = item.get(key, "")
            try:
                item[key] = float(value)
            except (TypeError, ValueError):
                item[key] = float("nan")
        out.append(item)
    return out
