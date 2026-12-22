"""v2/analysis/metrics.py
第四章指标口径：把一天的执行轨迹汇总成一行日指标，再写出/读回 CSV。
用法：
    trajectory → day_row（逐日指标）→ write_table（CSV）→ read_table
    group_mean（按任意键分组求均值）
列名沿用旧版口径；只保留当前图、可行性和论文表读取的字段。
"""
from __future__ import annotations

import csv
import math

from . import paths

# %% 1. 指标列定义
# 逐日一行的全部列（前 5 列为分组键）
DAY_COLUMNS = (
    "method", "seed", "scenario", "level", "day",
    "NetCost", "CO2", "CarbonQuota", "CarbonExcess", "PeakGrid", "CurtailmentRate",
    "ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "GridExcess",
    "ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess", "GridSuccess",
    "OverallFeasible",
    "QueueBacklog", "Q_HVAC_Max", "Q_Carbon_Max",
    "CostGrid", "CostCarbon", "CostWear", "CostCurtail",
    "BES_Throughput", "EV_Throughput",
    "PaperScore", "ViolationFOM", "ComfortMargin",
)

# 典型日轨迹列
TRACE_COLUMNS = ("t", "hour", "pv", "wt", "grid_buy", "bes_dis", "ev_dis", "base_load",
                 "hvac_total", "bes_ch", "ev_ch", "ren_curtail", "cum_emission",
                 "cum_carbon_quota")
TYPICAL_COLUMNS = ("carbon_left", "budget_left", "comfort_margin", "bes_margin",
                   "ev_margin", "grid_margin", "carbon_margin", "net_cost")

TOL = 1e-6                                  # 可行性判定容差
SCALES = dict(comfort=5.0, bes=200.0, ev=200.0, carbon=1000.0)   # ViolationFOM 归一化尺度


# %% 2. 单日指标与综合评分
def _mean(values):
    # 有效值求均值；没有有效值时记 0
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else 0.


def _number(value):
    # 取数值：缺失、空串、非数值与 NaN 都记为 None
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if math.isnan(float(value)) else float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def feasibility_flags(row) -> dict:
    # 四类长时约束 + 进线约束的可行标志（OverallFeasible 为唯一“是否可行”口径）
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
    # 归一化约束违反量（只反映量级，不决定成功标志）
    values = (row["ComfortViolation"], row["BES_FinalSOCDev"],
              row["EV_TerminalGap"], row["CarbonExcess"])
    scales = (SCALES["comfort"], SCALES["bes"], SCALES["ev"], SCALES["carbon"])
    return float(sum(max(0., float(v) - TOL) / s for v, s in zip(values, scales)))


def paper_score(row) -> float:
    # 综合评价量 = 净成本 + 违约惩罚 + 峰值/弃电/队列惩罚
    return float(
        row["NetCost"] + 120. * row["ComfortViolation"] + row["EV_TerminalGap"]
        + 1.5 * row["BES_FinalSOCDev"] + .05 * row["PeakGrid"]
        + 3000. * row["CurtailmentRate"] + 20. * row["QueueBacklog"])


# %% 3. 轨迹 -> 一行日指标
def day_row(traj, cfg, **extra) -> dict:
    steps = traj["steps"]
    totals = traj["totals"]

    # 1) 成本、排放、峰值、弃电、磨损分项
    cost = float(totals["cost"])
    co2 = sum(s["emission"] for s in steps)
    quota = float(cfg.quota)
    peak = max((s["grid"] for s in steps), default=0.)
    renewable = sum(s["pv"] + s["wt"] for s in steps)
    curtail = sum(s["curtail"] for s in steps)
    wear = sum(s["wear"] for s in steps)
    carbon_cost = sum(s["carbon_cost"] for s in steps)
    cost_grid = sum(s["grid"] * s["price"] * cfg.dt for s in steps)
    cost_curtail = sum(s["curtail"] * cfg.curtail_price * cfg.dt for s in steps)

    # 2) 队列、吞吐量
    queue = [s["queue"] for s in steps]
    q_hvac = max((q[0] for q in queue), default=0.)
    q_carbon = max((q[3] for q in queue), default=0.)
    backlog = _mean([sum(q) for q in queue])
    bes_throughput = sum(abs(s["power"][1]) for s in steps) * cfg.dt
    ev_throughput = sum(abs(s["power"][2]) for s in steps) * cfg.dt

    # 3) 舒适余量：当天最小归一化余量（其余约束余量见 typical_day 的逐时轨迹）
    comfort_values = [s["comfort_margin"] for s in steps
                      if s.get("comfort_margin") is not None
                      and not math.isnan(float(s["comfort_margin"]))]
    comfort_margin = min(comfort_values) if comfort_values else float("nan")

    # 4) 拼装指标行
    row = dict(
        NetCost=cost,
        CO2=co2,
        CarbonQuota=quota,
        CarbonExcess=max(0., co2 - quota),
        PeakGrid=peak,
        CurtailmentRate=curtail / renewable if renewable > 0 else 0.,
        ComfortViolation=float(totals["comfort"]),
        BES_FinalSOCDev=float(totals["bes_gap"]),
        EV_TerminalGap=float(totals["ev_gap"]),
        GridExcess=float(totals["grid_excess"]),
        QueueBacklog=backlog,
        Q_HVAC_Max=q_hvac,
        Q_Carbon_Max=q_carbon,
        CostGrid=cost_grid, CostCarbon=carbon_cost, CostWear=wear, CostCurtail=cost_curtail,
        BES_Throughput=bes_throughput, EV_Throughput=ev_throughput,
        ComfortMargin=comfort_margin,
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


# %% 4. 汇总与 CSV 读写
def group_mean(rows, keys, columns) -> list:
    # 按 keys 分组，对 columns 求均值；返回分组键 + 各列均值的字典列表
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row.get(key) for key in keys), []).append(row)

    out = []
    for key, items in groups.items():
        record = dict(zip(keys, key))
        for column in columns:
            record[column] = _mean([_number(item.get(column)) for item in items])
        out.append(record)
    return out


def write_table(name: str, rows: list, columns=None) -> str:
    # 写实验表（CSV，utf-8-sig）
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
    # 读实验表（数值仍是字符串，绘图时用 to_float）
    path = paths.data_path(name)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def to_float(rows, *keys) -> list:
    # 把若干列转为 float，缺失或空串记为 nan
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
