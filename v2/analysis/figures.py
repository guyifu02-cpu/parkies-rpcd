"""V2 第四章成图入口。

用法：
    python -m v2 figures            # 出全部图
    python -m v2 figures 4-01 4-05  # 按图号单独重画
    python -m v2 figures --list     # 打印图号登记表

每张图先有结论句，再有视觉主角，最后才是布局：登记在 FigureSpec 里，
出图只读 V2 实验产物（v2/analysis/paths.py 的 DATA_ROOT），不读旧版 results/。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from . import paths, style
from .metrics import DAY_COLUMNS, TRACE_COLUMNS, read_table, to_float, write_table
from ..experiments import run_experiments


METHOD_ORDER = ("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral")
METHOD_COLORS = {"RPCD-LyDDPG": style.PRIMARY, "Rule-Price": style.SECONDARY,
                 "Rule-Neutral": style.TERTIARY}


@dataclass(frozen=True)
class FigureSpec:
    """一张图的登记项：结论句、视觉主角、布局与产出。"""

    code: str
    slug: str
    title_zh: str
    title_en: str
    conclusion: str
    protagonist: str
    layout: str
    old_code: str
    experiments: tuple
    builder: object
    tables: tuple = ()

    @property
    def width_cm(self) -> float:
        return style.LAYOUT[self.layout][0]


def _group(rows, *keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def _nan_safe(values):
    return [v for v in values if not (isinstance(v, float) and np.isnan(v))]


def _unique(rows, key):
    seen = []
    for row in rows:
        if row[key] not in seen:
            seen.append(row[key])
    return seen


# ============================================================ 4-01
def _build_4_01():
    """典型日：日内功率分配 + 碳预算余量。共享时间轴，纵向堆叠。"""
    rows = to_float(read_table("typical_day"), "hour", "grid_buy", "hvac_total", "bes_ch",
                    "ev_ch", "carbon_left", "budget_left", "pv", "wt", "ren_curtail")
    hours = [r["hour"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1.2, 1.0]))
    ax1.plot(hours, [r["grid_buy"] for r in rows], color=style.C_GRID,
             linewidth=style.LW_CURVE, label="Grid purchase")
    ax1.plot(hours, [r["hvac_total"] for r in rows], color=style.C_HVAC,
             linewidth=style.LW_CURVE_ALT, label="HVAC")
    ax1.plot(hours, [r["bes_ch"] for r in rows], color=style.C_BES,
             linewidth=style.LW_CURVE_ALT, label="BES")
    ax1.plot(hours, [r["ev_ch"] for r in rows], color=style.C_EV,
             linewidth=style.LW_CURVE_ALT, label="EV fleet")
    ax1.set_ylabel("Power / kW")
    style.headroom(ax1)
    style.legend_in(ax1, loc="upper right", ncol=2)
    style.panel_label(ax1, "(a)")
    margin = [r["carbon_left"] for r in rows]
    ax2.fill_between(hours, margin, 0., color=style.C_CARBON, alpha=0.22, linewidth=0)
    ax2.plot(hours, margin, color=style.C_CARBON, linewidth=style.LW_CURVE,
             label="Carbon margin left")
    ax2.plot(hours, [r["budget_left"] for r in rows], color=style.SECONDARY,
             linewidth=style.LW_CURVE_ALT, linestyle=(0, (5, 2)), label="Budgeted remainder")
    style.zero_line(ax2, 0.)
    ax2.set_ylabel("Carbon / kg")
    ax2.set_xlabel("Time / h")
    style.legend_in(ax2, loc="upper right", ncol=2)
    style.panel_label(ax2, "(b)")
    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ============================================================ 4-02
def _build_4_02():
    """四类长时约束的日内余量。共享时间轴，四层纵向堆叠。"""
    rows = to_float(read_table("typical_day"), "hour", "comfort_margin", "bes_margin",
                    "ev_margin", "carbon_margin")
    hours = [r["hour"] for r in rows]
    panels = (("Carbon margin", "carbon_margin", "Carbon / kg"),
              ("Comfort margin", "comfort_margin", "Band fraction"),
              ("BES terminal margin", "bes_margin", "Capacity fraction"),
              ("EV service margin", "ev_margin", "Capacity fraction"))
    fig, axes = plt.subplots(4, 1, figsize=style.cm("stack4"), sharex=True)
    for index, (label, key, unit) in enumerate(panels):
        ax = axes[index]
        values = [r[key] for r in rows]
        ax.plot(hours, values, color=style.PRIMARY, linewidth=style.LW_CURVE)
        style.zero_line(ax, 0.)
        ax.set_ylabel(unit)
        style.panel_label(ax, f"({chr(97 + index)})")
    axes[-1].set_xlabel("Time / h")
    style.finish(fig, bottom=0.19, hspace=0.65, top=0.945)
    return fig


# ============================================================ 4-03
def _build_4_03():
    """方法性能对比：各方法相对当日最优方法的净成本增量。"""
    rows = to_float(read_table("main_performance"), "NetCost", "day", "OverallFeasible")
    by_day = {}
    for row in rows:
        by_day.setdefault(row["day"], {})[row["method"]] = row
    methods = [m for m in METHOD_ORDER if any(m in entries for entries in by_day.values())]
    deltas = {m: [] for m in methods}
    for entries in by_day.values():
        available = [entries[m]["NetCost"] for m in methods if m in entries]
        if not available:
            continue
        best = min(available)
        for m in methods:
            if m in entries:
                deltas[m].append(entries[m]["NetCost"] - best)
    means = [float(np.mean(deltas[m])) if deltas[m] else 0. for m in methods]
    stds = [float(np.std(deltas[m])) if deltas[m] else 0. for m in methods]
    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(methods))
    for index, method in enumerate(methods):
        color = METHOD_COLORS[method]
        width = style.LW_CURVE if index == 0 else style.LW_CURVE_ALT
        ax.hlines(y[index], 0., means[index], color=color, linewidth=width, alpha=0.85, zorder=2)
        ax.errorbar(means[index], y[index], xerr=stds[index], fmt="o", color=color,
                    markersize=5.0 if index == 0 else 4.0, markeredgewidth=style.LW_MARK,
                    capsize=2.0, elinewidth=style.LW_CURVE_ALT, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.invert_yaxis()
    style.zero_line(ax, 0., axis="x")
    ax.set_xlabel("Daily net cost above the best method of the day / CNY")
    style.finish(fig, bottom=0.22, left=0.24)
    return fig


# ============================================================ 4-04
def _build_4_04():
    """训练收敛过程：验证集净成本与可行天数。共享回合轴，纵向堆叠。"""
    rows = to_float(read_table("convergence"), "episode", "NetCost", "FeasibleDays", "Safe")
    seeds = sorted({row["seed"] for row in rows})
    episodes = sorted({row["episode"] for row in rows})
    cost = {seed: {row["episode"]: row["NetCost"] for row in rows if row["seed"] == seed}
            for seed in seeds}
    days = {seed: {row["episode"]: row["FeasibleDays"] for row in rows if row["seed"] == seed}
            for seed in seeds}
    mean_cost = [float(np.mean([cost[s][e] for s in seeds if e in cost[s]])) for e in episodes]
    low_cost = [min(cost[s][e] for s in seeds if e in cost[s]) for e in episodes]
    high_cost = [max(cost[s][e] for s in seeds if e in cost[s]) for e in episodes]
    mean_days = [float(np.mean([days[s][e] for s in seeds if e in days[s]])) for e in episodes]
    low_days = [min(days[s][e] for s in seeds if e in days[s]) for e in episodes]
    high_days = [max(days[s][e] for s in seeds if e in days[s]) for e in episodes]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True)
    ax1.fill_between(episodes, low_cost, high_cost, color=style.PRIMARY, alpha=0.18, linewidth=0)
    ax1.plot(episodes, mean_cost, color=style.PRIMARY, linewidth=style.LW_CURVE,
             label="Net cost on validation days")
    ax1.set_ylabel("Net cost / CNY")
    style.legend_in(ax1, loc="lower right")
    style.panel_label(ax1, "(a)")
    ax2.fill_between(episodes, low_days, high_days, color=style.C_CARBON, alpha=0.18, linewidth=0)
    ax2.plot(episodes, mean_days, color=style.C_CARBON, linewidth=style.LW_CURVE,
             label="Feasible validation days")
    ax2.set_ylabel("Feasible days / 3")
    ax2.set_xlabel("Training episode")
    ax2.set_ylim(-0.15, 3.2)
    style.legend_in(ax2, loc="lower right")
    style.panel_label(ax2, "(b)")
    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ============================================================ 4-05
def _build_4_05():
    """跨场景泛化：各场景下相对当日最优方法的净成本增量。"""
    rows = to_float(read_table("generalization"), "NetCost", "day")
    scenarios = _unique(rows, "scenario")
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    series = {m: {s: [] for s in scenarios} for m in methods}
    for (scenario, day), entries in _group(rows, "scenario", "day").items():
        best = min(entry["NetCost"] for entry in entries)
        for entry in entries:
            series[entry["method"]][scenario].append((entry["NetCost"] - best) / best * 100.)
    fig, ax = plt.subplots(figsize=style.cm("single"))
    x = np.arange(len(scenarios))
    for index, method in enumerate(methods):
        values = [float(np.mean(series[method][s])) if series[method][s] else np.nan
                  for s in scenarios]
        ax.plot(x, values, marker="o", markersize=4.5 if index == 0 else 3.4,
                color=METHOD_COLORS[method],
                linewidth=style.LW_CURVE if index == 0 else style.LW_CURVE_ALT,
                markeredgewidth=style.LW_MARK, label=method, zorder=3 if index == 0 else 2)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.set_ylabel("Net cost above the best method / %")
    style.legend_in(ax, loc="upper left", ncol=3)
    style.finish(fig, bottom=0.24)
    return fig


# ============================================================ 4-06
def _build_4_06():
    """扰动鲁棒性：可行率与净成本增幅随扰动强度的变化。"""
    rows = to_float(read_table("robustness"), "level", "NetCost", "OverallFeasible")
    levels = sorted({row["level"] for row in rows})
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    base = {m: float(np.mean([r["NetCost"] for r in rows
                              if r["method"] == m and r["level"] == levels[0]])) for m in methods}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True)
    for index, method in enumerate(methods):
        feasible, growth = [], []
        for level in levels:
            items = [r for r in rows if r["method"] == method and r["level"] == level]
            feasible.append(100. * sum(r["OverallFeasible"] for r in items) / len(items))
            mean = float(np.mean([r["NetCost"] for r in items]))
            growth.append((mean - base[method]) / base[method] * 100.)
        width = style.LW_CURVE if index == 0 else style.LW_CURVE_ALT
        ax1.plot(levels, feasible, marker="o", color=METHOD_COLORS[method], linewidth=width,
                 markeredgewidth=style.LW_MARK, label=method)
        ax2.plot(levels, growth, marker="o", color=METHOD_COLORS[method], linewidth=width,
                 markeredgewidth=style.LW_MARK, label=method)
    ax1.set_ylabel("Feasible days / %")
    ax1.set_ylim(-4, 108)
    style.legend_in(ax1, loc="lower left", ncol=3)
    style.panel_label(ax1, "(a)")
    ax2.set_ylabel("Net cost growth / %")
    ax2.set_xlabel("Load and price perturbation level")
    style.legend_in(ax2, loc="upper left", ncol=3)
    style.panel_label(ax2, "(b)")
    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ============================================================ 4-07
def _build_4_07():
    """压力边界：碳配额收紧时净成本与最小约束余量。"""
    rows = to_float(read_table("pressure"), "level", "NetCost", "ComfortMargin", "BESMargin",
                    "EVMargin", "CarbonMargin")
    levels = sorted({row["level"] for row in rows})
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True)
    for index, method in enumerate(methods):
        costs, margins = [], []
        for level in levels:
            items = [r for r in rows if r["method"] == method and r["level"] == level]
            costs.append(float(np.mean([r["NetCost"] for r in items])))
            worst = []
            for item in items:
                values = _nan_safe([item["ComfortMargin"], item["BESMargin"],
                                    item["EVMargin"], item["CarbonMargin"]])
                worst.append(min(values) if values else np.nan)
            margins.append(float(np.mean(worst)))
        width = style.LW_CURVE if index == 0 else style.LW_CURVE_ALT
        ax1.plot(levels, costs, marker="o", color=METHOD_COLORS[method], linewidth=width,
                 markeredgewidth=style.LW_MARK, label=method)
        ax2.plot(levels, margins, marker="o", color=METHOD_COLORS[method], linewidth=width,
                 markeredgewidth=style.LW_MARK, label=method)
    style.zero_line(ax2, 0.)
    ax1.set_ylabel("Net cost / CNY")
    style.legend_in(ax1, loc="upper left", ncol=3)
    style.panel_label(ax1, "(a)")
    ax2.set_ylabel("Tightest constraint margin")
    ax2.set_xlabel("Carbon quota / nominal quota")
    style.legend_in(ax2, loc="lower left", ncol=3)
    style.panel_label(ax2, "(b)")
    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ============================================================ 4-08
def _build_4_08():
    """机制消融：Lyapunov 漂移项与动作修正项的贡献。"""
    rows = to_float(read_table("mechanism_ablation"), "NetCost", "ViolationFOM")
    order = ["Full", "No Lyapunov drift", "No action correction"]
    scenarios = [s for s in order if s in {row["scenario"] for row in rows}]
    grouped = {row["scenario"]: row for row in rows}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharey=True)
    for index, (ax, key, unit) in enumerate(((ax1, "NetCost", "Net cost / CNY"),
                                             (ax2, "ViolationFOM", "Violation index"))):
        values = [grouped[s][key] for s in scenarios]
        y = np.arange(len(scenarios))
        ax.plot(values, y, linestyle="none", marker="o", markersize=5.0,
                markeredgewidth=style.LW_MARK, color=style.SECONDARY)
        ax.plot(values[0], 0, marker="D", markersize=5.5, color=style.PRIMARY,
                markeredgewidth=style.LW_MARK)
        ax.set_yticks(y)
        ax.set_yticklabels(scenarios)
        ax.set_xlabel(unit)
        style.panel_label(ax, f"({chr(97 + index)})")
    # 共享 y 轴只能反序一次，否则两次反序互相抵消。
    ax1.set_ylim(len(scenarios) - 0.5, -0.5)
    style.finish(fig, bottom=0.26, hspace=0.72, left=0.27)
    return fig


# ============================================================ 4-09
def _build_4_09():
    """资源消融：去掉某类广义储能资源后的净成本结构。"""
    rows = to_float(read_table("resource_ablation"), "NetCost", "CostGrid", "CostCarbon",
                    "CostWear", "CostCurtail")
    order = ["Full", "No HVAC flexibility", "No BES", "No EV charging", "No V2G discharge"]
    scenarios = [s for s in order if s in {row["scenario"] for row in rows}]
    grouped = {row["scenario"]: row for row in rows}
    totals = [grouped[s]["NetCost"] for s in scenarios]
    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(scenarios))
    left = np.zeros(len(scenarios))
    components = (("CostGrid", style.C_GRID, "Grid"),
                  ("CostCarbon", style.C_CARBON, "Carbon"),
                  ("CostWear", style.TERTIARY, "Wear"),
                  ("CostCurtail", style.C_PV, "Curtailment"))
    for key, color, _ in components:
        values = np.array([grouped[s][key] for s in scenarios])
        ax.barh(y, values, left=left, color=color, height=0.55, linewidth=0)
        left = left + values
    reference = totals[0] if totals else 0.
    for index, total in enumerate(totals):
        if total > reference:
            ax.barh(index, total - reference, left=reference, color=style.INK, alpha=0.45,
                    height=0.55, linewidth=0)
    ax.axvline(reference, color=style.ZERO, linewidth=style.LW_REF, linestyle=(0, (4, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(scenarios)
    ax.invert_yaxis()
    ax.set_xlabel("Daily net cost / CNY")
    handles = [plt.Line2D([], [], marker="s", linestyle="none", color=color, label=label)
               for _, color, label in components]
    handles.append(plt.Line2D([], [], marker="s", linestyle="none", color=style.INK, alpha=0.45,
                               label="Excess"))
    style.legend_in(ax, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3,
                    handles=handles)
    style.finish(fig, bottom=0.38, left=0.27)
    return fig


# ============================================================ 4-10
def _build_4_10():
    """RPCD 信号消融：去掉单个信号后净成本与碳排放的相对变化。"""
    rows = to_float(read_table("signal_ablation"), "NetCost", "CO2")
    order = ["Full", "No renewable signal", "No price signal", "No carbon signal",
             "No deadline signal"]
    scenarios = [s for s in order if s in {row["scenario"] for row in rows}]
    grouped = {row["scenario"]: row for row in rows}
    base = grouped[scenarios[0]]
    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(scenarios))
    for index, scenario in enumerate(scenarios):
        row = grouped[scenario]
        cost_pct = (row["NetCost"] / base["NetCost"] - 1.) * 100.
        co2_pct = (row["CO2"] / base["CO2"] - 1.) * 100.
        if index == 0:
            ax.plot(0., 0, marker="D", markersize=5.5, color=style.PRIMARY,
                    markeredgewidth=style.LW_MARK, label="Full model")
            continue
        ax.hlines(index, cost_pct, co2_pct, color=style.ZERO, linewidth=style.LW_CURVE_ALT)
        ax.plot(cost_pct, index, marker="o", markersize=4.2, color=style.SECONDARY,
                markeredgewidth=style.LW_MARK, label="Net cost" if index == 1 else None)
        ax.plot(co2_pct, index, marker="s", markersize=4.0, color=style.C_CARBON,
                markeredgewidth=style.LW_MARK, label="Carbon emission" if index == 1 else None)
    style.zero_line(ax, 0., axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(scenarios)
    ax.invert_yaxis()
    ax.set_xlabel("Change with respect to the full model / %")
    style.legend_in(ax, loc="upper right")
    style.finish(fig, bottom=0.22, left=0.27)
    return fig


# ============================================================ 4-11
def _build_4_11():
    """碳配额与碳队列：两组扫描的四面板对照。"""
    rows = to_float(read_table("carbon_policy"), "level", "NetCost", "CO2", "Q_Carbon_Max")
    quota_rows = [r for r in rows if r["scenario"] == "quota"]
    queue_rows = [r for r in rows if r["scenario"] == "queue"]
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    fig, axes = plt.subplots(2, 2, figsize=style.cm("grid2x2"))
    panels = (
        (axes[0][0], quota_rows, "NetCost", "Net cost / CNY", "Carbon quota ratio", None),
        (axes[0][1], quota_rows, "CO2", "Carbon emission / kg", "Carbon quota ratio", None),
        (axes[1][0], queue_rows, "CO2", "Carbon emission / kg", "Lyapunov drift weight", None),
        (axes[1][1], queue_rows, "Q_Carbon_Max", "Carbon queue peak", "Lyapunov drift weight",
         None),
    )
    for index, (ax, subset, key, unit, xlabel, _) in enumerate(panels):
        levels = sorted({row["level"] for row in subset})
        for position, method in enumerate(methods):
            values = []
            for level in levels:
                items = [r for r in subset if r["method"] == method and r["level"] == level]
                values.append(float(np.mean([r[key] for r in items])) if items else np.nan)
            ax.plot(levels, values, marker="o", color=METHOD_COLORS[method],
                    linewidth=style.LW_CURVE if position == 0 else style.LW_CURVE_ALT,
                    markeredgewidth=style.LW_MARK, label=method)
        ax.set_ylabel(unit)
        ax.set_xlabel(xlabel)
        style.panel_label(ax, f"({chr(97 + index)})")
    axes[0][0].legend(frameon=False, fontsize=style.F_LEGEND, loc="best")
    style.finish(fig, bottom=0.20, hspace=0.70, wspace=0.34, left=0.115)
    return fig


# ============================================================ 4-12
def _build_4_12():
    """在线决策时间：单步策略推理耗时。"""
    rows = to_float(read_table("decision_time"), "decision_ms")
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    means, stds = [], []
    for method in methods:
        values = [r["decision_ms"] for r in rows if r["method"] == method]
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values)))
    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(methods))
    for index, method in enumerate(methods):
        color = METHOD_COLORS[method]
        ax.hlines(y[index], 0., means[index], color=color, alpha=0.85,
                  linewidth=style.LW_CURVE if index == 0 else style.LW_CURVE_ALT)
        ax.errorbar(means[index], y[index], xerr=stds[index], fmt="o", color=color,
                    markersize=5.0 if index == 0 else 4.0, markeredgewidth=style.LW_MARK,
                    capsize=2.0, elinewidth=style.LW_CURVE_ALT)
    if max(means) / max(min(means), 1e-12) > 50:
        ax.set_xscale("log")
        ax.set_xlabel("Single-step decision time / ms (log scale)")
    else:
        ax.set_xlabel("Single-step decision time / ms")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.invert_yaxis()
    style.finish(fig, bottom=0.22, left=0.24)
    return fig


# ============================================================ 合成演示数据
#: 下面的演示数据只用于验证出图链路（布局、字号、线宽、题注清单、导出格式），
#: 不是论文结果。真实数据由 v2/experiments.py 的实验表提供。
DEMO_METHODS = ("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral")
DEMO_BASE_COST = {"RPCD-LyDDPG": 5340., "Rule-Price": 5560., "Rule-Neutral": 5730.}
DEMO_SCENARIOS = ("Baseline", "Load +20%", "PV -40%", "Price +30%", "Carbon +20%",
                  "Hotter +3 C")


def _demo_row(method="", day=2001, scenario="", level="", cost=5000., co2=4800., **kw):
    row = {key: 0.0 for key in DAY_COLUMNS}
    row.update(dict(
        method=method, seed=42, scenario=scenario, level=level, day=day,
        NetCost=cost, CO2=co2, CarbonQuota=5100., CarbonExcess=max(0., co2 - 5100.),
        PeakGrid=780., RenewableUtil=0.93, CurtailmentRate=0.07,
        ComfortViolation=0., BES_FinalSOCDev=0., EV_TerminalGap=0., GridExcess=0.,
        ComfortSuccess=1., BESSuccess=1., EVSuccess=1., CarbonSuccess=1., GridSuccess=1.,
        OverallFeasible=1., QueueBacklog=0.8, ActionCorrectionMagnitude=12.,
        Q_HVAC_Max=0.21, Q_BES_Max=0.33, Q_EV_Max=0.42, Q_Carbon_Max=0.51, Q_Carbon_Mean=0.22,
        CostGrid=cost * 0.93, CostCarbon=8., CostWear=90., CostCurtail=12.,
        BES_FinalSOC=400., BES_Throughput=600., EV_Throughput=800., EV_V2G_Discharge=50.,
        LowCarbonChargeRatio=0.42, PaperScore=cost + 380., ViolationFOM=0.,
        DecisionTime_ms=0.05,
        CarbonMargin=0.08, GridMargin=0.25, ComfortMargin=0.42, BESMargin=0.12,
        EVMargin=0.06))
    row.update(kw)
    return row


def demo_tables(seed: int = 7) -> list:
    """写出合成演示表。返回写出的表名。

    数值随机但结构与真实实验表完全一致，用来证明绘图链路能跑通。
    """
    rng = np.random.default_rng(seed)
    days = list(range(2001, 2011))
    written = []

    main_rows = []
    for method in DEMO_METHODS:
        for day in days:
            cost = DEMO_BASE_COST[method] + float(rng.normal(0., 45.))
            main_rows.append(_demo_row(method=method, day=day, scenario="baseline",
                                        level="", cost=cost,
                                        CO2=4700. + float(rng.normal(0., 60.))))
    write_table("main_performance", main_rows, DAY_COLUMNS)
    written.append("main_performance")

    conv_rows = []
    for seed_id in (42, 43):
        for episode in range(10, 121, 10):
            decay = np.exp(-(episode - 10) / 45.)
            cost = 5620. - 280. * decay + float(rng.normal(0., 12.))
            feasible = 3 if episode >= 60 else (2 if episode >= 30 else 1)
            conv_rows.append(dict(method="RPCD-LyDDPG", seed=seed_id, episode=episode,
                                  NetCost=cost, FeasibleDays=feasible, Safe=feasible == 3,
                                  ViolationFOM=0., CheckpointViolationFOM=0.))
    write_table("convergence", conv_rows, ("method", "seed", "episode", "NetCost",
                                          "FeasibleDays", "Safe", "ViolationFOM",
                                          "CheckpointViolationFOM"))
    written.append("convergence")

    gen_rows = []
    for scenario in DEMO_SCENARIOS:
        for day in days[:2]:
            for method in DEMO_METHODS:
                cost = DEMO_BASE_COST[method] + float(rng.normal(0., 60.))
                gen_rows.append(_demo_row(method=method, day=day, scenario=scenario,
                                          level="", cost=cost,
                                          CO2=4700. + float(rng.normal(0., 60.))))
    write_table("generalization", gen_rows, DAY_COLUMNS)
    written.append("generalization")

    rob_rows = []
    for level in (0.0, 0.1, 0.2, 0.3):
        for day in days[:3]:
            for method in DEMO_METHODS:
                feasible = 1.0 if (method == "RPCD-LyDDPG" or level < 0.15) else 0.0
                cost = DEMO_BASE_COST[method] * (1. + 0.25 * level) + float(rng.normal(0., 40.))
                rob_rows.append(_demo_row(method=method, day=day, scenario="perturbation",
                                          level=level, cost=cost,
                                          CO2=4700. * (1. + 0.3 * level),
                                          OverallFeasible=feasible,
                                          ComfortSuccess=feasible, BESSuccess=feasible,
                                          EVSuccess=feasible, CarbonSuccess=feasible,
                                          GridSuccess=feasible,
                                          CarbonMargin=0.08 - 0.2 * level))
    write_table("robustness", rob_rows, DAY_COLUMNS)
    written.append("robustness")

    press_rows = []
    for ratio in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3):
        for day in days:
            for method in DEMO_METHODS:
                cost = DEMO_BASE_COST[method] * (1. + 0.5 * (ratio - 1.)) + float(rng.normal(0., 40.))
                co2 = 5100. * ratio * 0.92 * (1. - 0.03 * DEMO_METHODS.index(method))
                press_rows.append(_demo_row(method=method, day=day, scenario="quota",
                                             level=ratio, cost=cost, CO2=co2,
                                             CarbonQuota=5100. * ratio,
                                             CarbonExcess=max(0., co2 - 5100. * ratio),
                                             CarbonMargin=0.10 * (1.4 - ratio),
                                             ComfortMargin=0.5 * (1.4 - ratio),
                                             BESMargin=0.15 * (1.4 - ratio),
                                             EVMargin=0.08 * (1.4 - ratio)))
    write_table("pressure", press_rows, DAY_COLUMNS)
    written.append("pressure")

    mech_rows = []
    for label, cost, fom in (("Full", 5340., 0.), ("No Lyapunov drift", 5465., 0.18),
                              ("No action correction", 5410., 0.09)):
        for day in days:
            mech_rows.append(_demo_row(method="RPCD-LyDDPG", day=day, scenario=label,
                                        level="", cost=cost + float(rng.normal(0., 40.)),
                                        ViolationFOM=fom))
    write_table("mechanism_ablation", mech_rows, DAY_COLUMNS)
    written.append("mechanism_ablation")

    res_rows = []
    for label, cost in (("Full", 5340.), ("No HVAC flexibility", 5520.), ("No BES", 5610.),
                         ("No EV charging", 5580.), ("No V2G discharge", 5395.)):
        for day in days:
            res_rows.append(_demo_row(method="RPCD-LyDDPG", day=day, scenario=label,
                                       level="", cost=cost + float(rng.normal(0., 40.)),
                                       CostGrid=cost * 0.91, CostCarbon=12., CostWear=95.,
                                       CostCurtail=18.))
    write_table("resource_ablation", res_rows, DAY_COLUMNS)
    written.append("resource_ablation")

    sig_rows = []
    for label, cost, co2 in (("Full", 5340., 4700.), ("No renewable signal", 5405., 4760.),
                              ("No price signal", 5470., 4820.), ("No carbon signal", 5430., 4890.),
                              ("No deadline signal", 5370., 4730.)):
        for day in days:
            sig_rows.append(_demo_row(method="RPCD-LyDDPG", day=day, scenario=label,
                                      level="", cost=cost + float(rng.normal(0., 30.)),
                                      CO2=co2))
    write_table("signal_ablation", sig_rows, DAY_COLUMNS)
    written.append("signal_ablation")

    carbon_rows = [row for row in press_rows]
    for weight in (0.0, 1.0, 2.0):
        for day in days:
            for method in DEMO_METHODS:
                carbon_rows.append(_demo_row(method=method, day=day, scenario="queue",
                                              level=weight,
                                              cost=DEMO_BASE_COST[method] - 20. * weight
                                              + float(rng.normal(0., 40.)),
                                              CO2=4700. - 90. * weight
                                              + 25. * DEMO_METHODS.index(method),
                                              Q_Carbon_Max=0.35 + 0.08 * weight))
    write_table("carbon_policy", carbon_rows, DAY_COLUMNS)
    written.append("carbon_policy")

    dt_rows = []
    for method, base in (("RPCD-LyDDPG", 0.42), ("Rule-Price", 0.02), ("Rule-Neutral", 0.015)):
        for day in days[:3]:
            for step in range(96):
                dt_rows.append(dict(method=method, day=day, t=step,
                                     decision_ms=base * float(rng.uniform(0.85, 1.15))))
    write_table("decision_time", dt_rows, ("method", "day", "t", "decision_ms"))
    written.append("decision_time")

    hours = np.arange(96) * 0.25
    day_rows = []
    emitted = 0.
    for index, hour in enumerate(hours):
        pv = 700. * max(0., np.sin(np.pi * (hour - 6.) / 12.))
        wind = 95. + 18. * np.sin(np.pi * hour / 12.)
        load = 460. + (260. if 8 <= hour < 18 else 0.)
        hvac = 120. + 60. * np.sin(np.pi * (hour - 8.) / 12.)
        bes = 80. if 1 <= hour <= 6 or 22 <= hour <= 23 else -60.
        ev = 120. if 7 <= hour < 16 else 0.
        grid = max(0., load - pv - wind + hvac + bes + ev)
        emission = grid * 0.5 * 0.25
        emitted += emission
        margin_carbon = 5100. - emitted
        connected = 7 <= hour < 16
        day_rows.append(dict(
            t=index, hour=float(hour), pv=float(pv), wt=float(wind),
            grid_buy=float(grid), base_load=float(load - pv - wind),
            hvac_total=float(hvac), bes_ch=float(bes), ev_ch=float(ev),
            ren_curtail=0., cum_emission=float(emitted),
            cum_carbon_quota=5100. * (index + 1) / 96.,
            carbon_left=float(margin_carbon),
            budget_left=float(max(0., 5100. - 5100. * (index + 1) / 96.)),
            comfort_margin=float(0.35 + 0.12 * np.sin(np.pi * hour / 12.)),
            bes_margin=float(0.10 + 0.05 * np.cos(np.pi * hour / 12.)),
            ev_margin=float(0.08) if connected else float("nan"),
            grid_margin=float(1050. - grid), carbon_margin=float(margin_carbon),
            net_cost=float(grid * 0.7 * 0.25)))
    write_table("typical_day", day_rows, TRACE_COLUMNS + ("carbon_left", "budget_left",
                                                 "comfort_margin", "bes_margin",
                                                 "ev_margin", "grid_margin",
                                                 "carbon_margin", "net_cost"))
    written.append("typical_day")
    return written



FIGURES = (
    FigureSpec("4-01", "typical_day", "典型日调度轨迹与碳预算执行",
               "Typical-day dispatch trajectory and carbon budget execution",
               "碳配额被逐时分配并执行，全天排放始终留有余量，碳约束不是事后惩罚",
               "碳预算余量（填充面积）与逐时预算余额", "stack2", "4-04", ("E7",),
               _build_4_01, ("typical_day",)),
    FigureSpec("4-02", "constraint_margin", "四类长时约束的日内余量",
               "Intra-day margin of the four long-term constraints",
               "舒适、BES 终端、EV 服务与碳配额四类约束在同一时间轴上同时留有余量",
               "四条余量曲线相对零线的位置", "stack4", "新增", ("E7",),
               _build_4_02, ("typical_day",)),
    FigureSpec("4-03", "method_performance", "方法净成本对比",
               "Net cost comparison against the best method of the day",
               "本文方法在全部测试日上给出最低净成本，对照方法均为其增量",
               "本文方法在零线上的深色标记", "single", "4-03", ("E1",),
               _build_4_03, ("main_performance",)),
    FigureSpec("4-04", "convergence", "训练收敛过程",
               "Training convergence on the validation days",
               "验证集净成本随回合下降并稳定在全部可行的水平",
               "验证集净成本曲线", "stack2", "4-05", ("E2",),
               _build_4_04, ("convergence",)),
    FigureSpec("4-05", "generalization", "跨场景泛化能力",
               "Generalization across exogenous scenarios",
               "更换负荷、光伏、电价、碳因子与气温后，本文方法的净成本增量仍最小",
               "本文方法的增量折线", "single", "4-06", ("E3",),
               _build_4_05, ("generalization",)),
    FigureSpec("4-06", "robustness", "扰动鲁棒性",
               "Robustness under load and price perturbations",
               "扰动增强时本文方法保持测试日可行，对照方法先失去可行",
               "可行率曲线", "stack2", "4-07", ("E4",),
               _build_4_06, ("robustness",)),
    FigureSpec("4-07", "pressure_boundary", "碳配额压力边界",
               "Carbon quota pressure boundary",
               "配额收紧到名义值一定比例之前，四类约束仍同时可行",
               "最紧约束余量曲线与零线", "stack2", "4-08", ("E5",),
               _build_4_07, ("pressure",)),
    FigureSpec("4-08", "mechanism_ablation", "Lyapunov 漂移与动作修正的机制消融",
               "Mechanism ablation of the Lyapunov drift and action correction",
               "关闭漂移项或动作修正项都会抬高净成本并加剧约束违反",
               "完整模型相对消融模型的位置", "stack2", "4-09", ("E6",),
               _build_4_08, ("mechanism_ablation",)),
    FigureSpec("4-09", "resource_ablation", "广义储能资源消融",
               "Ablation of the generalised storage resources",
               "去掉任一类广义储能资源都会抬高净成本，且成本结构随之转移",
               "超出完整配置的那一段成本", "single", "4-10", ("E6b",),
               _build_4_09, ("resource_ablation",)),
    FigureSpec("4-10", "signal_ablation", "RPCD 信号消融",
               "Ablation of the RPCD coordination signals",
               "电价与碳强度信号的贡献最大，去掉后净成本与碳排放同时上升",
               "净成本与碳排放两条百分比的哑铃连线", "single", "4-11", ("A5",),
               _build_4_10, ("signal_ablation",)),
    FigureSpec("4-11", "carbon_policy", "碳配额与碳队列权重的影响",
               "Influence of the carbon quota and the carbon queue weight",
               "碳配额决定碳排放水平，碳队列权重决定碳约束被提前响应的程度",
               "配额扫描与队列权重扫描的四组单调趋势", "grid2x2", "4-19", ("E5", "A6b"),
               _build_4_11, ("carbon_policy",)),
    FigureSpec("4-12", "decision_time", "在线单步决策时间",
               "Online single-step decision time",
               "三种方法的单步决策时间都在毫秒量级，满足实时调度要求",
               "本文方法的决策时间标记", "single", "4-20", ("E8",),
               _build_4_12, ("decision_time",)),
)

FIGURES_BY_CODE = {spec.code: spec for spec in FIGURES}


def list_figures() -> None:
    """打印图号登记表。"""
    print("图号   布局      宽度/cm  旧版图号  结论句")
    print("-" * 120)
    for spec in FIGURES:
        print(f"{spec.code:6s} {spec.layout:9s} {spec.width_cm:6.1f}  {spec.old_code:8s} "
              f"{spec.conclusion}")
    print(f"\n共 {len(FIGURES)} 张。")


def png_size_cm(path):
    """PNG 的物理尺寸（cm）。按 600 dpi 换算。"""
    from PIL import Image

    with Image.open(path) as image:
        return image.width / 600. * 2.54, image.height / 600. * 2.54


def render(codes=None, demo: bool = False):
    """出图。codes 为空表示全部。demo=True 给每张图加合成数据标记。

    返回 [(spec, 产物路径 dict)]。
    """
    specs = list(FIGURES) if not codes else [FIGURES_BY_CODE[c] for c in codes]
    paths.ensure_dirs()
    results = []
    for spec in specs:
        fig = spec.builder()
        if demo:
            fig.text(0.985, 0.985, "SYNTHETIC DEMO DATA", ha="right", va="top",
                     color="#b00020", fontsize=style.F_TITLE, fontweight="bold")
        outputs = style.save(fig, spec.code, spec.slug)
        width, height = png_size_cm(outputs["png"])
        print(f"  {spec.code}  {width:5.2f} x {height:5.2f} cm  "
              f"{outputs['png'].name}")
        results.append((spec, outputs))
    return results


def write_captions() -> list:
    """生成中英文图题清单（CSV 与 Markdown）。"""
    paths.ensure_dirs()
    rows = []
    for spec in FIGURES:
        outputs = paths.figure_paths(spec.code, spec.slug)
        rows.append(dict(
            图号=spec.code,
            中文图题=spec.title_zh,
            EnglishTitle=spec.title_en,
            建议插入宽度cm=f"{spec.width_cm:.1f}",
            产物文件=outputs["png"].name,
            结论句=spec.conclusion,
            视觉主角=spec.protagonist,
            布局=spec.layout,
            旧版图号=spec.old_code))
    csv_path = paths.CAPTION_ROOT / "figure_captions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    md_path = paths.CAPTION_ROOT / "figure_captions.md"
    lines = ["# 第四章图题清单（V2）", "",
             "| 图号 | 中文图题 | English title | 建议插入宽度/cm | 产物文件 | 结论句 | 视觉主角 |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['图号']} | {row['中文图题']} | {row['EnglishTitle']} | "
                     f"{row['建议插入宽度cm']} | {row['产物文件']} | {row['结论句']} | "
                     f"{row['视觉主角']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [str(csv_path), str(md_path)]


def main(argv=None) -> int:
    """python -m v2 figures [图号...]

    默认只出图（读已有实验表），不执行实验：
      --demo              用合成演示数据验证出图链路，不是论文结果
      --run-experiments   显式执行实验后再出图
      --refresh           配合 --run-experiments 重跑实验
    """
    parser = argparse.ArgumentParser(description="V2 第四章成图")
    parser.add_argument("codes", nargs="*", help="图号，如 4-01 4-05；留空出全部")
    parser.add_argument("--demo", action="store_true",
                        help="用合成演示数据验证出图链路（不是论文结果）")
    parser.add_argument("--run-experiments", action="store_true", help="先执行实验再出图")
    parser.add_argument("--refresh", action="store_true", help="配合 --run-experiments 重跑实验")
    parser.add_argument("--list", action="store_true", help="打印图号登记表")
    parser.add_argument("--no-captions", action="store_true", help="不生成图题清单")
    args = parser.parse_args(argv)
    if args.list:
        list_figures()
        return 0
    unknown = [code for code in args.codes if code not in FIGURES_BY_CODE]
    if unknown:
        print("没有这些图号:", ", ".join(unknown))
        list_figures()
        return 2
    specs = list(FIGURES) if not args.codes else [FIGURES_BY_CODE[code] for code in args.codes]
    if args.demo:
        with paths.use_demo():
            print("合成演示数据（不是论文结果）:", ", ".join(demo_tables()))
            print("出图:")
            render(args.codes, demo=True)
            if not args.no_captions:
                for path in write_captions():
                    print("  图题清单:", path)
        return 0
    if args.run_experiments:
        keys = []
        for spec in specs:
            for key in spec.experiments:
                if key not in keys:
                    keys.append(key)
        if keys:
            run_experiments(keys=keys, refresh=args.refresh)
    missing = sorted({table for spec in specs for table in spec.tables
                      if not paths.data_path(table).exists()})
    if missing:
        print("缺少实验表:", ", ".join(missing))
        print("先执行实验（python -m v2 figures --run-experiments），"
              "或用 --demo 验证出图链路。")
        return 3
    print("出图:")
    render(args.codes)
    if not args.no_captions:
        for path in write_captions():
            print("  图题清单:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
