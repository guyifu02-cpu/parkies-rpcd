"""v2/analysis/figures.py
第四章成图入口：每张图 = 结论句 → 视觉主角 → 布局，登记在 FigureSpec。
用法：
    python -m v2 figures             出全部图
    python -m v2 figures 4-01 4-05   按图号单独重画
    python -m v2 figures --list      打印图号登记表
    python -m v2 figures --demo      用合成演示数据验证出图链路（不是论文结果）
方法名单与顺序来自 v2.experiments.METHODS，本模块不另存副本。
出图只读 v2/analysis/paths.py 的 DATA_ROOT 实验表，不读旧版 results/。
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
from .demo import demo_tables
from .metrics import TOL, group_mean, read_table, to_float
from ..experiments import METHODS, SCENARIOS, run_experiments


# %% 1. 方法名单与配色（派生自 v2.experiments.METHODS）
# 方法显示顺序（唯一真源在 experiments.METHODS）
METHOD_ORDER = tuple(item[0] for item in METHODS)

# 7 方法配色序列（跨图一致）：本文方法深蓝居首，对照方法依次取暖色、中性色与冷色
METHOD_PALETTE = (style.PRIMARY, style.SECONDARY, style.TERTIARY,
                  "#548235", "#7d3c98", "#b03a2e", "#8c6d3f")


METHOD_COLORS = {name: METHOD_PALETTE[index % len(METHOD_PALETTE)]
                 for index, name in enumerate(METHOD_ORDER)}


def _queue_color(label, index: int = 0) -> str:
    # 队列族配色：HVAC / BES / EV / 碳队列各一色
    text = str(label).lower()
    if "hvac" in text or "comfort" in text:
        return style.C_HVAC
    if "bes" in text or "battery" in text or "storage" in text:
        return style.C_BES
    if "ev" in text:
        return style.C_EV
    if "carbon" in text or "co2" in text:
        return style.C_CARBON
    return METHOD_PALETTE[(index + 1) % len(METHOD_PALETTE)]


# %% 2. 图登记项与公共小工具
@dataclass(frozen=True)
class FigureSpec:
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
    # 按若干键把行分组
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def _nan_safe(values):
    # 去掉 NaN
    return [v for v in values if not (isinstance(v, float) and np.isnan(v))]


def _unique(rows, key):
    # 按出现顺序取某列的唯一值
    seen = []
    for row in rows:
        if row[key] not in seen:
            seen.append(row[key])
    return seen


def _spread(rows, key, column):
    # 每组的列标准差（误差棒用）
    out = {}
    for group, items in _group(rows, key).items():
        values = _nan_safe([item[column] for item in items])
        out[group] = float(np.std(values)) if values else 0.
    return out


def _level_number(value):
    # level 取值的数值形式；不能转数值时记 NaN
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _by_level(rows, *keys):
    # 分组均值按 level 升序排列
    return sorted(rows, key=lambda row: _level_number(row.get("level")))


def _order_by_level(rows, key="scenario"):
    # 各分组的 level 均值（用于把类别按参数大小排序）
    out = {}
    for name, items in _group(rows, key).items():
        numbers = _nan_safe([_level_number(item.get("level")) for item in items])
        out[name] = float(np.mean(numbers)) if numbers else 0.
    return out


def _family_items(rows, names):
    # 取若干族名下的分组均值，按 level 升序
    return _by_level([row for row in rows if row["scenario"] in names])


def _split_families(rows, keywords):
    # 把 scenario 名称分到若干族：先按关键词判定，未命中的按出现顺序补位
    names = _unique(rows, "scenario")
    first = [n for n in names if any(k in str(n).lower() for k in keywords[0])]
    second = [n for n in names if any(k in str(n).lower() for k in keywords[1])]
    rest = [n for n in names if n not in first and n not in second]
    if not first and rest:
        first, rest = rest[:1], rest[1:]
    if not second and rest:
        second = rest[:1]
    return first, second


# %% 3. 逐图实现：4-01 ~ 4-12

# ---- 4-01 典型日：日内功率分配 + 碳预算余量（共享时间轴，纵向堆叠） ----
def _build_4_01():
    rows = to_float(read_table("typical_day"), "hour", "grid_buy", "hvac_total", "bes_ch",
                    "ev_ch", "carbon_left", "budget_left")
    hours = [r["hour"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1.2, 1.0]))

    # (a) 功率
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

    # (b) 碳预算余量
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


# ---- 4-02 四类长时约束的日内余量（共享时间轴，四层纵向堆叠） ----
def _build_4_02():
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


# ---- 4-03 论文图 4-3：六种方法的四类约束违约幅度堆叠柱 ----
def _build_4_03():
    keys = ("ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "CarbonExcess")
    rows = to_float(read_table("main_performance"), *keys)
    summary = group_mean(rows, ["method"], list(keys))
    for row in summary:
        for key in keys:
            row[key] = row[key] if row[key] > TOL else 0.
        row["CarbonExcess"] = max(0., row["CarbonExcess"])
        row["_total"] = sum(row[key] for key in keys)
    summary.sort(key=lambda row: row["_total"])

    labels = {"RPCD-LyDDPG": "LyDDPG"}
    stacks = (
        ("ComfortViolation", "舒适", "#4e79a7"),
        ("BES_FinalSOCDev", "BES", "#f28e2b"),
        ("EV_TerminalGap", "EV", "#e15759"),
        ("CarbonExcess", "正碳超额", "#76b7b2"),
    )

    fig, ax = plt.subplots(figsize=style.cm("single"))
    x = np.arange(len(summary))
    bottom = np.zeros(len(summary))
    for key, label, color in stacks:
        values = np.array([row[key] for row in summary])
        ax.bar(x, values, bottom=bottom, width=0.62, color=color, label=label,
               edgecolor="white", linewidth=0.55)
        bottom = bottom + values

    maximum = float(bottom.max()) if len(bottom) else 0.
    top = maximum * 1.18 if maximum > 0 else 1.
    for index, total in enumerate(bottom):
        ax.text(x[index], total + top * 0.02, f"{total:.0f}", ha="center", va="bottom",
                fontsize=style.F_TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(row["method"], row["method"]) for row in summary])
    ax.set_ylim(0., top)
    ax.set_ylabel("约束违约幅度")
    style.legend_in(ax, loc="upper left", ncol=2, fontsize=7,
                    handlelength=1.0, handletextpad=0.3, columnspacing=0.6,
                    labelspacing=0.2)
    style.finish(fig, bottom=0.20, left=0.15, top=0.945)
    ax._v2_x_labelsize = 6.0
    return fig


# ---- 4-04 论文图 4-5：四种学习方法的运行成本与约束违约收敛 ----
def _build_4_04():
    rows = to_float(read_table("convergence"), "episode", "NetCost", "ViolationFOM")
    methods = [m for m in METHOD_ORDER if any(row["method"] == m for row in rows)]
    episodes = sorted({row["episode"] for row in rows})
    summary = {(row["method"], row["episode"]): row
               for row in group_mean(rows, ["method", "episode"],
                                     ["NetCost", "ViolationFOM"])}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=style.cm("row2"))
    for method in methods:
        color = METHOD_COLORS[method]
        main = method == "RPCD-LyDDPG"
        width = style.LW_CURVE if method == "RPCD-LyDDPG" else style.LW_CURVE_ALT
        cost = [summary.get((method, episode), {}).get("NetCost", np.nan) for episode in episodes]
        fom = [summary.get((method, episode), {}).get("ViolationFOM", np.nan)
               for episode in episodes]
        ax1.plot(episodes, cost, color=color, linewidth=width, marker="o", markersize=2.8,
                 markeredgewidth=style.LW_MARK, label=method, zorder=3 if main else 2)
        ax2.plot(episodes, fom, color=color, linewidth=width, marker="o", markersize=2.8,
                 markeredgewidth=style.LW_MARK, label=method, zorder=3 if main else 2)
    ax1.set_title("(a) 运行成本收敛")
    ax2.set_title("(b) 约束违约收敛")
    ax1.set_ylabel("净运行成本")
    ax2.set_ylabel("约束违约指标")
    for ax in (ax1, ax2):
        ax.set_xlabel("训练回合")
        ax.set_xticks(episodes)
    max_cost = max((row["NetCost"] for row in rows), default=0.)
    max_fom = max((row["ViolationFOM"] for row in rows), default=0.)
    ax1.set_ylim(0., max_cost * 1.65 if max_cost > 0 else 1.)
    ax2.set_ylim(0., max_fom * 1.45 if max_fom > 0 else 1.)
    style.legend_in(ax1, loc="upper right", ncol=1)
    style.legend_in(ax2, loc="upper right", ncol=1)
    style.finish(fig, bottom=0.18, left=0.095, right=0.975, top=0.90, wspace=0.28)
    return fig


# ---- 4-05 跨场景泛化：各场景下相对当日最优方法的净成本增量 ----
def _build_4_05():
    rows = to_float(read_table("generalization"), "NetCost", "day")
    scenarios = _unique(rows, "scenario")
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]

    # 先按场景与测试日求出当日最优，再转成相对增量
    deltas = []
    for entries in _group(rows, "scenario", "day").values():
        best = min(entry["NetCost"] for entry in entries)
        for entry in entries:
            deltas.append(dict(method=entry["method"], scenario=entry["scenario"],
                               delta=(entry["NetCost"] - best) / best * 100.))
    summary = group_mean(deltas, ["method", "scenario"], ["delta"])

    fig, ax = plt.subplots(figsize=style.cm("single"))
    x = np.arange(len(scenarios))
    for index, method in enumerate(methods):
        values = [next((row["delta"] for row in summary
                        if row["method"] == method and row["scenario"] == s), np.nan)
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


# ---- 4-06 多类扰动鲁棒性：可行率与净成本增幅随扰动强度的变化 ----
def _build_4_06():
    rows = to_float(read_table("robustness"), "level", "NetCost", "OverallFeasible")
    levels = sorted({row["level"] for row in rows})
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]

    # 按方法与扰动档位分组求均值
    summary = group_mean(rows, ["method", "level"], ["NetCost", "OverallFeasible"])
    lookup = {(row["method"], row["level"]): row for row in summary}
    base = {m: lookup[(m, levels[0])]["NetCost"] for m in methods
            if (m, levels[0]) in lookup}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True)
    for index, method in enumerate(methods):
        feasible, growth = [], []
        for level in levels:
            item = lookup.get((method, level))
            if item is None:
                feasible.append(np.nan)
                growth.append(np.nan)
                continue
            feasible.append(100. * item["OverallFeasible"])
            growth.append((item["NetCost"] - base[method]) / base[method] * 100.)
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
    ax2.set_xlabel("Perturbation severity")
    style.legend_in(ax2, loc="upper left", ncol=3)
    style.panel_label(ax2, "(b)")
    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ---- 4-07 压力边界：四类约束逐级收紧时的越限轨迹 ----
def _build_4_07():
    rows = to_float(read_table("pressure"), "level", "OverallFeasible", "CarbonExcess",
                    "EV_TerminalGap", "BES_FinalSOCDev", "ComfortViolation")
    summary = group_mean(rows, ["scenario", "level"],
                         ["OverallFeasible", "CarbonExcess", "EV_TerminalGap",
                          "BES_FinalSOCDev", "ComfortViolation"])
    panels = (
        ("carbon_quota", "CarbonExcess", "Carbon quota", "Quota / nominal",
         "Carbon excess / kg"),
        ("ev_target", "EV_TerminalGap", "EV target SOC", "Target SOC shift",
         "EV terminal gap / kWh"),
        ("bes_reference", "BES_FinalSOCDev", "BES size", "BES size / nominal",
         "BES terminal deviation / kWh"),
        ("comfort_band", "ComfortViolation", "Comfort band", "Band width / nominal",
         "Comfort violation / °C·h"),
    )

    fig, axes = plt.subplots(2, 2, figsize=style.cm("grid2x2"))
    for index, (scenario, key, title, xlabel, ylabel) in enumerate(panels):
        ax = axes[index // 2][index % 2]
        items = sorted((row for row in summary if row["scenario"] == scenario),
                       key=lambda row: row["level"])
        if not items:
            ax.axis("off")
            continue
        levels = [row["level"] for row in items]
        values = [row[key] for row in items]
        feasible = [row["OverallFeasible"] >= 0.5 for row in items]
        ax.plot(levels, values, color=style.ZERO, linewidth=style.LW_CURVE_ALT, zorder=1)
        ax.plot([x for x, ok in zip(levels, feasible) if ok],
                [v for v, ok in zip(values, feasible) if ok],
                marker="o", linestyle="none", markersize=4.4, color=style.C_CARBON,
                markeredgewidth=style.LW_MARK, label="Feasible days", zorder=3)
        ax.plot([x for x, ok in zip(levels, feasible) if not ok],
                [v for v, ok in zip(values, feasible) if not ok],
                marker="X", linestyle="none", markersize=5.0, color=style.C_HVAC,
                markeredgewidth=style.LW_MARK, label="Infeasible days", zorder=3)
        style.zero_line(ax, 0.)
        low, high = ax.get_ylim()
        ax.set_ylim(min(low, 0.), high)
        ax.set_title(title, pad=4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        style.panel_label(ax, f"({chr(97 + index)})")
        if index == 0:
            style.legend_in(ax, loc="upper right")
    style.finish(fig, bottom=0.20, hspace=0.70, wspace=0.34, left=0.115)
    return fig


# ---- 4-08 机制消融：M0 仅 Actor → M1 +队列 → M2 +协调器 → M3 +安全层 ----
_MECH_ORDER = tuple(item.name for item in SCENARIOS["mechanism"])
_MECH_LABELS = {
    "M0_ActorOnly": "M0 Actor only",
    "M1_AddQueues": "M1 + queues",
    "M2_AddCoordinator": "M2 + coordinator",
    "M3_FullQueueCoordSafety": "M3 + safety (full)",
}


def _build_4_08():
    rows = to_float(read_table("mechanism_ablation"), "NetCost", "ViolationFOM")
    summary = {row["scenario"]: row
               for row in group_mean(rows, ["scenario"], ["NetCost", "ViolationFOM"])}
    scenarios = [s for s in _MECH_ORDER if s in summary] or _unique(rows, "scenario")
    labels = [_MECH_LABELS.get(s, s) for s in scenarios]
    full = "M3_FullQueueCoordSafety" if "M3_FullQueueCoordSafety" in scenarios else scenarios[-1]
    full_index = scenarios.index(full)
    y = np.arange(len(scenarios))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharey=True)
    for index, (ax, key, unit) in enumerate(((ax1, "NetCost", "Net cost / CNY"),
                                             (ax2, "ViolationFOM", "Violation index"))):
        values = [summary[s][key] for s in scenarios]
        ax.plot(values, y, linestyle="none", marker="o", markersize=5.0,
                markeredgewidth=style.LW_MARK, color=style.SECONDARY)
        ax.plot(values[full_index], full_index, marker="D", markersize=5.5,
                color=style.PRIMARY, markeredgewidth=style.LW_MARK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel(unit)
        style.panel_label(ax, f"({chr(97 + index)})")
    ax1.set_ylim(len(scenarios) - 0.5, -0.5)
    style.finish(fig, bottom=0.26, hspace=0.72, left=0.28)
    return fig


# ---- 4-09 资源消融：R0 无柔性 → R6 完整配置的四类成本构成 ----
_RESOURCE_ORDER = tuple(item.name for item in SCENARIOS["resource"])
_RESOURCE_LABELS = {
    "R0_NoFlexibleGES": "R0 No flex",
    "R1_HVACOnly": "R1 HVAC",
    "R2_BESOnly": "R2 BES",
    "R3_EVOnly": "R3 EV",
    "R4_HVAC_BES": "R4 HVAC+BES",
    "R5_BES_EV": "R5 BES+EV",
    "R6_FullGES": "R6 Full",
}


def _build_4_09():
    rows = to_float(read_table("resource_ablation"), "NetCost", "CostGrid", "CostCarbon",
                    "CostWear", "CostCurtail")
    summary = {row["scenario"]: row
               for row in group_mean(rows, ["scenario"],
                                     ["NetCost", "CostGrid", "CostCarbon", "CostWear",
                                      "CostCurtail"])}
    scenarios = [s for s in _RESOURCE_ORDER if s in summary] or _unique(rows, "scenario")
    labels = [_RESOURCE_LABELS.get(s, s) for s in scenarios]
    totals = [summary[s]["NetCost"] for s in scenarios]
    full = "R6_FullGES" if "R6_FullGES" in scenarios else scenarios[-1]
    reference = summary[full]["NetCost"]

    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(scenarios))
    left = np.zeros(len(scenarios))
    components = (("CostGrid", style.C_GRID, "Grid"),
                  ("CostCarbon", style.C_CARBON, "Carbon"),
                  ("CostWear", style.TERTIARY, "Wear"),
                  ("CostCurtail", style.C_PV, "Curtailment"))
    for key, color, _ in components:
        values = np.array([summary[s][key] for s in scenarios])
        ax.barh(y, values, left=left, color=color, height=0.55, linewidth=0)
        left = left + values
    for index, total in enumerate(totals):
        if total > reference:
            ax.barh(index, total - reference, left=reference, color=style.INK, alpha=0.45,
                    height=0.55, linewidth=0)
    ax.axvline(reference, color=style.ZERO, linewidth=style.LW_REF, linestyle=(0, (4, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Daily net cost / CNY")
    handles = [plt.Line2D([], [], marker="s", linestyle="none", color=color, label=label)
               for _, color, label in components]
    handles.append(plt.Line2D([], [], marker="s", linestyle="none", color=style.INK, alpha=0.45,
                               label="Cost above full GES"))
    style.legend_in(ax, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3,
                    handles=handles)
    style.finish(fig, bottom=0.38, left=0.27)
    return fig


# ---- 4-10 RPCD 信号消融：S0 完整 → S4 逐个去掉 R/P/C/D ----
_SIGNAL_ORDER = tuple(item.name for item in SCENARIOS["signal"])
_SIGNAL_LABELS = {
    "S0_Full_RPCD": "Full RPCD",
    "S1_no_R_renewable": "No R (renewable)",
    "S2_no_P_price": "No P (price)",
    "S3_no_C_carbon": "No C (carbon)",
    "S4_no_D_deadline": "No D (deadline)",
}


def _build_4_10():
    rows = to_float(read_table("signal_ablation"), "NetCost", "CO2")
    summary = {row["scenario"]: row
               for row in group_mean(rows, ["scenario"], ["NetCost", "CO2"])}
    scenarios = [s for s in _SIGNAL_ORDER if s in summary] or _unique(rows, "scenario")
    labels = [_SIGNAL_LABELS.get(s, s) for s in scenarios]
    base = summary[scenarios[0]]

    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(scenarios))
    for index, scenario in enumerate(scenarios):
        row = summary[scenario]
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
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Change with respect to the full model / %")
    style.legend_in(ax, loc="upper right")
    style.finish(fig, bottom=0.22, left=0.28)
    return fig


# ---- 4-11 碳配额与碳队列：两组扫描的四面板对照 ----
def _build_4_11():
    rows = to_float(read_table("carbon_policy"), "level", "NetCost", "CO2", "Q_Carbon_Max")
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]

    # 按方法、场景与档位分组求均值
    summary = group_mean(rows, ["method", "scenario", "level"],
                         ["NetCost", "CO2", "Q_Carbon_Max"])

    fig, axes = plt.subplots(2, 2, figsize=style.cm("grid2x2"))
    panels = (
        (axes[0][0], "quota", "NetCost", "Net cost / CNY", "Carbon quota ratio"),
        (axes[0][1], "quota", "CO2", "Carbon emission / kg", "Carbon quota ratio"),
        (axes[1][0], "queue", "CO2", "Carbon emission / kg", "Carbon queue weight"),
        (axes[1][1], "queue", "Q_Carbon_Max", "Carbon queue peak", "Carbon queue weight"),
    )
    for index, (ax, scenario, key, unit, xlabel) in enumerate(panels):
        levels = sorted({row["level"] for row in summary if row["scenario"] == scenario})
        for position, method in enumerate(methods):
            values = []
            for level in levels:
                hit = next((row[key] for row in summary
                            if row["method"] == method and row["scenario"] == scenario
                            and row["level"] == level), np.nan)
                values.append(hit)
            ax.plot(levels, values, marker="o", color=METHOD_COLORS[method],
                    linewidth=style.LW_CURVE if position == 0 else style.LW_CURVE_ALT,
                    markeredgewidth=style.LW_MARK, label=method)
        ax.set_ylabel(unit)
        ax.set_xlabel(xlabel)
        style.panel_label(ax, f"({chr(97 + index)})")
    axes[0][0].legend(frameon=False, fontsize=style.F_LEGEND, loc="best")
    style.finish(fig, bottom=0.20, hspace=0.70, wspace=0.34, left=0.115)
    return fig


# ---- 4-12 在线决策时间：单步策略推理耗时 ----
def _build_4_12():
    rows = to_float(read_table("decision_time"), "decision_ms")
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]

    # 按方法分组求均值，误差棒用组内标准差
    summary = {row["method"]: row["decision_ms"]
               for row in group_mean(rows, ["method"], ["decision_ms"])}
    stds = _spread(rows, "method", "decision_ms")
    means = [summary.get(m, 0.) for m in methods]

    fig, ax = plt.subplots(figsize=style.cm("single"))
    y = np.arange(len(methods))
    for index, method in enumerate(methods):
        color = METHOD_COLORS[method]
        ax.hlines(y[index], 0., summary.get(method, 0.), color=color, alpha=0.85,
                  linewidth=style.LW_CURVE if index == 0 else style.LW_CURVE_ALT)
        ax.errorbar(summary.get(method, 0.), y[index], xerr=stds.get(method, 0.), fmt="o",
                    color=color, markersize=5.0 if index == 0 else 4.0,
                    markeredgewidth=style.LW_MARK, capsize=2.0, elinewidth=style.LW_CURVE_ALT)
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


# %% 4. 逐图实现：4-13 ~ 4-19

# ---- 4-13 设计空间可行性与成本-碳排放权衡 ----
def _build_4_13():
    rows = to_float(read_table("design_space"), "NetCost", "CO2", "CarbonQuota")

    # 每个设计点按测试日取均值
    summary = group_mean(rows, ["scenario"], ["NetCost", "CO2", "CarbonQuota"])
    points = [dict(label=row["scenario"], cost=row["NetCost"], co2=row["CO2"],
                   margin=row["CarbonQuota"] - row["CO2"]) for row in summary]
    points.sort(key=lambda item: item["margin"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"))

    # (a) 碳裕度排序
    y = np.arange(len(points))
    ax1.barh(y, [p["margin"] for p in points], height=0.6, linewidth=0,
             color=[style.C_CARBON if p["margin"] >= 0. else style.C_HVAC for p in points])
    style.zero_line(ax1, 0., axis="x")
    ax1.set_yticks(y)
    ax1.set_yticklabels([p["label"] for p in points])
    ax1.set_xlabel("Carbon margin / kg CO2")
    style.panel_label(ax1, "(a)")

    # (b) 成本-碳排放权衡
    for point in points:
        color = style.C_CARBON if point["margin"] >= 0. else style.C_HVAC
        ax2.plot(point["co2"], point["cost"], marker="o", markersize=4.5, color=color,
                 markeredgewidth=style.LW_MARK, linestyle="none")
        ax2.annotate(point["label"], (point["co2"], point["cost"]),
                     textcoords="offset points", xytext=(4., 3.), fontsize=style.F_TEXT,
                     color=style.INK)
    ax2.set_xlabel("Carbon emission / kg")
    ax2.set_ylabel("Daily net cost / CNY")
    style.panel_label(ax2, "(b)")

    style.finish(fig, bottom=0.26, hspace=0.45, left=0.26)
    return fig


# ---- 4-14 Lyapunov 队列权重的敏感性 ----
def _build_4_14():
    rows = to_float(read_table("queue_weights"), "PaperScore")

    # 按队列族与权重倍数分组求均值
    summary = group_mean(rows, ["scenario", "level"], ["PaperScore"])
    families = _unique(rows, "scenario")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"))
    spans = []
    for index, family in enumerate(families):
        items = _family_items(summary, [family])
        if not items:
            continue
        levels = [_level_number(item["level"]) for item in items]
        base = _baseline_value(items)
        deltas = [item["PaperScore"] - base for item in items]
        spans.append((family, max(deltas) - min(deltas)))
        ax1.plot(levels, deltas, marker="o", markersize=4.0, color=_queue_color(family, index),
                 linewidth=style.LW_CURVE_ALT, markeredgewidth=style.LW_MARK, label=family)
    style.zero_line(ax1, 0.)
    ax1.set_xlabel("Queue weight multiplier")
    ax1.set_ylabel("Change of the composite score / CNY")
    style.legend_in(ax1, loc="upper right", ncol=2)
    style.panel_label(ax1, "(a)")

    # (b) 敏感性排序：各族在 0.6~1.4 倍内的波动幅度
    spans.sort(key=lambda item: item[1])
    y = np.arange(len(spans))
    ax2.barh(y, [item[1] for item in spans], height=0.55, linewidth=0,
             color=[_queue_color(item[0], index) for index, item in enumerate(spans)])
    ax2.set_yticks(y)
    ax2.set_yticklabels([item[0] for item in spans])
    ax2.set_xlabel("Score span over 0.6x-1.4x")
    style.panel_label(ax2, "(b)")

    style.finish(fig, bottom=0.26, hspace=0.45, left=0.26)
    return fig


# ---- 4-15 HVAC 舒适带配置与灵活性 ----
def _build_4_15():
    rows = to_float(read_table("hvac_variants"), "NetCost", "Q_HVAC_Max", "ComfortMargin")

    # 每种舒适带配置按测试日取均值
    summary = group_mean(rows, ["scenario"], ["NetCost", "Q_HVAC_Max", "ComfortMargin"])
    order = _order_by_level(rows, "scenario")
    items = sorted(summary, key=lambda row: order.get(row["scenario"], 0.))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"))
    x = np.arange(len(items))
    labels = [row["scenario"] for row in items]

    # (a) 净成本
    ax1.bar(x, [row["NetCost"] for row in items], width=0.55, color=style.PRIMARY, linewidth=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Daily net cost / CNY")
    style.panel_label(ax1, "(a)")

    # (b) HVAC 柔性（左轴柱）与热舒适余量（右轴线）
    ax2.bar(x, [row["Q_HVAC_Max"] for row in items], width=0.55, color=style.C_HVAC,
            linewidth=0, label="HVAC flexibility")
    axr = ax2.twinx()
    axr.plot(x, [row["ComfortMargin"] for row in items], marker="o", color=style.C_CARBON,
             linewidth=style.LW_CURVE_ALT, markeredgewidth=style.LW_MARK,
             label="Comfort margin")
    axr.set_ylabel("Comfort margin")
    handles = ax2.get_legend_handles_labels()[0] + axr.get_legend_handles_labels()[0]
    labels_legend = ax2.get_legend_handles_labels()[1] + axr.get_legend_handles_labels()[1]
    style.legend_in(ax2, loc="upper left", ncol=2, handles=handles, labels=labels_legend)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("HVAC queue peak")
    ax2.set_xlabel("Comfort band variant")
    style.panel_label(ax2, "(b)")

    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ---- 4-16 BES 容量与效率敏感性 ----
def _build_4_16():
    rows = to_float(read_table("bes_sensitivity"), "NetCost", "CO2", "PeakGrid",
                    "BES_Throughput")

    # 按扫描族与参数档位分组求均值
    summary = group_mean(rows, ["scenario", "level"],
                         ["NetCost", "CO2", "PeakGrid", "BES_Throughput"])
    capacity, efficiency = _split_families(rows, (("cap", "power", "energy", "容量"),
                                                   ("eff", "效率")))

    fig, axes = plt.subplots(2, 2, figsize=style.cm("grid2x2"))
    panels = ((axes[0][0], capacity, "NetCost", "Daily net cost / CNY", "BES capacity scale"),
              (axes[0][1], capacity, "PeakGrid", "Peak grid / kW", "BES capacity scale"),
              (axes[1][0], efficiency, "NetCost", "Daily net cost / CNY",
               "BES round-trip efficiency"),
              (axes[1][1], efficiency, "CO2", "Carbon emission / kg",
               "BES round-trip efficiency"))
    for index, (ax, family, key, unit, xlabel) in enumerate(panels):
        items = _family_items(summary, family)
        if not items:
            ax.axis("off")
            continue
        levels = [_level_number(item["level"]) for item in items]
        values = [item[key] for item in items]
        ax.plot(levels, values, marker="o", color=style.PRIMARY,
                linewidth=style.LW_CURVE, markeredgewidth=style.LW_MARK)
        if key == "NetCost" and family is capacity:
            best = int(np.argmin(values))
            ax.plot(levels[best], values[best], marker="D", markersize=5.5,
                    color=style.SECONDARY, markeredgewidth=style.LW_MARK, linestyle="none")
        ax.set_ylabel(unit)
        ax.set_xlabel(xlabel)
        style.panel_label(ax, f"({chr(97 + index)})")
    style.finish(fig, bottom=0.20, hspace=0.70, wspace=0.34, left=0.115)
    return fig


# ---- 4-17 EV 车队构成对运行指标的影响 ----
def _build_4_17():
    rows = to_float(read_table("ev_mix"), "PeakGrid", "NetCost", "CO2", "EV_Throughput")

    # 每种车队构成按测试日取均值
    summary = group_mean(rows, ["scenario"], ["PeakGrid", "NetCost", "CO2", "EV_Throughput"])
    order = _order_by_level(rows, "scenario")
    items = sorted(summary, key=lambda row: order.get(row["scenario"], 0.))
    base = items[0] if items else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"))
    x = np.arange(len(items))
    labels = [row["scenario"] for row in items]

    # (a) 电网峰值（车型构成的主要影响）
    ax1.bar(x, [row["PeakGrid"] for row in items], width=0.55, color=style.PRIMARY, linewidth=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Peak grid / kW")
    style.panel_label(ax1, "(a)")

    # (b) 其余指标相对基准构成的变化
    metrics = (("NetCost", "Net cost", style.SECONDARY),
               ("CO2", "Carbon emission", style.TERTIARY),
               ("EV_Throughput", "EV throughput", style.C_PV))
    width = 0.26
    for index, (key, label, color) in enumerate(metrics):
        values = [((row[key] / base[key] - 1.) * 100. if base and base[key] else 0.)
                  for row in items]
        ax2.bar(x + (index - 1) * width, values, width, color=color, linewidth=0, label=label)
    style.zero_line(ax2, 0.)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Change with respect to the baseline / %")
    ax2.set_xlabel("EV fleet composition")
    style.legend_in(ax2, loc="upper right", ncol=3)
    style.panel_label(ax2, "(b)")

    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


# ---- 4-18 EV 渗透率压力分析 ----
def _build_4_18():
    rows = to_float(read_table("ev_penetration"), "QueueBacklog", "NetCost", "PeakGrid",
                    "OverallFeasible")

    # 按方法与渗透率档位分组求均值
    summary = group_mean(rows, ["method", "scenario", "level"],
                         ["QueueBacklog", "NetCost", "PeakGrid", "OverallFeasible"])
    method = next((m for m in METHOD_ORDER if any(row["method"] == m for row in summary)), None)
    items = _by_level([row for row in summary if row["method"] == method])

    fig, ax = plt.subplots(figsize=style.cm("single"))
    levels = [_level_number(item["level"]) for item in items]
    backlog = [item["QueueBacklog"] for item in items]
    feasible = [item["OverallFeasible"] >= 0.5 for item in items]
    ax.plot(levels, backlog, color=style.ZERO, linewidth=style.LW_CURVE_ALT, zorder=2)
    ax.plot([x for x, ok in zip(levels, feasible) if ok],
            [b for b, ok in zip(backlog, feasible) if ok],
            marker="o", linestyle="none", markersize=4.5, color=style.C_CARBON,
            markeredgewidth=style.LW_MARK, label="Feasible days", zorder=3)
    ax.plot([x for x, ok in zip(levels, feasible) if not ok],
            [b for b, ok in zip(backlog, feasible) if not ok],
            marker="X", linestyle="none", markersize=5.0, color=style.C_HVAC,
            markeredgewidth=style.LW_MARK, label="Infeasible days", zorder=3)

    # 渗透率上限：最后一个仍然可行的档位
    ok_levels = [x for x, ok in zip(levels, feasible) if ok]
    if ok_levels and any(not ok for ok in feasible):
        limit = max(ok_levels)
        ax.axvline(limit, color=style.ZERO, linewidth=style.LW_REF, linestyle=(0, (4, 3)))
        ax.annotate("Penetration limit", xy=(limit, max(backlog)),
                    textcoords="offset points", xytext=(-4., -10.), ha="right",
                    fontsize=style.F_TEXT, color=style.ZERO)
    ax.set_xlabel("EV penetration rate")
    ax.set_ylabel("Queue backlog")
    style.legend_in(ax, loc="upper left")
    style.finish(fig, bottom=0.22)
    return fig


# ---- 4-19 用户行为不确定性的影响（确定性 + EV/HVAC/联合各 20 组） ----
def _build_4_19():
    rows = to_float(read_table("uncertainty"), "NetCost", "CO2", "OverallFeasible")
    summary = group_mean(rows, ["scenario"], ["NetCost", "CO2", "OverallFeasible"])
    lookup = {row["scenario"]: row for row in summary}
    base = lookup.get("deterministic", summary[0])
    groups = [g for g in ("EV", "HVAC", "joint") if g in lookup]
    if not groups:
        groups = [name for name in lookup if name != "deterministic"]
    group_labels = {"EV": "EV behaviour", "HVAC": "HVAC preference", "joint": "Joint"}
    labels = [group_labels.get(g, g) for g in groups]
    x = np.arange(len(groups))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=style.cm("stack2"), sharex=True)

    # (a) 相对确定性情形的净成本与碳排放变化
    cost_delta = [(lookup[g]["NetCost"] / base["NetCost"] - 1.) * 100. for g in groups]
    co2_delta = [(lookup[g]["CO2"] / base["CO2"] - 1.) * 100. for g in groups]
    ax1.bar(x - 0.18, cost_delta, width=0.36, color=style.PRIMARY, linewidth=0,
            label="Net cost")
    ax1.bar(x + 0.18, co2_delta, width=0.36, color=style.C_CARBON, linewidth=0,
            label="Carbon emission")
    style.zero_line(ax1, 0.)
    ax1.set_ylabel("Change with respect to the deterministic case / %")
    style.legend_in(ax1, loc="upper right", ncol=2)
    style.panel_label(ax1, "(a)")

    # (b) 违约比例
    violation = [(1. - lookup[g]["OverallFeasible"]) * 100. for g in groups]
    ax2.bar(x, violation, width=0.5, color=style.C_HVAC, linewidth=0)
    for index, value in enumerate(violation):
        ax2.text(x[index], value + 0.1, f"{value:.1f}%", ha="center", va="bottom",
                 fontsize=style.F_TEXT, color=style.INK)
    ax2.set_ylim(0., max(5., max(violation, default=0.) * 1.35))
    ax2.set_ylabel("Infeasible days / %")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("User behaviour uncertainty group")
    style.panel_label(ax2, "(b)")

    style.finish(fig, bottom=0.26, hspace=0.45)
    return fig


def _baseline_value(items):
    # 以最接近 1.0 倍的档位为基准；level 不能转数值时取第一条
    numbers = [_level_number(item["level"]) for item in items]
    if all(np.isnan(numbers)):
        return items[0]["PaperScore"]
    best = int(np.nanargmin(np.abs(np.array(numbers) - 1.)))
    return items[best]["PaperScore"]


# %% 5. 图号登记表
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
    FigureSpec("4-03", "method_performance", "RPCD-LyDDPG 算法性能对比",
               "Performance comparison of the RPCD-LyDDPG algorithm",
               "仅 RPCD-LyDDPG 四类约束违约均为零；对照方法分别出现舒适、BES、EV或正碳超额违约",
               "六种方法的四类约束违约幅度堆叠柱（按总违约升序）", "single", "4-03", ("E1",),
               _build_4_03, ("main_performance",)),
    FigureSpec("4-04", "convergence", "RPCD-LyDDPG 与其他算法收敛过程对比",
               "Convergence comparison of RPCD-LyDDPG and the other algorithms",
               "RPCD-LyDDPG 的运行成本更快收敛，综合约束违约指标保持为零；对照方法在训练初期存在明显违约",
               "四种学习方法的逐回合净运行成本与约束违约指标", "row2", "4-05", ("E2",),
               _build_4_04, ("convergence",)),
    FigureSpec("4-05", "generalization", "跨场景泛化能力",
               "Generalization across exogenous scenarios",
               "更换负荷、光伏、电价、碳因子与气温后，本文方法的净成本增量仍最小",
               "本文方法的增量折线", "single", "4-06", ("E3",),
               _build_4_05, ("generalization",)),
    FigureSpec("4-06", "robustness", "多类扰动下的鲁棒性",
               "Robustness under multi-source perturbations",
               "扰动增强时本文方法保持测试日可行，对照方法先失去可行",
               "可行率曲线", "stack2", "4-07", ("E4",),
               _build_4_06, ("robustness",)),
    FigureSpec("4-07", "pressure_boundary", "四类约束压力边界",
               "Constraint pressure boundaries of the four long-term constraints",
               "逐级收紧碳配额、EV 目标、BES 规模与舒适带时，对应约束的越限从零线抬升后转为不可行",
               "四类越限曲线与可行/不可行标记", "grid2x2", "4-08", ("E5",),
               _build_4_07, ("pressure",)),
    FigureSpec("4-08", "mechanism_ablation", "机制消融：队列、协调器与安全层的逐级贡献",
               "Mechanism ablation: incremental contribution of queues, coordinator and safety layer",
               "逐级加入 Lyapunov 队列、边际协调与安全投影后，净成本与约束违反的变化",
               "M0→M3 的净成本与约束违反指数", "stack2", "4-09", ("E6",),
               _build_4_08, ("mechanism_ablation",)),
    FigureSpec("4-09", "resource_ablation", "广义储能资源消融（R0–R6）",
               "Ablation of generalized storage resources (R0–R6)",
               "从无柔性资源到完整配置，保留的资源越齐全净成本越低，成本结构随之转移",
               "相对 R6 完整配置的超额成本与四类成本构成", "single", "4-10", ("E6b",),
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
               "六种方法的单步决策时间都在毫秒量级，满足实时调度要求",
               "本文方法的决策时间标记", "single", "4-20", ("E8",),
               _build_4_12, ("decision_time",)),
    FigureSpec("4-13", "design_space", "设计空间可行性与成本-碳排放权衡",
               "Design-space feasibility and cost-carbon trade-off",
               "风光装机提高同时改善碳裕度与成本，EV 规模扩大推高碳排放",
               "碳裕度排序条形图与成本-碳排放散点", "stack2", "4-13", ("A4b",),
               _build_4_13, ("design_space",)),
    FigureSpec("4-14", "queue_weights", "Lyapunov 队列权重的敏感性",
               "Sensitivity of the Lyapunov queue weights",
               "队列权重在 0.6~1.4 倍内性能波动有限，各族敏感度不同",
               "权重响应曲线与各族敏感度排序", "stack2", "4-14", ("E9",),
               _build_4_14, ("queue_weights",)),
    FigureSpec("4-15", "hvac_variants", "HVAC 舒适带配置与灵活性",
               "HVAC comfort-band variants and flexibility",
               "放宽舒适带可释放 HVAC 柔性，但受热舒适约束",
               "净成本与 HVAC 柔性随舒适带宽度的变化", "stack2", "4-15", ("A1",),
               _build_4_15, ("hvac_variants",)),
    FigureSpec("4-16", "bes_sensitivity", "BES 容量与效率敏感性",
               "Sensitivity of BES capacity and efficiency",
               "效率越高成本与碳越低，容量存在最优区间",
               "容量与效率扫描的成本、碳与峰值曲线", "grid2x2", "4-16", ("A2",),
               _build_4_16, ("bes_sensitivity",)),
    FigureSpec("4-17", "ev_mix", "EV 车队构成对运行指标的影响",
               "Impact of the EV fleet composition",
               "车型构成主要改变电网峰值",
               "各车型构成的电网峰值柱与相对基准的变化", "stack2", "4-17", ("A3",),
               _build_4_17, ("ev_mix",)),
    FigureSpec("4-18", "ev_penetration", "EV 渗透率压力分析",
               "EV penetration-rate stress analysis",
               "渗透率升高队列积压单调上升，存在上限",
               "队列积压随渗透率上升的曲线与渗透率上限", "single", "4-18", ("A3b",),
               _build_4_18, ("ev_penetration",)),
    FigureSpec("4-19", "uncertainty", "用户行为不确定性的影响",
               "Effect of user-behaviour uncertainty",
               "相对确定性基准，EV、HVAC 与联合行为随机下的成本、碳排放与违约比例变化",
               "三类行为随机相对确定性基准的成本/碳变化与违约比例", "stack2", "4-21", ("E10",),
               _build_4_19, ("uncertainty",)),
)

FIGURES_BY_CODE = {spec.code: spec for spec in FIGURES}


# %% 6. 入口与导出
def list_figures() -> None:
    print("图号   布局      宽度/cm  旧版图号  结论句")
    print("-" * 120)
    for spec in FIGURES:
        print(f"{spec.code:6s} {spec.layout:9s} {spec.width_cm:6.1f}  {spec.old_code:8s} "
              f"{spec.conclusion}")
    print(f"\n共 {len(FIGURES)} 张。")


def png_size_cm(path):
    # PNG 的物理尺寸（cm），按导出 DPI 换算
    from PIL import Image

    with Image.open(path) as image:
        return (image.width / style.EXPORT_DPI * 2.54,
                image.height / style.EXPORT_DPI * 2.54)


def render(codes=None, demo: bool = False):
    # 出图；codes 为空表示全部，demo=True 给每张图加合成数据标记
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
    # 生成中英文图题清单（CSV 与 Markdown）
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
      --demo              用合成演示数据验证出图链路（不是论文结果）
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

    # 1) 演示模式：合成数据
    if args.demo:
        with paths.use_demo():
            print("合成演示数据（不是论文结果）:", ", ".join(demo_tables()))
            print("出图:")
            render(args.codes, demo=True)
            if not args.no_captions:
                for path in write_captions():
                    print("  图题清单:", path)
        return 0

    # 2) 可选：先跑实验（按图登记的 experiments 收集 key）
    if args.run_experiments:
        keys = []
        for spec in specs:
            for key in spec.experiments:
                if key not in keys:
                    keys.append(key)
        if keys:
            run_experiments(keys=keys, refresh=args.refresh)

    # 3) 检查实验表并出图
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
