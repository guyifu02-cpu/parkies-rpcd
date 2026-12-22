"""v2/analysis/style.py
论文版式唯一真源：字号、线宽、画布尺寸、配色、图例、子图编号、导出。
用法：import 本模块即套用 rcParams，出图后调用 finish() 与 save()。
规则：
  1. 画布按最终插入宽度排版（单图/纵向堆叠 10 cm，并排四格 14 cm，不缩放）；
  2. 字号与线宽只在这里定义；
  3. 默认无网格；
  4. 图例无边框，放在数据空白区。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

# %% 1. 字号与线宽（磅）
F_TICK = 8.5        # 刻度标签
F_LABEL = 9.0       # 坐标轴标题
F_TITLE = 9.5       # 面板标题与子图编号
F_LEGEND = 8.0      # 图例
F_TEXT = 8.0        # 数据标注

LW_CURVE = 1.25     # 主曲线
LW_CURVE_ALT = 1.05  # 次曲线
LW_AXIS = 0.65      # 坐标轴
LW_REF = 0.80       # 参考线（零线、阈值线）
LW_MARK = 0.90      # 标记描边
LW_BAR_EDGE = 0.0   # 柱子不描边
EXPORT_DPI = 600    # PNG 导出与物理尺寸换算

# %% 2. 画布（厘米，按最终插入宽度）与配色
LAYOUT = {
    "single": (10.0, 6.2),
    "row2": (14.0, 6.2),
    "stack2": (10.0, 7.6),
    "stack4": (10.0, 11.2),
    "grid2x2": (14.0, 10.0),
}

PRIMARY = "#1b4f72"     # 本文方法 / 主角
SECONDARY = "#c55a11"   # 对照方法一
TERTIARY = "#6b7a8f"    # 对照方法二
INK = "#2b2b2b"
ZERO = "#6b6b6b"
C_PV = "#e0a300"
C_GRID = "#3b3b3b"
C_BES = "#2e75b6"
C_EV = "#7d3c98"
C_HVAC = "#c0392b"
C_CARBON = "#548235"

# 西文用 Times New Roman，中文回退到宋体（论文原图中文题注/标签）
_FONT_CANDIDATES = ("Times New Roman", "SimSun", "Nimbus Roman", "DejaVu Serif")
_AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
FONT_FAMILY = [n for n in _FONT_CANDIDATES if n in _AVAILABLE] or ["DejaVu Serif"]


def cm(layout: str) -> tuple:
    # 画布尺寸（英寸）
    width, height = LAYOUT[layout]
    return (width / 2.54, height / 2.54)


def setup() -> list:
    # 论文版式 rcParams（import 时执行一次）
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": LW_AXIS,
        "axes.grid": False,
        "axes.axisbelow": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": LW_AXIS,
        "ytick.major.width": LW_AXIS,
        "axes.labelsize": F_LABEL,
        "axes.titlesize": F_TITLE,
        "xtick.labelsize": F_TICK,
        "ytick.labelsize": F_TICK,
        "legend.fontsize": F_LEGEND,
        "lines.linewidth": LW_CURVE,
        "lines.markersize": 3.4,
        "patch.linewidth": LW_BAR_EDGE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
    })
    return FONT_FAMILY


setup()


def _style_legend(legend) -> None:
    # 图例无边框 + 紧凑间距
    legend.set_frame_on(False)
    legend.borderpad = 0.20
    legend.labelspacing = 0.25
    legend.handletextpad = 0.45
    legend.handlelength = 1.5
    legend.columnspacing = 0.8
    legend.borderaxespad = 0.30
    for text in legend.get_texts():
        text.set_fontsize(F_LEGEND)


def apply(fig) -> None:
    # 统一边框、刻度、字号与图例口径（保存前调用）
    for ax in fig.axes:
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(LW_AXIS)
            ax.spines[side].set_color(INK)
        ax.grid(False)
        ax.tick_params(axis="both", which="major", direction="in", top=True, right=True,
                       length=2.4, width=LW_AXIS, labelsize=F_TICK, colors=INK)
        if getattr(ax, "_v2_x_labelsize", None) is not None:
            ax.tick_params(axis="x", labelsize=ax._v2_x_labelsize)
        ax.xaxis.label.set_fontsize(F_LABEL)
        ax.yaxis.label.set_fontsize(F_LABEL)
        ax.title.set_fontsize(F_TITLE)
        legend = ax.get_legend()
        if legend is not None:
            _style_legend(legend)
    for legend in fig.legends:
        _style_legend(legend)


def legend_in(ax, *, loc: str = "best", ncol: int = 1, **kwargs):
    # 无边框图例，默认放在数据空白区
    legend = ax.legend(loc=loc, ncol=ncol, frameon=False, **kwargs)
    _style_legend(legend)
    return legend


def panel_label(ax, text: str) -> None:
    # 登记子图编号 (a)(b)(c)，由 finish() 统一摆到子图下方
    ax._v2_panel_label = text


def headroom(ax) -> None:
    # 抬高 y 轴上界，给顶部图例留白
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * 0.22)


def zero_line(ax, value: float = 0.0, *, axis: str = "y") -> None:
    # 参考线（零线或阈值线）
    if axis == "y":
        ax.axhline(value, color=ZERO, linewidth=LW_REF, linestyle=(0, (4, 3)), zorder=1)
    else:
        ax.axvline(value, color=ZERO, linewidth=LW_REF, linestyle=(0, (4, 3)), zorder=1)


def save(fig, code: str, slug: str) -> dict:
    # 统一导出：600 dpi PNG + 矢量 PDF（可选 SVG），不做墨迹裁剪
    from . import paths

    apply(fig)
    outputs = paths.figure_paths(code, slug)
    for ext in ("png", "pdf"):
        path = outputs[ext]
        path.parent.mkdir(parents=True, exist_ok=True)
        if ext == "png":
            fig.savefig(path, dpi=EXPORT_DPI)
        else:
            fig.savefig(path)
    plt.close(fig)
    return outputs


def _place_panel_labels(fig) -> None:
    # 按最终版面把子图编号放到子图下方（必要时在 x 轴标题之下）
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points_per_pixel = 72. / fig.dpi
    for ax in fig.axes:
        text = getattr(ax, "_v2_panel_label", None)
        if text is None:
            continue
        axes_box = ax.get_window_extent(renderer)
        offset = -12.
        title = ax.xaxis.label
        if title.get_text():
            title_box = title.get_window_extent(renderer)
            offset = -((axes_box.y0 - title_box.y0) * points_per_pixel + 5.)
        ax.annotate(text, xy=(0.5, 0.), xycoords="axes fraction", xytext=(0., offset),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=F_TITLE, color=INK, annotation_clip=False)
        if ax.texts[-1].get_window_extent(renderer).y0 < 0:
            print(f"[style] 警告: 子图编号 {text} 越出画布下沿，请调大 bottom")


def finish(fig, *, left: float = 0.155, right: float = 0.965, top: float = 0.945,
           bottom: float = 0.115, wspace: float = 0.30, hspace: float = 0.55) -> None:
    # 统一边距，并把登记过的子图编号摆到子图下方
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom,
                        wspace=wspace, hspace=hspace)
    _place_panel_labels(fig)
