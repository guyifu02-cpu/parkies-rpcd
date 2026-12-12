# -*- coding: utf-8 -*-
"""论文版式绘图模板（第四章）——统一字号、全边框、无网格、向内刻度、图例白底。

设计原则（RSI 后重构）：
  1. 字号只有一个来源：本文件的 F_* 常量；apply() 会强制统一，禁止各图各自写 5.5/6pt 造成忽大忽小。
  2. 图例一律白底半透明，位置由各图显式指定（不再自动挪到图中央）。
  3. 画布尺寸统一走 LAYOUT_CM：单版 10cm、双版 14cm、2×2 14cm。
  4. 翻译（英文→中文）与字体回退（宋体中文 + Times 英文）在 apply() 内完成。

用法：
    from pfig import style as py_style
    fig = plt.figure(figsize=py_style.cm("double"))
    ...
    py_style.apply(fig)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text

from .zh import translate  # 复用中英文字符串词典

# 中文宋体 + 英文 Times New Roman：font.family 必须直接写成列表，才能触发逐字回退
_FONT_LIST = ["Times New Roman", "SimSun", "STSong", "DejaVu Serif"]
_AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
FONT_FAMILY = [n for n in _FONT_LIST if n in _AVAILABLE] or ["DejaVu Sans"]

# ---------------- 统一字号（唯一来源） ----------------
F_TICK = 9.0      # 刻度标签
F_LABEL = 9.0     # 坐标轴标题
F_TITLE = 9.5     # 面板小标题
F_LEGEND = 7.0    # 图例
F_TEXT = 7.5      # 数值/注释文字

# ---------------- 统一画布尺寸（cm） ----------------
LAYOUT_CM = {
    "single": (10.0, 6.2),   # 单面板
    "double": (14.0, 6.2),   # 1×2 双面板
    "2x2": (14.0, 9.0),      # 2×2
    "stack2": (14.0, 8.0),   # 上下两行共享 x
}


def cm(kind: str):
    """返回 matplotlib 的 figsize（英寸）。"""
    w, h = LAYOUT_CM[kind]
    return (w / 2.54, h / 2.54)


def setup() -> list:
    """设置论文版式 rcParams（import 时自动调用一次）。"""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 600,
        # 四边全框、无网格
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.85,
        "axes.grid": False,
        "axes.axisbelow": True,
        # 刻度向内，四边都有
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        # 字号
        "axes.labelsize": F_LABEL,
        "axes.titlesize": F_TITLE,
        "xtick.labelsize": F_TICK,
        "ytick.labelsize": F_TICK,
        "legend.fontsize": F_LEGEND,
        # 线宽 / 点
        "lines.linewidth": 1.0,
        "lines.markersize": 3.8,
        "patch.linewidth": 0.8,
        # 矢量导出字体
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",   # 文字转路径：Word/浏览器渲染完全一致，避免字体替换导致的变粗/错位
    })
    return FONT_FAMILY


setup()


def _is_3d(ax) -> bool:
    return hasattr(ax, "get_zlim")


def _style_axes(ax) -> None:
    try:
        if _is_3d(ax):
            ax.tick_params(labelsize=F_TICK - 0.5, direction="in")
            return
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(0.85)
            ax.spines[side].set_color("#333333")
        ax.grid(False, which="major")
        ax.tick_params(axis="both", which="major", direction="in",
                       top=True, right=True, length=2.8, width=0.85,
                       labelsize=F_TICK, colors="#333333")
        ax.xaxis.label.set_fontsize(F_LABEL)
        ax.yaxis.label.set_fontsize(F_LABEL)
        ax.title.set_fontsize(F_TITLE)
    except Exception:
        pass


def _style_legend(lg) -> None:
    try:
        # 用户要求：图例不要大白框、不要压图，尽量小巧
        lg.set_frame_on(False)
        lg.set_borderpad(0.22)
        lg.set_labelspacing(0.20)
        lg.set_handletextpad(0.35)
        lg.set_handlelength(1.05)
        lg.set_columnspacing(0.55)
        lg.set_borderaxespad(0.20)
        for t in lg.get_texts():
            t.set_fontfamily(FONT_FAMILY)
            t.set_fontsize(F_LEGEND)
        if lg.get_title() is not None:
            lg.get_title().set_fontfamily(FONT_FAMILY)
            lg.get_title().set_fontsize(F_LEGEND)
    except Exception:
        pass


def _translate_tick_labels(fig) -> None:
    """刻度标签不在 fig.findobj(Text) 里；matplotlib 3.8 直接 set_text 无效，
    必须用 set_xticklabels/set_yticklabels 重设，并统一字号与字体。"""
    for ax in fig.axes:
        for getter, setter in ((ax.get_xticklabels, ax.set_xticklabels),
                               (ax.get_yticklabels, ax.set_yticklabels)):
            try:
                ticks = getter()
                if not ticks:
                    continue
                new = [translate(t.get_text()) for t in ticks]
                if new != [t.get_text() for t in ticks]:
                    setter(new, rotation=ticks[0].get_rotation(),
                           ha=ticks[0].get_ha(), va=ticks[0].get_va(),
                           fontsize=F_TICK, fontfamily=FONT_FAMILY)
            except Exception:
                pass


def apply(fig, translate_texts: bool = True) -> None:
    """统一版式 + 中英翻译（savefig 之前调用）。"""
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text("")

    for ax in fig.axes:
        _style_axes(ax)

    legends = list(fig.legends)
    for ax in fig.axes:
        try:
            lg = ax.get_legend()
            if lg is not None:
                legends.append(lg)
        except Exception:
            pass
    for lg in legends:
        _style_legend(lg)

    # 受保护对象：标题 / 轴标题 / 图例文字（它们有专属字号，不被统一覆盖）
    protect = set()
    for ax in fig.axes:
        for obj in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if obj is not None:
                protect.add(obj)
    for lg in legends:
        try:
            for t in lg.get_texts():
                protect.add(t)
            if lg.get_title() is not None:
                protect.add(lg.get_title())
        except Exception:
            pass

    for t in fig.findobj(Text):
        try:
            raw = t.get_text()
            if translate_texts and raw.strip():
                new = translate(raw)
                if new != raw:
                    t.set_text(new)
            t.set_fontfamily(FONT_FAMILY)
            t.set_fontweight("normal")
            if t not in protect:
                t.set_fontsize(F_TEXT)   # 数值/注释统一小字号
        except Exception:
            pass

    if translate_texts:
        _translate_tick_labels(fig)

    # 最后统一标题与轴标题字号（避免被上面的循环覆盖）
    for ax in fig.axes:
        try:
            ax.title.set_fontsize(F_TITLE)
            ax.xaxis.label.set_fontsize(F_LABEL)
            ax.yaxis.label.set_fontsize(F_LABEL)
        except Exception:
            pass


def ink_bbox_and_crop(fig, png_path, dpi=600, pad=0.15, threshold=250, margin_px=2):
    """tight+大边距渲染 -> 量真实墨迹包围盒 -> 四边各留 margin_px -> 裁剪 PNG -> 返回英寸 Bbox。

    用 bbox_inches='tight'（字符串，pad_inches 生效）把画布扩到包含所有内容
    （含 3D 图 / 越界 colorbar / 全角标题），再按真实像素墨迹裁到最小，
    四边只留 margin_px（默认 2px ≈ 0.085mm）。PNG / PDF / SVG / EPS 共用此 Bbox。
    """
    import numpy as np
    from PIL import Image
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    b = fig.get_tightbbox(fig.canvas.get_renderer())
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=pad, facecolor="white")
    a = np.asarray(Image.open(png_path).convert("RGB"))
    mask = (a < threshold).any(axis=2)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    H, W = mask.shape
    if not len(rows) or not len(cols):
        return Bbox.from_extents(b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad)
    x0 = max(0, int(cols[0]) - margin_px)
    y0 = max(0, int(rows[0]) - margin_px)
    x1 = min(W - 1, int(cols[-1]) + margin_px)
    y1 = min(H - 1, int(rows[-1]) + margin_px)
    Image.open(png_path).convert("RGB").crop(
        (x0, y0, x1 + 1, y1 + 1)).save(png_path, dpi=(dpi, dpi))
    xl = b.x0 - pad + x0 / dpi
    xr = b.x0 - pad + (x1 + 1) / dpi
    yt = b.y1 + pad - y0 / dpi
    yb = b.y1 + pad - (y1 + 1) / dpi
    return Bbox.from_extents(xl, yb, xr, yt)
