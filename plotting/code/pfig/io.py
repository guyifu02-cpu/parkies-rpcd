# -*- coding: utf-8 -*-
"""绘图公共工具：统一网格样式 + 图件多格式导出 + 归档读取（绘图层唯一实现）。

重构前，``style_grid`` / ``style_axis`` / ``save_all`` 在
``_impl/e_series`` 与 ``_impl/a_series`` 的多个实现模块里各写一份，
网格配色/线宽与落盘流程高度重复。这里只保留一份，各模块 import 使用。

同时收拢了四类真·重复实现：
  1. zip 内读 CSV 的三种写法（按后缀找成员 / 按内路径读 / 批量读）；
  2. 按 (method, episode) 分组的 ``aggregate_mean_std``；
  3. A1/A2 与 A3 两份逐字相同的拼版（contact sheet）函数；
  4. A1/A2 与 A3 两份逐字相同的网格分派 ``_grid``（见 ``apply_grid``）。

本轮再收拢三处：
  5. BASE 与 E34 两份逐字相同的 ``save_all`` 包装（改用本文件的 ``save_to_context``）；
  6. A1/A2 的 ``norm_score`` 与 A3 的 ``score``：同一个 min-max 指标（见 ``minmax_score``）；
  7. A1/A2、A3、ASER 三模块重复定义的基色（见 ``PALETTE``）。

语义确实不同的变体（A1/A2/A3 模板里带 ``out_dir`` 参数、只出三格式的
``save_all``；A1/A2/A3 更浅的 ``#E7EAF0`` 网格）没有强行合并，仍在原模块内
保留并在重构报告中单独列出。
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from . import paths
from . import style as py_style

# ---------------- 共用配色（A 系列三模块口径一致的基色） ----------------
#: A1/A2、A3、ASER 三个模块逐字相同的基色；模块私有的灰/深色等仍留在各自 COL 里。
#: （ASER 的 purple 是 #8F73C5，与 A1/A2、A3 的 #B07AA1 不同，故 ASER 侧显式覆盖。）
PALETTE = {
    "blue":   "#4E79A7",
    "orange": "#F28E2B",
    "green":  "#59A14F",
    "red":    "#E15759",
    "teal":   "#76B7B2",
    "purple": "#B07AA1",
}


# ---------------- 统一网格（E/A 系列共用口径） ----------------
GRID_COLOR = "#d9d9d9"
GRID_LINEWIDTH = 0.80
GRID_ALPHA = 0.78


def style_grid(ax, axis: str = "both") -> None:
    """浅灰细网格、置于数据之下（pfig.style「无网格」基调下的辅助线）。"""
    ax.grid(True, axis=axis, color=GRID_COLOR,
            linewidth=GRID_LINEWIDTH, alpha=GRID_ALPHA)
    ax.set_axisbelow(True)


#: ``style_axis`` 是历史命名，行为与 ``style_grid`` 完全一致
style_axis = style_grid


def apply_grid(grid_fn, fallback, ax, axis: str = "both") -> None:
    """施加网格：优先用上层显式传入的 ``grid_fn``，否则用本模块默认实现。

    A1/A2 与 A3 两个模块原本各写一份逐字相同的 ``_grid``（只有默认网格实现不同：
    A1/A2 为 #E7EAF0/0.8pt，A3 为 #E7EAF0/0.75pt），这里收敛为一份；两个模块
    各自的 ``style_grid`` 仍作为默认口径保留，行为不变。
    """
    (grid_fn or fallback)(ax, axis=axis)


# ---------------- 归档读取（zip / 目录通用） ----------------
def find_zip_member(z, suffix: str) -> str:
    """在 zip 内按后缀找成员：优先非 _legacy，其次取路径短者。"""
    hits = [n for n in z.namelist() if n.endswith(suffix)]
    if not hits:
        raise FileNotFoundError(suffix)
    return sorted(hits, key=lambda x: ('/_legacy/' in x, len(x)))[0]


def normalize_columns(df):
    """去掉列名里的 BOM 与首尾空白。"""
    out = df.copy()
    out.columns = [str(c).replace('\ufeff', '').strip() for c in out.columns]
    return out


def read_zip_csv(zip_path, suffix: str, encoding: str = "utf-8-sig"):
    """读 zip 内按后缀匹配的那张 CSV（列名去 BOM）。"""
    import pandas as pd

    with zipfile.ZipFile(zip_path) as z:
        member = find_zip_member(z, suffix)
        return normalize_columns(pd.read_csv(z.open(member), encoding=encoding))


def read_csv_from_root(root, inner_path: str):
    """从数据根目录读一张 CSV：根是目录就直读，是 zip 就按内路径读。"""
    import pandas as pd

    root = Path(root)
    if root.is_dir():
        return pd.read_csv(root / inner_path)
    with zipfile.ZipFile(root) as z:
        return pd.read_csv(BytesIO(z.read(inner_path)))


def read_many_csv_from_root(root, prefix: str, suffix: str = ".csv"):
    """从数据根目录读一批 CSV：目录按前缀 glob，zip 按前缀过滤成员。"""
    import pandas as pd

    root = Path(root)
    out = []
    if root.is_dir():
        for p in sorted((root / prefix).glob('*' + suffix)):
            try:
                out.append(pd.read_csv(p))
            except Exception:
                pass
    else:
        with zipfile.ZipFile(root) as z:
            names = [n for n in z.namelist() if n.startswith(prefix) and n.endswith(suffix)]
            for n in names:
                try:
                    out.append(pd.read_csv(z.open(n)))
                except Exception:
                    pass
    if not out:
        raise FileNotFoundError(prefix)
    return pd.concat(out, ignore_index=True)


# ---------------- 分组聚合（E 系列共用口径） ----------------
def aggregate_mean_std(df, value_col):
    """按 (method, episode) 分组求均值/标准差；std 缺失补 0。"""
    g = df.groupby(['method', 'episode'])[value_col].agg(['mean', 'std']).reset_index()
    g['std'] = g['std'].fillna(0)
    return g


def minmax_score(s, higher_better: bool):
    """min-max 归一化到 0-100；``higher_better=False`` 时反向（越小越好→分越高）。

    A1/A2 的 ``norm_score`` 与 A3 的 ``score`` 是同一个指标的两份实现，这里
    收敛为一份（A3 版多一步 ``to_numeric``，对已数值化的列结果完全一致）。
    """
    import numpy as np
    import pandas as pd

    s = pd.to_numeric(s, errors='coerce').astype(float)
    if float(s.max() - s.min()) < 1e-12:
        return pd.Series(np.full(len(s), 50.0), index=s.index)
    out = 100.0 * (s - s.min()) / (s.max() - s.min())
    return out if higher_better else 100.0 - out


# ---------------- 拼版预览（contact sheet） ----------------
def make_contact_sheet(images, out_path):
    """把若干图拼成一张预览大图（A1/A2 与 A3 模板共用同一实现）。"""
    thumbs = []
    for p in images:
        if p.exists():
            img = Image.open(p).convert('RGB')
            img.thumbnail((1000, 720))
            thumbs.append((p.stem, img))
    if not thumbs:
        return
    cols = 1 if len(thumbs) <= 2 else 2
    pad, title_h = 24, 36
    cell_w = max(im.width for _, im in thumbs) + 2 * pad
    cell_h = max(im.height for _, im in thumbs) + title_h + 2 * pad
    rows = (len(thumbs) + cols - 1) // cols
    canvas = Image.new('RGB', (cell_w * cols, cell_h * rows), 'white')
    draw = ImageDraw.Draw(canvas)
    for idx, (name, im) in enumerate(thumbs):
        r, c = divmod(idx, cols)
        x, y = c * cell_w, r * cell_h
        draw.text((x + pad, y + 8), name, fill=(20, 20, 20))
        canvas.paste(im, (x + (cell_w - im.width) // 2, y + title_h))
    canvas.save(out_path)


# ---------------- 图件导出 ----------------
def save_all(fig, stem: str, out_root, manifest=None, note: str = "",
             dedupe: bool = False) -> None:
    """导出 PNG/PDF/SVG/EPS（统一墨迹包围盒），可选记入 manifest，然后关闭 figure。

    参数
    ----
    out_root : str | Path
        输出根目录，内部按 png/pdf/svg/eps 四个子目录落盘。
    manifest : list | None
        图件清单；None 表示不记账（如 fig09 单独出图）。
    dedupe : bool
        记账前先删掉同 stem 的旧条目（E34 的覆盖语义）。
    """
    out_root = Path(out_root)
    dirs = {ext: out_root / ext for ext in ("png", "pdf", "svg", "eps")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    png = dirs["png"] / f"{stem}.png"
    pdf = dirs["pdf"] / f"{stem}.pdf"
    svg = dirs["svg"] / f"{stem}.svg"
    eps = dirs["eps"] / f"{stem}.eps"

    py_style.apply(fig)
    # 所有格式共用同一个 tight bbox（用 Agg 渲染器算），避免 3D 图 PNG/矢量尺寸不一致
    try:
        bbox = py_style.ink_bbox_and_crop(fig, png)   # 墨迹包围盒：不裁标题、不留白边
    except Exception:
        bbox = "tight"
        fig.savefig(png, dpi=600, bbox_inches=bbox, facecolor="white", pad_inches=0.0)
    fig.savefig(pdf, bbox_inches=bbox, facecolor="white", pad_inches=0.0)
    fig.savefig(svg, bbox_inches=bbox, facecolor="white", pad_inches=0.0)
    try:
        fig.savefig(eps, format="eps", bbox_inches=bbox, facecolor="white", pad_inches=0.0)
    except Exception:
        pass
    plt.close(fig)

    if manifest is None:
        return
    if dedupe:
        manifest[:] = [m for m in manifest if m.get("figure") != stem]
    manifest.append({"figure": stem, "png": str(png), "pdf": str(pdf),
                     "svg": str(svg), "eps": str(eps), "note": note})


def write_manifest_csv(manifest, path) -> None:
    """把图件清单写成 UTF-8-BOM 的 CSV（Excel 直接打开不乱码）。"""
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest).to_csv(path, index=False, encoding="utf-8-sig")


# ---------------- 输出上下文（E 系列共享单例） ----------------
@dataclass
class OutContext:
    """图件输出上下文：出图根目录 + 图件清单 + 同名去重策略。

    E 系列的 BASE / E34 共用同一个上下文实例：BASE 单独运行时指向
    ``_raw_base``，E34 装配时显式切换到 E 出图目录与 E 清单。
    旧实现靠「运行时改 base.xxx 属性」达到同样效果，这里换成共享单例，
    依赖关系对静态工具可见。
    """
    out_root: Path
    manifest: list | None = None
    dedupe: bool = False

    def save(self, fig, stem: str, note: str = "") -> None:
        """按本上下文导出图件。"""
        save_all(fig, stem, self.out_root, self.manifest, note=note, dedupe=self.dedupe)


#: 当前共享输出上下文（绘图层唯一真源）
_CONTEXT = OutContext(paths.BASE_OUT, [], dedupe=False)


def get_context() -> OutContext:
    """返回当前共享输出上下文。"""
    return _CONTEXT


def set_context(ctx: OutContext) -> OutContext:
    """显式切换共享输出上下文，返回被替换掉的旧上下文。"""
    global _CONTEXT
    old, _CONTEXT = _CONTEXT, ctx
    return old


def save_to_context(fig, stem: str, note: str = "") -> None:
    """按当前共享输出上下文导出图件（E 系列实现模块的统一出口）。"""
    ctx = get_context()
    save_all(fig, stem, ctx.out_root, ctx.manifest, note=note, dedupe=ctx.dedupe)
