"""V2 分析层路径唯一真源。

实验产物（表）与成图（png/pdf）分开管理：绘图只读实验产物，不读旧版 results/。
所有路径都可用环境变量覆盖，便于换机器复现。
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

#: 仓库根目录（v2/analysis/paths.py -> v2/analysis -> v2 -> 仓库根）
REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


#: V2 分析层根目录：实验产物、权重与成图都落在这里
ANALYSIS_ROOT = _env("V2_ANALYSIS_ROOT", REPO_ROOT / "runs" / "v2" / "analysis")

#: 实验层写出的数据表（CSV）。绘图层只读这里。
DATA_ROOT = _env("V2_DATA_ROOT", ANALYSIS_ROOT / "tables")

#: 训练权重
CHECKPOINT_ROOT = _env("V2_CHECKPOINT_ROOT", ANALYSIS_ROOT / "checkpoints")

#: 成图目录（PNG/PDF/SVG）与双语图题清单
FIGURES_ROOT = _env("V2_FIGURES_ROOT", REPO_ROOT / "figures" / "v2")

#: 单图产物（按图号命名）
RAW_ROOT = _env("V2_RAW_ROOT", FIGURES_ROOT / "_raw")

#: 双语图题清单
CAPTION_ROOT = _env("V2_CAPTION_ROOT", FIGURES_ROOT / "captions")


def ensure_dirs() -> None:
    """创建所有输出目录。绘图与实验写文件前调用一次即可。"""
    for path in (DATA_ROOT, CHECKPOINT_ROOT, RAW_ROOT, CAPTION_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def data_path(name: str) -> Path:
    """实验表路径。name 不含扩展名。"""
    return DATA_ROOT / f"{name}.csv"


def figure_paths(code: str, slug: str) -> dict:
    """某张图的全部产物路径。"""
    stem = f"{code}_{slug}"
    return {ext: RAW_ROOT / f"{stem}.{ext}" for ext in ("png", "pdf", "svg")}


#: 合成演示数据目录。只用于验证出图链路，不代表论文结果。
DEMO_ROOT = _env("V2_DEMO_ROOT", ANALYSIS_ROOT / "demo")
DEMO_DATA_ROOT = DEMO_ROOT / "tables"
DEMO_FIGURES_ROOT = _env("V2_DEMO_FIGURES_ROOT", FIGURES_ROOT / "_demo")


@contextlib.contextmanager
def use_demo():
    """临时把数据表与成图目录切到演示目录。

    演示数据只用于验证绘图链路，退出后原样恢复，绝不会写进论文目录。
    """
    global DATA_ROOT, RAW_ROOT, CAPTION_ROOT
    saved = (DATA_ROOT, RAW_ROOT, CAPTION_ROOT)
    DATA_ROOT = DEMO_DATA_ROOT
    RAW_ROOT = DEMO_FIGURES_ROOT / "_raw"
    CAPTION_ROOT = DEMO_FIGURES_ROOT / "captions"
    try:
        yield
    finally:
        DATA_ROOT, RAW_ROOT, CAPTION_ROOT = saved
