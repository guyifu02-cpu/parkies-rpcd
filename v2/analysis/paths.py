"""v2/analysis/paths.py
V2 分析层路径唯一真源：实验表、权重、成图、图题各自根目录。
所有路径可用环境变量覆盖，便于换机器复现：
    V2_ANALYSIS_ROOT / V2_DATA_ROOT / V2_CHECKPOINT_ROOT
    V2_FIGURES_ROOT / V2_RAW_ROOT / V2_CAPTION_ROOT
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

# 仓库根目录（v2/analysis/paths.py -> v2/analysis -> v2 -> 仓库根）
REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# 1) 分析与产物根目录
ANALYSIS_ROOT = _env("V2_ANALYSIS_ROOT", REPO_ROOT / "runs" / "v2" / "analysis")
DATA_ROOT = _env("V2_DATA_ROOT", ANALYSIS_ROOT / "tables")              # 实验表 CSV
CHECKPOINT_ROOT = _env("V2_CHECKPOINT_ROOT", ANALYSIS_ROOT / "checkpoints")  # 训练权重

# 2) 成图与图题
FIGURES_ROOT = _env("V2_FIGURES_ROOT", REPO_ROOT / "figures" / "v2")
RAW_ROOT = _env("V2_RAW_ROOT", FIGURES_ROOT / "_raw")                  # 单图产物
CAPTION_ROOT = _env("V2_CAPTION_ROOT", FIGURES_ROOT / "captions")      # 双语图题清单

# 3) 合成演示数据目录（只验证出图链路，不代表论文结果）
DEMO_ROOT = _env("V2_DEMO_ROOT", ANALYSIS_ROOT / "demo")
DEMO_DATA_ROOT = DEMO_ROOT / "tables"
DEMO_FIGURES_ROOT = _env("V2_DEMO_FIGURES_ROOT", FIGURES_ROOT / "_demo")


def ensure_dirs() -> None:
    # 写文件前创建全部输出目录
    for path in (DATA_ROOT, CHECKPOINT_ROOT, RAW_ROOT, CAPTION_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def data_path(name: str) -> Path:
    # 实验表路径（name 不含扩展名）
    return DATA_ROOT / f"{name}.csv"


def figure_paths(code: str, slug: str) -> dict:
    # 某张图的全部产物路径
    stem = f"{code}_{slug}"
    return {ext: RAW_ROOT / f"{stem}.{ext}" for ext in ("png", "pdf", "svg")}


@contextlib.contextmanager
def use_demo():
    # 临时把数据表与成图目录切到演示目录，退出后恢复
    global DATA_ROOT, RAW_ROOT, CAPTION_ROOT
    saved = (DATA_ROOT, RAW_ROOT, CAPTION_ROOT)
    DATA_ROOT = DEMO_DATA_ROOT
    RAW_ROOT = DEMO_FIGURES_ROOT / "_raw"
    CAPTION_ROOT = DEMO_FIGURES_ROOT / "captions"
    try:
        yield
    finally:
        DATA_ROOT, RAW_ROOT, CAPTION_ROOT = saved
