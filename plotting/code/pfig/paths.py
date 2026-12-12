# -*- coding: utf-8 -*-
"""第四章成图的统一路径配置（唯一真源）。

目录布局（**源码与生成物分离**）::

    CHAPTER4_CLEAN/
    ├─ results/                      ← 实验结果（实验层写出，绘图层只读）
    ├─ figures/                      ← 所有生成物（本文件统一定义）
    │   ├─ _raw/e|a/                 ← 单图输出（png/pdf/svg/eps/preview）
    │   ├─ _raw_base/                ← 旧版底层函数的输出
    │   ├─ chapter4_assembled_21/    ← 21 张装配成品
    │   ├─ _历史_原始图/             ← 历史图与论文原始图
    │   └─ _源图/                    ← 外部提供的源图
    └─ plotting/
        └─ code/
            ├─ pfig/                 ← 本包（paths / style / zh）
            └─ figures.py            ← 21 张图的绘制入口

注意：``plotting/code/`` 下**只放源码**；任何 png/pdf/svg/eps 都写进
``figures/``，并由 .gitignore 排除。

所有绘图脚本只从这里取路径，不再各自写死。
如需改位置，设置环境变量：
  CHAPTER4_DATA_ROOT / CHAPTER4_OUT_ROOT / CHAPTER4_BASE_OUT_ROOT /
  CHAPTER4_FIGURES_ROOT / CHAPTER4_ASSEMBLED_OUT
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent      # plotting/code
PLOTTING_ROOT = CODE_ROOT.parent                        # plotting
WORKSPACE_ROOT = PLOTTING_ROOT.parent                   # 工程根目录


def _env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# 数据根目录：实验层写出的 results/（A0x.zip 或 E01_* 目录树）
DATA_ROOT = _env("CHAPTER4_DATA_ROOT", WORKSPACE_ROOT / "results")

# 成图目录：所有生成物的唯一根
FIGURES_ROOT = _env("CHAPTER4_FIGURES_ROOT", WORKSPACE_ROOT / "figures")

# 单图输出（源码树之外）
OUT_ROOT = _env("CHAPTER4_OUT_ROOT", FIGURES_ROOT / "_raw")
E_OUT = OUT_ROOT / "e"
A_OUT = OUT_ROOT / "a"

# 旧版底层函数的输出目录
BASE_OUT = _env("CHAPTER4_BASE_OUT_ROOT", FIGURES_ROOT / "_raw_base")

# 历史 / 原始图
THESIS_ORIGINAL = FIGURES_ROOT / "_历史_原始图" / "_thesis_original"
PREVIOUS19 = FIGURES_ROOT / "_历史_原始图" / "_previous19"
EXT_FIGS = FIGURES_ROOT / "_源图"

# 21 图装配输出
ASSEMBLED_OUT = _env("CHAPTER4_ASSEMBLED_OUT", FIGURES_ROOT / "chapter4_assembled_21")
