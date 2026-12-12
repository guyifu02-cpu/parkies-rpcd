# -*- coding: utf-8 -*-
"""第四章绘图层（包根）。

目录结构::

    plotting/
    ├─ code/
    │   ├─ pfig/          ← 公共包（paths / style / zh / io）
    │   ├─ _impl/         ← 各系列出图实现模块（正常可导入的模块）
    │   └─ figures.py     ← 21 张图的绘制入口

本层只读 results/，生成物一律写到 figures/（见 pfig.paths）。
"""