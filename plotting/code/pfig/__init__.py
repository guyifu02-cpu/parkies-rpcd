# -*- coding: utf-8 -*-
"""第四章绘图统一入口（paths / style / zh / io 四件套）。

用法::

    from plotting.code.pfig import style, paths, zh, io
    fig = plt.figure(figsize=style.cm("double"))
    ...
    style.apply(fig)          # 统一版式 + 中英翻译
    fig.savefig(...)

或直接复用公共工具：::

    from plotting.code.pfig import io as pfig_io
    pfig_io.style_grid(ax)    # 统一网格
    pfig_io.save_all(fig, "fig01", paths.E_OUT, manifest)
"""
from . import io, paths, style, zh  # noqa: F401

__all__ = ["io", "paths", "style", "zh"]
