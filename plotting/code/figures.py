#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第四章成图入口（21 张，对齐论文 2026-12-05）。

    python figures.py all      # 画全部 21 张并装配
    python figures.py 4-19     # 只画一张
    python figures.py list

    from figures import make_figures
    make_figures()

六个实现模块位于 _impl/ 下，都是可正常 import 的真模块；模块之间的依赖写在
各自的 import 语句里（不再用 exec 装载脚本，也不再运行时改属性互相覆盖）。
import 本文件不执行任何绘图动作；全部副作用在 make_figures() 首次调用时发生。
"""
from __future__ import annotations

import importlib
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

CODE = Path(__file__).resolve().parent
# 仓库根目录：pfig 包（plotting.code.pfig）与各实现模块都在其下
REPO_ROOT = CODE.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from plotting.code.pfig import paths  # noqa: E402

# 生成物路径统一由 pfig.paths 定义（唯一真源），这里不再硬编码盘符
FIG_ROOT = paths.FIGURES_ROOT
ASSEMBLED_OUT = paths.ASSEMBLED_OUT
THESIS = paths.THESIS_ORIGINAL
EXT_FIGS = paths.EXT_FIGS

#: 六个实现模块的模块路径（可直接 import 的真模块）
_IMPL_PATHS = {
    "BASE": "plotting.code._impl.e_series.make_e_series_full_redraw_v32_base",
    "E34": "plotting.code._impl.e_series.make_e_series_final_v34_1",
    "F09": "plotting.code._impl.e_series.make_fig09_zh",
    "M12": "plotting.code._impl.a_series.modules.make_A1_A2_storage_figures_v2",
    "M3": "plotting.code._impl.a_series.modules.make_A3_ev_fleet_figures_v2",
    "ASER": "plotting.code._impl.a_series.make_a_series_v34_1_selected",
}
#: 导入顺序：模块之间的依赖写在各自的 import 语句里，Python 的 import 机制
#: 会自动先导入被依赖的模块（BASE 先于 E34，M12/M3 先于 ASER）
_IMPL_ORDER = ("BASE", "E34", "F09", "M12", "M3", "ASER")


def _boot() -> None:
    """导入六个实现模块（普通 import）。

    旧实现用 exec 把脚本装进预建命名空间，模块之间只能靠运行时改属性
    （base.save_all = ...）互相通信，静态工具看不见依赖关系。现在每个实现
    模块都是正常可导入的模块，依赖写在各自的 import 语句里。
    """
    for key in _IMPL_ORDER:
        importlib.import_module(_IMPL_PATHS[key])


def _impl(key: str):
    """取实现模块对象（真模块；出图函数直接 getattr 取）。"""
    return importlib.import_module(_IMPL_PATHS[key])














@dataclass(frozen=True)
class Figure:
    code: str
    func: str
    module: str
    title: str


FIGURES = [
    Figure("4-01", "-", "static", "园区广义储能调度的CMDP交互过程"),
    Figure("4-02", "-", "static", "RPCD-LyDDPG实时调度训练框架"),
    Figure("4-03", "make_fig02", "E34", "RPCD-LyDDPG算法性能对比"),
    Figure("4-04", "make_fig07", "BASE", "算法典型日调度轨迹与碳预算演化"),
    Figure("4-05", "make_fig01", "E34", "RPCD-LyDDPG与其他算法收敛过程对比"),
    Figure("4-06", "make_fig03", "E34", "RPCD-LyDDPG算法泛化性分析"),
    Figure("4-07", "make_fig04", "E34", "RPCD-LyDDPG算法鲁棒性分析"),
    Figure("4-08", "make_fig05", "E34", "RPCD-LyDDPG算法压力边界实验"),
    Figure("4-09", "make_fig06b", "BASE", "RPCD-LyDDPG算法机制消融性分析"),
    Figure("4-10", "make_fig06", "E34", "广义储能资源消融结果"),
    Figure("4-11", "make_A05a", "ASER", "RPCD信号消融实验"),
    Figure("4-12", "make_A05b", "ASER", "RPCD信号消融的多指标响应"),
    Figure("4-13", "make_A04B", "ASER", "设计空间可行性与成本-碳排放权衡分析"),
    Figure("4-14", "main", "F09", "Lyapunov参数的鲁棒性与性能敏感性分析"),
    Figure("4-15", "make_A01", "ASER", "HVAC虚拟储能响应与灵活性利用分析"),
    Figure("4-16", "make_A02", "ASER", "BES功率容量与效率敏感性分析"),
    Figure("4-17", "make_A03a", "ASER", "EV车队构成对运行指标的影响"),
    Figure("4-18", "make_A03b", "ASER", "EV车队渗透率压力分析"),
    Figure("4-19", "make_A06B", "ASER", "碳配额与碳队列权重对调度性能的影响"),
    Figure("4-20", "make_fig08", "BASE", "不同算法在线决策时间对比"),
    Figure("4-21", "-", "static", "用户行为不确定性对调度性能的影响"),
]

MAPPING = {
    "1": ("__THESIS__", "园区广义储能调度的CMDP交互过程"),
    "2": ("__THESIS__", "RPCD-LyDDPG实时调度训练框架"),
    "3": ("fig02ab_performance_constraint_tradeoff_final.png", "RPCD-LyDDPG算法性能对比"),
    "4": ("fig07ad_typical_day_dispatch_and_carbon_redrawn.png", "算法典型日调度轨迹与碳预算演化"),
    "5": ("fig01_training_safety_advantage_final.png", "RPCD-LyDDPG与其他算法收敛过程对比"),
    "6": ("fig03b_generalization_queue.png", "RPCD-LyDDPG算法泛化性分析"),
    "7": ("fig04b_robustness_queue.png", "RPCD-LyDDPG算法鲁棒性分析"),
    "8": ("fig05abcd_pressure_boundary_panels_final.png", "RPCD-LyDDPG算法压力边界实验"),
    "9": ("fig06b_ab_mechanism_ablation_redrawn.png", "RPCD-LyDDPG算法机制消融性分析"),
    "10": ("fig06ab_resource_ablation_final.png", "广义储能资源消融结果"),
    "11": ("figA05a_signal_ablation_gain.png", "RPCD信号消融实验"),
    "12": ("figA05b_signal_metrics.png", "RPCD信号消融的多指标响应"),
    "13": ("figA04B_selected_ab_v34_1.png", "设计空间可行性与成本-碳排放权衡分析"),
    "14": ("fig09_lyapunov_Q_sensitivity.png", "Lyapunov参数的鲁棒性与性能敏感性分析"),
    "15": ("figA01_selected_bc_v34_1.png", "HVAC虚拟储能响应与灵活性利用分析"),
    "16": ("figA02_1x2_indicators.png", "BES功率容量与效率敏感性分析"),
    "17": ("figA03a_fleet_structure.png", "EV车队构成对运行指标的影响"),
    "18": ("figA03b_penetration.png", "EV车队渗透率压力分析"),
    "19": ("figA06B_heatmap_single.png", "碳配额与碳队列权重对调度性能的影响"),
    "20": ("fig08_online_runtime_efficiency_redrawn.png", "不同算法在线决策时间对比"),
    "21": ("behavior_uncertainty.png", "用户行为不确定性对调度性能的影响"),
}


def list_figures() -> None:
    print("图号     函数                   模块     图题")
    print("-" * 92)
    for f in FIGURES:
        print(f"{f.code:8s} {f.func:22s} {f.module:8s} {f.title}")
    print(f"\n共 {len(FIGURES)} 张。")


def render(code: str) -> int:
    hit = [f for f in FIGURES if f.code == code]
    if not hit:
        print("没有图号", code)
        return 2
    fig = hit[0]
    if fig.module == "static":
        print("图" + fig.code + "：静态源图")
        return 0
    _boot()
    t0 = time.time()
    print("== 图" + fig.code + " " + fig.title)
    getattr(_impl(fig.module), fig.func)()
    print(f"   完成 {time.time()-t0:.1f}s")
    return 0


def make_e_series() -> int:
    _boot(); t0 = time.time(); print("== E 系列")
    _impl("E34").main(); print(f"   完成 {time.time()-t0:.1f}s"); return 0


def make_fig09() -> int:
    _boot(); t0 = time.time(); print("== 图4-14")
    _impl("F09").main(); print(f"   完成 {time.time()-t0:.1f}s"); return 0


def make_a_series() -> int:
    _boot(); t0 = time.time(); print("== A 系列")
    _impl("ASER").main(); print(f"   完成 {time.time()-t0:.1f}s"); return 0


def _resolve(name):
    for d in (paths.E_OUT / "png", paths.BASE_OUT / "png", paths.A_OUT / "png", EXT_FIGS):
        p = d / name
        if p.exists():
            return p
    return None


def assemble() -> int:
    from PIL import Image
    import csv
    import numpy as np

    print("== 装配 21 张")
    ASSEMBLED_OUT.mkdir(parents=True, exist_ok=True)
    for p in ASSEMBLED_OUT.glob("图4-*"):
        p.unlink()
    rows, missing = [], []
    for num, (src, title) in MAPPING.items():
        nd = f"{int(num):02d}"; stem = f"图4-{nd}_{title}"
        if src == "__THESIS__":
            cand = next(THESIS.glob(f"图4-{nd}_*.png"), None)
        else:
            cand = _resolve(src)
        if cand is None:
            missing.append("图4-" + nd); continue
        im = Image.open(cand).convert("RGB")
        if src == "__THESIS__":
            a = np.asarray(im); mask = (a < 253).any(axis=2)
            r = np.where(mask.any(axis=1))[0]; c = np.where(mask.any(axis=0))[0]
            if len(r) and len(c):
                im = im.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1))
        im.save(ASSEMBLED_OUT / f"{stem}.png", dpi=(600, 600), optimize=True)
        bd = cand.parent.parent
        vp = bd / "pdf" / f"{cand.stem}.pdf"
        if vp.exists():
            shutil.copyfile(vp, ASSEMBLED_OUT / f"{stem}.pdf")
        else:
            im.save(ASSEMBLED_OUT / f"{stem}.pdf", resolution=600.0)
        for sub, ext in (("eps", ".eps"), ("svg", ".svg")):
            f = bd / sub / f"{cand.stem}{ext}"
            if f.exists():
                shutil.copyfile(f, ASSEMBLED_OUT / f"{stem}{ext}")
        rows.append([f"图4-{nd}", title, f"{stem}.png", f"{im.width}x{im.height}", cand.name])
    with open(ASSEMBLED_OUT / "figure_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["图号", "图题", "文件名", "像素尺寸", "来源"]); w.writerows(rows)
    print("assembled", len(rows))
    if missing:
        print("  缺失:", ", ".join(missing))
    return 0


def make_figures(codes=None, do_assemble: bool = True) -> int:
    """唯一画图函数：不传参=全部 21 张；传图号列表=只画这些。"""
    if codes:
        rc = 0
        for c in codes:
            rc |= render(c)
        return rc | (assemble() if do_assemble else 0)
    rc = 0
    rc |= make_e_series()
    rc |= make_fig09()
    rc |= make_a_series()
    rc |= assemble()
    return rc


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__); return 0
    if args[0] == "list":
        list_figures(); return 0
    if args[0] == "all":
        return make_figures()
    if args[0] == "e":
        return make_e_series()
    if args[0] == "fig09":
        return make_fig09()
    if args[0] == "a":
        return make_a_series()
    if args[0] == "assemble":
        return assemble()
    return make_figures(args, do_assemble=False)


if __name__ == "__main__":
    raise SystemExit(main())
