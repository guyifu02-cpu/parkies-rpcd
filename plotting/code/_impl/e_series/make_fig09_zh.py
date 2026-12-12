"""E9：队列权重（Q 族）敏感性——1×2（响应曲线 + 敏感性排序），中文版。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 仓库根目录：pfig 包（plotting.code.pfig）与 BASE 实现模块都在其下
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from plotting.code.pfig import paths  # noqa: E402
from plotting.code.pfig import io as pfig_io  # noqa: E402

# BASE 提供 E9 数据与解析工具（普通 import，依赖关系对静态工具可见）
from plotting.code._impl.e_series import make_e_series_full_redraw_v32_base as base


def main():
    df = base.e9.copy()
    rec = []
    for _, r in df.iterrows():
        p = base.parse_e9_config(str(r["config"]))
        if p is None:
            continue
        cat, target, mult = p
        if cat != "Q":            # 只保留四类队列权重
            continue
        rec.append({"target": target, "mult": mult, "score": float(r["PaperScore"])})
    d = pd.DataFrame(rec)

    Q_muls = [0.6, 0.8, 1.0, 1.2, 1.4]
    params = [("comfort", "Q-舒适"), ("bes", "Q-BES"), ("ev", "Q-EV"), ("carbon", "Q-碳")]

    def score_at(target, mult):
        m = d[(d["target"] == target) & (np.isclose(d["mult"], mult))]
        return float(m["score"].iloc[0]) if not m.empty else np.nan

    mat = np.full((5, 4), np.nan)          # Δ评分（相对 1.0×）
    for j, (target, lbl) in enumerate(params):
        base_sc = score_at(target, 1.0)
        for i, mu in enumerate(Q_muls):
            sc = score_at(target, mu)
            if np.isfinite(sc) and np.isfinite(base_sc):
                mat[i, j] = sc - base_sc
    spans = np.nanmax(mat, axis=0) - np.nanmin(mat, axis=0)
    mean_abs = np.nanmean(np.abs(mat), axis=0)
    xlabels = [p[1] for p in params]

    # ============ 1×2：左=响应曲线，右=敏感性排序 ============
    fig, (axc, axr) = plt.subplots(1, 2, figsize=(14 / 2.54, 6.2 / 2.54),
                                   constrained_layout=True,
                                   gridspec_kw={"wspace": 0.07, "width_ratios": [1.0, 1.0]})
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    q_colors = ["#2F5C86", "#4E79A7", "#7FA7C9", "#A9C3DA"]

    # ---- (a) 各乘子档下的评分变化：分组柱（跳过 1.0× 基准，避免整组为 0） ----
    lv_show = [0, 1, 3, 4]          # 0.6× / 0.8× / 1.2× / 1.4×
    xb = np.arange(len(lv_show))
    wb = 0.20
    for j in range(4):
        axc.bar(xb + (j - 1.5) * wb, mat[lv_show, j], wb, color=q_colors[j],
                label=xlabels[j], edgecolor="white", linewidth=0.4, zorder=2)
    axc.axhline(0, color="#666666", lw=0.9, zorder=3)
    axc.set_xticks(xb, [f"{Q_muls[i]:.1f}×" for i in lv_show], fontsize=7.2)
    axc.set_xlabel("队列权重乘子")
    axc.set_ylabel("Δ综合评分（相对 1.0×）")
    axc.set_title("（a）各乘子档下的评分变化", pad=2)
    axc.grid(True, axis="y", color="#E7E7E7", linewidth=0.5)
    axc.set_axisbelow(True)
    axc.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left",
               handlelength=1.0, handletextpad=0.3, columnspacing=0.7,
               labelspacing=0.2, borderaxespad=0.25)

    # ---- (b) 敏感性排序（跨度 + 平均|Δ|） ----
    order = np.argsort(spans)             # 升序 → 左→右越来越敏感
    xx = np.arange(4)
    srt = spans[order]
    mabs_s = mean_abs[order]
    ww = 0.36
    axr.bar(xx - ww / 2, srt, ww, color="#4E79A7", edgecolor="white",
            linewidth=0.5, label="评分跨度（最大−最小）")
    axr.bar(xx + ww / 2, mabs_s, ww, color="#F28E2B", edgecolor="white",
            linewidth=0.5, label="平均 |Δ评分|（相对 1.0×）")
    ymax = float(np.nanmax(np.concatenate([srt, mabs_s])))
    axr.set_ylim(0, ymax * 1.30)
    axr.set_xticks(xx, [xlabels[i] for i in order], rotation=0, ha="center", fontsize=7)
    axr.set_ylabel("综合评分变化幅度")
    axr.set_title("（b）队列权重敏感性排序", pad=2)
    axr.grid(True, axis="y", color="#E7E7E7", linewidth=0.55)
    axr.set_axisbelow(True)
    axr.legend(frameon=False, loc="upper left", fontsize=6.8,
               handlelength=1.3, handletextpad=0.3, labelspacing=0.25, borderaxespad=0.25)

    pfig_io.save_all(fig, "fig09_lyapunov_Q_sensitivity", paths.E_OUT)
    print("saved fig09 Q-only 1x2")


if __name__ == "__main__":
    main()