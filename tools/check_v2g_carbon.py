# -*- coding: utf-8 -*-
"""V2G 放电意愿的碳因子方向门禁。

修复前：z = price_w·Δprice + soc_w·soc + bias + carbon_w·(0.5 − μ)，
碳因子越低（电网越干净）放电意愿越大，与 BES 侧口径（高碳惩罚充电、鼓励放电）
以及 V2G 碳信用 r_ev_carbon ∝ μ 相反。

修复后：z 的碳项为 carbon_w·(μ − 0.5)，碳因子越高越愿意放电。
本脚本断言该单调性，并给出实测数值。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from parkies.framework.setup import make_env

    cfg, env = make_env(2024, lyapunov_enabled=True, ly_safety_layer=True)
    failures = []
    print("=== V2G 放电意愿 w(mu)：碳因子越高应越愿意放电 ===")
    print(f"{'车型':>10} {'mu=0.35':>12} {'mu=0.55':>12} {'mu=0.75':>12} {'单调递增':>10}")
    for t in env.ev.types:
        vals = [env.ev.sigmoid(t, 1.12 - 0.38, 0.7, mu) for mu in (0.35, 0.55, 0.75)]
        mono = vals[0] < vals[1] < vals[2]
        print(f"{t[0]:>10} {vals[0]:>12.6f} {vals[1]:>12.6f} {vals[2]:>12.6f} {str(mono):>10}")
        if not mono:
            failures.append(f"{t[0]}: 放电意愿未随碳因子单调递增（{vals}）")

    print()
    if failures:
        print("=== 门禁未通过 ===")
        for f in failures:
            print("   -", f)
        return 1
    print("=== 门禁通过：V2G 放电意愿与碳因子方向正确 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())