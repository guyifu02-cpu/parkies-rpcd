# -*- coding: utf-8 -*-
from __future__ import annotations

"""实验用例入口：基准用例、鲁棒性用例、碳配额×队列权重网格。"""

from parkies.framework.grid import Case
from specs.e_series import safe_robustness_specs


def base_case(label: str = "base"):
    """单配置实验的基准用例（不扫描）。"""
    return (Case(label),)


def robustness_cases(args=None):
    """E4 鲁棒性：按命令行 --robust-levels 现算扰动档位。"""
    levels = tuple(getattr(args, "robust_levels", (0.1, 0.2, 0.3))) if args else (0.1, 0.2, 0.3)
    return safe_robustness_specs(levels=levels)


def a6b_specs():
    """A6b：碳配额 × 碳队列权重，4 × 4 = 16 个组合。"""
    out = []
    for q in ["1.0", "0.9", "0.8", "0.7"]:
        for sc in ["0.0", "0.50", "0.70", "1.05"]:
            qf, sf = float(q), float(sc)
            label = f"A6b1_QR{qf:.2f}_QS{sf:.2f}"
            out.append(Case(label, dict(
                carbon_daily_quota=12000.0 * qf, ec_price_carbon_weight=1.0,
                queue_drift_carbon_scale=sf,
                carbon_queue_decay=1.0 if sf > 0 else 0.0, config=label)))
    return out
