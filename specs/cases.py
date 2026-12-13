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
    """图 4-19 的四档配额与三档队列权重。"""
    return [
        Case(f"A6b1_QR{q:.2f}_QS{scale:.2f}",
             dict(carbon_daily_quota=12000. * q, ec_price_carbon_weight=1.,
                  queue_drift_carbon_scale=scale, carbon_queue_decay=1.))
        for q in (1., 1.03, 1.06, 1.10) for scale in (.5, 1., 1.5)
    ]


def behavior_cases():
    """表 4-9、4-10。三个随机组按行为种子配对，复用同一训练策略。"""
    cases = [Case("deterministic", group="deterministic")]
    for group in ("EV", "HVAC", "joint"):
        for seed in range(1, 21):
            cases.append(Case(f"{group}_{seed}", dict(
                behavior_seed=seed, ev_stochastic=group != "HVAC", ev_arrival_sigma=.4,
                ev_no_trip_prob=0., ev_early_return_prob=0.,
                ev_soc_sigma=.05, ev_mileage_sigma=.05, hvac_pref_sigma=.25 if group != "EV" else 0.,
            ), group=group))
    return cases
