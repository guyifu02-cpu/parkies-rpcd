# -*- coding: utf-8 -*-
"""残差强化学习的参考基线。

规则策略（:func:`parkies.framework.policies.rule_policy`）在物理动作空间里
回答"该做什么"；这里给出它在广义储能预算空间的等价形式：三个有符号净量
（HVAC、BES、EV），取值 [-1, 1]，正值是充/蓄方向，负值是放/释方向。

分工：物理模型与安全层负责可行，规则基线负责保供与基本套利，
强化学习只学习对这组参考量的修正量（经济性与碳）。
关闭 EV 时只返回 HVAC 与 BES 两个净量。
"""
from __future__ import annotations

import numpy as np


def reference_net(env) -> np.ndarray:
    """返回 (HVAC, BES, EV) 有符号净量；EV 关闭时只返回前两个。"""
    cfg = env.cfg
    t = min(env.t, cfg.horizon - 1)
    price = float(env.data["price"][t])
    hvac = 0.3 if float(env.data["work"][t]) > 0.5 else 0.0
    if price > 0.9:
        bes = -0.5
    elif price < 0.5:
        bes = 0.4
    else:
        bes = 0.0
    if price < 0.5:
        ev = 0.3
    elif price > 1.0:
        ev = -0.2
    else:
        ev = 0.0
    nets = [hvac, bes]
    ev_on = bool(cfg.ev_enabled) and getattr(env, "ev", None) is not None
    if ev_on:
        nets.append(ev)
    return np.asarray(nets, dtype=np.float32)
