# -*- coding: utf-8 -*-
"""DDPG 的网络层：Actor / Critic。"""
from __future__ import annotations

import torch
import torch.nn as nn


class Actor(nn.Module):
    """策略网络。

    ref_dim > 0 时启用**残差强化学习**：观测末尾 ref_dim 个分量是参考净量
    （规则基线给出的有符号量），网络输出的是对它的修正量，
    组合只在这一处发生，因此 act、critic 目标与 actor 损失用的是同一个动作。
    """

    def __init__(self, sd, ad, h, ref_dim=0, residual_scale=1.0):
        super().__init__()
        self.ref_dim = int(ref_dim)
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.Linear(sd, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, ad), nn.Tanh(),
        )

    def _combine(self, x, out):
        """把网络输出当作对参考净量的修正量。"""
        if not self.ref_dim:
            return out
        ref = x[..., -self.ref_dim:]
        return torch.clamp(ref + self.residual_scale * out, -1.0, 1.0)

    def forward(self, x):
        return self._combine(x, self.net(x))


class BudgetActor(Actor):
    """三个有符号净动作，末端转换为标准设备接口。

    每个自由度用一个符号量表示"方向 + 幅度"：正值是充电/蓄能方向，负值是
    放电/释放方向。解码时拆成正负两路，天然满足同一资源不能同时充放电。

    自由度与设备接口的对应：设备接口 6 维（HVAC 充/放、BES 充/放、EV 充/放）
    对应 3 个自由度；关闭 EV 时设备接口 4 维，对应 2 个自由度。
    旧版用 4 个自由度（HVAC 净、BES 净、EV 弹性充电预算、EV V2G 预算），
    EV 两路各自独立、可以同时非零；现在 EV 合并成一个有符号净量，
    车队层面不能再同时给出充电与反送请求。
    """

    def __init__(self, sd, ad, h, ref_dim=0, residual_scale=1.0):
        if ad not in (4, 6):
            raise ValueError("Aggregate budgets require 4 or 6 physical channels")
        super().__init__(sd, ad // 2, h, ref_dim=ref_dim, residual_scale=residual_scale)

    @staticmethod
    def decode(latent):
        """有符号净量 -> 正负两路设备通道（每对互斥）。"""
        pairs = torch.stack((latent.clamp_min(0.), (-latent).clamp_min(0.)), dim=-1)
        return pairs.flatten(-2)

    def forward(self, x):
        return self.decode(self._combine(x, self.net(x)))


class Critic(nn.Module):
    def __init__(self, sd, ad, h):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sd + ad, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))
