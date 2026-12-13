# -*- coding: utf-8 -*-
"""DDPG 的网络层：Actor / Critic。"""
from __future__ import annotations

import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, sd, ad, h):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sd, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, ad), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class BudgetActor(Actor):
    """两个有符号净动作和可选的两类 EV 预算，末端转换为标准设备接口。"""

    def __init__(self, sd, ad, h):
        if ad not in (4, 6):
            raise ValueError("Aggregate budgets require 4 or 6 physical channels")
        super().__init__(sd, ad - 2, h)

    @staticmethod
    def decode(latent):
        net = latent[..., :2]
        pairs = torch.stack((net.clamp_min(0.), (-net).clamp_min(0.)), dim=-1).flatten(-2)
        return torch.cat((pairs, (latent[..., 2:] + 1.) * .5), dim=-1)

    def forward(self, x):
        return self.decode(self.net(x))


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
