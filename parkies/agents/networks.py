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
