"""离策略训练共用的批次、优化步和双价值网络操作。"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .networks import Critic


def training_options(cfg, defaults, *, sac=False):
    """折扣按小时给定。SAC 三个学习率相同，确定性策略保持 1:10。"""
    options = dict(batch_size=int(getattr(cfg, "exp_batch_size", defaults.batch_size)),
                   gamma=float(getattr(cfg, "exp_gamma", defaults.gamma)) ** cfg.dt)
    if hasattr(cfg, "exp_learning_rate"):
        lr = float(cfg.exp_learning_rate)
        if sac:
            options.update(policy_lr=lr, q_lr=lr, alpha_lr=lr)
        else:
            options.update(actor_lr=lr, critic_lr=lr * 10.)
    return options


class Batch(NamedTuple):
    states: Tensor
    actions: Tensor
    rewards: Tensor
    next_states: Tensor
    done: Tensor

    def target(self, discount, next_value):
        return self.rewards + discount * (1. - self.done) * next_value


def optimize(optimizer, loss, network=None):
    """对网络梯度裁剪到 5，SAC 的温度参数沿用无裁剪更新。"""
    optimizer.zero_grad()
    loss.backward()
    norm = None if network is None else torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
    optimizer.step()
    return norm


def twin_critics(state_dim, action_dim, hidden, device, lr):
    # 两个在线网络先于两个目标网络初始化，固定随机数消耗顺序。
    q1, q2, t1, t2 = (Critic(state_dim, action_dim, hidden).to(device) for _ in range(4))
    t1.load_state_dict(q1.state_dict())
    t2.load_state_dict(q2.state_dict())
    return q1, q2, t1, t2, torch.optim.Adam(q1.parameters(), lr=lr), torch.optim.Adam(q2.parameters(), lr=lr)


def train_twins(batch, target, q1, q2, opt1, opt2):
    first = F.mse_loss(q1(batch.states, batch.actions), target)
    second = F.mse_loss(q2(batch.states, batch.actions), target)
    optimize(opt1, first, q1)
    optimize(opt2, second, q2)
    return first.item(), second.item()
