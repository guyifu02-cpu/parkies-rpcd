# -*- coding: utf-8 -*-
"""TD3 基线：与所提方法共用同一套状态/动作接口与回放池。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from parkies.agents.base import DeterministicAgent
from parkies.agents.registry import register
from parkies.agents.optimization import optimize, train_twins, training_options, twin_critics


@dataclass
class TD3Config:
    gamma: float = 0.98
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    batch_size: int = 128
    buffer_size: int = 100000
    noise_std_init: float = 0.12
    noise_std_min: float = 0.035
    noise_decay: float = 0.995
    policy_noise: float = 0.20
    noise_clip: float = 0.50
    policy_delay: int = 2
    hidden: int = 128
    device: str = "cpu"

    @classmethod
    def from_cfg(cls, cfg) -> "TD3Config":
        return cls(**training_options(cfg, cls))


class TD3Agent(DeterministicAgent):
    """双价值网络、目标策略平滑和延迟策略更新。"""
    network_names = ("actor", "actor_target", "critic1", "critic2", "critic1_target", "critic2_target")

    def __init__(self, state_dim: int, action_dim: int, cfg: TD3Config):
        super().__init__(state_dim, action_dim, cfg)
        (self.critic1, self.critic2, self.critic1_target, self.critic2_target,
         self.opt_c1, self.opt_c2) = twin_critics(state_dim, action_dim, cfg.hidden, self.device, cfg.critic_lr)
        self.total_it = 0

    def _update(self) -> Dict[str, float]:
        self.total_it += 1
        batch, _ = self._sample()
        with torch.no_grad():
            noise = torch.randn_like(batch.actions) * self.cfg.policy_noise
            noise = noise.clamp(-self.cfg.noise_clip, self.cfg.noise_clip)
            ns = batch.next_states
            next_a = (self.actor_target(ns) + noise).clamp(-1., 1.)
            value = torch.min(self.critic1_target(ns, next_a), self.critic2_target(ns, next_a))
            target = batch.target(self.cfg.gamma, value)
        c1, c2 = train_twins(batch, target, self.critic1, self.critic2, self.opt_c1, self.opt_c2)
        actor_loss = 0.
        if self.total_it % max(1, int(self.cfg.policy_delay)) == 0:
            loss = -self.critic1(batch.states, self.actor(batch.states)).mean()
            optimize(self.opt_a, loss, self.actor)
            self.soft_update(self.actor_target, self.actor)
            self.soft_update(self.critic1_target, self.critic1)
            self.soft_update(self.critic2_target, self.critic2)
            actor_loss = loss.item()
        return dict(loss_c1=c1, loss_c2=c2, loss_a=actor_loss)


@register("td3")
def _build_td3(cfg, state_dim: int, device=None):
    tcfg = TD3Config.from_cfg(cfg)
    if device:
        tcfg.device = device
    return TD3Agent(state_dim, cfg.action_dim, tcfg)
