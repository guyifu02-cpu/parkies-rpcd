# -*- coding: utf-8 -*-
"""TD3 基线：与所提方法共用同一套状态/动作接口与回放池。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from parkies.agents.base import AgentBase
from parkies.agents.networks import Actor, Critic
from parkies.agents.registry import register
from parkies.agents.replay import ReplayBuffer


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
        """从 CampusConfig 构造（原先散在 train.build_agent 里）。"""
        tc = cls(
            hidden=128,
            batch_size=int(getattr(cfg, "exp_batch_size", 128)),
            noise_std_init=0.12,
        )
        if hasattr(cfg, "exp_learning_rate"):
            tc.actor_lr = float(getattr(cfg, "exp_learning_rate"))
            tc.critic_lr = float(getattr(cfg, "exp_learning_rate")) * 10.0
        if hasattr(cfg, "exp_gamma"):
            tc.gamma = float(getattr(cfg, "exp_gamma"))
        return tc


class TD3Agent(AgentBase):
    """TD3 基线。

    不使用 Lyapunov 队列与边际协调器：公平性由环境侧统一的物理可行裁剪保证。
    """
    def __init__(self, state_dim: int, action_dim: int, cfg: TD3Config):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.actor = Actor(state_dim, action_dim, cfg.hidden).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic1 = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic2 = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic1_target = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic2_target = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.opt_c1 = torch.optim.Adam(self.critic1.parameters(), lr=cfg.critic_lr)
        self.opt_c2 = torch.optim.Adam(self.critic2.parameters(), lr=cfg.critic_lr)
        self.buf = ReplayBuffer(cfg.buffer_size)
        self.action_dim = action_dim
        self.noise_std = cfg.noise_std_init
        self.noise_scales = self.make_noise_scales(action_dim)
        self.total_it = 0



    def _act(self, state: np.ndarray, explore: bool) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            a = self.actor(x).cpu().numpy()[0]
        if explore:
            a = a + np.random.normal(0.0, self.noise_std, size=self.action_dim) * self.noise_scales
        return a



    def _update(self) -> Dict[str, float]:
        self.total_it += 1
        s, a, r, ns, d = self.buf.sample(self.cfg.batch_size, meta=False)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.float32, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            noise = torch.randn_like(a) * self.cfg.policy_noise
            noise = noise.clamp(-self.cfg.noise_clip, self.cfg.noise_clip)
            next_a = (self.actor_target(ns) + noise).clamp(-1.0, 1.0)
            tq1 = self.critic1_target(ns, next_a)
            tq2 = self.critic2_target(ns, next_a)
            target_q = r + self.cfg.gamma * (1.0 - d) * torch.min(tq1, tq2)

        q1 = self.critic1(s, a)
        q2 = self.critic2(s, a)
        loss_c1 = F.mse_loss(q1, target_q)
        loss_c2 = F.mse_loss(q2, target_q)
        self.opt_c1.zero_grad(); loss_c1.backward(); nn.utils.clip_grad_norm_(self.critic1.parameters(), 5.0); self.opt_c1.step()
        self.opt_c2.zero_grad(); loss_c2.backward(); nn.utils.clip_grad_norm_(self.critic2.parameters(), 5.0); self.opt_c2.step()

        loss_a = None
        if self.total_it % max(1, int(self.cfg.policy_delay)) == 0:
            act = self.actor(s)
            loss_a = -self.critic1(s, act).mean()
            self.opt_a.zero_grad(); loss_a.backward(); nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0); self.opt_a.step()
            self.soft_update(self.actor_target, self.actor)
            self.soft_update(self.critic1_target, self.critic1)
            self.soft_update(self.critic2_target, self.critic2)

        return {
            "loss_c1": float(loss_c1.detach().cpu()),
            "loss_c2": float(loss_c2.detach().cpu()),
            "loss_a": float(loss_a.detach().cpu()) if loss_a is not None else 0.0,
        }

    def _state_dict(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
        }

    def _load_state_dict(self, state: Dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic1.load_state_dict(state["critic1"])
        self.critic2.load_state_dict(state["critic2"])
        self.critic1_target.load_state_dict(state["critic1_target"])
        self.critic2_target.load_state_dict(state["critic2_target"])



@register("td3")
def _build_td3(cfg, state_dim: int, device=None):
    tcfg = TD3Config.from_cfg(cfg)
    if device:
        tcfg.device = device
    return TD3Agent(state_dim, cfg.action_dim, tcfg)
