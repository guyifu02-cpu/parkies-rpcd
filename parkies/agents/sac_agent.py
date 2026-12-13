# -*- coding: utf-8 -*-
"""SAC 基线：与所提方法共用同一套状态/动作接口与回放池。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from parkies.agents.base import AgentBase
from parkies.agents.registry import register
from parkies.agents.optimization import optimize, train_twins, training_options, twin_critics


@dataclass
class SACConfig:
    gamma: float = 0.98
    tau: float = 0.005
    policy_lr: float = 3e-4
    q_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 128
    buffer_size: int = 100000
    hidden: int = 128
    init_alpha: float = 0.20
    target_entropy: float | None = None
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    device: str = "cpu"

    @classmethod
    def from_cfg(cls, cfg) -> "SACConfig":
        return cls(**training_options(cfg, cls, sac=True))


class GaussianPolicy(nn.Module):
    def __init__(self, sd: int, ad: int, h: int, log_std_min: float, log_std_max: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(sd, h), nn.LayerNorm(h), nn.ReLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
        )
        self.mean = nn.Linear(h, ad)
        self.log_std = nn.Linear(h, ad)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, s):
        z = self.backbone(s)
        mean = self.mean(z)
        log_std = self.log_std(z).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, s):
        mean, log_std = self.forward(s)
        std = log_std.exp()
        dist = Normal(mean, std)
        x = dist.rsample()
        a = torch.tanh(x)
        logp = dist.log_prob(x) - torch.log(1.0 - a.pow(2) + 1e-6)
        logp = logp.sum(dim=-1, keepdim=True)
        mean_a = torch.tanh(mean)
        return a, logp, mean_a


class SACAgent(AgentBase):
    """熵正则随机策略，温度与两个 Q 网络独立更新。"""
    network_names = ("policy", "q1", "q2", "q1_target", "q2_target")

    def __init__(self, state_dim: int, action_dim: int, cfg: SACConfig):
        super().__init__(action_dim, cfg)
        self.policy = GaussianPolicy(state_dim, action_dim, cfg.hidden, cfg.log_std_min, cfg.log_std_max).to(self.device)
        self.opt_policy = torch.optim.Adam(self.policy.parameters(), lr=cfg.policy_lr)
        self.q1, self.q2, self.q1_target, self.q2_target, self.opt_q1, self.opt_q2 = twin_critics(
            state_dim, action_dim, cfg.hidden, self.device, cfg.q_lr)
        self.log_alpha = torch.tensor(np.log(cfg.init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
        self.target_entropy = float(-action_dim if cfg.target_entropy is None else cfg.target_entropy)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def _act(self, state: np.ndarray, explore: bool) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            a, _, mean_a = self.policy.sample(x)
            out = a if explore else mean_a
        return out.cpu().numpy()[0]

    def decay_noise(self) -> None:
        """SAC 的探索由策略熵驱动，没有可衰减的外加噪声。"""
        return None

    def _update(self) -> Dict[str, float]:
        batch, _ = self._sample()
        with torch.no_grad():
            ns = batch.next_states
            na, nlogp, _ = self.policy.sample(ns)
            value = torch.min(self.q1_target(ns, na), self.q2_target(ns, na))
            target = batch.target(self.cfg.gamma, value - self.alpha.detach() * nlogp)
        q1, q2 = train_twins(batch, target, self.q1, self.q2, self.opt_q1, self.opt_q2)

        s = batch.states
        pa, logp, _ = self.policy.sample(s)
        q_pi = torch.min(self.q1(s, pa), self.q2(s, pa))
        loss_policy = (self.alpha.detach() * logp - q_pi).mean()
        optimize(self.opt_policy, loss_policy, self.policy)
        loss_alpha = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        optimize(self.opt_alpha, loss_alpha)
        self.soft_update(self.q1_target, self.q1)
        self.soft_update(self.q2_target, self.q2)
        return dict(loss_q1=q1, loss_q2=q2, loss_policy=loss_policy.item(), alpha=self.alpha.item())

    def _state_dict(self):
        return {"log_alpha": self.log_alpha.detach().clone(), **super()._state_dict()}

    def _load_state_dict(self, state):
        if "log_alpha" in state:
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"])
        super()._load_state_dict(state)


@register("sac")
def _build_sac(cfg, state_dim: int, device=None):
    scfg = SACConfig.from_cfg(cfg)
    if device:
        scfg.device = device
    return SACAgent(state_dim, cfg.action_dim, scfg)
