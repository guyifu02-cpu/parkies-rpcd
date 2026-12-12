# -*- coding: utf-8 -*-
"""SAC 基线：与所提方法共用同一套状态/动作接口与回放池。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from parkies.agents.base import AgentBase
from parkies.agents.networks import Critic as QNet
from parkies.agents.registry import register
from parkies.agents.replay import ReplayBuffer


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
    target_entropy: float = None
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    device: str = "cpu"

    @classmethod
    def from_cfg(cls, cfg) -> "SACConfig":
        """从 CampusConfig 构造（原先散在 train.build_agent 里）。"""
        sc = cls(
            hidden=128,
            batch_size=int(getattr(cfg, "exp_batch_size", 128)),
        )
        if hasattr(cfg, "exp_learning_rate"):
            lr = float(getattr(cfg, "exp_learning_rate"))
            sc.policy_lr = lr
            sc.q_lr = lr
            sc.alpha_lr = lr
        if hasattr(cfg, "exp_gamma"):
            sc.gamma = float(getattr(cfg, "exp_gamma"))
        return sc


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
    """SAC baseline sharing the experiment interface used by exp_common_final.py."""
    def __init__(self, state_dim: int, action_dim: int, cfg: SACConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.policy = GaussianPolicy(state_dim, action_dim, cfg.hidden, cfg.log_std_min, cfg.log_std_max).to(self.device)
        self.q1 = QNet(state_dim, action_dim, cfg.hidden).to(self.device)
        self.q2 = QNet(state_dim, action_dim, cfg.hidden).to(self.device)
        self.q1_target = QNet(state_dim, action_dim, cfg.hidden).to(self.device)
        self.q2_target = QNet(state_dim, action_dim, cfg.hidden).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.opt_policy = torch.optim.Adam(self.policy.parameters(), lr=cfg.policy_lr)
        self.opt_q1 = torch.optim.Adam(self.q1.parameters(), lr=cfg.q_lr)
        self.opt_q2 = torch.optim.Adam(self.q2.parameters(), lr=cfg.q_lr)
        self.log_alpha = torch.tensor(np.log(cfg.init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
        self.target_entropy = float(-action_dim if cfg.target_entropy is None else cfg.target_entropy)
        self.buf = ReplayBuffer(cfg.buffer_size)
        self.action_dim = action_dim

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
        s, a, r, ns, d = self.buf.sample(self.cfg.batch_size, meta=False)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.float32, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            na, nlogp, _ = self.policy.sample(ns)
            tq1 = self.q1_target(ns, na)
            tq2 = self.q2_target(ns, na)
            target_q = r + self.cfg.gamma * (1.0 - d) * (torch.min(tq1, tq2) - self.alpha.detach() * nlogp)

        q1 = self.q1(s, a)
        q2 = self.q2(s, a)
        loss_q1 = F.mse_loss(q1, target_q)
        loss_q2 = F.mse_loss(q2, target_q)
        self.opt_q1.zero_grad(); loss_q1.backward(); nn.utils.clip_grad_norm_(self.q1.parameters(), 5.0); self.opt_q1.step()
        self.opt_q2.zero_grad(); loss_q2.backward(); nn.utils.clip_grad_norm_(self.q2.parameters(), 5.0); self.opt_q2.step()

        pa, logp, _ = self.policy.sample(s)
        q_pi = torch.min(self.q1(s, pa), self.q2(s, pa))
        loss_policy = (self.alpha.detach() * logp - q_pi).mean()
        self.opt_policy.zero_grad(); loss_policy.backward(); nn.utils.clip_grad_norm_(self.policy.parameters(), 5.0); self.opt_policy.step()

        loss_alpha = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.opt_alpha.zero_grad(); loss_alpha.backward(); self.opt_alpha.step()

        self.soft_update(self.q1_target, self.q1)
        self.soft_update(self.q2_target, self.q2)
        return {
            "loss_q1": float(loss_q1.detach().cpu()),
            "loss_q2": float(loss_q2.detach().cpu()),
            "loss_policy": float(loss_policy.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
        }

    def _state_dict(self) -> Dict[str, Any]:
        return {
            "log_alpha": self.log_alpha.detach().clone(),
            "policy": self.policy.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
        }

    def _load_state_dict(self, state: Dict[str, Any]) -> None:
        if "log_alpha" in state:
            # Preserve the optimizer's reference to this leaf tensor.
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"])
        self.policy.load_state_dict(state["policy"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.q1_target.load_state_dict(state["q1_target"])
        self.q2_target.load_state_dict(state["q2_target"])



@register("sac")
def _build_sac(cfg, state_dim: int, device=None):
    scfg = SACConfig.from_cfg(cfg)
    if device:
        scfg.device = device
    return SACAgent(state_dim, cfg.action_dim, scfg)
