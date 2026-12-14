# -*- coding: utf-8 -*-
"""DDPG 智能体：只保留配置、初始化与 act/update 编排。

* 网络       -> :mod:`parkies.agents.networks`
* 经验回放   -> :mod:`parkies.agents.replay`
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from parkies.agents.base import DeterministicAgent
from parkies.agents.networks import Actor, Critic, BudgetActor
from parkies.agents.registry import register
from parkies.agents.optimization import optimize, training_options


@dataclass
class DDPGConfig:
    gamma: float = 0.98
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    batch_size: int = 128
    buffer_size: int = 100000
    noise_std_init: float = 0.35
    noise_std_min: float = 0.04
    noise_decay: float = 0.995
    hidden: int = 128
    device: str = "cpu"

    aggregate_budgets: bool = False
    residual_rl: bool = False
    ref_gain: float = 1.0
    ref_dim: int = 0

    @classmethod
    def from_cfg(cls, cfg, proposed: bool = False) -> "DDPGConfig":
        """从 CampusConfig 构造：算法的超参由算法自己拥有（原先散在 train.build_agent 里）。

        ``proposed=True`` 对应所提方法 lyddpg（聚合预算动作空间 + 论文噪声），
        ``False`` 对应基线 ddpg（保持原有 0.14/0.035/0.995 噪声设置）。
        """
        acfg = cls(
            **training_options(cfg, cls),
            noise_std_init=float(getattr(cfg, "exp_noise_std_init", cls.noise_std_init)) if proposed else 0.14,
            noise_std_min=float(getattr(cfg, "exp_noise_std_min", cls.noise_std_min)) if proposed else 0.035,
            noise_decay=float(getattr(cfg, "exp_noise_decay", 0.995)) if proposed else 0.995,
        )
        # 聚合预算动作空间：所提方法用广义储能聚合接口，基线走直接物理动作。
        acfg.aggregate_budgets = proposed and bool(cfg.aggregate_resource_action)
        # 残差强化学习：策略输出的是对规则参考净量的修正量。
        acfg.residual_rl = bool(cfg.residual_rl) and acfg.aggregate_budgets
        acfg.ref_gain = float(cfg.residual_scale)
        acfg.ref_dim = (3 if cfg.ev_enabled else 2) if acfg.residual_rl else 0
        return acfg


class DDPGAgent(DeterministicAgent):
    network_names = ("actor", "critic", "actor_t", "critic_t")

    def __init__(self, state_dim, action_dim, cfg: DDPGConfig):
        super().__init__(state_dim, action_dim, cfg, BudgetActor if cfg.aggregate_budgets else Actor)
        self.actor_t = self.actor_target  # 保留已有权重键名
        self.critic = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic_t = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

    def _decode_latent(self, latent, state=None):
        """把自由度还原成设备通道；残差模式下先与参考净量组合。

        组合必须发生在解码之前，否则探索路径会绕过参考量，
        训练时的行为策略与评估时的部署策略就不是同一个映射。
        """
        raw = torch.from_numpy(np.asarray(latent, dtype=np.float32)).reshape(1, -1)
        if state is not None and int(getattr(self.actor, "ref_dim", 0)):
            x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            raw = self.actor._combine(x, raw)
        return self.actor.decode(raw).numpy()[0]

    def random_action(self, state=None):
        if not self.cfg.aggregate_budgets:
            return super().random_action()
        latent = np.random.uniform(-1., 1., self.action_dim // 2).astype(np.float32)
        return self._decode_latent(latent, state)

    @torch.no_grad()
    def _act(self, state, explore):
        if not (explore and self.cfg.aggregate_budgets):
            return super()._act(state, explore)
        # 噪声施加在修正量上；参考净量与尺度在解码前组合，解码后仍然充放互斥。
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        latent = self.actor.net(x)[0].cpu().numpy()
        noise = np.random.normal(0., self.noise_std, len(latent)).astype(np.float32)
        return self._decode_latent(latent + noise, state)

    def _train_critic(self, batch, action):
        with torch.no_grad():
            value = self.critic_t(batch.next_states, self.actor_t(batch.next_states))
            target = batch.target(self.cfg.gamma, value)
        loss = F.mse_loss(self.critic(batch.states, action), target)
        optimize(self.opt_c, loss, self.critic)
        return loss

    def _update(self) -> Dict[str, Any]:
        # Critic 始终学习实际提交给环境的动作。安全投影属于环境转移。
        batch = self._sample()
        critic_loss = self._train_critic(batch, batch.actions)
        pred = self.actor(batch.states)
        rl = -self.critic(batch.states, pred).mean()
        norm = optimize(self.opt_a, rl, self.actor)
        self.soft_update(self.actor_t, self.actor)
        self.soft_update(self.critic_t, self.critic)
        return dict(ActorLoss=rl.item(), CriticLoss=critic_loss.item(),
                    ActorGradNorm=float(norm), UpdateSteps=self.update_steps)

    def _load_state_dict(self, state):
        if self.cfg.aggregate_budgets and state["actor"]["net.6.weight"].shape != self.actor.net[-2].weight.shape:
            raise ValueError("Incompatible budget actor head. Retrain the net-action policy.")
        # 仅含在线网络的同结构权重也可恢复。
        super()._load_state_dict({"actor_t": state["actor"], "critic_t": state["critic"], **state})


# ---------------------------------------------------------------------------
# 注册：lyddpg（所提方法）与 ddpg（基线）共用 DDPGAgent，聚合策略使用净动作与残差修正
# ---------------------------------------------------------------------------
@register("lyddpg")
def _build_lyddpg(cfg, state_dim: int, device=None):
    acfg = DDPGConfig.from_cfg(cfg, proposed=True)
    if device:
        acfg.device = device
    return DDPGAgent(state_dim, cfg.action_dim, acfg)


@register("ddpg")
def _build_ddpg(cfg, state_dim: int, device=None):
    acfg = DDPGConfig.from_cfg(cfg, proposed=False)
    if device:
        acfg.device = device
    return DDPGAgent(state_dim, cfg.action_dim, acfg)
