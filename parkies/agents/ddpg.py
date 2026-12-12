# -*- coding: utf-8 -*-
"""DDPG 智能体：只保留配置、初始化与 act/update 编排。

* 网络       -> :mod:`parkies.agents.networks`
* 经验回放   -> :mod:`parkies.agents.replay`
* 安全克隆   -> :mod:`parkies.agents.safe_bc`
"""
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
from parkies.agents.safe_bc import SafeBCMixin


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

    # Coordinator-aware safe distillation:
    # actor first learns the marginal coordinator target (raw -> coord),
    # and only secondarily learns the residual GSAOM correction (coord -> safe).
    # This avoids forcing the actor to imitate the whole post-processing chain
    # as if it were a single ordinary safety layer.
    safe_bc_enabled: bool = False
    safe_bc_lambda: float = 0.08
    safe_bc_start_ep: int = 20
    safe_bc_warmup_steps: int = 400
    safe_bc_min_mask_mean: float = 1e-6
    safe_bc_mode: str = "coord_gsaom_hinge"  # {"coord_gsaom_hinge", "budget_hinge_delta", "delta", "full"}
    # These two weights refer to the coordinator-teacher branch and
    # the residual GSAOM branch respectively.  The old names are retained for
    # backward compatibility with existing experiment scripts.
    safe_bc_full_weight: float = 1.00
    safe_bc_delta_weight: float = 0.35
    safe_bc_delta_threshold: float = 1e-4
    safe_bc_correction_threshold: float = 1e-3
    safe_bc_correction_weight: float = 4.0
    safe_bc_violation_weight: float = 2.0
    safe_bc_max_weight: float = 5.0
    safe_bc_recent_window: int = 5000
    safe_bc_recent_min_weight: float = 0.25
    safe_bc_zero_margin: float = 0.02
    safe_bc_positive_eps: float = 1e-4

    # Close the training loop between actor, critic, and GSAOM.
    # Critic action relabeling prevents the critic from assigning GSAOM-corrected
    # rewards to unsafe raw actor actions.  Adaptive safe-BC keeps the distillation
    # term visible relative to the RL actor loss without hard-coding a brittle scale.
    critic_relabel_safe_action: bool = True
    # Critic relabeling follows the executed pipeline.  It prefers the
    # coordinator target and switches to the GSAOM safe target only on dimensions
    # actually corrected by GSAOM.  Valid modes: {"safe", "coord", "coord_safe"}.
    critic_relabel_target: str = "coord_safe"
    critic_relabel_min_mask_mean: float = 1e-6
    safe_bc_ratio_target: float = 0.01
    safe_bc_lambda_max: float = 5.0
    safe_bc_physical_delta_weight: float = 2.5
    safe_bc_physical_delta_scale: float = 300.0
    safe_bc_physical_delta_threshold: float = 1e-3

    # Raw-to-coordinator distillation.  The coordinator is treated as a
    # Lyapunov-driven GES mentor, while GSAOM remains a residual safety guard.
    safe_bc_coord_weight: float = 1.00
    safe_bc_gsaom_weight: float = 0.35
    safe_bc_raw_to_coord_weight: float = 3.00
    safe_bc_raw_to_coord_scale: float = 300.0
    safe_bc_raw_to_coord_threshold: float = 1e-3
    safe_bc_coord_zero_margin: float = 0.02
    safe_bc_safe_zero_margin: float = 0.02

    @classmethod
    def from_cfg(cls, cfg, safe_bc: bool = False) -> "DDPGConfig":
        """从 CampusConfig 构造：算法的超参由算法自己拥有（原先散在 train.build_agent 里）。

        ``safe_bc=True`` 对应所提方法 lyddpg（协调器/GSAOM 蒸馏），
        ``False`` 对应基线 ddpg（保持原有 0.14/0.035/0.995 噪声设置）。
        """
        acfg = cls(
            hidden=128,
            batch_size=int(getattr(cfg, "exp_batch_size", 128)),
            noise_std_init=float(getattr(cfg, "exp_noise_std_init", 0.14)) if safe_bc else 0.14,
            noise_std_min=float(getattr(cfg, "exp_noise_std_min", 0.035)) if safe_bc else 0.035,
            noise_decay=float(getattr(cfg, "exp_noise_decay", 0.995)) if safe_bc else 0.995,
        )
        if safe_bc:
            # No-teacher coordinator-aware safe distillation.
            acfg.safe_bc_enabled = bool(getattr(cfg, "safe_bc_enabled", True))
            acfg.safe_bc_lambda = float(getattr(cfg, "safe_bc_lambda", cls.safe_bc_lambda))
            acfg.safe_bc_start_ep = int(getattr(cfg, "safe_bc_start_ep", cls.safe_bc_start_ep))
            acfg.safe_bc_warmup_steps = int(getattr(cfg, "safe_bc_warmup_steps", cls.safe_bc_warmup_steps))
            acfg.safe_bc_mode = str(getattr(cfg, "safe_bc_mode", "coord_gsaom_hinge"))
            acfg.safe_bc_full_weight = float(getattr(cfg, "safe_bc_full_weight", cls.safe_bc_full_weight))
            acfg.safe_bc_delta_weight = float(getattr(cfg, "safe_bc_delta_weight", cls.safe_bc_delta_weight))
            acfg.safe_bc_delta_threshold = float(getattr(cfg, "safe_bc_delta_threshold", 1e-4))
            acfg.safe_bc_correction_threshold = float(getattr(cfg, "safe_bc_correction_threshold", 1e-3))
            acfg.safe_bc_correction_weight = float(getattr(cfg, "safe_bc_correction_weight", cls.safe_bc_correction_weight))
            acfg.safe_bc_violation_weight = float(getattr(cfg, "safe_bc_violation_weight", cls.safe_bc_violation_weight))
            acfg.safe_bc_max_weight = float(getattr(cfg, "safe_bc_max_weight", cls.safe_bc_max_weight))
            acfg.safe_bc_recent_window = int(getattr(cfg, "safe_bc_recent_window", cls.safe_bc_recent_window))
            acfg.safe_bc_recent_min_weight = float(getattr(cfg, "safe_bc_recent_min_weight", cls.safe_bc_recent_min_weight))
            acfg.safe_bc_zero_margin = float(getattr(cfg, "safe_bc_zero_margin", cls.safe_bc_zero_margin))
            acfg.safe_bc_positive_eps = float(getattr(cfg, "safe_bc_positive_eps", 1e-4))
            acfg.critic_relabel_safe_action = bool(getattr(cfg, "critic_relabel_safe_action", cls.critic_relabel_safe_action))
            acfg.critic_relabel_target = str(getattr(cfg, "critic_relabel_target", "coord_safe"))
            acfg.critic_relabel_min_mask_mean = float(getattr(cfg, "critic_relabel_min_mask_mean", 1e-6))
            acfg.safe_bc_ratio_target = float(getattr(cfg, "safe_bc_ratio_target", cls.safe_bc_ratio_target))
            acfg.safe_bc_lambda_max = float(getattr(cfg, "safe_bc_lambda_max", cls.safe_bc_lambda_max))
            acfg.safe_bc_physical_delta_weight = float(getattr(cfg, "safe_bc_physical_delta_weight", cls.safe_bc_physical_delta_weight))
            acfg.safe_bc_physical_delta_scale = float(getattr(cfg, "safe_bc_physical_delta_scale", cls.safe_bc_physical_delta_scale))
            acfg.safe_bc_physical_delta_threshold = float(getattr(cfg, "safe_bc_physical_delta_threshold", 1e-3))
            acfg.safe_bc_coord_weight = float(getattr(cfg, "safe_bc_coord_weight", cls.safe_bc_coord_weight))
            acfg.safe_bc_gsaom_weight = float(getattr(cfg, "safe_bc_gsaom_weight", cls.safe_bc_gsaom_weight))
            acfg.safe_bc_raw_to_coord_weight = float(getattr(cfg, "safe_bc_raw_to_coord_weight", cls.safe_bc_raw_to_coord_weight))
            acfg.safe_bc_raw_to_coord_scale = float(getattr(cfg, "safe_bc_raw_to_coord_scale", cls.safe_bc_raw_to_coord_scale))
            acfg.safe_bc_raw_to_coord_threshold = float(getattr(cfg, "safe_bc_raw_to_coord_threshold", 1e-3))
            acfg.safe_bc_coord_zero_margin = float(getattr(cfg, "safe_bc_coord_zero_margin", cls.safe_bc_coord_zero_margin))
            acfg.safe_bc_safe_zero_margin = float(getattr(cfg, "safe_bc_safe_zero_margin", cls.safe_bc_safe_zero_margin))
        if hasattr(cfg, "exp_learning_rate"):
            acfg.actor_lr = float(getattr(cfg, "exp_learning_rate"))
            acfg.critic_lr = float(getattr(cfg, "exp_learning_rate")) * 10.0
        if hasattr(cfg, "exp_gamma"):
            acfg.gamma = float(getattr(cfg, "exp_gamma"))
        return acfg


class DDPGAgent(SafeBCMixin, AgentBase):
    def __init__(self, state_dim, action_dim, cfg: DDPGConfig):
        """构建 actor/critic/目标网络、优化器、回放池与安全克隆相关状态。"""
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.actor = Actor(state_dim, action_dim, cfg.hidden).to(self.device)
        self.actor_t = Actor(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic_t = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.buf = ReplayBuffer(cfg.buffer_size)
        self.noise_std = cfg.noise_std_init
        self.action_dim = action_dim
        self.noise_scales = self.make_noise_scales(action_dim)

        self.current_ep = 0
        self.update_steps = 0
        self.last_update_info = {}
    @staticmethod
    def _tensor_pair(meta_dict, key, device, default_dim=None):
        """Return (value_tensor, row_mask_tensor) from ReplayBuffer metadata."""
        val = meta_dict.get(key, None) if isinstance(meta_dict, dict) else None
        if isinstance(val, tuple) and len(val) == 2:
            arr, mask = val
            return (
                torch.tensor(arr, dtype=torch.float32, device=device),
                torch.tensor(mask, dtype=torch.float32, device=device),
            )
        if default_dim is None:
            default_dim = 1
        return (
            torch.zeros((0, default_dim), dtype=torch.float32, device=device),
            torch.zeros((0, 1), dtype=torch.float32, device=device),
        )
    def _act(self, state: np.ndarray, explore: bool) -> np.ndarray:
        """Actor 前向 + 可选高斯探索噪声；裁剪与类型由基类统一处理。"""
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            a = self.actor(x).cpu().numpy()[0]
        if explore:
            a = a + np.random.normal(0, self.noise_std, size=self.action_dim) * self.noise_scales
        return a

    def _update(self) -> Dict[str, float]:
        """DDPG 单步更新：更新 critic 与 actor，并叠加安全行为克隆损失。"""
        # ---- 1. 采样一个批次并转成张量 ----
        sample = self.buf.sample(self.cfg.batch_size)
        s, a, r, ns, d, drift = sample[:6]
        safe_meta = sample[6] if len(sample) > 6 else {}
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.float32, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)
        drift = torch.tensor(drift, dtype=torch.float32, device=self.device)

        # Critic action relabeling.  The environment reward is produced
        # by the GSAOM-executed safe action, not necessarily by the raw action
        # originally sent by the actor.  Training Q(s, raw_action) with safe-action
        # reward lets unsafe actor outputs receive undeserved credit.  Relabel the
        # critic input toward SafeActorTarget where GSAOM provides a valid target.
        # ---- 2. critic 目标：可选的安全动作重标记 ----
        critic_action = a
        critic_relabel_enabled = float(bool(self.cfg.critic_relabel_safe_action))
        critic_relabel_applied = 0.0
        critic_relabel_mask_mean = 0.0
        critic_relabel_coverage = 0.0
        critic_relabel_mse = 0.0
        critic_relabel_abs_mean = 0.0
        if critic_relabel_enabled > 0.0 and isinstance(safe_meta, dict):
            # Critic relabeling.  The reward belongs to the post-processed
            # pipeline action, not to the raw actor action.  But relabeling every
            # dimension to the final GSAOM target makes the critic ignore the
            # coordinator layer.  Use coord target by default and switch to safe
            # target only on dimensions where coord->safe residual correction exists.
            relabel_mode = str(self.cfg.critic_relabel_target or "coord_safe").lower()
            coord_target, coord_row = self._tensor_pair(safe_meta, "coord_actor_target", self.device, self.action_dim)
            safe_target, safe_row = self._tensor_pair(safe_meta, "safe_actor_target", self.device, self.action_dim)
            relabel_dim_mask, relabel_dim_row = self._tensor_pair(safe_meta, "safe_actor_target_mask", self.device, self.action_dim)
            if coord_target.numel() > 0 and safe_target.numel() > 0 and relabel_dim_mask.numel() > 0:
                coord_target = coord_target[:, : a.shape[-1]]
                safe_target = safe_target[:, : a.shape[-1]]
                relabel_dim_mask = relabel_dim_mask[:, : a.shape[-1]]
                if coord_target.shape == a.shape and safe_target.shape == a.shape and relabel_dim_mask.shape == a.shape:
                    base_relabel_mask = torch.clamp(relabel_dim_mask, 0.0, 1.0) * torch.clamp(coord_row * safe_row * relabel_dim_row, 0.0, 1.0)
                    if relabel_mode == "safe":
                        relabel_target = safe_target
                    elif relabel_mode == "coord":
                        relabel_target = coord_target
                    else:
                        # Detect residual GSAOM dimensions.  Actor-space safe-vs-coord
                        # delta is enough here because both targets are normalized.
                        dth = float(self.cfg.safe_bc_delta_threshold or 0.0)
                        residual_dim = ((safe_target - coord_target).abs() > dth).float() * base_relabel_mask
                        relabel_target = coord_target * (1.0 - residual_dim) + safe_target * residual_dim
                    relabel_mask = base_relabel_mask
                    critic_relabel_mask_mean = float(relabel_mask.mean().detach().cpu().item()) if relabel_mask.numel() else 0.0
                    critic_relabel_coverage = float((relabel_mask.sum(dim=1, keepdim=True) > 0).float().mean().detach().cpu().item())
                    if critic_relabel_mask_mean > float(self.cfg.critic_relabel_min_mask_mean or 0.0):
                        relabel_target = torch.clamp(relabel_target, -1.0, 1.0)
                        critic_action = a * (1.0 - relabel_mask) + relabel_target * relabel_mask
                        critic_relabel_applied = 1.0
                        diff = (critic_action - a) * relabel_mask
                        denom = relabel_mask.sum().clamp_min(1.0)
                        critic_relabel_mse = float((diff.pow(2).sum() / denom).detach().cpu().item())
                        critic_relabel_abs_mean = float((diff.abs().sum() / denom).detach().cpu().item())

        # ---- 3. critic 更新（MSE + 梯度裁剪） ----
        with torch.no_grad():
            y = r + self.cfg.gamma * (1 - d) * self.critic_t(ns, self.actor_t(ns))
        q = self.critic(s, critic_action)
        loss_c = F.mse_loss(q, y)
        self.opt_c.zero_grad()
        loss_c.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.opt_c.step()

        # ---- 4. actor 更新 + 安全克隆损失 ----
        act_pred = self.actor(s)
        rl_actor_loss = -self.critic(s, act_pred).mean()
        loss_a = rl_actor_loss

        safe_bc_loss = None
        safe_bc_mask_mean = 0.0
        safe_bc_eff_mult = 0.0
        safe_bc_enabled_now = 0.0
        safe_bc_full_loss = 0.0
        safe_bc_delta_loss = 0.0
        safe_bc_delta_mask_mean = 0.0
        safe_bc_delta_active_rate = 0.0
        safe_bc_delta_dim_active_rate = 0.0
        safe_bc_correction_active_rate = 0.0
        safe_bc_violation_active_rate = 0.0
        safe_bc_recent_weight_mean = 1.0
        safe_bc_budget_hinge_active_rate = 0.0
        safe_bc_delta_increase_rate = 0.0
        safe_bc_delta_decrease_rate = 0.0
        safe_bc_physical_delta_dim_active_rate = 0.0
        safe_bc_physical_delta_weight_mean = 1.0
        safe_bc_lambda_eff = float(self.cfg.safe_bc_lambda or 0.0)
        safe_bc_ratio_target = float(self.cfg.safe_bc_ratio_target or 0.0)
        safe_bc_lambda_max = float(self.cfg.safe_bc_lambda_max or safe_bc_lambda_eff)
        safe_bc_term = torch.zeros((), dtype=torch.float32, device=self.device)
        safe_bc_mode = str(self.cfg.safe_bc_mode or "hybrid_delta")
        safe_bc_pack = self._safe_bc_loss(act_pred, safe_meta)
        if isinstance(safe_bc_pack, dict):
            safe_bc_loss = safe_bc_pack.get("loss", None)
            safe_bc_mask_mean = float(safe_bc_pack.get("mask_mean", 0.0) or 0.0)
            safe_bc_eff_mult = float(safe_bc_pack.get("eff_mult", 0.0) or 0.0)
            safe_bc_full_loss = float(safe_bc_pack.get("full_loss", 0.0).detach().cpu().item()) if hasattr(safe_bc_pack.get("full_loss", None), "detach") else float(safe_bc_pack.get("full_loss", 0.0) or 0.0)
            safe_bc_delta_loss = float(safe_bc_pack.get("delta_loss", 0.0).detach().cpu().item()) if hasattr(safe_bc_pack.get("delta_loss", None), "detach") else float(safe_bc_pack.get("delta_loss", 0.0) or 0.0)
            safe_bc_delta_mask_mean = float(safe_bc_pack.get("delta_mask_mean", 0.0) or 0.0)
            safe_bc_delta_active_rate = float(safe_bc_pack.get("delta_active_rate", 0.0) or 0.0)
            safe_bc_delta_dim_active_rate = float(safe_bc_pack.get("delta_dim_active_rate", 0.0) or 0.0)
            safe_bc_correction_active_rate = float(safe_bc_pack.get("correction_active_rate", 0.0) or 0.0)
            safe_bc_violation_active_rate = float(safe_bc_pack.get("violation_active_rate", 0.0) or 0.0)
            safe_bc_recent_weight_mean = float(safe_bc_pack.get("recent_weight_mean", 1.0) or 1.0)
            safe_bc_budget_hinge_active_rate = float(safe_bc_pack.get("budget_hinge_active_rate", 0.0) or 0.0)
            safe_bc_delta_increase_rate = float(safe_bc_pack.get("delta_increase_rate", 0.0) or 0.0)
            safe_bc_delta_decrease_rate = float(safe_bc_pack.get("delta_decrease_rate", 0.0) or 0.0)
            safe_bc_physical_delta_dim_active_rate = float(safe_bc_pack.get("physical_delta_dim_active_rate", 0.0) or 0.0)
            safe_bc_physical_delta_weight_mean = float(safe_bc_pack.get("physical_delta_weight_mean", 1.0) or 1.0)
            safe_bc_mode = str(safe_bc_pack.get("mode", safe_bc_mode))
            safe_bc_lambda = float(self.cfg.safe_bc_lambda or 0.0)
            if safe_bc_loss is not None and safe_bc_lambda > 0.0:
                # Adaptive visibility: keep safe-BC from being numerically buried
                # by the RL actor objective, while capping its influence for
                # stability.  The adaptive coefficient is detached from the graph.
                safe_loss_det = abs(float(safe_bc_loss.detach().cpu().item())) + 1e-8
                rl_abs_for_adapt = abs(float(rl_actor_loss.detach().cpu().item())) + 1e-8
                lambda_adapt = safe_bc_lambda
                if safe_bc_ratio_target > 0.0:
                    lambda_adapt = max(safe_bc_lambda, safe_bc_ratio_target * rl_abs_for_adapt / safe_loss_det)
                safe_bc_lambda_eff = float(min(max(lambda_adapt, 0.0), max(safe_bc_lambda_max, safe_bc_lambda)))
                safe_bc_term = safe_bc_lambda_eff * safe_bc_loss
                # ---- 5. 合并 actor 总损失并反传 ----
                loss_a = loss_a + safe_bc_term
                safe_bc_enabled_now = 1.0

        self.opt_a.zero_grad()
        loss_a.backward()
        actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.opt_a.step()

        # ---- 6. 目标网络软更新 ----
        self.soft_update(self.actor_t, self.actor)
        self.soft_update(self.critic_t, self.critic)

        safe_bc_term_value = float(safe_bc_term.detach().cpu().item()) if hasattr(safe_bc_term, "detach") else 0.0
        rl_abs = abs(float(rl_actor_loss.detach().cpu().item())) + 1e-8
        actor_grad_norm_value = float(actor_grad_norm.detach().cpu().item()) if hasattr(actor_grad_norm, "detach") else float(actor_grad_norm)
        self.last_update_info = {
            "ActorLoss": float(loss_a.item()),
            "CriticLoss": float(loss_c.item()),
            "RLActorLoss": float(rl_actor_loss.item()),
            "ActorGradNorm": actor_grad_norm_value,
            "SafeBCEnabled": float(bool(self.cfg.safe_bc_enabled)),
            "SafeBCApplied": float(safe_bc_enabled_now),
            "SafeBCMode": str(safe_bc_mode),
            "SafeBCLambda": float(self.cfg.safe_bc_lambda or 0.0),
            "SafeBCLambdaEff": float(safe_bc_lambda_eff),
            "SafeBCRatioTarget": float(safe_bc_ratio_target),
            "SafeBCLambdaMax": float(safe_bc_lambda_max),
            "SafeBCFullWeight": float(self.cfg.safe_bc_full_weight or 0.0),
            "SafeBCDeltaWeight": float(self.cfg.safe_bc_delta_weight or 0.0),
            "SafeBCCorrectionWeight": float(self.cfg.safe_bc_correction_weight or 0.0),
            "SafeBCViolationWeight": float(self.cfg.safe_bc_violation_weight or 0.0),
            "SafeBCRecentWindow": float(self.cfg.safe_bc_recent_window or 0.0),
            "SafeBCRecentMinWeight": float(self.cfg.safe_bc_recent_min_weight or 0.0),
            "SafeBCZeroMargin": float(self.cfg.safe_bc_zero_margin or 0.0),
            "SafeBCLoss": float(safe_bc_loss.item()) if safe_bc_loss is not None else 0.0,
            "SafeBCFullLoss": float(safe_bc_full_loss),
            "SafeBCDeltaLoss": float(safe_bc_delta_loss),
            "SafeBCTerm": float(safe_bc_term_value),
            "SafeBCTermToRLActorLossRatio": float(abs(safe_bc_term_value) / rl_abs),
            "SafeBCMaskMean": float(safe_bc_mask_mean),
            "SafeBCDeltaMaskMean": float(safe_bc_delta_mask_mean),
            "SafeBCDeltaActiveRate": float(safe_bc_delta_active_rate),
            "SafeBCDeltaDimActiveRate": float(safe_bc_delta_dim_active_rate),
            "SafeBCCorrectionActiveRate": float(safe_bc_correction_active_rate),
            "SafeBCViolationActiveRate": float(safe_bc_violation_active_rate),
            "SafeBCRecentWeightMean": float(safe_bc_recent_weight_mean),
            "SafeBCBudgetHingeActiveRate": float(safe_bc_budget_hinge_active_rate),
            "SafeBCDeltaIncreaseRate": float(safe_bc_delta_increase_rate),
            "SafeBCDeltaDecreaseRate": float(safe_bc_delta_decrease_rate),
            "SafeBCPhysicalDeltaDimActiveRate": float(safe_bc_physical_delta_dim_active_rate),
            "SafeBCPhysicalDeltaWeightMean": float(safe_bc_physical_delta_weight_mean),
            "SafeBCEffectiveMultiplier": float(safe_bc_eff_mult),
            "CriticRelabelEnabled": float(critic_relabel_enabled),
            "CriticRelabelApplied": float(critic_relabel_applied),
            "CriticRelabelMaskMean": float(critic_relabel_mask_mean),
            "CriticRelabelCoverage": float(critic_relabel_coverage),
            "CriticRelabelMSE": float(critic_relabel_mse),
            "CriticRelabelAbsMean": float(critic_relabel_abs_mean),
            "UpdateSteps": int(self.update_steps),
        }
        # Expose coordinator-aware safe-distillation diagnostics without
        # breaking older log readers.  All keys are prefixed with SafeBC*, and the
        # experiment harness will automatically write them as UpdateSafeBC*.
        if isinstance(safe_bc_pack, dict):
            _extra_safe_bc_keys = {
                "coord_loss": "SafeBCCoordLoss",
                "coord_full_loss": "SafeBCCoordFullLoss",
                "coord_delta_loss": "SafeBCCoordDeltaLoss",
                "gsaom_loss": "SafeBCGSAOMLoss",
                "coord_active_rate": "SafeBCCoordActiveRate",
                "coord_dim_active_rate": "SafeBCCoordDimActiveRate",
                "gsaom_active_rate": "SafeBCGSAOMActiveRate",
                "gsaom_dim_active_rate": "SafeBCGSAOMDimActiveRate",
                "raw_to_coord_dim_active_rate": "SafeBCRawToCoordDimActiveRate",
                "raw_to_coord_row_active_rate": "SafeBCRawToCoordRowActiveRate",
                "raw_to_coord_weight_mean": "SafeBCRawToCoordWeightMean",
                "raw_risk_active_rate": "SafeBCRawRiskActiveRate",
                "coord_risk_active_rate": "SafeBCCoordRiskActiveRate",
                "coord_weight": "SafeBCCoordWeight",
                "gsaom_weight": "SafeBCGSAOMWeight",
            }
            for _src, _dst in _extra_safe_bc_keys.items():
                _v = safe_bc_pack.get(_src, 0.0)
                try:
                    if hasattr(_v, "detach"):
                        _v = float(_v.detach().cpu().item())
                    else:
                        _v = float(_v)
                except Exception:
                    _v = 0.0
                self.last_update_info[_dst] = _v
        self.last_update_info["CriticRelabelTarget"] = str(self.cfg.critic_relabel_target)
        return self.last_update_info

    def _state_dict(self) -> Dict[str, Any]:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "actor_t": self.actor_t.state_dict(), "critic_t": self.critic_t.state_dict()}

    def _load_state_dict(self, state: Dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_t.load_state_dict(state.get("actor_t", state["actor"]))
        self.critic_t.load_state_dict(state.get("critic_t", state["critic"]))


# ---------------------------------------------------------------------------
# 注册：lyddpg（所提方法）与 ddpg（基线）共用 DDPGAgent，差别只在 safe_bc 蒸馏
# ---------------------------------------------------------------------------
@register("lyddpg")
def _build_lyddpg(cfg, state_dim: int, device=None):
    acfg = DDPGConfig.from_cfg(cfg, safe_bc=True)
    if device:
        acfg.device = device
    return DDPGAgent(state_dim, cfg.action_dim, acfg)


@register("ddpg")
def _build_ddpg(cfg, state_dim: int, device=None):
    acfg = DDPGConfig.from_cfg(cfg, safe_bc=False)
    if device:
        acfg.device = device
    return DDPGAgent(state_dim, cfg.action_dim, acfg)
