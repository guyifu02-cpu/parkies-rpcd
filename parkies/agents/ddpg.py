# -*- coding: utf-8 -*-
"""DDPG 智能体：只保留配置、初始化与 act/update 编排。

* 网络       -> :mod:`parkies.agents.networks`
* 经验回放   -> :mod:`parkies.agents.replay`
* 安全克隆   -> :mod:`parkies.agents.safe_bc`
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict

import torch
import torch.nn.functional as F

from parkies.agents.base import DeterministicAgent
from parkies.agents.networks import Critic
from parkies.agents.registry import register
from parkies.agents.optimization import optimize, training_options
from parkies.agents.safe_bc import SafeBCMixin, Supervision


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
            **training_options(cfg, cls),
            noise_std_init=float(getattr(cfg, "exp_noise_std_init", 0.14)) if safe_bc else 0.14,
            noise_std_min=float(getattr(cfg, "exp_noise_std_min", 0.035)) if safe_bc else 0.035,
            noise_decay=float(getattr(cfg, "exp_noise_decay", 0.995)) if safe_bc else 0.995,
        )
        if safe_bc:
            # 配置默认值和类型由本类声明，实验入口只接收已登记的覆盖项。
            acfg.safe_bc_enabled = True
            for field in fields(acfg):
                key = field.name
                if key.startswith(("safe_bc_", "critic_relabel_")) and hasattr(cfg, key):
                    setattr(acfg, key, type(field.default)(getattr(cfg, key)))
        acfg.safe_bc_warmup_steps = round(acfg.safe_bc_warmup_steps / cfg.dt)
        acfg.safe_bc_recent_window = round(acfg.safe_bc_recent_window / cfg.dt)
        return acfg


_EXTRA_STATS = {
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

def _actor_objective(cfg, rl, pack):
    """自适应系数只使用分离的损失标量，梯度来自两项原始损失。"""
    stats = pack or {}
    loss = stats.get("loss")
    coefficient = float(cfg.safe_bc_lambda or 0.)
    ratio = float(cfg.safe_bc_ratio_target or 0.)
    maximum = float(cfg.safe_bc_lambda_max or coefficient)
    applied = float(loss is not None and coefficient > 0.)
    rl_abs = abs(rl.item()) + 1e-8
    term_value = 0.
    total = rl
    if applied:
        if ratio > 0.:
            desired = ratio * rl_abs / (abs(loss.item()) + 1e-8)
            coefficient = min(max(coefficient, desired), max(maximum, coefficient))
        term = coefficient * loss
        total = rl + term
        term_value = term.item()

    def number(key):
        value = stats.get(key, 1. if key in ("recent_weight_mean", "physical_delta_weight_mean") else 0.)
        return value.item() if torch.is_tensor(value) else float(value)

    return total, {
        "SafeBCEnabled": float(bool(cfg.safe_bc_enabled)),
        "SafeBCApplied": applied,
        "SafeBCMode": str(stats.get("mode", cfg.safe_bc_mode or "hybrid_delta")),
        "SafeBCLambda": float(cfg.safe_bc_lambda or 0.0),
        "SafeBCLambdaEff": coefficient,
        "SafeBCRatioTarget": ratio,
        "SafeBCLambdaMax": maximum,
        "SafeBCFullWeight": float(cfg.safe_bc_full_weight or 0.0),
        "SafeBCDeltaWeight": float(cfg.safe_bc_delta_weight or 0.0),
        "SafeBCCorrectionWeight": float(cfg.safe_bc_correction_weight or 0.0),
        "SafeBCViolationWeight": float(cfg.safe_bc_violation_weight or 0.0),
        "SafeBCRecentWindow": float(cfg.safe_bc_recent_window or 0.0),
        "SafeBCRecentMinWeight": float(cfg.safe_bc_recent_min_weight or 0.0),
        "SafeBCZeroMargin": float(cfg.safe_bc_zero_margin or 0.0),
        "SafeBCLoss": float(loss.item()) if loss is not None else 0.0,
        "SafeBCFullLoss": number("full_loss"),
        "SafeBCDeltaLoss": number("delta_loss"),
        "SafeBCTerm": term_value,
        "SafeBCTermToRLActorLossRatio": float(abs(term_value) / rl_abs),
        "SafeBCMaskMean": number("mask_mean"),
        "SafeBCDeltaMaskMean": number("delta_mask_mean"),
        "SafeBCDeltaActiveRate": number("delta_active_rate"),
        "SafeBCDeltaDimActiveRate": number("delta_dim_active_rate"),
        "SafeBCCorrectionActiveRate": number("correction_active_rate"),
        "SafeBCViolationActiveRate": number("violation_active_rate"),
        "SafeBCRecentWeightMean": number("recent_weight_mean"),
        "SafeBCBudgetHingeActiveRate": number("budget_hinge_active_rate"),
        "SafeBCDeltaIncreaseRate": number("delta_increase_rate"),
        "SafeBCDeltaDecreaseRate": number("delta_decrease_rate"),
        "SafeBCPhysicalDeltaDimActiveRate": number("physical_delta_dim_active_rate"),
        "SafeBCPhysicalDeltaWeightMean": number("physical_delta_weight_mean"),
        "SafeBCEffectiveMultiplier": number("eff_mult"),
    }


class DDPGAgent(SafeBCMixin, DeterministicAgent):
    network_names = ("actor", "critic", "actor_t", "critic_t")

    def __init__(self, state_dim, action_dim, cfg: DDPGConfig):
        super().__init__(state_dim, action_dim, cfg)
        self.actor_t = self.actor_target  # 保留已有权重键名
        self.critic = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic_t = Critic(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.uses_supervision = cfg.critic_relabel_safe_action or cfg.safe_bc_enabled

    def _critic_action(self, action, targets):
        """只在有效维度做重标记，混合模式取安全层实际修正的维度。"""
        cfg = self.cfg
        log = dict(CriticRelabelEnabled=float(bool(cfg.critic_relabel_safe_action)),
                   CriticRelabelApplied=0., CriticRelabelMaskMean=0., CriticRelabelCoverage=0.,
                   CriticRelabelMSE=0., CriticRelabelAbsMean=0.)
        if not cfg.critic_relabel_safe_action or targets is None:
            return action, log
        coord, safe, mask = targets
        log["CriticRelabelMaskMean"] = mask.mean().item()
        log["CriticRelabelCoverage"] = (mask.sum(dim=1, keepdim=True) > 0).float().mean().item()
        if log["CriticRelabelMaskMean"] <= (cfg.critic_relabel_min_mask_mean or 0.):
            return action, log
        mode = (cfg.critic_relabel_target or "coord_safe").lower()
        if mode in ("coord", "safe"):
            target = safe if mode == "safe" else coord
        else:
            changed = ((safe - coord).abs() > cfg.safe_bc_delta_threshold).float() * mask
            target = coord * (1. - changed) + safe * changed
        result = action * (1. - mask) + target.clamp(-1., 1.) * mask
        diff = (result - action) * mask
        denom = mask.sum().clamp_min(1.)
        log.update(CriticRelabelApplied=1., CriticRelabelMSE=(diff.pow(2).sum() / denom).item(),
                   CriticRelabelAbsMean=(diff.abs().sum() / denom).item())
        return result, log

    def _train_critic(self, batch, action):
        with torch.no_grad():
            value = self.critic_t(batch.next_states, self.actor_t(batch.next_states))
            target = batch.target(self.cfg.gamma, value)
        loss = F.mse_loss(self.critic(batch.states, action), target)
        optimize(self.opt_c, loss, self.critic)
        return loss

    def _train_actor(self, states, meta, targets):
        pred = self.actor(states)
        rl = -self.critic(states, pred).mean()
        pack = self._safe_bc_loss(pred, meta, targets=targets)
        total, log = _actor_objective(self.cfg, rl, pack)
        norm = optimize(self.opt_a, total, self.actor)
        return total, rl, norm, log, pack

    def _update(self) -> Dict[str, Any]:
        """采样一次，按 critic、actor、两个目标网络的顺序更新。"""
        batch, meta = self._sample(targets=self.cfg.critic_relabel_safe_action, distill=self._distill_now())
        targets = Supervision(meta, batch.actions).targets() if meta else None
        action, critic_log = self._critic_action(batch.actions, targets)
        critic_loss = self._train_critic(batch, action)
        total, rl, norm, actor_log, pack = self._train_actor(batch.states, meta, targets)
        self.soft_update(self.actor_t, self.actor)
        self.soft_update(self.critic_t, self.critic)

        log = dict(ActorLoss=total.item(), CriticLoss=critic_loss.item(), RLActorLoss=rl.item(),
                   ActorGradNorm=float(norm), **actor_log, **critic_log, UpdateSteps=int(self.update_steps))
        if pack is not None:
            log.update({label: float(pack[key].detach() if torch.is_tensor(pack[key]) else pack[key])
                        for key, label in _EXTRA_STATS.items()})
        log["CriticRelabelTarget"] = str(self.cfg.critic_relabel_target)
        return log

    def _load_state_dict(self, state):
        # 仅含在线网络的旧权重也可恢复。
        super()._load_state_dict({"actor_t": state["actor"], "critic_t": state["critic"], **state})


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
