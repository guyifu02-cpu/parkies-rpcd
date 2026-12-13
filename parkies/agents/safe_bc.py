"""按回放掩码蒸馏协调器预算和安全投影的残余修正。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F


class Targets(NamedTuple):
    coord: Tensor
    safe: Tensor
    mask: Tensor


@dataclass
class Supervision:
    """同一批回放数据只解码一次，供 critic 重标记与 actor 蒸馏共用。"""

    meta: dict
    reference: Tensor

    def pair(self, key, width):
        pair = self.meta.get(key) if isinstance(self.meta, dict) else None
        if not isinstance(pair, tuple) or len(pair) != 2:
            return None
        value, mask = (torch.as_tensor(v, dtype=torch.float32, device=self.reference.device) for v in pair)
        rows = self.reference.shape[0]
        if value.ndim != 2 or value.shape[0] != rows or value.shape[1] < width:
            return None
        if mask.ndim != 2 or mask.shape[0] != rows or mask.shape[1] not in (1, width):
            return None
        return value[:, :width], mask

    def targets(self):
        pairs = [self.pair(key, self.reference.shape[1])
                 for key in ("coord_actor_target", "safe_actor_target", "safe_actor_target_mask")]
        if any(p is None for p in pairs):
            return None
        (coord, c), (safe, s), (valid, v) = pairs
        return Targets(coord, safe, valid.clamp(0, 1) * (c * s * v).clamp(0, 1))

    def vector(self, key):
        pair = self.pair(key, self.reference.shape[1])
        if pair is None:
            return torch.zeros_like(self.reference), torch.zeros_like(self.reference)
        value, mask = pair
        return value, mask.clamp(0, 1).expand_as(self.reference)

    def scalar(self, key):
        pair = self.pair(key, 1)
        if pair is None:
            zero = self.reference.new_zeros((len(self.reference), 1))
            return zero, zero
        return pair[0], pair[1].clamp(0, 1)


class Correction(NamedTuple):
    delta: Tensor
    threshold: float
    dim: Tensor
    row: Tensor
    weight: Tensor


def _correction(delta, mask, threshold, scale, weight, limit):
    magnitude = delta.abs() * mask
    dim = (magnitude > threshold).float() * mask
    row = (dim.sum(dim=1, keepdim=True) > 0).float()
    gain = 1.0 + weight * (magnitude / max(scale or 300., 1e-6)).clamp(0, limit)
    return Correction(delta, threshold, dim, row, 1.0 + (gain - 1.0) * dim)


def _corrections(batch, cfg):
    raw, r = batch.vector("raw_action")
    coord, c = batch.vector("coord_action")
    delta, mask = batch.vector("delta_action")
    if delta.abs().sum().item() <= 0:
        safe, s = batch.vector("safe_action")
        delta, mask = safe - coord, (c * s).clamp(0, 1)
    return (
        _correction(coord - raw, (r * c).clamp(0, 1), cfg.safe_bc_raw_to_coord_threshold,
                    cfg.safe_bc_raw_to_coord_scale, cfg.safe_bc_raw_to_coord_weight, cfg.safe_bc_max_weight),
        _correction(delta, mask, cfg.safe_bc_physical_delta_threshold, cfg.safe_bc_physical_delta_scale,
                    cfg.safe_bc_physical_delta_weight, cfg.safe_bc_max_weight),
    )


class Weights(NamedTuple):
    coord: Tensor
    safe: Tensor
    raw_risk: Tensor
    coord_risk: Tensor
    active: Tensor
    recent: float


def _weights(batch, cfg, rtc):
    def risk(key):
        value, mask = batch.scalar(key)
        return (value > 1e-8).float() * mask

    raw = risk("raw_final_violation_fom")
    coord = risk("coord_final_violation_fom")
    corr, valid = batch.scalar("correction_norm")
    corr = corr.clamp_min(0)
    active = (corr > cfg.safe_bc_correction_threshold).float() * valid
    scaled = (corr / 100.).clamp(0, cfg.safe_bc_max_weight)
    wc = 1.0 + cfg.safe_bc_violation_weight * raw + cfg.safe_bc_raw_to_coord_weight * rtc.row
    ws = 1.0 + cfg.safe_bc_correction_weight * scaled + cfg.safe_bc_violation_weight * coord
    wc, ws = (w.clamp(1., 1. + cfg.safe_bc_max_weight) for w in (wc, ws))
    recent = 1.
    if cfg.safe_bc_recent_window > 1:
        age, mask = batch.scalar("transition_age")
        low = max(0., min(1., cfg.safe_bc_recent_min_weight or .25))
        factor = low + (1. - low) * torch.exp(-age.clamp_min(0) / cfg.safe_bc_recent_window)
        factor = factor * mask + (1. - mask)
        wc, ws, recent = wc * factor, ws * factor, factor.mean().item()
    return Weights(wc, ws, raw, coord, active, recent)


def _mean_loss(error, mask, rows, dims):
    # 仅按有效掩码归一化，风险和时效权重保留在分子。
    return (error * (mask * rows * dims)).sum() / mask.sum().clamp_min(1.)


def _hinge(pred, budget, margin, eps):
    positive = (budget > eps).float()
    return positive * (pred - budget).pow(2) + (1. - positive) * F.relu(pred - margin).pow(2)


def _directional(pred, target, margin, up, down, fallback=None):
    error = down * F.relu(pred - target - margin).pow(2) + up * F.relu(target - pred).pow(2)
    if fallback is not None:
        error = error + (1. - (up + down).clamp(0, 1)) * fallback
    return error


def _coord_loss(pred, targets, cfg, rtc, weights):
    base = targets.mask
    budget = targets.coord.clamp(0, 1)
    margin = cfg.safe_bc_coord_zero_margin
    error = _hinge(pred, budget, margin, cfg.safe_bc_positive_eps)
    full = _mean_loss(error, base, weights.coord, rtc.weight)
    # 优先使用物理修正方向。未修正维度用策略预算差判断。
    gap = budget - pred.detach().clamp(0, 1)
    def direction(delta, gap):
        return torch.maximum((delta > rtc.threshold).float() * rtc.dim,
                             (gap > cfg.safe_bc_delta_threshold).float() * (1. - rtc.dim) * base)
    up, down = direction(rtc.delta, gap), direction(-rtc.delta, -gap)
    dim = (up + down).clamp(0, 1) * base
    row = ((dim.sum(dim=1, keepdim=True) > 0).float() + weights.raw_risk + rtc.row).clamp(0, 1)
    mask = base * dim * row
    active = mask.sum().item() > 0.
    delta = pred.new_zeros(())
    if active:
        delta = _mean_loss(_directional(pred, budget, margin, up, down), mask, weights.coord, rtc.weight)
    stats = dict(coord_active_rate=row.mean().item(), coord_dim_active_rate=dim.mean().item(),
                 budget_hinge_active_rate=((error > 1e-12).float() * base).mean().item())
    return full, delta, active, stats


def _guard_loss(pred, targets, cfg, guard, weights):
    base = targets.mask
    risk, active = weights.coord_risk, weights.active
    mask = base * (guard.dim + risk + active).clamp(0, 1)
    if mask.sum().item() <= 0:
        return pred.new_zeros(()), mask
    margin = cfg.safe_bc_safe_zero_margin
    budget = targets.safe.clamp(0, 1)
    error = _hinge(pred, budget, margin, cfg.safe_bc_positive_eps)
    gap = (budget - targets.coord.clamp(0, 1)).clamp(-2, 2)
    def direction(delta, gap):
        return torch.maximum((gap > cfg.safe_bc_delta_threshold).float(),
                             (delta > guard.threshold).float() * guard.dim)
    up, down = direction(guard.delta, gap), direction(-guard.delta, -gap)
    dim = (up + down + guard.dim).clamp(0, 1) * base
    selected = base * dim * (guard.row + risk + active).clamp(0, 1)
    if selected.sum().item() > 0:
        error = _directional(pred, budget, margin, up, down, error)
        return _mean_loss(error, selected, weights.safe, guard.weight), mask
    return _mean_loss(error, mask, weights.safe, guard.weight), mask


def _combine(cfg, mode, full, delta, active, guard):
    if mode == "full":
        return full
    if mode == "delta":
        return delta if active else .02 * full
    if mode in ("budget_hinge_delta", "safe_only"):
        return cfg.safe_bc_full_weight * full + cfg.safe_bc_delta_weight * guard
    return cfg.safe_bc_coord_weight * (.35 * full + delta) + cfg.safe_bc_gsaom_weight * guard


class SafeBCMixin:
    def _distill_now(self):
        return (self.cfg.safe_bc_enabled and self.current_ep >= self.cfg.safe_bc_start_ep
                and self.update_steps >= self.cfg.safe_bc_warmup_steps)

    def _safe_bc_loss(self, act_pred, safe_meta, *, targets=None):
        """返回保留梯度的监督损失和诊断。缺少有效目标时跳过蒸馏。"""
        cfg = self.cfg
        if not self._distill_now():
            return None
        batch = Supervision(safe_meta, act_pred)
        targets = batch.targets() if targets is None else targets
        if targets is None or not targets.mask.numel() or targets.mask.mean().item() <= cfg.safe_bc_min_mask_mean:
            return None
        rtc, guard = _corrections(batch, cfg)
        weights = _weights(batch, cfg, rtc)
        full, delta, active, stats = _coord_loss(act_pred, targets, cfg, rtc, weights)
        residual, mask = _guard_loss(act_pred, targets, cfg, guard, weights)
        mode = (cfg.safe_bc_mode or "coord_gsaom_hinge").lower()
        base = targets.mask
        denom = max(base.sum().item(), 1.)
        stats.update(
            loss=_combine(cfg, mode, full, delta, active, residual), mode=mode,
            mask_mean=base.mean().item(), eff_mult=(weights.coord.mean() + weights.safe.mean()).item() / 2.,
            full_loss=full, delta_loss=residual, delta_mask_mean=mask.mean().item(),
            delta_active_rate=guard.row.mean().item(), delta_dim_active_rate=guard.dim.mean().item(),
            correction_active_rate=weights.active.mean().item(),
            violation_active_rate=(weights.raw_risk + weights.coord_risk).clamp(0, 1).mean().item(),
            recent_weight_mean=weights.recent,
            physical_delta_dim_active_rate=guard.dim.mean().item(),
            physical_delta_weight_mean=(guard.weight * base).sum().item() / denom,
            delta_increase_rate=((guard.delta > guard.threshold).float() * guard.dim).mean().item(),
            delta_decrease_rate=((guard.delta < -guard.threshold).float() * guard.dim).mean().item(),
            coord_loss=full + delta, coord_full_loss=full, coord_delta_loss=delta, gsaom_loss=residual,
            gsaom_active_rate=guard.row.mean().item(), gsaom_dim_active_rate=guard.dim.mean().item(),
            raw_to_coord_dim_active_rate=(rtc.dim * base).mean().item(),
            raw_to_coord_row_active_rate=rtc.row.mean().item(),
            raw_to_coord_weight_mean=(rtc.weight * base).sum().item() / denom,
            raw_risk_active_rate=weights.raw_risk.mean().item(),
            coord_risk_active_rate=weights.coord_risk.mean().item(),
            coord_weight=float(cfg.safe_bc_coord_weight), gsaom_weight=float(cfg.safe_bc_gsaom_weight))
        return stats
