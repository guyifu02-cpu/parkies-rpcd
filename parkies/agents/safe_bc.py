# -*- coding: utf-8 -*-
"""安全行为克隆（Safe-BC）：把安全投影后的动作蒸馏进 actor。

DDPGAgent 通过 SafeBCMixin 继承该方法；这样算法主类只保留 act/update 编排。
"""
from __future__ import annotations


import torch
import torch.nn.functional as F


class SafeBCMixin:
    """提供 ``_safe_bc_loss`` 安全监督项。"""

    def _safe_bc_loss(self, act_pred, safe_meta):
        """安全行为克隆损失（把安全投影动作蒸馏进 actor）。

        输入：状态、安全动作、执行动作、掩码与权重
        结构：
        1. 目标构造：安全动作 / 执行动作（可选重标记）
        2. 掩码与维度加权；可选差异加权（只学被修正的维度）
        3. 计算 MSE 蒸馏损失并返回统计量
        输出：(loss, stats dict)

        """
        if not bool(self.cfg.safe_bc_enabled):
            return None
        if int(self.cfg.safe_bc_start_ep) > int(self.current_ep):
            return None
        if int(self.cfg.safe_bc_warmup_steps) > int(self.update_steps):
            return None
        if not isinstance(safe_meta, dict):
            return None

        # Required actor-space targets.
        coord_target, coord_row_mask = self._tensor_pair(safe_meta, "coord_actor_target", self.device, self.action_dim)
        safe_target, safe_row_mask = self._tensor_pair(safe_meta, "safe_actor_target", self.device, self.action_dim)
        dim_mask, dim_row_mask = self._tensor_pair(safe_meta, "safe_actor_target_mask", self.device, self.action_dim)
        if coord_target.numel() == 0 or safe_target.numel() == 0 or dim_mask.numel() == 0:
            return None
        coord_target = coord_target[:, : act_pred.shape[-1]]
        safe_target = safe_target[:, : act_pred.shape[-1]]
        dim_mask = dim_mask[:, : act_pred.shape[-1]]
        if coord_target.shape != act_pred.shape or safe_target.shape != act_pred.shape or dim_mask.shape != act_pred.shape:
            return None

        row_mask = torch.clamp(coord_row_mask * safe_row_mask * dim_row_mask, 0.0, 1.0)
        base_mask = torch.clamp(dim_mask, 0.0, 1.0) * row_mask
        base_mask_mean = float(base_mask.mean().detach().cpu().item()) if base_mask.numel() else 0.0
        if base_mask_mean <= float(self.cfg.safe_bc_min_mask_mean):
            return None

        def _pair_vec(key):
            v, m = self._tensor_pair(safe_meta, key, self.device, self.action_dim)
            if v.numel() == 0:
                return torch.zeros_like(act_pred), torch.zeros_like(act_pred)
            v = v[:, : act_pred.shape[-1]]
            if v.shape != act_pred.shape:
                return torch.zeros_like(act_pred), torch.zeros_like(act_pred)
            if m.shape[1] == 1:
                mm = torch.ones_like(act_pred) * torch.clamp(m, 0.0, 1.0)
            else:
                mm = torch.clamp(m[:, : act_pred.shape[-1]], 0.0, 1.0)
                if mm.shape != act_pred.shape:
                    mm = torch.zeros_like(act_pred)
            return v, mm

        raw_phys, raw_phys_mask = _pair_vec("raw_action")
        coord_phys, coord_phys_mask = _pair_vec("coord_action")
        safe_phys, safe_phys_mask = _pair_vec("safe_action")
        gsaom_delta_phys, gsaom_delta_mask = _pair_vec("delta_action")

        # Raw -> coord physical correction: this is the missing signal from the
        # previous safe-BC variants.  It indicates how much the marginal
        # coordinator had to rewrite the actor intent before GSAOM was even used.
        raw_to_coord_phys = coord_phys - raw_phys
        raw_to_coord_valid = torch.clamp(raw_phys_mask * coord_phys_mask, 0.0, 1.0)
        rtc_abs = torch.abs(raw_to_coord_phys) * raw_to_coord_valid
        rtc_th = float(self.cfg.safe_bc_raw_to_coord_threshold or 0.0)
        rtc_dim = (rtc_abs > rtc_th).float() * raw_to_coord_valid
        rtc_row = (rtc_dim.sum(dim=1, keepdim=True) > 0).float()
        rtc_scale = float(self.cfg.safe_bc_raw_to_coord_scale or 300.0)
        rtc_w = float(self.cfg.safe_bc_raw_to_coord_weight or 0.0)
        rtc_dim_weight = 1.0 + rtc_w * torch.clamp(rtc_abs / max(rtc_scale, 1e-6), min=0.0, max=float(self.cfg.safe_bc_max_weight))
        rtc_dim_weight = 1.0 + (rtc_dim_weight - 1.0) * rtc_dim

        # Coord -> safe physical correction: residual GSAOM signal.
        if gsaom_delta_phys.abs().sum().detach().cpu().item() <= 0.0 and coord_phys.shape == safe_phys.shape:
            gsaom_delta_phys = safe_phys - coord_phys
            gsaom_delta_mask = torch.clamp(coord_phys_mask * safe_phys_mask, 0.0, 1.0)
        phys_abs = torch.abs(gsaom_delta_phys) * torch.clamp(gsaom_delta_mask, 0.0, 1.0)
        phys_scale = float(self.cfg.safe_bc_physical_delta_scale or 300.0)
        phys_w = float(self.cfg.safe_bc_physical_delta_weight or 0.0)
        phys_th = float(self.cfg.safe_bc_physical_delta_threshold or 0.0)
        gsaom_dim = (phys_abs > phys_th).float() * torch.clamp(gsaom_delta_mask, 0.0, 1.0)
        gsaom_row = (gsaom_dim.sum(dim=1, keepdim=True) > 0).float()
        physical_delta_dim_weight = 1.0 + phys_w * torch.clamp(phys_abs / max(phys_scale, 1e-6), min=0.0, max=float(self.cfg.safe_bc_max_weight))
        physical_delta_dim_weight = 1.0 + (physical_delta_dim_weight - 1.0) * gsaom_dim

        # Risk emphasis.  raw_risk teaches the actor to reduce dependence on the
        # coordinator; coord_risk teaches it to reduce residual GSAOM dependence.
        coord_v, coord_v_mask = self._tensor_pair(safe_meta, "coord_final_violation_fom", self.device, 1)
        raw_v, raw_v_mask = self._tensor_pair(safe_meta, "raw_final_violation_fom", self.device, 1)
        coord_risk = ((coord_v > 1e-8).float() * torch.clamp(coord_v_mask, 0.0, 1.0)) if coord_v.numel() > 0 else torch.zeros((act_pred.shape[0], 1), dtype=torch.float32, device=self.device)
        raw_risk = ((raw_v > 1e-8).float() * torch.clamp(raw_v_mask, 0.0, 1.0)) if raw_v.numel() > 0 else torch.zeros((act_pred.shape[0], 1), dtype=torch.float32, device=self.device)

        corr, corr_mask = self._tensor_pair(safe_meta, "correction_norm", self.device, 1)
        correction_threshold = float(self.cfg.safe_bc_correction_threshold or 0.0)
        if corr.numel() > 0:
            corr = torch.clamp(corr, min=0.0)
            correction_active = ((corr > correction_threshold).float() * torch.clamp(corr_mask, 0.0, 1.0))
            corr_scaled = torch.clamp(corr / 100.0, min=0.0, max=float(self.cfg.safe_bc_max_weight))
        else:
            correction_active = torch.zeros((act_pred.shape[0], 1), dtype=torch.float32, device=self.device)
            corr_scaled = torch.zeros((act_pred.shape[0], 1), dtype=torch.float32, device=self.device)

        corr_weight = float(self.cfg.safe_bc_correction_weight or 0.0)
        vio_weight = float(self.cfg.safe_bc_violation_weight or 0.0)
        coord_row_weight = 1.0 + vio_weight * raw_risk + rtc_w * rtc_row
        gsaom_row_weight = 1.0 + corr_weight * corr_scaled + vio_weight * coord_risk
        coord_row_weight = torch.clamp(coord_row_weight, min=1.0, max=1.0 + float(self.cfg.safe_bc_max_weight))
        gsaom_row_weight = torch.clamp(gsaom_row_weight, min=1.0, max=1.0 + float(self.cfg.safe_bc_max_weight))

        # Recent-target weighting: both coordinator and GSAOM targets are generated
        # by historical policies, so stale samples are discounted.
        recent_weight_mean = 1.0
        age, age_mask = self._tensor_pair(safe_meta, "transition_age", self.device, 1)
        recent_window = float(self.cfg.safe_bc_recent_window or 0.0)
        if age.numel() > 0 and recent_window > 1.0:
            min_w = float(self.cfg.safe_bc_recent_min_weight or 0.25)
            min_w = max(0.0, min(1.0, min_w))
            rw = min_w + (1.0 - min_w) * torch.exp(-torch.clamp(age, min=0.0) / recent_window)
            rw = rw * torch.clamp(age_mask, 0.0, 1.0) + (1.0 - torch.clamp(age_mask, 0.0, 1.0))
            coord_row_weight = coord_row_weight * rw
            gsaom_row_weight = gsaom_row_weight * rw
            recent_weight_mean = float(rw.mean().detach().cpu().item()) if rw.numel() else 1.0

        def _weighted_mean(x, weight_mask, normalizer_mask):
            denom = normalizer_mask.sum().clamp_min(1.0)
            return (x * weight_mask).sum() / denom

        def _budget_hinge(pred, target_budget, zero_margin):
            pos_eps = float(self.cfg.safe_bc_positive_eps or 0.0)
            target_pos = (target_budget > pos_eps).float()
            target_zero = 1.0 - target_pos
            return target_pos * (pred - target_budget).pow(2) + target_zero * F.relu(pred - zero_margin).pow(2)

        coord_budget = torch.clamp(coord_target, 0.0, 1.0)
        safe_budget = torch.clamp(safe_target, 0.0, 1.0)
        coord_zero_margin = float(self.cfg.safe_bc_coord_zero_margin or 0.0)
        safe_zero_margin = float(self.cfg.safe_bc_safe_zero_margin or 0.0)

        # Coordinator full hinge branch.  Apply to all valid dimensions, but amplify
        # dimensions changed by raw->coord and rows with raw violation.
        coord_full_err = _budget_hinge(act_pred, coord_budget, coord_zero_margin)
        coord_weight_mask = base_mask * coord_row_weight * rtc_dim_weight
        coord_full_loss = _weighted_mean(coord_full_err, coord_weight_mask, base_mask)
        coord_hinge_active_rate = float(((coord_full_err > 1e-12).float() * base_mask).mean().detach().cpu().item()) if coord_full_err.numel() else 0.0

        # Coordinator directional branch.  This is the key signal: if the
        # coordinator increased/decreased a budget dimension, the actor is pushed in
        # that direction before GSAOM is considered.
        # Direction comes primarily from physical raw->coord correction; if physical
        # data are unavailable, fall back to actor-space coord-vs-safe/target gap.
        th = float(self.cfg.safe_bc_delta_threshold or 0.0)
        inc_coord = torch.maximum((raw_to_coord_phys > rtc_th).float() * rtc_dim, (coord_budget - torch.clamp(act_pred.detach(), 0.0, 1.0) > th).float() * (1.0 - rtc_dim) * base_mask)
        dec_coord = torch.maximum((raw_to_coord_phys < -rtc_th).float() * rtc_dim, (torch.clamp(act_pred.detach(), 0.0, 1.0) - coord_budget > th).float() * (1.0 - rtc_dim) * base_mask)
        coord_delta_dim = torch.clamp(inc_coord + dec_coord, 0.0, 1.0) * base_mask
        coord_delta_row = torch.clamp(((coord_delta_dim.sum(dim=1, keepdim=True) > 0).float() + raw_risk + rtc_row), 0.0, 1.0)
        coord_delta_base_mask = base_mask * coord_delta_dim * coord_delta_row
        coord_delta_mask = coord_delta_base_mask * coord_row_weight * rtc_dim_weight
        coord_delta_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if float(coord_delta_base_mask.sum().detach().cpu().item()) > 0.0:
            dec_err = F.relu(act_pred - coord_budget - coord_zero_margin).pow(2)
            inc_err = F.relu(coord_budget - act_pred).pow(2)
            coord_delta_err = dec_coord * dec_err + inc_coord * inc_err
            coord_delta_loss = _weighted_mean(coord_delta_err, coord_delta_mask, coord_delta_base_mask)

        # GSAOM residual branch.  It only learns dimensions where coord->safe is
        # active, so the final safety guard does not overwrite the coordinator target.
        safe_full_err = _budget_hinge(act_pred, safe_budget, safe_zero_margin)
        gsaom_base_mask = base_mask * torch.clamp(gsaom_dim + coord_risk + correction_active, 0.0, 1.0)
        gsaom_weight_mask = gsaom_base_mask * gsaom_row_weight * physical_delta_dim_weight
        gsaom_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if float(gsaom_base_mask.sum().detach().cpu().item()) > 0.0:
            # Direction-aware residual: use safe target only on residual dimensions.
            safe_delta = torch.clamp(safe_budget - coord_budget, min=-2.0, max=2.0)
            inc_safe = torch.maximum((safe_delta > th).float(), (gsaom_delta_phys > phys_th).float() * gsaom_dim)
            dec_safe = torch.maximum((safe_delta < -th).float(), (gsaom_delta_phys < -phys_th).float() * gsaom_dim)
            safe_delta_dim = torch.clamp(inc_safe + dec_safe + gsaom_dim, 0.0, 1.0) * base_mask
            safe_delta_base = base_mask * safe_delta_dim * torch.clamp(gsaom_row + coord_risk + correction_active, 0.0, 1.0)
            if float(safe_delta_base.sum().detach().cpu().item()) > 0.0:
                dec_err = F.relu(act_pred - safe_budget - safe_zero_margin).pow(2)
                inc_err = F.relu(safe_budget - act_pred).pow(2)
                safe_delta_err = dec_safe * dec_err + inc_safe * inc_err + (1.0 - torch.clamp(inc_safe + dec_safe, 0.0, 1.0)) * safe_full_err
                gsaom_delta_weight_mask = safe_delta_base * gsaom_row_weight * physical_delta_dim_weight
                gsaom_loss = _weighted_mean(safe_delta_err, gsaom_delta_weight_mask, safe_delta_base)
            else:
                gsaom_loss = _weighted_mean(safe_full_err, gsaom_weight_mask, gsaom_base_mask)

        coord_w = float(self.cfg.safe_bc_coord_weight or 0.0)
        gsaom_w = float(self.cfg.safe_bc_gsaom_weight or 0.0)
        old_full_w = float(self.cfg.safe_bc_full_weight or 0.0)
        old_delta_w = float(self.cfg.safe_bc_delta_weight or 0.0)
        mode = str(self.cfg.safe_bc_mode or "coord_gsaom_hinge").lower()
        if mode == "full":
            bc_loss = coord_full_loss
        elif mode == "delta":
            bc_loss = coord_delta_loss if float(coord_delta_base_mask.sum().detach().cpu().item()) > 0.0 else 0.02 * coord_full_loss
        elif mode in ("budget_hinge_delta", "safe_only"):
            # Backward-compatible behavior: mostly residual safe target.
            bc_loss = old_full_w * coord_full_loss + old_delta_w * gsaom_loss
        else:
            # Default.
            bc_loss = coord_w * (0.35 * coord_full_loss + coord_delta_loss) + gsaom_w * gsaom_loss

        coord_active_rate = float(coord_delta_row.mean().detach().cpu().item()) if coord_delta_row.numel() else 0.0
        coord_dim_active_rate = float(coord_delta_dim.mean().detach().cpu().item()) if coord_delta_dim.numel() else 0.0
        gsaom_active_rate = float(gsaom_row.mean().detach().cpu().item()) if gsaom_row.numel() else 0.0
        gsaom_dim_active_rate = float(gsaom_dim.mean().detach().cpu().item()) if gsaom_dim.numel() else 0.0
        raw_to_coord_weight_mean = float((rtc_dim_weight * base_mask).sum().detach().cpu().item() / max(float(base_mask.sum().detach().cpu().item()), 1.0))
        physical_delta_weight_mean = float((physical_delta_dim_weight * base_mask).sum().detach().cpu().item() / max(float(base_mask.sum().detach().cpu().item()), 1.0))
        correction_active_rate = float(correction_active.mean().detach().cpu().item()) if correction_active.numel() else 0.0
        violation_active = torch.clamp(raw_risk + coord_risk, 0.0, 1.0)
        violation_active_rate = float(violation_active.mean().detach().cpu().item()) if violation_active.numel() else 0.0

        return {
            "loss": bc_loss,
            "mask_mean": base_mask_mean,
            "eff_mult": float((coord_row_weight.mean() + gsaom_row_weight.mean()).detach().cpu().item() / 2.0),
            # Backward-compatible names used by existing logs.
            "full_loss": coord_full_loss,
            "delta_loss": gsaom_loss,
            "delta_mask_mean": float(gsaom_base_mask.mean().detach().cpu().item()) if gsaom_base_mask.numel() else 0.0,
            "delta_active_rate": gsaom_active_rate,
            "delta_dim_active_rate": gsaom_dim_active_rate,
            "correction_active_rate": float(correction_active_rate),
            "violation_active_rate": float(violation_active_rate),
            "recent_weight_mean": float(recent_weight_mean),
            "budget_hinge_active_rate": float(coord_hinge_active_rate),
            "physical_delta_dim_active_rate": float(gsaom_dim_active_rate),
            "physical_delta_weight_mean": float(physical_delta_weight_mean),
            "delta_increase_rate": float(((gsaom_delta_phys > phys_th).float() * gsaom_dim).mean().detach().cpu().item()) if gsaom_delta_phys.numel() else 0.0,
            "delta_decrease_rate": float(((gsaom_delta_phys < -phys_th).float() * gsaom_dim).mean().detach().cpu().item()) if gsaom_delta_phys.numel() else 0.0,
            # Diagnostics.
            "coord_loss": coord_full_loss + coord_delta_loss,
            "coord_full_loss": coord_full_loss,
            "coord_delta_loss": coord_delta_loss,
            "gsaom_loss": gsaom_loss,
            "coord_active_rate": coord_active_rate,
            "coord_dim_active_rate": coord_dim_active_rate,
            "gsaom_active_rate": gsaom_active_rate,
            "gsaom_dim_active_rate": gsaom_dim_active_rate,
            "raw_to_coord_dim_active_rate": float((rtc_dim * base_mask).mean().detach().cpu().item()) if rtc_dim.numel() else 0.0,
            "raw_to_coord_row_active_rate": float(rtc_row.mean().detach().cpu().item()) if rtc_row.numel() else 0.0,
            "raw_to_coord_weight_mean": float(raw_to_coord_weight_mean),
            "raw_risk_active_rate": float(raw_risk.mean().detach().cpu().item()) if raw_risk.numel() else 0.0,
            "coord_risk_active_rate": float(coord_risk.mean().detach().cpu().item()) if coord_risk.numel() else 0.0,
            "coord_weight": float(coord_w),
            "gsaom_weight": float(gsaom_w),
            "mode": mode,
        }
