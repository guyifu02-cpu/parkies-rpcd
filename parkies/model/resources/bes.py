"""BES 功率、终端可恢复区间、状态转移和调度候选。"""
from __future__ import annotations

import numpy as np

from parkies.model.config import BESConfig


def terminal_band(cfg: BESConfig, hours: float, margin: float):
    """当前步结束时仍能到达终端目标带的 SOC 区间及剩余充放电量。"""
    future_charge = cfg.bes_p_max * cfg.eta_ch * hours
    future_discharge = cfg.bes_p_max * hours / cfg.eta_dis
    tolerance = max(margin, 0.0) + max(cfg.bes_recovery_tolerance or 0., 0.)
    low = max(cfg.bes_soc_min, cfg.bes_soc_ref - tolerance - future_charge)
    high = min(cfg.bes_soc_max, cfg.bes_soc_ref + tolerance + future_discharge)
    if low > high:
        raise ValueError("BES terminal target outside physical SOC range")
    return low, high, future_charge, future_discharge


def recovery_band(cfg, t: int, margin: float):
    return terminal_band(cfg.bes, max(cfg.horizon - t - 1, 0) * cfg.dt, margin)


def recovery_limits(cfg: BESConfig, soc: float, remaining_steps: int, dt: float):
    floor, _, recover, _ = terminal_band(cfg, max(remaining_steps, 0) * dt, cfg.bes_recoverability_margin)
    required = max(0., (floor - soc) / (cfg.eta_ch * dt))
    return float(floor), float(recover), float(required)


def _bes_recoverability_limits(env, t: int) -> tuple[float, float, float]:
    cfg = env.cfg
    return recovery_limits(cfg.bes, env.soc, cfg.horizon - t - 1, cfg.dt)


def decode_ratio(cfg: BESConfig, ratio, charge_limit, discharge_limit):
    """把单个有符号动作换算为充、放电功率。"""
    limit = float(charge_limit if ratio >= 0 else discharge_limit)
    power = min(abs(float(ratio)) * limit, limit, float(cfg.bes_p_max))
    return (power, 0.0) if ratio >= 0 else (0.0, power)


def carbon_adjustment(cfg: BESConfig, bc, bd, mu, bank, signal):
    """按碳强度与充放电信号修正非零请求。"""
    if bd > 1e-9:
        value = max(0.0, float(mu) - float(bank))
        span = max(float(signal.mu_high) - float(signal.mu_low), 1e-6)
        gate = float(np.clip(value / span, 0.0, 1.0))
        floor = float(cfg.bes_carbon_discharge_floor)
        bd *= floor + (1.0 - floor) * float(np.clip(0.55 * gate + 0.45 * float(signal.discharge_score), 0.0, 1.0))
    if bc > 1e-9 and signal.high_carbon and signal.charge_score < signal.discharge_score:
        bc *= float(cfg.bes_high_carbon_charge_floor)
    return bc, bd


def guard_recovery(cfg: BESConfig, soc, remaining_steps, dt, mode, ratio, bc, bd):
    """完整模式保留严格正缺口，轻量模式保留原有 1e-9 阈值和放电上限。"""
    full = mode == "full"
    if not full and not cfg.bes_recoverability_lite:
        return bc, bd, cfg.bes_soc_min, 0.0, 0.0
    floor, future, required = recovery_limits(cfg, soc, remaining_steps, dt)
    if not full and ratio < 0.0:
        bd = min(bd, max(0.0, (soc - floor) * cfg.eta_dis / max(dt, 1e-6)))
    if required > (0.0 if full else 1e-9):
        bd = 0.0
        bc = max(bc, min(cfg.bes_p_max, required))
    return bc, bd, floor, future, required


def transition(cfg: BESConfig, soc, bc, bd, dt):
    """偏差按限幅前的状态计算，下一步使用限幅后的状态。"""
    raw = soc + cfg.eta_ch * bc * dt - bd * dt / cfg.eta_dis
    deviation = abs(raw - cfg.bes_soc_ref)
    return np.clip(raw, cfg.bes_soc_min, cfg.bes_soc_max), deviation


def step(env, bc: float, bd: float, charge_mu: float, mu: float):
    """先更新储能碳强度，再计算减排量与荷电状态。"""
    cfg = env.cfg
    if bc > 1e-6:
        e_old = env.soc
        e_ch = bc * cfg.dt * cfg.eta_ch
        env.bes_mu_bank = (e_old * env.bes_mu_bank + e_ch * charge_mu) / max(e_old + e_ch, 1e-6)
    carbon_saving = env.carbon_ledger.avoided_emission(mu, env.bes_mu_bank, bd * cfg.dt)
    env.bes_avoided_emission_cum += float(carbon_saving)
    soc_pre = float(env.soc)
    env.soc, be = transition(cfg.bes, env.soc, bc, bd, cfg.dt)
    env.bes_soc_min_reached = min(env.bes_soc_min_reached, env.soc)
    env.bes_soc_end = env.soc
    return soc_pre, be, carbon_saving


def add_candidates(cand, cfg, soc: float, sig, envlp, intent,
                   bes_ch_budget: float, bes_dis_budget: float) -> None:
    """单电池单向预算无须再次做经济决策。仅双向竞争时按边际价值仲裁。

    除共享信号外，还计入 SOC 相对参考的缺口/充盈、BES 的碳价值，
    以及切换损耗（充放切换的固定代价）。

    注意：恢复队列影子价 qB 在充/放两侧必须异号（充侧 +w*qB、放侧 -w*qB）。
    同号时二选一的比较会把该项精确抵消，队列影子价永远到不了资源层。
    """
    if max(bes_ch_budget, bes_dis_budget) <= 0:
        return
    soc_norm = float((float(soc) - float(cfg.bes_soc_min))
                     / max(float(cfg.bes_soc_max) - float(cfg.bes_soc_min), 1e-6))
    soc_gap = max(0.0, (float(cfg.bes_soc_ref) - float(soc)) / max(float(cfg.bes_capacity), 1.0))
    bes_mv_ch = (float(cfg.mv_lowcarbon_w) * sig.lowcarbon
                 + float(cfg.mv_renewable_w) * sig.renewable
                 + 0.45 * soc_gap
                 + float(cfg.mv_energy_balance_gain) * sig.surplus
                 + float(cfg.mv_bes_q_w) * sig.qB
                 - float(cfg.mv_qc_w) * sig.qC * sig.mu_norm
                 - float(cfg.mv_sat_w) * soc_norm
                 + float(cfg.mv_action_bias) * float(intent.get("bes_ch", 0.0))) if bes_ch_budget > 0 else -np.inf
    bes_mv_dis = (float(cfg.mv_highcarbon_w) * sig.highcarbon
                  + float(cfg.mv_price_w) * sig.price
                  + float(cfg.mv_qc_w) * sig.qC
                  + float(cfg.mv_bes_carbon_w) * float(envlp.bes_carbon_value)
                  + float(cfg.mv_energy_balance_gain) * sig.scarcity
                  - float(cfg.mv_bes_q_w) * sig.qB
                  - 0.10 * float(cfg.bes_switch_w)
                  - float(cfg.mv_depletion_w) * (1.0 - soc_norm)
                  + float(cfg.mv_action_bias) * float(intent.get("bes_dis", 0.0))) if bes_dis_budget > 0 else -np.inf
    if bes_mv_ch >= bes_mv_dis:
        cand.add("bes", 0, "ch", bes_mv_ch, min(float(envlp.bes_ch_max), bes_ch_budget), "bes_ch")
    else:
        cand.add("bes", 0, "dis", bes_mv_dis, min(float(envlp.bes_dis_max), bes_dis_budget), "bes_dis")
