"""BES 功率、终端可恢复区间、状态转移和调度候选。"""
from __future__ import annotations

import numpy as np


def recovery_band(cfg, t: int, margin: float):
    """当前步结束时仍能到达终端目标带的 SOC 区间及剩余充放电量。"""
    hours = max(cfg.horizon - t - 1, 0) * cfg.dt
    future_charge = cfg.bes_p_max * cfg.eta_ch * hours
    future_discharge = cfg.bes_p_max * hours / cfg.eta_dis
    tolerance = max(margin, 0.0) + max(cfg.bes_recovery_tolerance or 0., 0.)
    low = max(cfg.bes_soc_min, cfg.bes_soc_ref - tolerance - future_charge)
    high = min(cfg.bes_soc_max, cfg.bes_soc_ref + tolerance + future_discharge)
    if low > high:
        raise ValueError("BES terminal target outside physical SOC range")
    return low, high, future_charge, future_discharge


def _bes_recoverability_limits(env, t: int) -> tuple[float, float, float]:
    cfg = env.cfg
    floor, _, recover, _ = recovery_band(cfg, t, cfg.bes_recoverability_margin)
    required = max(0., (floor - env.soc) / (cfg.eta_ch * cfg.dt))
    return float(floor), float(recover), float(required)


def step(env, bc: float, bd: float, charge_mu: float, mu: float):
    """BES 一步演化：充电阻抗记账 → 碳排放避免量 → SOC 更新 → 极值跟踪。

    与原先写在 phases._phase_6 里的 BES 段逐字对应（顺序也一致）。
    返回 (soc_pre, be, carbon_saving)。
    """
    cfg = env.cfg
    if bc > 1e-6:
        e_old = env.soc
        e_ch = bc * cfg.dt * cfg.eta_ch
        env.bes_mu_bank = (e_old * env.bes_mu_bank + e_ch * charge_mu) / max(e_old + e_ch, 1e-6)
    carbon_saving = env.carbon_ledger.avoided_emission(mu, env.bes_mu_bank, bd * cfg.dt)
    env.bes_avoided_emission_cum += float(carbon_saving)
    soc_pre = float(env.soc)
    sn = env.soc + cfg.eta_ch * bc * cfg.dt - bd * cfg.dt / cfg.eta_dis
    be = abs(sn - cfg.bes_soc_ref)
    env.soc = np.clip(sn, cfg.bes_soc_min, cfg.bes_soc_max)
    env.bes_soc_min_reached = min(env.bes_soc_min_reached, env.soc)
    env.bes_soc_end = env.soc
    return soc_pre, be, carbon_saving


def add_candidates(cand, cfg, soc: float, sig, envlp, intent,
                   bes_ch_budget: float, bes_dis_budget: float) -> None:
    """BES 候选：在"充/放"两个方向里保留边际价值更高的一侧。

    除共享信号外，还计入 SOC 相对参考的缺口/充盈、BES 的碳价值，
    以及切换损耗（充放切换的固定代价）。

    注意：恢复队列影子价 qB 在充/放两侧必须异号（充侧 +w*qB、放侧 -w*qB）。
    同号时二选一的比较会把该项精确抵消，队列影子价永远到不了资源层。
    """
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
                 + float(cfg.mv_action_bias) * float(intent.get("bes_ch", 0.0)))
    bes_mv_dis = (float(cfg.mv_highcarbon_w) * sig.highcarbon
                  + float(cfg.mv_price_w) * sig.price
                  + float(cfg.mv_qc_w) * sig.qC
                  + float(cfg.mv_bes_carbon_w) * float(envlp.bes_carbon_value)
                  + float(cfg.mv_energy_balance_gain) * sig.scarcity
                  - float(cfg.mv_bes_q_w) * sig.qB
                  - 0.10 * float(cfg.bes_switch_w)
                  - float(cfg.mv_depletion_w) * (1.0 - soc_norm)
                  + float(cfg.mv_action_bias) * float(intent.get("bes_dis", 0.0)))
    if bes_mv_ch >= bes_mv_dis:
        cand.add("bes", 0, "ch", bes_mv_ch, min(float(envlp.bes_ch_max), bes_ch_budget), "bes_ch")
    else:
        cand.add("bes", 0, "dis", bes_mv_dis, min(float(envlp.bes_dis_max), bes_dis_budget), "bes_dis")
