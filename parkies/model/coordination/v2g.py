"""V2G 循环成本校验和 PureLyap 的市场前瞻。"""

from __future__ import annotations

import numpy as np


def cycle_margin(cfg, t, prices):
    """每放出 1 kWh 的电价差额上界，扣除往返损失和双向磨损。

    只取前瞻窗口内最低补能价。正值不保证车型届时接入，实际可行性由包络限制。
    """
    window = _lookahead(t, cfg.experiment.forecast_stop(t), cfg.ev_v2g_lookahead_window / cfg.dt)
    refill = (float(np.min(prices[window])) + cfg.ev_deg_cost_ch) / (cfg.ev_eta_ch * cfg.ev_eta_dis)
    return float(prices[t]) - cfg.ev_deg_cost_dis - refill


def _lookahead(t: int, horizon: int, width: float) -> slice:
    # 保留原终点约定：最后一步仍以本步为价格参照。
    return slice(min(t + 1, horizon - 1), min(t + 1 + max(1, int(width)), horizon))


def future_opportunity(cfg, t, prices, emissions):
    """价格与碳强度的联合前瞻，是否启用由使用该信号的策略决定。"""
    if not prices.size:
        return 0.0
    stop = cfg.experiment.forecast_stop(t)
    prices = prices[:stop]
    window = _lookahead(t, stop, cfg.ev_v2g_lookahead_window / cfg.dt)
    pl = float(np.quantile(prices, 0.35))
    ph = float(np.quantile(prices, 0.75))
    pscore = np.clip((prices[window] - pl) / max(ph - pl, 1e-6), 0.0, 1.0)
    if emissions is None:
        mscore = np.zeros_like(pscore)
    else:
        ml, mh = float(cfg.external_mu_min), float(cfg.external_mu_max)
        mscore = np.clip((emissions[window] - ml) / max(mh - ml, 1e-6), 0.0, 1.0)
        if mscore.size != pscore.size and mscore.size != 1:
            return 0.0
    return float(np.clip(np.max(0.55 * pscore + 0.45 * mscore), 0.0, 1.0))
