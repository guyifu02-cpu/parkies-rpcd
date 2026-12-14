"""PureLyap 基线的市场前瞻。

原 ``cycle_margin``（V2G 周期收益门槛）已随协调器经济决策一起删除：V2G 是否划算
由 Actor 通过状态与奖励学习；该函数在删除前已无生产调用。``future_opportunity``
仍被 PureLyap 基线使用，保留。
"""

from __future__ import annotations

import numpy as np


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
