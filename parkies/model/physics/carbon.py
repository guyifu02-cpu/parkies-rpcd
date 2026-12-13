# -*- coding: utf-8 -*-
"""碳相关模型：碳感知负荷信号/控制器 + 碳账本（配额、避免排放核算）。"""
from __future__ import annotations



# ==========================================================================
# 并入自 carbon_ledger.py
# ==========================================================================

from typing import Any, Dict, Iterable
import numpy as np

from parkies.model.coordination.signals import RPCDSignals


class CarbonLedger:
    def __init__(self, cfg: Any):
        self.cfg = cfg

    def ec_price(self, price: float, mu_grid: float, carbon_price: float | None = None) -> float:
        """Dynamic electric-carbon equivalent price.

        price is typically CNY/kWh. carbon_price is CNY/tCO2, mu is tCO2/MWh,
        so carbon_price*mu/1000 is CNY/kWh.
        """
        if carbon_price is None:
            carbon_price = float(self.cfg.carbon_market_price)
        w = float(self.cfg.ec_price_carbon_weight)
        return float(price) + w * float(carbon_price) * float(mu_grid) / 1000.0

    def source_intensity(self, mu_grid: float, renewable_surplus: float = 0.0, renewable_score: float = 0.0) -> float:
        """Approximate carbon intensity of energy charged into storage.

        If there is renewable surplus, storage charging is treated as primarily
        absorbing otherwise-curtailed low-carbon energy. Otherwise the charge
        inherits current grid carbon intensity.
        """
        ren_mu = float(self.cfg.renewable_carbon_intensity)
        if renewable_surplus > 1e-6:
            return ren_mu
        # Blend toward renewable intensity when the renewable score is high even
        # if surplus is not strictly positive.
        s = float(np.clip(renewable_score, 0.0, 1.0))
        blend_w = float(self.cfg.renewable_intensity_blend) * s
        return float((1.0 - blend_w) * float(mu_grid) + blend_w * ren_mu)

    @staticmethod
    def update_storage_intensity(kappa_old: float, energy_old: float, charge_energy: float, charge_mu: float) -> float:
        energy_old = max(float(energy_old), 0.0)
        charge_energy = max(float(charge_energy), 0.0)
        if charge_energy <= 1e-9:
            return float(kappa_old)
        return float((float(kappa_old) * energy_old + float(charge_mu) * charge_energy) / max(energy_old + charge_energy, 1e-9))

    @staticmethod
    def avoided_emission(mu_grid: float, stored_mu: float, discharge_energy: float) -> float:
        return float(max(float(mu_grid) - float(stored_mu), 0.0) * max(float(discharge_energy), 0.0))

    @staticmethod
    def carbon_aware_charge_ratio(charge_energies: Iterable[float], charge_mus: Iterable[float], mu_threshold: float) -> float:
        e = np.asarray(list(charge_energies), dtype=float)
        m = np.asarray(list(charge_mus), dtype=float)
        if e.size == 0 or e.sum() <= 1e-9:
            return 0.0
        return float(e[m <= float(mu_threshold)].sum() / max(e.sum(), 1e-9))

# ==========================================================================
# 并入自 carbon_load.py
# ==========================================================================

from dataclasses import dataclass


@dataclass


class CarbonLoadController:
    """Renewable-price-carbon signal, carbon settlement, and carbon queue."""

    def __init__(self, cfg: Any):
        self.cfg = cfg



    def signal(self, env: Any, t: int, *, price: float, mu: float,
               base_load: float, hvac_load: float, renewable: float,
               grid_buy: float | None = None, ev_must_charge: float = 0.0) -> RPCDSignals:
        """RPCD 电-碳-服务耦合信号（实现见 coordination/signals.py）。"""
        from parkies.model.coordination.signals import build_rpcd
        return build_rpcd(env, t, price=price, mu=mu, base_load=base_load,
                          hvac_load=hvac_load, renewable=renewable,
                          grid_buy=grid_buy, ev_must_charge=ev_must_charge)

    def state_features(self, sig: RPCDSignals) -> list[float]:
        """Compact RPCD state features for the actor."""
        return [
            sig.mu / 0.8,
            sig.ec_price / 1.2,
            sig.renewable_ratio,
            sig.renewable_score,
            sig.charge_score,
            sig.discharge_score,
            sig.shift_to_low_carbon_score,
            min(sig.q_carbon / 50.0, 5.0),
        ]

    def quota_step(self, env: Any, t: int, *, base_load: float, hvac_load: float,
                   grid_buy: float, emission: float) -> float:
        cfg = self.cfg
        if hasattr(cfg, "carbon_hourly_quota"):
            return float(getattr(cfg, "carbon_hourly_quota")) * cfg.dt
        if hasattr(cfg, "carbon_daily_quota"):
            # Settlement quota must sum to the daily quota.  The adaptive
            # remaining-budget value is used only for Q_C below.
            return float(cfg.carbon_daily_quota) / max(int(cfg.horizon), 1)
        return float(cfg.carbon_queue_eps) * float(cfg.carbon_em_norm)

    def queue_quota_step(self, env: Any, t: int, *, emission: float, settlement_quota: float) -> float:
        """Quota used by the Lyapunov carbon queue.

        In P0, Q_C is intended as a forward pressure signal.  Therefore it may
        use remaining-budget allocation, while the carbon trading settlement keeps
        the fixed daily quota schedule returned by quota_step().
        """
        cfg = self.cfg
        mode = str(cfg.carbon_queue_budget_mode).lower()
        if hasattr(cfg, "carbon_daily_quota") and mode in ("remaining", "remaining_budget", "adaptive"):
            daily = float(cfg.carbon_daily_quota)
            cum_now = float(getattr(env, "cum_emission", 0.0))
            cum_before = max(0.0, cum_now - max(float(emission), 0.0))
            remaining_budget = daily - cum_before
            remaining_steps = max(int(cfg.horizon) - int(t), 1)
            q = remaining_budget / remaining_steps
            return float(max(float(cfg.carbon_quota_min_step) * cfg.dt, q))
        return float(settlement_quota)

    def queue_next(self, q_prev: float, emission: float, quota: float) -> float:
        decay = float(self.cfg.carbon_queue_decay) ** self.cfg.dt
        return max(0.0, decay * float(q_prev) + float(emission) - float(quota))

    def drift_term(self, q: float, emission: float, quota: float) -> float:
        norm = max(float(self.cfg.carbon_em_norm), 1.0)
        return float(q) * (float(emission) - float(quota)) / norm

    def _ladder_bill_by_excess(self, excess: float, carbon_model: Any) -> float:
        l1 = float(getattr(carbon_model, "l1", self.cfg.carbon_lambda1))
        l2 = float(getattr(carbon_model, "l2", self.cfg.carbon_lambda2))
        l3 = float(getattr(carbon_model, "l3", self.cfg.carbon_lambda3))
        L1 = float(getattr(carbon_model, "L1", self.cfg.carbon_L1))
        L2 = float(getattr(carbon_model, "L2", self.cfg.carbon_L2))
        reward_price = float(getattr(carbon_model, "reward_price", self.cfg.carbon_reward_price))
        excess = float(excess)
        if excess <= 0:
            return -reward_price * abs(excess) / 1000.0
        if excess <= L1:
            return l1 * excess / 1000.0
        if excess <= L2:
            return (l1 * L1 + l2 * (excess - L1)) / 1000.0
        return (l1 * L1 + l2 * (L2 - L1) + l3 * (excess - L2)) / 1000.0

    def cumulative_trade_cost(self, carbon_model: Any, cum_emission: float, cum_quota: float | None = None, n_buildings: int = 1) -> float:
        if cum_quota is None:
            return float(carbon_model.carbon_cost(float(cum_emission), int(n_buildings)))
        return float(self._ladder_bill_by_excess(float(cum_emission) - float(cum_quota), carbon_model))

    def incremental_trade_cost(self, carbon_model: Any, cum_before: float, cum_after: float, n_buildings: int,
                               cum_quota_before: float | None = None, cum_quota_after: float | None = None) -> float:
        before = self.cumulative_trade_cost(carbon_model, cum_before, cum_quota_before, n_buildings)
        after = self.cumulative_trade_cost(carbon_model, cum_after, cum_quota_after, n_buildings)
        return float(after - before)

    def carbon_tax_cost(self, carbon_model: Any, emission: float) -> float:
        if not bool(self.cfg.carbon_tax_enabled):
            return 0.0
        return float(getattr(carbon_model, "tax_rate", 0.0)) * float(emission)

    def objective_carbon_cost(self, trade_step: float, tax_step: float) -> float:
        scale = max(float(self.cfg.carbon_cost_scale), 1.0)
        return (float(trade_step) + float(tax_step)) / scale

    def info_dict(self, sig: RPCDSignals, quota: float, emission: float,
                  trade_step: float, tax_step: float, carbon_obj: float) -> Dict[str, float | str]:
        return dict(
            carbon_mode=sig.mode,
            carbon_quota_step=float(quota),
            carbon_excess_step=float(emission - quota),
            carbon_charge_score=float(sig.charge_score),
            carbon_discharge_score=float(sig.discharge_score),
            carbon_shift_score=float(sig.shift_to_low_carbon_score),
            ec_price=float(sig.ec_price),
            carbon_trade_step=float(trade_step),
            carbon_tax_step=float(tax_step),
            carbon_objective=float(carbon_obj),
            renewable_available=float(sig.renewable_available),
            renewable_ratio=float(sig.renewable_ratio),
            renewable_score=float(sig.renewable_score),
            renewable_surplus_signal=float(sig.renewable_surplus),
            renewable_net_margin=float(sig.renewable_net_margin),
            renewable_deficit=float(sig.renewable_deficit),
            renewable_low=float(sig.renewable_low),
            renewable_high=float(sig.renewable_high),
        )
