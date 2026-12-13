# -*- coding: utf-8 -*-
"""广义储能模型：可行域包络（HVAC/BES/EV）+ 吞吐与贡献指标。"""


# ==========================================================================
# 并入自 ges_envelope.py
# ==========================================================================

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from parkies.core.diagnostics import note_failure
from parkies.model.resources import bes as _bes, ev as _ev
from parkies.model.resources import hvac as _hvac


@dataclass
class GESEnvelope:
    # HVAC virtual storage
    hvac_ch_max_by_building: np.ndarray
    hvac_dis_max_by_building: np.ndarray
    hvac_ch_max_by_cluster: np.ndarray
    hvac_dis_max_by_cluster: np.ndarray
    hvac_esoc_by_cluster: np.ndarray
    hvac_esoc_target_by_cluster: np.ndarray

    # BES physical storage
    bes_ch_max: float
    bes_dis_max: float
    bes_carbon_value: float

    # EV mobile storage envelope; empty arrays when EV is disabled.
    ev_must_ch_by_type: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    ev_flex_ch_max_by_type: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    ev_dis_max_by_type: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    ev_must_ch_total: float = 0.0
    ev_flex_ch_max: float = 0.0
    ev_dis_max: float = 0.0
    ev_deadline_pressure_mean: float = 0.0
    ev_recoverability_pressure_mean: float = 0.0
    ev_soft_pressure_mean: float = 0.0
    ev_soft_pressure_max: float = 0.0
    ev_laxity_min: float = 0.0
    ev_laxity_mean: float = 0.0
    ev_carbon_value_mean: float = 0.0
    ev_flexibility_mean: float = 0.0


class GeneralizedStorageEnvelope:
    def __init__(self, cfg: Any):
        self.cfg = cfg

    def _cluster_sum(self, env: Any, values: np.ndarray) -> np.ndarray:
        return _hvac.cluster_reduce(env, values, "sum")

    def _compute_ev_envelope(self, env: Any, t: int, mu: float, signal: Any = None, *, states=None) -> dict[str, np.ndarray | float]:
        """只导出分车型可调功率与调度使用的车队汇总量。"""
        cfg = env.cfg
        if not _ev._ev_enabled(env):
            return {}
        states = states if states is not None else env.ev_ctrl.all_states(env, t)
        n = len(states)
        must = np.zeros(n, dtype=float)
        flex_ch = np.zeros(n, dtype=float)
        dis = np.zeros(n, dtype=float)
        laxity = np.zeros(n, dtype=float)
        recover_pressure = np.zeros(n, dtype=float)
        soft_pressure = np.zeros(n, dtype=float)
        deadline = np.zeros(n, dtype=float)
        potential = np.zeros(n, dtype=float)
        cvalue = np.zeros(n, dtype=float)
        cap = np.ones(n, dtype=float)
        drive = env.ev_drive_by_type[:, t]
        ren_score = float(getattr(signal, "renewable_score", 0.0)) if signal is not None else 0.0

        for i, st in enumerate(states):
            cap[i] = max(float(st.cap), 1.0)
            bank_i = float(env.ev_mu_bank[i])
            cvalue[i] = max(0.0, float(mu) - bank_i)
            laxity[i] = float(st.laxity)
            recover_pressure[i] = max(0.0, float(st.recoverability_pressure))
            # Anticipatory deadline pressure.  Units are kWh: warn band is the
            # larger of a capacity fraction and several future charge slots.
            warn_e = max(float(cfg.ev_soft_pressure_warn_frac) * cap[i],
                         float(cfg.ev_soft_pressure_warn_steps) * float(st.p_ch) * float(env.ev.eta_ch))
            soft_pressure[i] = float(np.clip((warn_e - laxity[i]) / max(warn_e, 1e-6), 0.0, 1.0))
            deadline[i] = max(0.0, float(st.deadline_deficit))
            if not st.available:
                continue
            ch_limit, dis_limit = env.ev.power_limits(i, st.soc, drive[i], cfg.dt)
            must[i] = min(st.urgent_kw, ch_limit)
            flex_ch[i] = ch_limit - must[i]
            dis[i] = min(dis_limit, st.v2g_margin * env.ev.eta_dis / cfg.dt)
            if hasattr(env.ev_ctrl, "bidirectional_potential_state"):
                potential[i] = env.ev_ctrl.bidirectional_potential_state(st, ren_score, cvalue[i])
            else:
                potential[i] = np.clip((st.v2g_margin / cap[i]) / 0.30, 0.0, 1.0)

        deadline_norm = deadline / np.maximum(cap, 1.0)
        dis_mask = dis > 1e-9
        active_mask = np.asarray([bool(st.available) for st in states], dtype=bool) if n else np.zeros(0, dtype=bool)
        if np.any(active_mask):
            laxity = laxity[active_mask]
            soft_pressure = soft_pressure[active_mask]
        return dict(
            ev_must_ch_by_type=must, ev_flex_ch_max_by_type=flex_ch, ev_dis_max_by_type=dis,
            ev_must_ch_total=float(np.sum(must)),
            ev_flex_ch_max=float(np.sum(flex_ch)),
            ev_dis_max=float(np.sum(dis)),
            ev_deadline_pressure_mean=float(np.mean(deadline_norm)) if n else 0.0,
            ev_recoverability_pressure_mean=float(np.mean(recover_pressure)) if n else 0.0,
            ev_soft_pressure_mean=float(np.mean(soft_pressure)) if n else 0.0,
            ev_soft_pressure_max=float(np.max(soft_pressure)) if n else 0.0,
            ev_laxity_min=float(np.min(laxity)) if len(laxity) else 0.0,
            ev_laxity_mean=float(np.mean(laxity)) if len(laxity) else 0.0,
            ev_carbon_value_mean=float(np.mean(cvalue[dis_mask])) if np.any(dis_mask) else 0.0,
            ev_flexibility_mean=float(np.mean(potential[dis_mask])) if np.any(dis_mask) else (float(np.mean(potential)) if n else 0.0),
        )

    def compute(self, env: Any, t: int, hvac_power=None, signal: Any = None,
                hvac_enabled: bool = True, comfort_on: bool = True,
                hvac_min: float = 0.0, *, ev_states=None) -> GESEnvelope:
        """计算广义储能可行域：HVAC 虚拟储能、BES、EV 的充放电上限与软约束压力。

        """
        # ---- 1. 输入归一化 ----
        cfg = env.cfg
        n_b = int(cfg.n_buildings)
        if hvac_power is None:
            hvac_power = np.zeros(n_b, dtype=float)
        hp = np.asarray(hvac_power, dtype=float).reshape(-1)
        if hp.size != n_b:
            hp = np.resize(hp, n_b)
        pmax = np.maximum(np.asarray(cfg.hvac_p_max, dtype=float), 1e-6)

        # HVAC physical envelope around the neutral comfort baseline.
        # ---- 2. HVAC 虚拟储能包络 ----
        if hvac_enabled:
            try:
                tmin, tmax = env.ges.comfort_bounds(env, t)
                esoc_b = env.ges.hvac_esoc(env.temp, tmin, tmax)
                esoc_c = env.ges.cluster_mean(env, esoc_b)
                target_c = env.ges.hvac_esoc_targets(env, t, signal)
                hr_lo, hr_hi = _hvac.ratio_limits(env, t, hvac_enabled, comfort_on, hvac_min)
                p_lo = hr_lo * pmax
                p_hi = hr_hi * pmax
                hp_clip = np.clip(hp, p_lo, p_hi)
                ch = np.maximum(p_hi - hp_clip, 0.0)
                dis = np.maximum(hp_clip - p_lo, 0.0)

                # Dispatch envelope: optionally respect ESOC target/deadband so
                # the coordinator does not over-charge an already cold cluster or
                # release a cluster that is already short of thermal storage.
                if bool(cfg.ges_envelope_respect_esoc_target):
                    deadband = float(cfg.hvac_esoc_deadband)
                    for ci in range(len(esoc_c)):
                        mask = (env.cl == ci)
                        if np.sum(mask) == 0:
                            continue
                        if esoc_c[ci] >= target_c[ci] - deadband:
                            ch[mask] = 0.0
                        if esoc_c[ci] <= target_c[ci] + deadband:
                            dis[mask] = 0.0
            except Exception:
                n_cl = cfg.n_clusters if getattr(env, "use_clusters", False) else cfg.n_buildings
                esoc_c = np.zeros(n_cl, dtype=float)
                target_c = np.zeros(n_cl, dtype=float)
                ch = np.zeros(n_b, dtype=float)
                dis = np.zeros(n_b, dtype=float)
        else:
            n_cl = cfg.n_clusters if getattr(env, "use_clusters", False) else cfg.n_buildings
            esoc_c = np.zeros(n_cl, dtype=float)
            target_c = np.zeros(n_cl, dtype=float)
            ch = np.zeros(n_b, dtype=float)
            dis = np.zeros(n_b, dtype=float)

        # BES physical and recoverability envelope.
        # ---- 3. BES 充放电包络 ----
        bes_ch = min(float(cfg.bes_p_max), max((float(cfg.bes_soc_max) - float(env.soc)) /
                                              max(float(cfg.eta_ch) * float(cfg.dt), 1e-6), 0.0))
        bes_dis_phys = min(float(cfg.bes_p_max), max((float(env.soc) - float(cfg.bes_soc_min)) *
                                                     float(cfg.eta_dis) / max(float(cfg.dt), 1e-6), 0.0))
        if cfg.bes_recoverability_guard:
            floor, _, _ = _bes._bes_recoverability_limits(env, t)
            reserve = cfg.bes_peak_support_margin * cfg.ges_bes_recover_margin_frac
            bes_dis_rec = max(0., (env.soc - floor - reserve) * cfg.eta_dis / cfg.dt)
            bes_dis = min(bes_dis_phys, bes_dis_rec)
        else:
            # Raw-baseline protocol: keep hard SOC physics only.  Terminal
            # recovery remains an evaluation metric/penalty, not a hidden action
            # projector inherited from the proposed Lyapunov method.
            bes_dis = bes_dis_phys

        mu = float(getattr(signal, "mu", getattr(env, "bes_mu_bank", 0.5))) if signal is not None else float(getattr(env, "bes_mu_bank", 0.5))
        try:
            if signal is not None and not hasattr(signal, "mu"):
                tt = min(int(t), int(cfg.horizon) - 1)
                mu = float(env._grid_mu(tt, float(env.data["pv"][tt]), float(getattr(env, "wt_power", np.zeros(cfg.horizon))[tt]), 1.0))
        except Exception:
            note_failure(env, "model.physics.envelope.compute")
            pass
        bes_carbon_value = max(0.0, float(mu) - float(getattr(env, "bes_mu_bank", cfg.storage_carbon_init)))

        ch_c = self._cluster_sum(env, ch)
        dis_c = self._cluster_sum(env, dis)
        ev = self._compute_ev_envelope(env, t, mu, signal=signal, states=ev_states)
        bes_ch_pos = max(0., float(bes_ch))
        bes_dis_pos = max(0., float(bes_dis))
        return GESEnvelope(
            hvac_ch_max_by_building=ch,
            hvac_dis_max_by_building=dis,
            hvac_ch_max_by_cluster=ch_c,
            hvac_dis_max_by_cluster=dis_c,
            hvac_esoc_by_cluster=np.asarray(esoc_c, dtype=float),
            hvac_esoc_target_by_cluster=np.asarray(target_c, dtype=float),
            bes_ch_max=bes_ch_pos,
            bes_dis_max=bes_dis_pos,
            bes_carbon_value=float(bes_carbon_value),
            **ev,
        )

@dataclass
class HVACGESMetrics:
    esoc_by_building: np.ndarray
    esoc_by_cluster: np.ndarray
    esoc_mean: float
    esoc_std: float
    baseline_power: np.ndarray
    virtual_charge_power: float
    virtual_discharge_power: float
    virtual_charge_energy: float
    virtual_discharge_energy: float
    carbon_shift: float


class GeneralizedStorageMetrics:
    """Compute HVAC virtual storage and aggregate GES diagnostics."""

    def __init__(self, cfg: Any):
        self.cfg = cfg

    def comfort_bounds(self, env: Any, t: int):
        """委托 resources.hvac（聚合实现已迁出）。"""
        return _hvac.comfort_bounds(env, t)

    def hvac_esoc(self, temp: np.ndarray, tmin: np.ndarray, tmax: np.ndarray):
        """委托 resources.hvac（聚合实现已迁出）。"""
        return _hvac.hvac_esoc(self.cfg, temp, tmin, tmax)

    def cluster_mean(self, env: Any, values: np.ndarray):
        """委托 resources.hvac（聚合实现已迁出）。"""
        return _hvac.cluster_mean(env, values)

    def comfort_neutral_baseline_power(self, env: Any, t: int, tmin: np.ndarray, tmax: np.ndarray):
        """委托 resources.hvac（聚合实现已迁出）。"""
        return _hvac.comfort_neutral_baseline_power(env, t, tmin, tmax)

    def compute_hvac_metrics(self, env: Any, t: int, hvac_power: np.ndarray, mu_grid: float,
                             renewable_score: float = 0.0) -> HVACGESMetrics:
        cfg = env.cfg
        tmin, tmax = self.comfort_bounds(env, t)
        esoc_b = self.hvac_esoc(env.temp, tmin, tmax)
        esoc_c = self.cluster_mean(env, esoc_b)
        p_base = self.comfort_neutral_baseline_power(env, t, tmin, tmax)
        delta = np.asarray(hvac_power, dtype=float) - p_base
        vch_p = float(np.maximum(delta, 0.0).sum())
        vdis_p = float(np.maximum(-delta, 0.0).sum())
        vch_e = vch_p * float(cfg.dt)
        vdis_e = vdis_p * float(cfg.dt)
        # Carbon-shift is an explanatory metric: reduction of current grid-carbon
        # exposure by releasing HVAC thermal storage at high-carbon periods.  It is
        # not used as an additional reward term to avoid double-counting carbon.
        carbon_shift = vdis_e * max(float(mu_grid) - float(cfg.storage_carbon_init), 0.0)
        return HVACGESMetrics(
            esoc_by_building=esoc_b, esoc_by_cluster=esoc_c,
            esoc_mean=float(np.mean(esoc_b)), esoc_std=float(np.std(esoc_b)),
            baseline_power=p_base,
            virtual_charge_power=vch_p, virtual_discharge_power=vdis_p,
            virtual_charge_energy=vch_e, virtual_discharge_energy=vdis_e,
            carbon_shift=float(carbon_shift),
        )

    def hvac_esoc_targets(self, env: Any, t: int, signal: Any = None) -> np.ndarray:
        """Active HVAC storage target by cluster.

        The target is deliberately a *dispatch target*, not a comfort boundary.
        Low-carbon/renewable surplus hours raise the target (pre-cooling / thermal
        charging), while high-price/high-carbon/low-renewable hours lower it
        (thermal release), as long as the physical safety layer permits it.

        """
        cfg = env.cfg
        tt = int(max(0, min(int(t), int(cfg.horizon) - 1)))
        work = bool(env.data["work"][tt] > 0.5)
        prework = (6 <= tt * cfg.dt < 8)
        if prework:
            base = float(cfg.hvac_esoc_target_prework)
        elif work:
            base = float(cfg.hvac_esoc_target_work)
        else:
            base = float(cfg.hvac_esoc_target_off)

        # Electric-carbon coupling: the HVAC storage target responds to RPCD.
        if signal is not None:
            charge_score = float(getattr(signal, "charge_score", 0.0))
            discharge_score = float(getattr(signal, "discharge_score", 0.0))
            high_ren = bool(getattr(signal, "high_renewable", False))
            low_carbon = bool(getattr(signal, "low_carbon", False))
            high_carbon = bool(getattr(signal, "high_carbon", False))
            high_price = bool(getattr(signal, "high_price", False))
            low_ren = bool(getattr(signal, "low_renewable", False))
            if high_ren or low_carbon or charge_score > discharge_score + 0.10:
                base += float(cfg.hvac_esoc_target_lowcarbon_boost) * max(0.25, charge_score)
            if (high_price and high_carbon) or (low_ren and discharge_score > charge_score + 0.10):
                base -= float(cfg.hvac_esoc_target_release_drop) * max(0.35, discharge_score)

        # Respect the interior storage band used by the lower physical layer.
        if work or prework:
            lo = float(cfg.hvac_esoc_min_work) + float(cfg.coord_hvac_keepaway_margin)
            hi = float(cfg.hvac_esoc_max_work) - float(cfg.coord_hvac_keepaway_margin)
        else:
            lo = float(cfg.hvac_esoc_min_off) + float(cfg.coord_hvac_keepaway_margin)
            hi = float(cfg.hvac_esoc_max_off) - float(cfg.coord_hvac_keepaway_margin)
        n_cl = env.cfg.n_clusters if getattr(env, "use_clusters", False) else env.cfg.n_buildings
        return np.full(n_cl, float(np.clip(base, lo, hi)), dtype=float)

    def hvac_esoc_cluster(self, env: Any, t: int | None=None):
        """委托 resources.hvac（聚合实现已迁出）。"""
        return _hvac.hvac_esoc_cluster(env, t)

    def hvac_low_storage_pressure(self, env: Any, t: int, signal: Any = None) -> np.ndarray:
        """Pre-violation HVAC storage pressure used by Lyapunov q_comfort.

        Positive pressure means the building thermal SOC is below the active target;
        it therefore asks the actor/coordinator to charge HVAC storage before an
        actual comfort violation appears.
        """
        esoc_c = self.hvac_esoc_cluster(env, t)
        target = self.hvac_esoc_targets(env, t, signal)
        deadband = float(env.cfg.hvac_esoc_deadband)
        return np.maximum(target - esoc_c - deadband, 0.0)

    def state_features(self, env: Any, t: int):
        """委托 resources.hvac（聚合实现已迁出）。"""
        return _hvac.state_features(env, t)
