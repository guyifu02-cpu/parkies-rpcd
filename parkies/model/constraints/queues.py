"""Lyapunov 虚拟队列层：三类跨时段累积队列 + 四条诊断队列。

设计约定
--------
1. **核心三类**（论文 §4.3.1）:bes / ev_deadline / carbon
   它们进入奖励漂移、状态观测与协调器影子价。
2. **诊断四类**:ev_demand / grid / peak / subsidy
   只进状态与诊断量，不进漂移。
3. 每个队列的统一形式:q ← max(0, η·q + a − ε)
   其中 a 是本步"到达压力"，ε 是允许松弛。
4. **同一队列在三个消费者（状态 / 影子价 / 漂移）上使用同一套尺度**，
   尺度由 QueueSpec.norm 给出（当前先沿用 config 的 coord_*_norm）。
5. **只保留跨时段累积约束**：能在同一时刻由物理/投影直接保证的约束
   不再设虚拟队列（逐队列判定见 docs/队列职责.md）。

已删除的队列
------------
[spec:comfort] HVAC 舒适队列：
   舒适带由安全层 GSAOM 每步即时投影保证（constraints/safety.py
   project_hvac → resources/hvac._project_hvac_physical_ratio →
   comfort_ratio_bounds），执行步温度必然落在 [Tmin, Tmax] 内，
   于是"舒适违约累积"在提出方法下恒为 0；队列里剩下的 ESOC 低位压力
   已被观测里的 ESOC 特征（ges.state_features）和奖励里的瞬时 ESOC
   漂移项（reward.hvac_soc_drift_cost）覆盖。舒适影子价 qT 也不再进入
   任何排序（协调器只消费 qC / qE）。
   兼容处理：队列字段 comfort 保留为恒 0 占位数组、影子价 qT 恒为 0.0，
   以便 coordination/signals.py、framework/pure_lyap.py 和指标列 q_hvac
   继续按原样读取；占位值不参与任何更新、漂移与观测。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from parkies.model.config.protocol import queue_coefficients
from parkies.core.diagnostics import note_failure


@dataclass(frozen=True)
class QueueSpec:
    """一条虚拟队列的规格。"""

    name: str
    eta: float = 1.0      # 衰减系数
    gain: float = 1.0     # 压力增益
    eps: float = 0.0      # 允许松弛
    norm: float = 1.0     # 观测/影子价统一尺度
    core: bool = True     # 是否进入 Lyapunov 漂移


#: 论文 §4.3.1 的核心队列：只保留跨时段累积约束
#: （bes 恢复债务 / ev_deadline 服务欠账 / carbon 碳预算累计）
CORE_QUEUES = ("bes", "ev_deadline", "carbon")

#: 只进状态与诊断的四条队列
DIAG_QUEUES = ("ev_demand", "grid", "peak", "subsidy")

#: 已被硬投影保证、因而不再设虚拟队列的约束（字段保留为恒 0 占位）
REMOVED_QUEUES = ("comfort",)


#: 状态观测里各队列的归一化尺度（集中定义，避免魔数散落）
QUEUE_OBS_NORM = {
    "bes": 120.0,           # q_bes / 120
    "carbon_state": 50.0,   # 碳因子特征
    "carbon_queue": 200.0,  # 碳队列积压
    "ev_deadline": 50.0,
    "ev_demand": 100.0,
    "grid": 50.0,
    "peak": 100.0,
    "subsidy": 20.0,
}

#: 补贴诊断队列的尺度与松弛（只进状态与诊断，不进漂移）
_SUBSIDY_QUEUE_SCALE = 10.0
_SUBSIDY_QUEUE_EPS = 0.5
#: 电网诊断队列里基荷的下限，避免除以过小的基荷
_GRID_QUEUE_BASE_FLOOR = 50.0


class LyapunovQueues:
    """持有全部虚拟队列，并给出快照 / 影子价 / 观测三个只读视图。"""

    CORE = CORE_QUEUES
    DIAG = DIAG_QUEUES

    def __init__(self, cfg):
        self.cfg = cfg
        self.n_clusters = 0
        self.n_ev_types = 0
        self.reset(n_clusters=0, n_ev_types=0)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def reset(self, *, n_clusters: int, n_ev_types: int) -> None:
        """每个 episode 开始时复位全部队列。"""
        self.n_clusters = int(n_clusters)
        self.n_ev_types = int(n_ev_types)
        # comfort 队列已删除（舒适带由 GSAOM 每步投影保证）：恒 0 占位，
        # 仅供 coordination/signals.py、framework/pure_lyap.py 与指标列读取。
        self.comfort = np.zeros(self.n_clusters)
        self.bes = 0.0
        self.grid = 0.0
        self.peak = 0.0
        self.subsidy = 0.0
        self.carbon = 0.0
        if bool(self.cfg.lyapunov_enabled):
            # 碳队列的暖启动：给早期策略一点预期压力，不改变结算口径。
            self.carbon = float(self.cfg.rpcd_carbon_queue_warm_start)
        self.ev_soc = [0.0] * self.n_ev_types
        self.ev_demand = [0.0] * self.n_ev_types
        self.ev_deadline = [0.0] * self.n_ev_types

    def snapshot(self) -> Dict[str, object]:
        """步前快照，供 Lyapunov 漂移（drift 用 q(t) 而非 q(t+1)）。"""
        return {
            "bes": float(self.bes),
            "carbon": float(self.carbon),
            "grid": float(self.grid),
            "peak": float(self.peak),
            "ev_deadline": list(self.ev_deadline),
        }

    # ------------------------------------------------------------------
    # 只读视图
    # ------------------------------------------------------------------
    def shadow_prices(self) -> Dict[str, float]:
        """四类核心队列的归一化影子价格（上限 3.0），供协调器共用。"""
        cfg = self.cfg
        qC = min(float(self.carbon) / max(float(cfg.coord_qc_norm), 1.0), 3.0)
        qB = min(float(self.bes) / max(float(cfg.coord_qb_norm), 1.0), 3.0)
        qE_vals = np.asarray(self.ev_deadline, dtype=float).reshape(-1)
        qE = (min(float(np.mean(qE_vals)) / max(float(cfg.coord_qev_norm), 1.0), 3.0)
              if qE_vals.size else 0.0)
        # qT 恒为 0：舒适队列已删除（舒适带由 GSAOM 每步投影保证），该约束
        # 不再有影子价；键名保留是因为 coordination/signals.py 直接取它。
        return {"qC": qC, "qT": 0.0, "qB": qB, "qE": qE}


    def drift(self, prev, *, cfg, n_ev_types: int, ev_deadline_norm_mean: float,
              hvac_arrival, bes_pressure: float, bes_eps_eff: float,
              em: float, carbon_queue_quota: float, inflex_gb: float, bs: float,
              carbon_load) -> dict:
        """一步 Lyapunov 漂移（自 phases._phase_11 逐字迁出）。

        每项 = 上一步队列 q(t) × 本步净到达 (a − ε)，再乘 V_* 权重与资源尺度。
        核心三项与 CORE_QUEUES 一一对应；电网/峰值仅在 use_grid_queue_in_core 时计入。
        舒适漂移已删除：舒适带由安全层 GSAOM 每步即时投影保证。
        """
        drift_scale = cfg.drift_scale

        # ---- ① 舒适漂移已删除 ----
        # 舒适带由安全层 GSAOM 每步即时投影保证（constraints/safety.py），
        # 该约束不再需要虚拟队列。hvac_arrival 仅为兼容调用方保留，不参与漂移。
        dcomfort = 0.0

        # ---- ② BES 终端恢复 ----
        _bes_need = float(bes_pressure) - float(bes_eps_eff)
        dbes = cfg.V_medium * cfg.queue_drift_bes_scale * prev["bes"] * _bes_need

        # ---- ③ EV 截止服务 ----
        _qev_mean = sum(prev["ev_deadline"]) / max(n_ev_types, 1)
        _ev_eps = float(cfg.ev_deadline_queue_eps)
        dev = (cfg.V_medium * cfg.queue_drift_ev_scale
               * _qev_mean * (ev_deadline_norm_mean - _ev_eps))

        # ---- ④ 碳预算 ----
        dca = (cfg.V_slow * cfg.queue_drift_carbon_scale
               * carbon_load.drift_term(prev["carbon"], em, carbon_queue_quota))

        # ---- ⑤ 可选：电网 / 峰值 ----
        dg = 0.0
        dpeak = 0.0
        _grid_in_core = bool(cfg.use_grid_queue_in_core)
        if _grid_in_core:
            dg = cfg.V_fast * 0.1 * prev["grid"] * ((inflex_gb - max(bs, 50.0)) / max(cfg.grid_queue_norm, 1))
            dpeak = (cfg.V_fast * 0.1 * prev["peak"]
                     * (max(inflex_gb - cfg.grid_peak_ref, 0) - cfg.peak_queue_eps)
                     / max(cfg.grid_queue_norm, 1))

        # ---- 汇总：核心四项 +（可选）电网/峰值 ----
        # 碳到达量已经是每步 kg。其余压力按小时积分。
        dcomfort *= cfg.dt
        dbes *= cfg.dt
        dev *= cfg.dt
        dg *= cfg.dt
        dpeak *= cfg.dt
        _qv_core = np.array([dcomfort, dbes, dev, dca], dtype=float)
        d_coupled = float(_qv_core.sum())
        if _grid_in_core:
            d_coupled += float(dg + dpeak)

        return {"dcomfort": dcomfort, "dbes": dbes, "dev": dev, "dca": dca,
                "dg": dg, "dpeak": dpeak, "d_coupled": d_coupled,
                "drift_scale": drift_scale}


    # ------------------------------------------------------------------
    # 更新（自 phases._phase_8 逐字迁出）
    # ------------------------------------------------------------------
    def update(self, env, t: int, *, cv, be: float, em: float, carbon_sig,
               subsidy_level: float, ed: float, bs: float, hp, pv: float, wt: float,
               gb: float, ec_pt, ed_pt, cum_quota_after: float,
               carbon_quota_t: float) -> dict:
        """更新四类核心队列与四条诊断队列，并返回本步的压力中间量。

        统一形式 q ← max(0, η·q + a − ε)；返回的字段供奖励（dissat）、
        漂移（hvac_arrival / bes_pressure / ev_deadline_norm_mean 等）继续使用。
        """
        cfg = env.cfg
        # ==================== ① 碳预算队列 ====================
        # [spec:carbon] 口径 = measure_carbon(co2, quota)；队列字段 carbon；
        # 阈值字段 carbon_excess（FeasibilityThresholds）。
        em_norm = em / cfg.carbon_em_norm
        carbon_queue_quota_t = float(carbon_quota_t)
        env.cum_carbon_quota = cum_quota_after
        try:
            carbon_queue_quota_t = env.carbon_load.queue_quota_step(
                env, t, emission=float(em), settlement_quota=float(carbon_quota_t))
        except Exception:
            carbon_queue_quota_t = float(carbon_quota_t)
        if bool(cfg.lyapunov_enabled):
            _daily_margin = max(0.0, float(cfg.rpcd_carbon_queue_daily_margin))
            if _daily_margin > 1e-9:
                _remaining_steps = max(int(cfg.horizon) - int(t), 1)
                carbon_queue_quota_t = max(float(cfg.carbon_quota_min_step) * cfg.dt,
                                           float(carbon_queue_quota_t) - _daily_margin / _remaining_steps)
        self.carbon = env.carbon_load.queue_next(self.carbon, em, carbon_queue_quota_t)

        # ==================== ② BES 恢复队列 ====================
        # [spec:bes_terminal] 口径 = measure_bes_terminal(soc, cfg)（相对 bes_soc_ref）；
        # 队列字段 bes；阈值字段 bes_final_soc_dev（场景容差 BESRecoveryTolerance 优先）。
        # 日内恢复压力：gap 按容量归一，ramp 让尾段权重递增，使早期套利就受影响。
        _bes_gap_norm = (be / max(float(cfg.bes_capacity), 1.0)
                         if bool(cfg.bes_queue_capacity_norm)
                         else be / max(float(cfg.bes_queue_norm), 1.0))
        _bes_ramp = (float(cfg.bes_queue_ramp_floor)
                     + (1.0 - float(cfg.bes_queue_ramp_floor))
                     * ((t + 1.0) / max(float(cfg.horizon), 1.0)))
        _bes_pressure = float(cfg.bes_unified_queue_gain) * _bes_ramp * _bes_gap_norm
        _bes_eps_eff = float(cfg.bes_unified_queue_eps)
        decay, weight = queue_coefficients(cfg.bes_queue_decay, cfg.dt)
        self.bes = max(0.0, decay * self.bes + _bes_pressure * weight - _bes_eps_eff * weight)

        # ==================== ③ EV 截止服务队列 ====================
        # [spec:ev_service] 口径 = measure_ev_service(departure_gap)；
        # 队列字段 ev_deadline；阈值字段 ev_terminal_gap。
        _ev_states_post = env.ev_ctrl.all_states(env, t, after_step=True)
        for i, st in enumerate(_ev_states_post):
            # 主队列：只有"剩余可恢复能力不足"时才上升。
            self.ev_deadline[i] = env.ev_ctrl.deadline_queue_next(self.ev_deadline[i], st)
            # 诊断队列：EV 欠额，仅用于 dissat 惩罚项。
            ev_sr_i = ec_pt[i] * cfg.dt + 0.5 * ed_pt[i] * cfg.dt
            _arr_base = cfg.ev_queue_arrival_base * cfg.dt
            self.ev_demand[i] = max(self.ev_demand[i] - ev_sr_i + _arr_base, 0.0)
        _ev_deadline_norm_mean = env.ev_ctrl.deadline_norm_mean(_ev_states_post)
        dissat = cfg.ev_dissat_w * sum(
            0.1 * np.log(1 + max(q, 0)) for q in self.ev_demand if q > 0)

        # ==================== ④ HVAC 舒适队列（已删除）====================
        # [spec:comfort] 口径 = step_comfort_violation(temp, 工作带)；
        # 队列字段 comfort；阈值字段 comfort_violation。
        # 舒适带由安全层 GSAOM 每步即时投影保证（constraints/safety.py
        # project_hvac），该约束不再设虚拟队列：comfort 保持恒 0 占位。
        # 这里只保留瞬时的 ESOC 低位压力（仍进观测的 ESOC 特征与奖励的
        # 瞬时 ESOC 漂移项）；hvac_arrival 恒为 0，长度保持簇数口径。
        nq = cfg.n_clusters if env.use_clusters else cfg.n_buildings
        _hvac_queue_arrival = np.zeros(nq, dtype=float)
        _hvac_queue_pressure = np.zeros(nq, dtype=float)
        try:
            _hvac_queue_pressure = env.ges.hvac_low_storage_pressure(
                env, min(t + 1, cfg.horizon - 1))
        except Exception:
            _hvac_queue_pressure = np.zeros(nq, dtype=float)

        # ==================== ⑤ 诊断队列（不进漂移）====================
        subsidy_cost_total = subsidy_level * ed * cfg.dt
        self.subsidy = max(self.subsidy + subsidy_cost_total / _SUBSIDY_QUEUE_SCALE
                           - _SUBSIDY_QUEUE_EPS * cfg.dt, 0.0)
        inflex_gb = max(float(bs + hp.sum() - pv - wt), 0.0)
        _gn = max(float(cfg.grid_queue_norm), 1.0)
        self.grid = max(self.grid + inflex_gb * cfg.dt / _gn - max(bs, _GRID_QUEUE_BASE_FLOOR) * cfg.dt / _gn, 0.0)
        self.peak = max(self.peak + max(inflex_gb - cfg.grid_peak_ref, 0) * cfg.dt - cfg.peak_queue_eps * cfg.dt, 0.0)
        env.peak_grid = max(env.peak_grid, gb)

        # ==================== ⑥ EV 离站服务统计 ====================
        # 服务应在"车辆离站那一刻"结算，而不是在最后时刻对所有类型统一结算。
        ev_departure_gap_now = 0.0
        _ev_departure_flag_by_type = np.zeros(env.ev.n_types, dtype=float)
        _ev_departure_gap_by_type_step = np.zeros(env.ev.n_types, dtype=float)
        for i, st in enumerate(_ev_states_post):
            if not hasattr(env, "ev_avail"):
                continue
            avail_now = bool(env.ev_avail[i, t])
            avail_next = bool(env.ev_avail[i, t + 1]) if t + 1 < cfg.horizon else False
            if avail_now and (not avail_next):
                gap_i = max(0.0, st.target - env.soc_ev[i])
                _ev_departure_flag_by_type[i] = 1.0
                _ev_departure_gap_by_type_step[i] = float(gap_i)
                ev_departure_gap_now += gap_i
                env.ev_departure_events += 1
                try:
                    env.ev_departure_events_by_type[i] += 1
                    env.ev_departure_gap_by_type[i] += float(gap_i)
                except Exception:
                    note_failure(env, "ev_departure_events")
        env.ev_departure_gap += ev_departure_gap_now

        return {
            "hvac_arrival": _hvac_queue_arrival,
            "hvac_pressure": _hvac_queue_pressure,
            "bes_pressure": _bes_pressure,
            "bes_eps_eff": _bes_eps_eff,
            "ev_deadline_norm_mean": _ev_deadline_norm_mean,
            "ev_states_post": _ev_states_post,
            "ev_departure_flag_by_type": _ev_departure_flag_by_type,
            "ev_departure_gap_by_type_step": _ev_departure_gap_by_type_step,
            "ev_departure_gap_now": ev_departure_gap_now,
            "carbon_queue_quota": carbon_queue_quota_t,
            "em_norm": em_norm,
            "dissat": dissat,
            "inflex_gb": inflex_gb,
        }
