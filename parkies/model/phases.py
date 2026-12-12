# -*- coding: utf-8 -*-
"""ParkIESEnv.step 的阶段实现（13 个阶段，由 env.py 的 step 拆分而来）。

每个阶段是 run_step 内的嵌套函数，通过 ``nonlocal`` 直接读写 ``run_step`` 的
同名局部变量，因此与拆分前的方法体语义一致。

原 step 中的 ``locals().get("x", default)`` 动态访问已改写为
``(x if x is not _UNSET else default)``，保留"未赋值则用默认值"的原语义。

    阶段数据流（由 AST 提取，反映每个阶段写入的状态字段 StepState）：

    阶段 1  HVAC 调度（写入 17 个）
        _comfort_on, _hvac_coord_diag, _hvac_enabled, _hvac_neutral_start_used,
        _pre_bes_envlp, _q_prev, bs, carbon_sig, charge_mu, hp, hr_b, hvac_ges_metrics,
        hvac_min, mu, p_ren_surplus, pv, wt
    阶段 2  BES 动作与安全（写入 11 个）
        _bes_ch_int, _bes_dis_int, _bes_dynamic_floor, _bes_future_recover,
        _bes_required_now, _hvac_ch_int, _hvac_dis_int, _safe_mode, bc, bd, br
    阶段 3  EV 动作与协调（写入 54 个）
        _bes_required_now, _coord_diag, _coord_trim_pen, _ei, _ev_audit_action_coord_by,
        _ev_audit_action_pre_coord_by, _ev_audit_action_safe_by, _ev_audit_available_by,
        _ev_audit_deadline_def_pre_by, _ev_audit_deadline_recover_pre_by,
        _ev_audit_future_recover_pre_by, _ev_audit_laxity_pre_by,
        _ev_audit_must_charge_pre_by, _ev_audit_names, _ev_audit_need_pre_by,
        _ev_audit_ref_pre_by, _ev_audit_soc_pre_by, _ev_audit_target_pre_by,
        _ev_audit_urgent_def_pre_by, _ev_ch_coord_by, _ev_ch_safe_est_by, _ev_dis_coord_by,
        _ev_dis_safe_est_by, _ev_flex_int, _ev_v2g_int, _gsaom_bes_diag, _gsaom_diag,
        _gsaom_ev_diag, _gsaom_hvac_diag, _phase1_action_correction, _phase1_coord_to_safe,
        _phase1_correction_rate, _phase1_decoded_actor_dispatch_kw,
        _phase1_executed_dispatch_kw, _phase1_legacy_pre_coord_dispatch_kw,
        _phase1_raw_to_coord, _phase2_coord_dispatch_kw, _safe_mode, bc, bd, charge_mu, ec,
        ec_pt, ed, ed_pt, ev_avoided_emission, ev_charge_energies, ev_charge_mus, hp,
        hvac_ges_metrics, i, p_ren_surplus, soc_new, subsidy_level
    阶段 4  功率平衡与排放（写入 3 个）
        _cum_emission_before, em, gb
    阶段 5  温度动态（写入 4 个）
        Tmax0, Tmin0, cv, gta_phase
    阶段 6  储能 SOC 更新（写入 7 个）
        _bes_soc_pre_for_violation_audit, _ei, be, bes_carbon_saving, bes_terminal_dev, ee,
        i
    阶段 7  碳成本（写入 8 个）
        _cum_quota_after, carbon_obj, carbon_quota_t, carbon_synergy, cc, cc_tax, i,
        r_ev_carbon
    阶段 8  Lyapunov 虚拟队列更新（实现见 queues.py）（写入 14 个）
        _bes_eps_eff, _bes_pressure, _ev_deadline_norm_mean, _ev_departure_flag_by_type,
        _ev_departure_gap_by_type_step, _ev_states_post, _hvac_queue_arrival,
        _hvac_queue_pressure, carbon_queue_quota_t, dissat, em_norm, ev_departure_gap_now,
        inflex_gb, nq
    阶段 9  可再生能源吸收与弃电（写入 8 个）
        _ren_absorb, curtail_cost_raw, curtail_obj, ren_absorb_flex, ren_available,
        ren_curtail, ren_used_total, renewable_utilization
    阶段 10  EV 用户满意度（写入 12 个）
        _ev_ref_gap_by_type_snapshot, _ev_safety_gap_by_type_snapshot,
        _ev_target_gap_by_type_snapshot, _ev_target_post_by_type, _gsaom_report_diag,
        _gsaom_violation_diag, c_safe, c_terminal, ev_ref_gap_snapshot, i, safety_gap,
        terminal_gap
    阶段 11  Lyapunov 一步漂移（实现见 queues.py）（写入 8 个）
        d_coupled, dbes, dca, dcomfort, dev, dg, dpeak, drift_scale
    阶段 12  奖励计算（写入 18 个）
        _ei, _instant_baseline_reward, baseline_ev_action_tracking,
        baseline_ev_carbon_action_bias, baseline_ev_user_service,
        baseline_ev_v2g_service_credit, dissat, ecost, ev_asym_pen, ev_deadline_cost,
        ev_safety_every_step, ev_service_cost, grid_peak_soft, grid_ramp_soft,
        hvac_soc_drift_cost, i, recover_deficit_sum, reward
    阶段 13  阶段 13（写入 0 个）

"""
from __future__ import annotations

import numpy as np

from parkies.core.constraint_spec import (measure_bes_terminal, step_comfort_violation)
from parkies.core.diagnostics import note_failure
from parkies.model.coordination import marginal as _coord

from parkies.model.resources import bes as _bes
from parkies.model.resources import ev as _ev
from parkies.model.resources import hvac as _hvac
from parkies.model.phases_state import StepContext, StepState, _UNSET




def _phase_1(st: StepState, ctx: StepContext) -> None:
    """阶段 1：HVAC 调度。解析舒适区间/工作时段，计算 HVAC 虚拟储能的充电与释放基线，并落到各楼栋功率比例。

    """
    
    # === 1. HVAC schedule ===
    # ---- 1. 解析 HVAC 分段计划 ----
    _seg = None
    if hasattr(ctx.cfg, "hvac_schedule"):
        for _s in ctx.cfg.hvac_schedule:
            if _s[0] <= ctx.t < _s[1]: _seg = _s; break
    st._hvac_enabled = _seg[2] if _seg else True
    st._comfort_on = _seg[3] if _seg else True
    _hvac_min_sched = _seg[4] if _seg else ctx.cfg.hvac_min_ratio_work

    # HVAC actor action is a generalized-storage call, not a raw power
    # ratio.  Positive action charges virtual thermal storage around the
    # neutral comfort baseline; negative action releases it.
    # ---- 2. 工作时段与舒适温度上下限 ----
    is_work_t = ctx.data["work"][ctx.t]
    st.hvac_min = (_hvac_min_sched if _seg and hasattr(ctx.cfg, "hvac_schedule")
                else ctx.cfg.hvac_min_ratio_work + ctx.cfg.hvac_min_work_extra * is_work_t)
    _tmin = ctx.cfg.temp_min_work if is_work_t > 0.5 else ctx.cfg.temp_min_off
    _tmax = ctx.cfg.temp_max_work if is_work_t > 0.5 else ctx.cfg.temp_max_off
    if st._comfort_on:
        if ctx.cfg.thermal_chi < 0 and ctx.data["tout"][ctx.t] < _tmin[0] - ctx.cfg.hvac_free_cooling_margin:
            st.hvac_min = 0.0
        elif ctx.cfg.thermal_chi > 0 and ctx.data["tout"][ctx.t] > _tmax[0] + ctx.cfg.hvac_free_cooling_margin:
            st.hvac_min = 0.0
    st._hvac_neutral_start_used = False
    # ---- 3. 聚合资源动作：中性基线与虚拟储能充放 ----
    if bool(ctx.cfg.aggregate_resource_action):
        # Actor no longer controls individual HVAC clusters.
        # RPCD-LyDDPG starts from the comfort-neutral GES baseline, while
        # strict raw-DRL baselines start from the physical minimum ratio so
        # they do not inherit an expert comfort controller.
        # raw_aggregate 路径已删除，该分支恒为 False
        _baseline_raw_physical = False
        if _baseline_raw_physical:
            st.hr_b = _hvac._project_hvac_physical_ratio(
                ctx.env, ctx.t, np.zeros(ctx.n_buildings) + float(st.hvac_min),
                bool(st._hvac_enabled), bool(st._comfort_on), float(st.hvac_min))
        else:
            try:
                p_base0 = ctx.env.ges.comfort_neutral_baseline_power(ctx.env, ctx.t, np.asarray(_tmin), np.asarray(_tmax))
                st.hr_b = p_base0 / np.maximum(ctx.cfg.hvac_p_max, 1e-6)
                st.hr_b = _hvac._project_hvac_physical_ratio(
                    ctx.env, ctx.t, st.hr_b, bool(st._hvac_enabled), bool(st._comfort_on), float(st.hvac_min))
                st._hvac_neutral_start_used = True
            except Exception:
                st.hr_b = _hvac._project_hvac_physical_ratio(
                    ctx.env, ctx.t, np.zeros(ctx.n_buildings) + float(st.hvac_min), bool(st._hvac_enabled), bool(st._comfort_on), float(st.hvac_min))
    else:
        st.hr_b = _hvac._hvac_actor_intent_to_ratio(
            ctx.env, ctx.t, ctx.action[:ctx.n_clusters], hvac_enabled=bool(st._hvac_enabled), comfort_on=bool(st._comfort_on),
            hvac_min=float(st.hvac_min), signal=None)
    # Keep HVAC virtual storage inside a comfort interior band.
    # This preserves the GES behavior without using the whole comfort boundary.
    if bool(ctx.cfg.hvac_esoc_interior_guard) and st._hvac_enabled:
        # Use work comfort interior shortly before work starts to prevent
        # pre-cooling from creating a comfort violation at 8:00.
        _near_work = (6 <= ctx.t < 8)
        bounds_min = ctx.cfg.temp_min_work if (is_work_t > 0.5 or _near_work) else ctx.cfg.temp_min_off
        bounds_max = ctx.cfg.temp_max_work if (is_work_t > 0.5 or _near_work) else ctx.cfg.temp_max_off
        span = np.maximum(np.asarray(bounds_max) - np.asarray(bounds_min), 1e-6)
        if ctx.cfg.thermal_chi < 0:
            esoc_b = (np.asarray(bounds_max) - ctx.env.temp) / span
        else:
            esoc_b = (ctx.env.temp - np.asarray(bounds_min)) / span
        esoc_min = float(ctx.cfg.hvac_esoc_min_work if (is_work_t > 0.5 or _near_work) else ctx.cfg.hvac_esoc_min_off)
        esoc_max = float(ctx.cfg.hvac_esoc_max_work if (is_work_t > 0.5 or _near_work) else ctx.cfg.hvac_esoc_max_off)
        guard_gain = float(ctx.cfg.hvac_interior_guard_gain)
        for ci in range(ctx.n_clusters):
            mask = (ctx.env.cl == ci)
            if mask.sum() == 0:
                continue
            eavg = float(np.mean(esoc_b[mask]))
            if eavg > esoc_max:
                st.hr_b[mask] = np.minimum(st.hr_b[mask], st.hvac_min + guard_gain * max(0.0, esoc_max - esoc_min))
            elif eavg < esoc_min:
                st.hr_b[mask] = np.maximum(st.hr_b[mask], st.hvac_min + guard_gain)
    st.hp = st.hr_b * ctx.cfg.hvac_p_max
    st.bs = ctx.data["base"][:,ctx.t].sum()
    st.pv = ctx.data["pv"][ctx.t]
    st.wt = ctx.env.wt_power[ctx.t]
    st.mu = ctx.env._grid_mu(ctx.t, st.pv, st.wt, st.bs + 1)
    st.carbon_sig = ctx.env.carbon_load.signal(
        ctx.env, ctx.t, price=ctx.price, mu=st.mu, base_load=float(st.bs), hvac_load=float(st.hp.sum()),
        renewable=float(st.pv + st.wt), grid_buy=None,
        ev_must_charge=(_ev._ev_must_charge_power(ctx.env, ctx.t) if bool(ctx.cfg.ev_must_charge_in_renewable_signal) else 0.0))

    # Active HVAC-as-storage control.  The actor output is treated as
    # intent; this bounded soft layer makes HVAC respond to RPCD and ESOC queue
    # before comfort violation appears.
    st._hvac_coord_diag = {"hvac_coord_delta_kw": 0.0, "hvac_esoc_target_mean": 0.0, "hvac_esoc_mean": 0.0}
    if bool(ctx.cfg.unified_ges_coord_enabled) and not bool(ctx.cfg.aggregate_resource_action):
        st.hr_b, st._hvac_coord_diag = _hvac._apply_hvac_active_storage(
            ctx.env, ctx.t, st.hr_b, bs=float(st.bs), pv=float(st.pv), wt=float(st.wt), price=float(ctx.price), mu=float(st.mu),
            signal=st.carbon_sig, hvac_enabled=bool(st._hvac_enabled), comfort_on=bool(st._comfort_on),
            hvac_min=float(st.hvac_min))
        st.hp = st.hr_b * ctx.cfg.hvac_p_max
        st.carbon_sig = ctx.env.carbon_load.signal(
            ctx.env, ctx.t, price=ctx.price, mu=st.mu, base_load=float(st.bs), hvac_load=float(st.hp.sum()),
            renewable=float(st.pv + st.wt), grid_buy=None,
            ev_must_charge=(_ev._ev_must_charge_power(ctx.env, ctx.t) if bool(ctx.cfg.ev_must_charge_in_renewable_signal) else 0.0))

    # Save Q_t before queue updates.  Drift-plus-penalty should use current
    # queues Q_t multiplied by current violations g_t, not the already-updated
    # Q_{t+1}.
    st._q_prev = ctx.env.queues.snapshot()
    st.p_ren_surplus = max(0.0, float(st.pv + st.wt - st.bs - float(st.hp.sum())))
    # GES carbon attribution: when flexible storage absorbs otherwise-curtailed
    # PV/WT, the charged energy obtains a low carbon intensity.  This is used
    # for explainable device-level carbon metrics, not as duplicated reward.
    st.charge_mu = ctx.env.carbon_ledger.source_intensity(st.mu, renewable_surplus=st.p_ren_surplus,
                                                    renewable_score=float(getattr(st.carbon_sig, "renewable_score", 0.0)))
    st.hvac_ges_metrics = None  # computed after unified coordinator finalizes hp
    st._pre_bes_envlp = ctx.env.ges_env.compute(ctx.env, ctx.t, st.hp, signal=st.carbon_sig,
                                          hvac_enabled=bool(st._hvac_enabled), comfort_on=bool(st._comfort_on),
                                          hvac_min=float(st.hvac_min))

def _phase_2(st: StepState, ctx: StepContext) -> None:
    """阶段 2：BES 动作与安全。把动作映射为充放电功率，按 SOC/功率上下限与可恢复性约束裁剪。

    """
    
    # === 2. BES action with configurable safety ===
    # safe_mode="full": keep the old dynamic recovery floor.
    # safe_mode="lite": enforce only physical SOC bounds; terminal recovery is handled
    #                   by Q_BES / terminal penalty, leaving arbitrage flexibility.
    st._safe_mode = str(ctx.cfg.safe_mode).lower()
    if bool(ctx.cfg.aggregate_resource_action):
        # Resource-level aggregate actions in [0,1].  Actual dispatch is done
        # by marginal-value sorting; these are budgets/biases, not final power.
        st._hvac_ch_int = float(np.clip(ctx.action[0] if len(ctx.action) > 0 else 0.0, 0.0, 1.0))
        st._hvac_dis_int = float(np.clip(ctx.action[1] if len(ctx.action) > 1 else 0.0, 0.0, 1.0))
        st._bes_ch_int = float(np.clip(ctx.action[2] if len(ctx.action) > 2 else 0.0, 0.0, 1.0))
        st._bes_dis_int = float(np.clip(ctx.action[3] if len(ctx.action) > 3 else 0.0, 0.0, 1.0))
        st.br = st._bes_ch_int - st._bes_dis_int
        st.bc = 0.0
        st.bd = 0.0
    else:
        st.br = ctx.action[ctx.n_clusters] if len(ctx.action) > ctx.n_clusters else 0.0
        # BES action is also a generalized-storage call ratio.  The envelope
        # converts the dimensionless actor intent into physically recoverable kW.
        if st.br >= 0:
            st.bc = min(abs(float(st.br)) * float(st._pre_bes_envlp.bes_ch_max), float(st._pre_bes_envlp.bes_ch_max), float(ctx.cfg.bes_p_max))
            st.bd = 0.0
        else:
            st.bd = min(abs(float(st.br)) * float(st._pre_bes_envlp.bes_dis_max), float(st._pre_bes_envlp.bes_dis_max), float(ctx.cfg.bes_p_max))
            st.bc = 0.0
    # P0 electric-carbon coupling at the action layer: the BES is encouraged
    # to charge in low-carbon/renewable hours and to release previously stored
    # low-carbon electricity in high-carbon hours.  This is a soft gate; the
    # actor can still learn economic arbitrage, but high-carbon charging and
    # low-carbon-value discharging are damped.
    if bool(ctx.cfg.bes_carbon_aware_dispatch):
        try:
            _cv = max(0.0, float(st.mu) - float(ctx.env.bes_mu_bank))
            _span = max(float(getattr(st.carbon_sig, "mu_high", 0.58)) - float(getattr(st.carbon_sig, "mu_low", 0.48)), 1e-6)
            _carbon_gate = float(np.clip(_cv / _span, 0.0, 1.0))
            _dis_signal = float(getattr(st.carbon_sig, "discharge_score", 0.0))
            _ch_signal = float(getattr(st.carbon_sig, "charge_score", 0.0))
            if st.bd > 1e-9:
                _floor = float(ctx.cfg.bes_carbon_discharge_floor)
                _gate = _floor + (1.0 - _floor) * float(np.clip(0.55 * _carbon_gate + 0.45 * _dis_signal, 0.0, 1.0))
                st.bd *= _gate
            if st.bc > 1e-9 and bool(getattr(st.carbon_sig, "high_carbon", False)) and _ch_signal < _dis_signal:
                st.bc *= float(ctx.cfg.bes_high_carbon_charge_floor)
        except Exception:
            note_failure(ctx.env, "model.phases.run_step")
            pass

    st._bes_dynamic_floor = ctx.cfg.bes_soc_min
    st._bes_future_recover = 0.0
    st._bes_required_now = 0.0
    if st._safe_mode == "full":
        _bes_remaining = ctx.cfg.horizon - ctx.t - 1
        st._bes_future_recover = ctx.cfg.bes_p_max * ctx.cfg.eta_ch * max(_bes_remaining, 0) * ctx.cfg.dt
        st._bes_dynamic_floor = max(ctx.cfg.bes_soc_min, ctx.cfg.bes_soc_init - st._bes_future_recover)
        st._bes_required_now = max(0.0, (st._bes_dynamic_floor - ctx.env.soc) / (ctx.cfg.eta_ch * max(ctx.cfg.dt, 1e-6)))
        if st._bes_required_now > 0:
            st.bd = 0.0
            st.bc = max(st.bc, min(ctx.cfg.bes_p_max, st._bes_required_now))
    elif bool(ctx.cfg.bes_recoverability_lite):
        # Terminal recoverability guard for Safe-Lite: do not force the
        # battery to track SOC_ref during the day, but block actions that
        # make end-of-day recovery physically impossible.
        st._bes_dynamic_floor, st._bes_future_recover, st._bes_required_now = _bes._bes_recoverability_limits(ctx.env, ctx.t)
        if st.br < 0.0:
            _max_bd_recover = max(0.0, (ctx.env.soc - st._bes_dynamic_floor) * ctx.cfg.eta_dis / max(ctx.cfg.dt, 1e-6))
            st.bd = min(st.bd, _max_bd_recover)
        if st._bes_required_now > 1e-9:
            st.bd = 0.0
            st.bc = max(st.bc, min(ctx.cfg.bes_p_max, st._bes_required_now))

def _phase_3(st: StepState, ctx: StepContext) -> None:
    """阶段 3：EV 动作与协调。EV 可用窗口/必须充电/截止时间约束，随后进入 GES 协调与统一安全投影（raw→coord→safe 三层）。

    """
    
    # === 3. EV actions with safety gates ===
    # ---- 1. 聚合动作模式下取预算动作 ----
    if bool(ctx.cfg.aggregate_resource_action):
        ev_start = 4
        st._ev_flex_int = float(np.clip(ctx.action[4] if len(ctx.action) > 4 else 0.0, 0.0, 1.0)) if ctx.env.ev.n_types else 0.0
        st._ev_v2g_int = float(np.clip(ctx.action[5] if len(ctx.action) > 5 else 0.0, 0.0, 1.0)) if ctx.env.ev.n_types else 0.0
        ev_actions = [0.0] * ctx.env.ev.n_types
    else:
        ev_start = ctx.n_clusters + 1
        ev_actions = (ctx.action[ev_start:ev_start+ctx.env.ev.n_types]
                      if len(ctx.action) >= ev_start+ctx.env.ev.n_types
                      else [0.0]*ctx.env.ev.n_types)
    # Availability mask
    # ---- 2. EV 可用性掩码 ----
    _avail_t = (ctx.env.ev_avail[:, ctx.t]
                if hasattr(ctx.env, "ev_avail") and ctx.t < ctx.env.ev_avail.shape[1]
                else np.ones(ctx.env.ev.n_types))
    ev_actions = [act if _avail_t[st.i] else 0.0 for st.i, act in enumerate(ev_actions)]

    # Explicit EV safety projection.  In Safe-Lite mode this only enforces
    # availability, physical reserve, and final-window mild service protection.
    # It does NOT replace the economic/low-carbon scheduling policy.
    # ---- 3. 安全模式解析与原始动作分支 ----
    st._safe_mode = str(ctx.cfg.safe_mode).lower()
    if not bool(ctx.cfg.aggregate_resource_action):
        ev_actions, _ev_states_pre = ctx.env.ev_ctrl.project_actions(ctx.env, ctx.t, ev_actions, mode=st._safe_mode)
    else:
        _ev_states_pre = ctx.env.ev_ctrl.all_states(ctx.env, ctx.t)

    # EV audit: snapshot the EV hard-service quantities before
    # the GES coordinator and carbon GSAOM modify the resource actions.
    try:
        st._ev_audit_names = [str(getattr(st, "name", f"ev{st.i}")) for st.i, st in enumerate(_ev_states_pre)]
        st._ev_audit_available_by = np.asarray([1.0 if bool(getattr(st, "available", False)) else 0.0 for st in _ev_states_pre], dtype=float)
        st._ev_audit_soc_pre_by = np.asarray([float(getattr(st, "soc", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_target_pre_by = np.asarray([float(getattr(st, "target", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_ref_pre_by = np.asarray([float(getattr(st, "soc_ref", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_need_pre_by = np.asarray([float(getattr(st, "need", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_deadline_def_pre_by = np.asarray([float(getattr(st, "deadline_deficit", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_urgent_def_pre_by = np.asarray([float(getattr(st, "urgent_deficit", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_future_recover_pre_by = np.asarray([float(getattr(st, "future_recover", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_deadline_recover_pre_by = np.asarray([float(getattr(st, "deadline_recover", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_laxity_pre_by = np.asarray([float(getattr(st, "laxity", 0.0)) for st in _ev_states_pre], dtype=float)
        st._ev_audit_must_charge_pre_by = np.asarray(_ev._ev_must_charge_power_by_type(ctx.env, ctx.t), dtype=float)
    except Exception:
        _n_ev_audit = int(getattr(ctx.env.ev, "n_types", 0))
        st._ev_audit_names = [f"ev{st.i}" for st.i in range(_n_ev_audit)]
        st._ev_audit_available_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_soc_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_target_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_ref_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_need_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_deadline_def_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_urgent_def_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_future_recover_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_deadline_recover_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_laxity_pre_by = np.zeros(_n_ev_audit, dtype=float)
        st._ev_audit_must_charge_pre_by = np.zeros(_n_ev_audit, dtype=float)
    # ---- 4. EV 审计快照（协调前状态） ----
    st._ev_audit_action_pre_coord_by = np.asarray(ev_actions, dtype=float).copy()

    # Grid peak cap is a policy preference, not hard safety. Keep it only in full mode.
    if st._safe_mode == "full":
        _inflex_now = max(float(ctx.data["base"][:,ctx.t].sum() + st.hp.sum() - ctx.data["pv"][ctx.t] - ctx.env.wt_power[ctx.t]), 0.0)
        if _inflex_now > ctx.cfg.grid_peak_ref * 0.8:
            _ch_max = max(1.0 - (_inflex_now - ctx.cfg.grid_peak_ref * 0.8) / (ctx.cfg.grid_peak_ref * 0.8), 0.0)
            ev_actions = [min(act, _ch_max) if act > 0 else act for act in ev_actions]

    if bool(ctx.cfg.aggregate_resource_action):
        st.subsidy_level = 0.0
    else:
        st.subsidy_level = max(0, ctx.action[ev_start+ctx.env.ev.n_types] if len(ctx.action) > ev_start+ctx.env.ev.n_types else 0.0) * ctx.cfg.subsidy_max

    # Step EV fleet
    # In full mode, keep the old recoverability floor. In lite mode, the same service
    # requirement is represented by Q_EV_deadline and terminal penalty, so we do not
    # hard-override normal V2G/arbitrage decisions except near the final available slot.
    if st._safe_mode == "full":
        for st._ei in range(ctx.env.ev.n_types):
            _cap = ctx.env.ev.cap_by_type[st._ei]
            _ref_kwh = ctx.env.ev.ref_kwh_by_type[st._ei]
            _p_ch_max = ctx.env.ev.types[st._ei][3] * ctx.env.ev.types[st._ei][1]
            _remaining = max(0, int(np.sum(ctx.env.ev_avail[st._ei, ctx.t+1:])))
            _future_recover = _p_ch_max * ctx.env.ev.eta_ch * _remaining * ctx.cfg.dt
            # 行驶能耗口径对齐 constraints/safety.py：从当前时刻 t 起算（含 drive[t]），
            # 因为决策时刻的 SOC 尚未扣除本步行驶能耗，服务目标必须把它算进去。
            _future_drive = max(0.0, float(np.sum(ctx.env.ev_drive_by_type[st._ei, ctx.t:]))) if hasattr(ctx.env, "ev_drive_by_type") else max(0.0, float(np.sum(ctx.env.ev_drive[ctx.t:])) * _cap / max(ctx.env.ev.total_cap, 1))
            _required_energy = max(0.0, _ref_kwh + _future_drive - ctx.env.soc_ev[st._ei] - _future_recover)
            _required_action = min(1.0, _required_energy / max(ctx.env.ev.eta_ch * ctx.cfg.dt * _p_ch_max, 1e-6))
            if _required_action > 1e-6:
                ev_actions[st._ei] = max(ev_actions[st._ei], _required_action)
                ev_actions[st._ei] = max(0.0, ev_actions[st._ei])
    # Unified GES coordinator: HVAC/BES/EV share one soft allocation
    # layer.  This is the main architectural change from BES+EV-only trimming.
    # ---- 5. 协调诊断初始化 ----
    st._coord_diag = {"coord_trim_kw": 0.0, "coord_hvac_release_kw": 0.0, "coord_surplus_absorb_kw": 0.0, "coord_bes_support_kw": 0.0}
    _intent_hp_sum = float(np.sum(st.hp)); _intent_bc = float(st.bc); _intent_bd = float(st.bd)
    _intent_ev = np.asarray(ev_actions, dtype=float).copy()
    # Diagnostics: preserve the legacy pre-coordinator physical
    # dispatch vector, but do not use it as the actor-decoded action.  In
    # aggregate-resource mode, actor outputs are dimensionless budgets; the
    # actual physical kW intent must be decoded using the current GES envelope.
    _intent_ev_ch_kw, _intent_ev_dis_kw = _ev._diag_ev_action_kw(ctx.env, _intent_ev, _ev_states_pre)
    st._phase1_legacy_pre_coord_dispatch_kw = np.asarray([
        max(_intent_hp_sum - float(np.sum(st.hr_b * ctx.cfg.hvac_p_max)), 0.0),
        max(float(np.sum(st.hr_b * ctx.cfg.hvac_p_max)) - _intent_hp_sum, 0.0),
        max(_intent_bc, 0.0), max(_intent_bd, 0.0),
        max(_intent_ev_ch_kw, 0.0), max(_intent_ev_dis_kw, 0.0),
    ], dtype=float)
    try:
        if bool(ctx.cfg.aggregate_resource_action):
            st._phase1_decoded_actor_dispatch_kw = np.asarray([
                max(float((st._hvac_ch_int if st._hvac_ch_int is not _UNSET else 0.0)) * float(np.sum(getattr(st._pre_bes_envlp, "hvac_ch_max_by_building", np.zeros(0)))), 0.0),
                max(float((st._hvac_dis_int if st._hvac_dis_int is not _UNSET else 0.0)) * float(np.sum(getattr(st._pre_bes_envlp, "hvac_dis_max_by_building", np.zeros(0)))), 0.0),
                max(float((st._bes_ch_int if st._bes_ch_int is not _UNSET else 0.0)) * float(getattr(st._pre_bes_envlp, "bes_ch_max", 0.0)), 0.0),
                max(float((st._bes_dis_int if st._bes_dis_int is not _UNSET else 0.0)) * float(getattr(st._pre_bes_envlp, "bes_dis_max", 0.0)), 0.0),
                max(float((st._ev_flex_int if st._ev_flex_int is not _UNSET else 0.0)) * float(getattr(st._pre_bes_envlp, "ev_flex_ch_max", 0.0)), 0.0),
                max(float((st._ev_v2g_int if st._ev_v2g_int is not _UNSET else 0.0)) * float(getattr(st._pre_bes_envlp, "ev_dis_max", 0.0)), 0.0),
            ], dtype=float)
        else:
            st._phase1_decoded_actor_dispatch_kw = st._phase1_legacy_pre_coord_dispatch_kw.copy()
    except Exception:
        st._phase1_decoded_actor_dispatch_kw = st._phase1_legacy_pre_coord_dispatch_kw.copy()
    if bool(ctx.cfg.aggregate_resource_action):
        ctx.env._aggregate_resource_intent = {
            "hvac_ch": float((st._hvac_ch_int if st._hvac_ch_int is not _UNSET else 0.0)),
            "hvac_dis": float((st._hvac_dis_int if st._hvac_dis_int is not _UNSET else 0.0)),
            "bes_ch": float((st._bes_ch_int if st._bes_ch_int is not _UNSET else 0.0)),
            "bes_dis": float((st._bes_dis_int if st._bes_dis_int is not _UNSET else 0.0)),
            "ev_flex": float((st._ev_flex_int if st._ev_flex_int is not _UNSET else 0.0)),
            "ev_v2g": float((st._ev_v2g_int if st._ev_v2g_int is not _UNSET else 0.0)),
        }
    # 只有一个协调器：边际价值协调器（论文方法）。
    # 未启用协调时走 physical_adapter（基线直通，仅做物理限幅，不做资源间分配）。
    if bool(ctx.cfg.unified_ges_coord_enabled) and bool(ctx.cfg.marginal_ges_coord_enabled):
        st.hp, st.bc, st.bd, ev_actions, st._coord_diag = _coord.marginal_algorithm(ctx.env,
            ctx.t, float(st.bs), st.hp, float(st.pv), float(st.wt), float(st.bc), float(st.bd),
            ev_actions, bes_required_now=float(st._bes_required_now), signal=st.carbon_sig,
            hvac_enabled=bool(st._hvac_enabled), comfort_on=bool(st._comfort_on), hvac_min=float(st.hvac_min))
    else:
        st.bc, st.bd, ev_actions = _coord.physical_adapter(ctx.env, 
            ctx.t, float(st.bs), float(st.hp.sum()), float(st.pv), float(st.wt), float(st.bc), float(st.bd),
            ev_actions, bes_required_now=float(st._bes_required_now))

    # GSAOM entry point: keep the current marginal coordinator as
    # the economic allocator, then apply a minimal carbon remaining-budget
    # safety filter.  HVAC/BES/EV device guards are not rewritten here.
    st._ev_audit_action_coord_by = np.asarray(ev_actions, dtype=float).copy()
    st._ev_ch_coord_by, st._ev_dis_coord_by = _coord._estimate_ev_step_power_by_type(ctx.env, ctx.t, ev_actions, ctx.price, st.mu)
    st._phase2_coord_dispatch_kw = np.asarray([
        max(float(np.sum(st.hp)) - float(np.sum(st.hr_b * ctx.cfg.hvac_p_max)), 0.0),
        max(float(np.sum(st.hr_b * ctx.cfg.hvac_p_max)) - float(np.sum(st.hp)), 0.0),
        max(float(st.bc), 0.0), max(float(st.bd), 0.0),
        max(float(np.sum(st._ev_ch_coord_by)), 0.0), max(float(np.sum(st._ev_dis_coord_by)), 0.0),
    ], dtype=float)

    # Unified-GSAOM EV projection: enforce next-departure recoverability before
    # the carbon projection trims optional flexible charging. This prevents
    # aggregate-mode EV safety from depending only on urgent must-charge.
    try:
        ev_actions, st._gsaom_ev_diag = ctx.env.gsaom.project_ev(ctx.t, ev_actions, price=float(ctx.price), mu=float(st.mu))
        st._coord_diag.update(st._gsaom_ev_diag)
    except Exception:
        st._gsaom_ev_diag = {}

    # Unified-GSAOM BES projection: terminal-SOC recoverability is enforced
    # after the GES coordinator and before carbon trimming. The carbon projection
    # receives the updated required BES charge so it only trims optional BES charging.
    try:
        st.bc, st.bd, st._gsaom_bes_diag = ctx.env.gsaom.project_bes(ctx.t, float(st.bc), float(st.bd))
        st._coord_diag.update(st._gsaom_bes_diag)
        st._bes_required_now = max(float(st._bes_required_now), float(getattr(ctx.env, "_gsaom_bes_required_charge_kw", 0.0)))
    except Exception:
        st._gsaom_bes_diag = {}

    # Unified-GSAOM HVAC projection: make comfort/interior feasibility explicit
    # and logged as part of the unified GSAOM sequence.
    try:
        st.hp, st._gsaom_hvac_diag = ctx.env.gsaom.project_hvac(
            ctx.t, st.hp, hvac_enabled=bool(st._hvac_enabled), comfort_on=bool(st._comfort_on), hvac_min=float(st.hvac_min))
        st._coord_diag.update(st._gsaom_hvac_diag)
    except Exception:
        st._gsaom_hvac_diag = {}

    st.hp, st.bc, st.bd, ev_actions, st._gsaom_diag = ctx.env.gsaom.project_carbon(
        ctx.t, float(st.bs), st.hp, float(st.pv), float(st.wt), float(st.bc), float(st.bd),
        ev_actions, bes_required_now=float(st._bes_required_now), price=float(ctx.price), mu=float(st.mu))
    try:
        st._coord_diag.update(st._gsaom_diag)
    except Exception:
        note_failure(ctx.env, "coord_diag_merge")
    st._ev_audit_action_safe_by = np.asarray(ev_actions, dtype=float).copy()
    st._ev_ch_safe_est_by, st._ev_dis_safe_est_by = _coord._estimate_ev_step_power_by_type(ctx.env, ctx.t, ev_actions, ctx.price, st.mu)

    # Final HVAC GES metrics after coordinator/GSAOM changes hp.
    st.p_ren_surplus = max(0.0, float(st.pv + st.wt - st.bs - float(np.sum(st.hp))))
    st.hvac_ges_metrics = ctx.env.ges.compute_hvac_metrics(
        ctx.env, ctx.t, st.hp, mu_grid=st.mu, renewable_score=float(getattr(st.carbon_sig, "renewable_score", 0.0)))
    ctx.env.hvac_virtual_charge_cum += st.hvac_ges_metrics.virtual_charge_energy
    ctx.env.hvac_virtual_discharge_cum += st.hvac_ges_metrics.virtual_discharge_energy
    ctx.env.hvac_carbon_shift_cum += st.hvac_ges_metrics.carbon_shift

    st._coord_trim_pen = float(ctx.cfg.coord_trim_penalty_w) * (
        (abs(float(np.sum(st.hp)) - _intent_hp_sum) + abs(float(st.bc) - _intent_bc)
         + abs(float(st.bd) - _intent_bd)
         + float(np.sum(np.abs(np.asarray(ev_actions, dtype=float) - _intent_ev))) * 100.0)
        / max(float(ctx.cfg.grid_scale), 1.0)) ** 2

    _drive_step = (ctx.env.ev_drive_by_type[:, min(ctx.t, ctx.cfg.horizon-1)]
                   if hasattr(ctx.env, "ev_drive_by_type") else ctx.env.ev_drive[min(ctx.t, ctx.cfg.horizon-1)])
    st.soc_new, st.ec, st.ed, st.ec_pt, st.ed_pt = ctx.env.ev.step(
        ev_actions, st.subsidy_level, ctx.price,
        _drive_step, ctx.cfg.dt, st.mu)

    # Unified-GSAOM diagnostic vectors. coord_action is the output of the
    # GES marginal coordinator; executed_action is the final safe action after
    # EV/BES/HVAC/carbon GSAOM projections and the EV plant step.
    st._phase1_executed_dispatch_kw = np.asarray([
        max(float(np.sum(st.hp)) - float(np.sum(st.hr_b * ctx.cfg.hvac_p_max)), 0.0),
        max(float(np.sum(st.hr_b * ctx.cfg.hvac_p_max)) - float(np.sum(st.hp)), 0.0),
        max(float(st.bc), 0.0), max(float(st.bd), 0.0),
        max(float(st.ec), 0.0), max(float(st.ed), 0.0),
    ], dtype=float)
    st._phase2_coord_dispatch_kw = (st._phase2_coord_dispatch_kw if st._phase2_coord_dispatch_kw is not _UNSET else st._phase1_executed_dispatch_kw.copy())
    st._phase1_raw_to_coord = ctx.env._diag_l1((st._phase1_decoded_actor_dispatch_kw if st._phase1_decoded_actor_dispatch_kw is not _UNSET else np.zeros(6)), st._phase2_coord_dispatch_kw)
    st._phase1_coord_to_safe = ctx.env._diag_l1(st._phase2_coord_dispatch_kw, st._phase1_executed_dispatch_kw)
    st._phase1_action_correction = ctx.env._diag_l1((st._phase1_decoded_actor_dispatch_kw if st._phase1_decoded_actor_dispatch_kw is not _UNSET else np.zeros(6)), st._phase1_executed_dispatch_kw)
    st._phase1_correction_rate = 1.0 if st._phase1_action_correction > 1e-6 else 0.0

    # Recompute storage charging carbon intensity after BES/EV charge power is
    # known.  If renewable surplus only covers part of the charge energy, only
    # that part receives renewable carbon intensity; the rest inherits the
    # current/blended grid intensity.
    _total_storage_ch_e = max(float(st.bc + st.ec), 0.0) * float(ctx.cfg.dt)
    if _total_storage_ch_e > 1e-9:
        _ren_mu = float(ctx.cfg.renewable_carbon_intensity)
        _ren_ch_e = min(max(float(st.p_ren_surplus), 0.0) * float(ctx.cfg.dt), _total_storage_ch_e)
        _grid_ch_mu = ctx.env.carbon_ledger.source_intensity(
            st.mu, renewable_surplus=0.0,
            renewable_score=float(getattr(st.carbon_sig, "renewable_score", 0.0)))
        st.charge_mu = (_ren_mu * _ren_ch_e + _grid_ch_mu * (_total_storage_ch_e - _ren_ch_e)) / _total_storage_ch_e

    # Device-level carbon ledger for EV mobile storage.  V2G avoided emission
    # compares the current grid carbon factor with the carbon intensity of
    # electricity previously stored in the EV batteries.
    st.ev_avoided_emission = 0.0
    st.ev_charge_mus = []
    st.ev_charge_energies = []
    for st._ei in range(ctx.env.ev.n_types):
        _cap = ctx.env.ev.cap_by_type[st._ei]
        _e_old = max(float(ctx.env.soc_ev[st._ei]), 0.0)
        _e_ch = max(float(st.ec_pt[st._ei]), 0.0) * ctx.cfg.dt * ctx.env.ev.eta_ch
        _e_dis = max(float(st.ed_pt[st._ei]), 0.0) * ctx.cfg.dt
        st.ev_avoided_emission += ctx.env.carbon_ledger.avoided_emission(st.mu, ctx.env.ev_mu_bank[st._ei], _e_dis)
        if _e_ch > 1e-9:
            ctx.env.ev_mu_bank[st._ei] = ctx.env.carbon_ledger.update_storage_intensity(
                ctx.env.ev_mu_bank[st._ei], _e_old, _e_ch, st.charge_mu)
        st.ev_charge_mus.append(st.charge_mu if _e_ch > 1e-9 else np.inf)
        st.ev_charge_energies.append(_e_ch)
    try:
        _mu_low_now = float(getattr(st.carbon_sig, "mu_low", 0.5))
        _mu_high_now = float(getattr(st.carbon_sig, "mu_high", 0.6))
        _ev_low_ch_now = sum(float(e) for e, m in zip(st.ev_charge_energies, st.ev_charge_mus) if np.isfinite(m) and float(m) <= _mu_low_now)
        _ev_ch_now = sum(float(e) for e in st.ev_charge_energies)
        _ev_high_dis_now = float(np.sum(st.ed_pt) * ctx.cfg.dt) if float(st.mu) >= _mu_high_now else 0.0
        _ev_dis_now = float(np.sum(st.ed_pt) * ctx.cfg.dt)
    except Exception:
        _ev_low_ch_now = _ev_ch_now = _ev_high_dis_now = _ev_dis_now = 0.0
    ctx.env.ev_low_carbon_charge_cum += float(_ev_low_ch_now)
    ctx.env.ev_charge_energy_cum_for_ratio += float(_ev_ch_now)
    ctx.env.ev_high_carbon_discharge_cum += float(_ev_high_dis_now)
    ctx.env.ev_discharge_energy_cum_for_ratio += float(_ev_dis_now)
    ctx.env.ev_avoided_emission_cum += float(st.ev_avoided_emission)

    # Recovery debt.  V2G discharge creates a soft debt;
    # subsequent charging repays it.  The cap prevents debt from dominating
    # service/deadline queues.
    if bool(ctx.cfg.ev_v2g_recovery_debt_enabled):
        try:
            if not hasattr(ctx.env, "ev_v2g_recovery_debt") or len(ctx.env.ev_v2g_recovery_debt) != ctx.env.ev.n_types:
                ctx.env.ev_v2g_recovery_debt = [0.0] * ctx.env.ev.n_types
            decay = float(ctx.cfg.ev_v2g_recovery_debt_decay)
            cap_frac = float(ctx.cfg.ev_v2g_recovery_debt_cap_frac)
            for st._ei in range(ctx.env.ev.n_types):
                _cap = ctx.env.ev.cap_by_type[st._ei]
                _debt_cap = max(cap_frac * _cap, 1.0)
                # EV SOC energy lost by V2G is grid-side discharge
                # divided by eta_dis, not the delivered grid energy.
                _dis_e = max(float(st.ed_pt[st._ei]), 0.0) * float(ctx.cfg.dt) / max(float(ctx.env.ev.eta_dis), 1e-6)
                _ch_e = max(float(st.ec_pt[st._ei]), 0.0) * float(ctx.cfg.dt) * float(ctx.env.ev.eta_ch)
                ctx.env.ev_v2g_recovery_debt[st._ei] = float(np.clip(
                    decay * float(ctx.env.ev_v2g_recovery_debt[st._ei]) + _dis_e - _ch_e,
                    0.0, _debt_cap))
        except Exception:
            note_failure(ctx.env, "ev_v2g_debt")

def _phase_4(st: StepState, ctx: StepContext) -> None:
    """阶段 4：功率平衡与排放。按调度结果计算电网购电、机组出力与当步碳排放。"""
    
    # === 4. Power balance and emissions ===
    nl = float(st.bs + st.hp.sum() + st.bc + st.ec - st.pv - st.wt - st.bd - st.ed)
    st.gb = max(nl, 0)
    st.em = st.mu * st.gb * ctx.cfg.dt
    st._cum_emission_before = ctx.env.cum_emission
    ctx.env.cum_emission += max(st.em, 0)
    ctx.env.cum_ev_ch += st.ec * ctx.cfg.dt
    ctx.env.cum_ev_dis += st.ed * ctx.cfg.dt

def _phase_5(st: StepState, ctx: StepContext) -> None:
    """阶段 5：温度动态。按热平衡模型更新室内温度，并计算舒适度偏差。

    """
    
    # === 5. Temperature dynamics ===
    chi = ctx.cfg.thermal_chi
    ctx.env.temp = (ctx.cfg.thermal_a * ctx.env.temp
                 + (1-ctx.cfg.thermal_a)*ctx.data["tout"][ctx.t]
                 + ctx.cfg.internal_gain_b*ctx.data["internal"][:,ctx.t]
                 + chi*ctx.cfg.hvac_b*st.hp)
    is_work = ctx.data["work"][ctx.t] > 0.5
    # The lower HVAC projection already enforces physical comfort safety.
    # Use the current comfort band for violation accounting.
    if is_work:
        st.Tmin0, st.Tmax0 = ctx.cfg.temp_min_work.copy(), ctx.cfg.temp_max_work.copy()
    else:
        st.Tmin0, st.Tmax0 = ctx.cfg.temp_min_off.copy(), ctx.cfg.temp_max_off.copy()

    # GTA phase
    st.gta_phase = "normal"
    if ctx.price < 0.45:
        st.gta_phase = "precool"
    elif ctx.price > 0.95:
        st.gta_phase = "release"
    if chi < 0:
        if st.gta_phase == "precool":
            Tmin = st.Tmin0 - ctx.cfg.gta_precool_temp; Tmax = st.Tmax0
        elif st.gta_phase == "release":
            Tmin = st.Tmin0; Tmax = st.Tmax0 + ctx.cfg.gta_release_temp
        else:
            Tmin = st.Tmin0; Tmax = st.Tmax0
    else:
        if st.gta_phase == "precool":
            Tmax = st.Tmax0 + ctx.cfg.gta_precool_temp; Tmin = st.Tmin0
        elif st.gta_phase == "release":
            Tmax = st.Tmax0; Tmin = st.Tmin0 - ctx.cfg.gta_release_temp
        else:
            Tmin = st.Tmin0; Tmax = st.Tmax0
    st.cv = step_comfort_violation(ctx.env.temp, Tmin, Tmax)
    if not st._comfort_on:
        st.cv = st.cv * 0.0

def _phase_6(st: StepState, ctx: StepContext) -> None:
    """阶段 6：储能 SOC 更新。更新 BES 与 EV 的荷电状态，并做物理边界裁剪。"""
    
    # === 6. SOC updates ===
    # BES 的资源演化已迁到 resources/bes.py
    st._bes_soc_pre_for_violation_audit, st.be, st.bes_carbon_saving = _bes.step(
        ctx.env, st.bc, st.bd, st.charge_mu, st.mu)
    # BES 终端偏差（相对终端参考 bes_soc_ref）在此一次性算出，
    # 供阶段 12 的奖励惩罚与阶段 13 的指标共用同一个值、同一基准。
    # 此前两处各写一遍表达式，正是 P0-1「指标按 init、奖励按 ref」错配的根因。
    st.bes_terminal_dev = measure_bes_terminal(ctx.env.soc, ctx.cfg)
    ctx.env.soc_ev = list(st.soc_new)
    st.ee = sum(abs(ctx.env.soc_ev[st.i] - ctx.env.ev.soc_ref[st.i]) for st.i in range(ctx.env.ev.n_types)) / max(ctx.env.ev.n_types, 1)

    # Track EV SOC extremes per type
    for st._ei in range(ctx.env.ev.n_types):
        ctx.env.ev_soc_end[st._ei] = ctx.env.soc_ev[st._ei]
        ctx.env.ev_soc_min_reached[st._ei] = min(ctx.env.ev_soc_min_reached[st._ei], ctx.env.soc_ev[st._ei])

def _phase_7(st: StepState, ctx: StepContext) -> None:
    """阶段 7：碳成本。计算碳交易成本、碳税与碳守卫带来的避免排放收益。

    """
    
    # === 7. Carbon costs ===
    # Use incremental carbon trading cost.  The previous version used the
    # cumulative carbon bill at every time step and then summed it in metrics,
    # which over-weighted late-day carbon cost and distorted the RL target.
    # Carbon settlement layer: the main path uses incremental ladder trading
    # cost exactly once.  Carbon tax/synergy/green-credit are disabled unless
    # explicitly requested as extension experiments.
    if ctx.cfg.carbon_load_core:
        st.carbon_quota_t = ctx.env.carbon_load.quota_step(
            ctx.env, ctx.t, base_load=float(st.bs), hvac_load=float(st.hp.sum()),
            grid_buy=float(st.gb), emission=float(st.em))
    else:
        st.carbon_quota_t = ctx.cfg.carbon_queue_eps * ctx.cfg.carbon_em_norm
    _cum_quota_before = float(ctx.env.cum_carbon_quota)
    st._cum_quota_after = _cum_quota_before + float(st.carbon_quota_t)
    st.cc = ctx.env.carbon_load.incremental_trade_cost(
        ctx.env.carbon, st._cum_emission_before, ctx.env.cum_emission, ctx.cfg.n_buildings,
        _cum_quota_before if ctx.cfg.carbon_load_core else None,
        st._cum_quota_after if ctx.cfg.carbon_load_core else None)
    st.cc_tax = ctx.env.carbon_load.carbon_tax_cost(ctx.env.carbon, st.em)
    st.carbon_synergy = 0.0
    if (not ctx.cfg.carbon_load_core):
        st.cc_tax = ctx.env.carbon.tax_rate * st.em / 1.0
        st.carbon_synergy = ctx.cfg.carbon_synergy_w * st.cc_tax * st.cc / max(abs(st.cc) + abs(st.cc_tax), 0.01)
    st.carbon_obj = ctx.env.carbon_load.objective_carbon_cost(st.cc, st.cc_tax)

    # V2G carbon credit via green bank
    # Charge adds low-carbon electrons to green bank
    mu_ref = 0.5
    total_green_withdraw = 0.0
    # ---- ① 遍历 range(self.ev.n_types) ----
    for st.i in range(ctx.env.ev.n_types):
        low_carbon_score = max(0.0, min(1.0, (mu_ref - st.mu) / (mu_ref - 0.2 + 1e-6)))
        ctx.env.ev_green_bank[st.i] += st.ec_pt[st.i] * ctx.cfg.dt * low_carbon_score

        # Only discharge above ref SOC can count for carbon credit
        cap_i = ctx.env.ev.cap_by_type[st.i]
        ref_i = ctx.env.ev.ref_kwh_by_type[st.i]
        excess_soc = max(0.0, ctx.env.soc_ev[st.i] - ref_i - 0.05 * cap_i)
        max_credit_dis = min(st.ed_pt[st.i] * ctx.cfg.dt, excess_soc)

        # Withdraw from green bank: only green electrons
        green_withdraw = min(max_credit_dis, ctx.env.ev_green_bank[st.i])
        ctx.env.ev_green_bank[st.i] -= green_withdraw
        total_green_withdraw += green_withdraw

    st.r_ev_carbon = total_green_withdraw * ctx.cfg.ev_carbon_quota_rate * st.mu * 500.0 / 1000.0
    st.r_ev_carbon = min(st.r_ev_carbon, 0.40 * st.ed * ctx.cfg.dt)
    if ctx.cfg.carbon_load_core:
        # In the main algorithm, V2G is rewarded economically through reduced
        # grid purchase and carbon-trading settlement, not through an extra
        # duplicated green-bank credit.
        st.r_ev_carbon = 0.0

def _phase_8(st: StepState, ctx: StepContext) -> None:
    """阶段 8：Lyapunov 虚拟队列更新（实现见 queues.py）。"""
    
    _qu = ctx.env.queues.update(
        ctx.env, ctx.t, cv=st.cv, be=st.be, em=st.em, carbon_sig=st.carbon_sig,
        subsidy_level=st.subsidy_level, ed=st.ed, bs=st.bs, hp=st.hp, pv=st.pv, wt=st.wt, gb=st.gb,
        ec_pt=st.ec_pt, ed_pt=st.ed_pt, cum_quota_after=st._cum_quota_after,
        carbon_quota_t=st.carbon_quota_t)
    st._hvac_queue_arrival = _qu["hvac_arrival"]
    st._hvac_queue_pressure = _qu["hvac_pressure"]
    st._bes_pressure = _qu["bes_pressure"]
    st._bes_eps_eff = _qu["bes_eps_eff"]
    st._ev_deadline_norm_mean = _qu["ev_deadline_norm_mean"]
    st._ev_states_post = _qu["ev_states_post"]
    st._ev_departure_flag_by_type = _qu["ev_departure_flag_by_type"]
    st._ev_departure_gap_by_type_step = _qu["ev_departure_gap_by_type_step"]
    st.ev_departure_gap_now = _qu["ev_departure_gap_now"]
    st.carbon_queue_quota_t = _qu["carbon_queue_quota"]
    st.em_norm = _qu["em_norm"]
    st.dissat = _qu["dissat"]
    st.inflex_gb = _qu["inflex_gb"]
    st.nq = max(len(st._hvac_queue_arrival), 1)

def _phase_9(st: StepState, ctx: StepContext) -> None:
    """阶段 9：可再生能源吸收与弃电。统计风光实际消纳、弃电量与弃电成本。"""
    
    # === 9. Renewable absorption / curtailment ===
    # Original code already tracked PV/WT absorption.  In RPCD-LyDDPG we keep
    # renewable control in three places: state signal, teacher guidance, and a
    # single curtailment cost term.  We do NOT introduce a fifth Lyapunov queue.
    st.ren_available = float(st.pv + st.wt)
    # Load that can be directly supplied by renewables. BES/EV discharge is a
    # supply source and therefore should not increase renewable demand.
    ren_demand_total = float(st.bs + st.hp.sum() + st.bc + st.ec)
    st.ren_used_total = min(st.ren_available, ren_demand_total)
    st.ren_curtail = max(0.0, st.ren_available - ren_demand_total)
    ren_surplus_after_load = max(0.0, st.ren_available - st.bs - st.hp.sum())
    st.ren_absorb_flex = min(ren_surplus_after_load, st.bc + st.ec)
    st._ren_absorb = max(0.0, min(st.ec + st.bc, st.p_ren_surplus)) if st.p_ren_surplus > 0 else 0.0
    st.renewable_utilization = st.ren_used_total / max(st.ren_available, 1e-6)
    st.curtail_cost_raw = float(ctx.cfg.renewable_curtail_penalty) * st.ren_curtail
    st.curtail_obj = st.curtail_cost_raw / max(float(ctx.cfg.renewable_curtail_scale), 1.0)

def _phase_10(st: StepState, ctx: StepContext) -> None:
    """阶段 10：EV 用户满意度。计算终端 SOC 缺口、离站截止服务违章与对应的惩罚项。

    """
    
    # === 10. EV user satisfaction (terminal & safety) ===
    # Safety is checked every step, but service is deadline/departure based.
    # `terminal_gap` here means the current departure gap, while cumulative
    # service violation is tracked in self.ev_departure_gap.
    # ---- 1. 终端缺口与安全缺口初值 ----
    st.terminal_gap = float((st.ev_departure_gap_now if st.ev_departure_gap_now is not _UNSET else 0.0))
    st.safety_gap = 0.0
    st.ev_ref_gap_snapshot = 0.0
    st._ev_ref_gap_by_type_snapshot = np.zeros(ctx.env.ev.n_types, dtype=float)
    st._ev_target_gap_by_type_snapshot = np.zeros(ctx.env.ev.n_types, dtype=float)
    st._ev_safety_gap_by_type_snapshot = np.zeros(ctx.env.ev.n_types, dtype=float)
    st._ev_target_post_by_type = np.zeros(ctx.env.ev.n_types, dtype=float)
    # ---- 2. 逐 EV 类型统计缺口/目标/参考 ----
    # ---- ① 遍历 range(self.ev.n_types) ----
    for st.i in range(ctx.env.ev.n_types):
        _ref_kwh = ctx.env.ev.ref_kwh_by_type[st.i]
        _min_kwh = ctx.env.ev.min_kwh_by_type[st.i]
        _target_kwh = float(getattr(st._ev_states_post[st.i], "target", _ref_kwh)) if st.i < len(st._ev_states_post) else _ref_kwh
        st._ev_target_post_by_type[st.i] = _target_kwh
        st._ev_ref_gap_by_type_snapshot[st.i] = max(0.0, _ref_kwh - ctx.env.soc_ev[st.i])
        st._ev_target_gap_by_type_snapshot[st.i] = max(0.0, _target_kwh - ctx.env.soc_ev[st.i])
        st._ev_safety_gap_by_type_snapshot[st.i] = max(0.0, _min_kwh - ctx.env.soc_ev[st.i])
        st.ev_ref_gap_snapshot += st._ev_ref_gap_by_type_snapshot[st.i]
        st.safety_gap += st._ev_safety_gap_by_type_snapshot[st.i]


    # Canonical Unified-GSAOM report used by the paper-facing interface.
    # Input:  coordinated action a_t^coord, state/queue/resource summaries.
    # Output: safe action a_t^safe, violation report xi_t and correction Delta a_t.
    try:
        _gsaom_report = ctx.env.gsaom.build_report(
            (st._phase2_coord_dispatch_kw if st._phase2_coord_dispatch_kw is not _UNSET else (st._phase1_executed_dispatch_kw if st._phase1_executed_dispatch_kw is not _UNSET else np.zeros(6))),
            (st._phase1_executed_dispatch_kw if st._phase1_executed_dispatch_kw is not _UNSET else np.zeros(6)),
            coord_violation_report={},
            executed_violation_report={},
            module_reports={
                "ev": (st._gsaom_ev_diag if st._gsaom_ev_diag is not _UNSET else {}),
                "bes": (st._gsaom_bes_diag if st._gsaom_bes_diag is not _UNSET else {}),
                "hvac": (st._gsaom_hvac_diag if st._gsaom_hvac_diag is not _UNSET else {}),
                "carbon": (st._gsaom_diag if st._gsaom_diag is not _UNSET else {}),
            },
        )
        st._gsaom_report_diag = _gsaom_report.as_diag()
        st._gsaom_violation_diag = dict(getattr(_gsaom_report, "violation_report", {}))
    except Exception:
        st._gsaom_report_diag = {}
        st._gsaom_violation_diag = {}
    st.c_terminal = ctx.cfg.c_terminal
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_strict_physical_only)
            and bool(ctx.cfg.baseline_disable_ev_terminal_penalty)):
        st.c_terminal = 0.0
    st.c_safe = ctx.cfg.c_safe

def _phase_11(st: StepState, ctx: StepContext) -> None:
    """阶段 11：Lyapunov 一步漂移（实现见 queues.py）。"""
    
    _d = ctx.env.queues.drift(
        st._q_prev, cfg=ctx.cfg, n_ev_types=ctx.env.ev.n_types,
        ev_deadline_norm_mean=st._ev_deadline_norm_mean,
        hvac_arrival=st._hvac_queue_arrival,
        bes_pressure=st._bes_pressure, bes_eps_eff=st._bes_eps_eff,
        em=st.em, carbon_queue_quota=st.carbon_queue_quota_t,
        inflex_gb=st.inflex_gb, bs=st.bs, carbon_load=ctx.env.carbon_load)
    st.dcomfort, st.dbes, st.dev, st.dca = _d["dcomfort"], _d["dbes"], _d["dev"], _d["dca"]
    st.dg, st.dpeak = _d["dg"], _d["dpeak"]
    st.drift_scale = _d["drift_scale"]
    st.d_coupled = _d["d_coupled"]

def _phase_12(st: StepState, ctx: StepContext) -> None:
    """阶段 12：奖励计算。汇总电费、碳、弃电、EV 服务、舒适、队列漂移与安全修正等各项，得到当步奖励。

    """
    
    # === 12. Reward computation ===
    # ---- 1. 电费与规模归一化 ----
    st.ecost = ctx.price * st.gb * ctx.cfg.dt
    cn = st.ecost / ctx.cfg.cost_scale
    # ---- 2. 舒适违规与动作平滑惩罚 ----
    ev_price_signal = 0.0  # removed to avoid conflicting incentives
    # [spec:comfort] 舒适违反经 fn 进入目标；st.cv 由 step_comfort_violation 生成，
    # 与指标列 ComfortViolation 同源。
    fn = float(np.mean(st.cv)) / ctx.cfg.comfort_scale
    sp = ctx.cfg.action_smooth_w * float(np.mean((ctx.action[:ctx.cfg.action_dim] - ctx.env.prev_action[:min(ctx.cfg.action_dim, len(ctx.action))])**2))
    # Additional very mild BES switching regularization to reduce low-price
    # charge/discharge chattering without suppressing useful arbitrage.
    try:
        _prev_bes_a = float(ctx.env.prev_action[ctx.n_clusters])
        sp += float(ctx.cfg.bes_switch_w) * abs(float(st.br) - _prev_bes_a)
    except Exception:
        note_failure(ctx.env, "model.phases.run_step")
        pass

    # EV asymmetric penalty
    # ---- 3. EV 非对称惩罚（充放电价格差） ----
    st.ev_asym_pen = 0.0
    ev_price_w_pen = max(0.5, ctx.data["price"][min(ctx.t, ctx.cfg.horizon-1)] / ctx.cfg.ev_price_reference)
    # ---- ① 遍历 range(self.ev.n_types) ----
    for st.i in range(ctx.env.ev.n_types):
        cap_i = ctx.env.ev.cap_by_type[st.i]
        soc_r_i = ctx.env.soc_ev[st.i] / cap_i
        soc_ref_i = ctx.env.ev.types[st.i][6]
        soc_d_i = max(0, soc_ref_i - soc_r_i)
        if soc_r_i < ctx.cfg.ev_pen_critical_thr:
            st.ev_asym_pen += ev_price_w_pen * (ctx.cfg.ev_pen_critical * (ctx.cfg.ev_pen_critical_thr - soc_r_i)**2 + ctx.cfg.ev_pen_low * soc_d_i)
        elif soc_r_i < ctx.cfg.ev_pen_low_thr:
            st.ev_asym_pen += ev_price_w_pen * (ctx.cfg.ev_pen_low * (ctx.cfg.ev_pen_low_thr - soc_r_i) + 3.0 * soc_d_i)
        elif soc_r_i < ctx.cfg.ev_pen_mid_thr:
            st.ev_asym_pen += ev_price_w_pen * ctx.cfg.ev_pen_mid * soc_d_i
        else:
            st.ev_asym_pen += ev_price_w_pen * ctx.cfg.ev_pen_high * soc_d_i

    st.ev_asym_pen *= getattr(ctx.cfg, "ev_asym_pen_w", 1.0)
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_strict_physical_only)
            and bool(ctx.cfg.baseline_disable_ev_asym_pen)):
        # [spec:ev_service] EV 低 SOC 分段惩罚（状态侧服务压力，非离站缺口）。
        st.ev_asym_pen = 0.0

    # Forward-looking EV opportunity cost is active only after EV is enabled.
    # ---- 4. EV 机会成本与退化成本 ----
    opp_cost = 0.0
    if _ev._ev_enabled(ctx.env):
        remain = ctx.cfg.horizon - ctx.t
        future_i = min(ctx.t+1, ctx.cfg.horizon-1)
        future_p = np.mean(ctx.data["price"][future_i:]) if remain > 1 else ctx.data["price"][ctx.t]
        fwd_coeff = ctx.cfg.fwd_coeff_base * (1.0 + 1.0 * min(st.mu / 0.8, 1.0))
        soc_gap = max(0, ctx.env.ev.soc_ref[0] - ctx.env.soc_ev[0]) / max(ctx.env.ev.types[0][1]*ctx.env.ev.types[0][2], 1)
        fwd_base = fwd_coeff * (ctx.data["price"][ctx.t] - future_p)
        if ctx.data["price"][ctx.t] < future_p and st.ec > 0:
            opp_cost = fwd_base * st.ec * max(soc_gap, ctx.cfg.fwd_soc_gap_floor)
        elif ctx.data["price"][ctx.t] < future_p and st.ed > 0:
            opp_cost = fwd_base * (-st.ed) * 1.0
        elif ctx.data["price"][ctx.t] >= future_p and st.ed > 0:
            opp_cost = fwd_base * (-st.ed) * 1.0
        else:
            opp_cost = fwd_base * st.ec * 1.0
        opp_cost += 0.1 * max(0, 0.5 - ctx.data["price"][ctx.t]) * max(st.ed - st.ec, 0)
        opp_cost *= ctx.cfg.ev_opp_cost_w

    # GTA bonus
    # ---- 5. 全局温度预冷奖励（GTA） ----
    gta_bonus = 0.0
    if st.gta_phase == "precool":
        gta_bonus += np.maximum(st.Tmin0 - ctx.env.temp, 0).sum() * ctx.cfg.gta_precool_bonus_w * ctx.cfg.hvac_p_max.sum() / 10.0
    elif st.gta_phase == "release":
        gta_bonus += np.maximum(ctx.env.temp - st.Tmax0, 0).sum() * ctx.cfg.gta_release_credit_w * ctx.cfg.hvac_p_max.sum() / 10.0

    # EV degradation cost.  Keep this in the same normalized objective
    # scale as electricity/carbon costs; otherwise EV V2G is over-penalized
    # relative to grid energy costs.
    deg_cost_raw = (float(ctx.cfg.ev_deg_cost_dis) * st.ed * ctx.cfg.dt
                    + float(ctx.cfg.ev_deg_cost_ch) * st.ec * ctx.cfg.dt)
    deg_cost = (float(ctx.cfg.ev_deg_cost_w) * deg_cost_raw
                / max(float(ctx.cfg.cost_scale), 1.0))

    # Final objective with EV safety (every step) + recover deficit (every step) + terminal (final only).
    # For isolated ordinary baselines, EV has no additional SOC "safety
    # target" in the reward.  The only EV safety floor is the hard physical
    # SOC/action clipping enforced by the plant.  EV departure target remains
    # a post-hoc long-term constraint metric.
    # ---- 6. 基线即时奖励模式判定 ----
    _baseline_reward_mode = str(ctx.cfg.baseline_reward_mode).lower()
    st._instant_baseline_reward = (
        (not bool(ctx.cfg.lyapunov_enabled))
        and bool(ctx.cfg.baseline_strict_physical_only)
        and _baseline_reward_mode in (
            "instant_control_only", "instant", "short_horizon",
            "instant_control_with_ev_user_service", "instant_ev_service"
        )
    )
    # ---- 7. EV 安全惩罚 ----
    st.ev_safety_every_step = st.c_safe * st.safety_gap
    if st._instant_baseline_reward and bool(ctx.cfg.baseline_disable_ev_safety_reward):
        st.ev_safety_every_step = 0.0
    st.recover_deficit_sum = 0.0
    for _st in ctx.env.ev_ctrl.all_states(ctx.env, ctx.t):
        st.recover_deficit_sum += max(0.0, _st.target + _st.future_drive - _st.soc - _st.future_recover)
    ev_recover_cost = ctx.cfg.ev_recover_cost_w * st.recover_deficit_sum
    # [spec:ev_service] EV 截止队列压力项。
    st.ev_deadline_cost = ctx.cfg.ev_deadline_cost_w * sum(ctx.env.queues.ev_deadline) / max(ctx.env.ev.n_types, 1)
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_disable_reward_shaping)):
        # Strict ordinary-DRL baseline: do not train DDPG/TD3/SAC with
        # proposed queue/recoverability/deadline service shaping.  The
        # physical plant and post-hoc safety metrics are unchanged.
        ev_recover_cost = 0.0
        st.ev_deadline_cost = 0.0
        st.dissat = 0.0
    if ctx.cfg.ev_core_objective:
        # In EV-Core, the deadline queue is the service signal.  Disable
        # duplicate per-step service/recover shaping unless explicitly enabled.
        st.ev_asym_pen *= getattr(ctx.cfg, "ev_core_asym_keep", 0.0)
        opp_cost *= getattr(ctx.cfg, "ev_core_opp_keep", 0.0)
        st.dissat *= getattr(ctx.cfg, "ev_core_dissat_keep", 0.0)
        ev_recover_cost *= getattr(ctx.cfg, "ev_core_recover_keep", 0.0)

    # Light grid-interaction regularization ().  This discourages local
    # import spikes/ramp swings without turning the method into a strict
    # peak-shaving controller.  It is intentionally small compared with the
    # energy-cost and Lyapunov terms.
    _grid_scale = max(float(ctx.cfg.grid_scale), 1.0)
    st.grid_peak_soft = float(ctx.cfg.grid_peak_core_w) * (max(st.gb - float(ctx.cfg.grid_peak_soft_ref), 0.0) / _grid_scale) ** 2
    st.grid_ramp_soft = float(ctx.cfg.grid_ramp_core_w) * ((st.gb - float(getattr(ctx.env, "prev_grid_buy", 0.0))) / _grid_scale) ** 2
    st.hvac_soc_drift_cost = float(ctx.cfg.hvac_soc_drift_w) * float(np.mean(np.square((st._hvac_queue_pressure if st._hvac_queue_pressure is not _UNSET else np.zeros(1)))))

    if st._instant_baseline_reward:
        # Ordinary baselines are not goal-free: they optimize an immediate
        # HVAC-BES-EV operating objective under hard physical limits.  What
        # they do NOT receive are long-horizon target/deadline penalties,
        # terminal recovery rewards, or Lyapunov queue drifts.
        #
        # Included here:
        #   - instantaneous electricity cost;
        #   - nonnegative instantaneous carbon cost (no daily-quota credit);
        #   - current comfort-band deviation;
        #   - BES degradation/throughput cost only;
        #   - curtailment, action smoothness, and light grid regularization.
        # Excluded here:
        #   - EV deadline/terminal-gap reward;
        #   - EV SOC target/safety reward beyond physical SOC lower bound;
        #   - BES terminal SOC penalty;
        #   - carbon-quota excess penalty/credit;
        #   - Q_T/Q_BES/Q_EV/Q_C drift terms and RPCD coordinator terms.
        _carbon_price = float(ctx.cfg.carbon_market_price)
        _carbon_scale = max(float(ctx.cfg.carbon_cost_scale), 1.0)
        baseline_instant_carbon = (float(ctx.cfg.baseline_instant_carbon_w)
                                   * _carbon_price * max(float(st.em), 0.0) / 1000.0 / _carbon_scale)
        baseline_instant_comfort = (float(ctx.cfg.baseline_instant_comfort_w)
                                    * float(fn) ** 2)
        # Do not give ordinary DRL baselines a BES mid-SOC regularizer.
        # Mid-SOC tracking is an implicit long-horizon prior that can hide
        # BES terminal deviation.  Baselines only keep physical SOC bounds
        # and degradation/throughput cost; BES_FinalSOCDev is evaluated
        # post hoc.
        baseline_bes_running = 0.0

        # Conventional EV-DRL user-service objective for ordinary baselines.
        # This is deliberately a fixed, instantaneous reward term rather than
        # a Lyapunov queue/recoverability/deadline projector.  It gives DDPG,
        # TD3 and SAC a meaningful EV charging-control target: when an EV
        # fleet is plugged in and its current SOC is below the user target,
        # the baseline is penalized for remaining below that target and for
        # failing to use available charging power.  It does NOT use Q_EV,
        # future recoverability, current-window deadline deficit, or terminal
        # EV_TerminalGap.  There is also no separate EV SOC safety reward; the
        # physical SOC lower bound remains the only safety floor.
        st.baseline_ev_user_service = 0.0
        st.baseline_ev_v2g_service_credit = 0.0
        st.baseline_ev_action_tracking = 0.0
        st.baseline_ev_carbon_action_bias = 0.0
        if _baseline_reward_mode in ("instant_control_with_ev_user_service", "instant_ev_service") and _ev._ev_enabled(ctx.env):
            _svc_quad_w = float(ctx.cfg.baseline_ev_user_service_w)
            _svc_lin_w = float(ctx.cfg.baseline_ev_user_service_linear_w)
            _p_w = float(ctx.cfg.baseline_ev_user_service_power_w)
            _track_w = float(ctx.cfg.baseline_ev_action_tracking_w)
            _v2g_w = float(ctx.cfg.baseline_ev_v2g_service_w)
            _v2g_track_w = float(ctx.cfg.baseline_ev_v2g_action_tracking_w)
            _v2g_margin_frac = float(ctx.cfg.baseline_ev_v2g_surplus_margin_frac)

            # The ordinary EV-DRL baseline rule is intentionally simple and
            # current-state based:
            #   SOC < user target  -> encourage charging;
            #   SOC > user target  -> encourage V2G discharge.
            # V2G service is not gated by carbon price, carbon queue, or
            # future recoverability.  Instantaneous carbon cost is already
            # present in the global objective, so no separate EV-carbon
            # action bias is needed here.

            for st._ei in range(ctx.env.ev.n_types):
                _available = bool(getattr(ctx.env, "ev_avail", np.ones((ctx.env.ev.n_types, ctx.cfg.horizon), dtype=bool))[st._ei, ctx.t])
                if not _available:
                    continue
                _typ = ctx.env.ev.types[st._ei]
                _cap = ctx.env.ev.cap_by_type[st._ei]
                _target = ctx.env.ev.ref_kwh_by_type[st._ei]
                _p_ch_max = max(float(_typ[3]) * float(_typ[1]), 1.0)
                _p_dis_max = max(float(_typ[4]) * float(_typ[1]), 1.0)
                _actual_ch_norm = min(1.0, max(float(st.ec_pt[st._ei]), 0.0) / _p_ch_max)
                _actual_dis_norm = min(1.0, max(float(st.ed_pt[st._ei]), 0.0) / _p_dis_max)

                # Rule-equivalent instantaneous EV control target for
                # conventional DDPG/TD3/SAC baselines:
                #   SOC < user target  -> encourage charging;
                #   SOC > user target  -> encourage V2G discharging.
                # This is a fixed current-slot target, not deadline-aware
                # recoverability, not a terminal EVGap penalty, and not
                # carbon-price-gated V2G.
                _def = max(0.0, _target - float(ctx.env.soc_ev[st._ei]))
                if _def > 1e-9:
                    _def_norm = min(1.0, _def / _cap)
                    _desired_ch = min(1.0, _def / max(float(getattr(ctx.env.ev, "eta_ch", 1.0)) * float(ctx.cfg.dt) * _p_ch_max, 1e-6))
                    # Do not gate EV charging-service reward by carbon or
                    # price.  Below-target EVs are a user-service demand; the
                    # global electricity/carbon costs create the trade-off.
                    _shortfall_norm = max(0.0, _desired_ch - _actual_ch_norm)
                    st.baseline_ev_user_service += (_svc_lin_w * _def_norm
                                                 + _svc_quad_w * (_def_norm ** 2)
                                                 + _p_w * (_shortfall_norm ** 2))
                    st.baseline_ev_action_tracking += _track_w * (_shortfall_norm ** 2)

                _surplus = max(0.0, float(ctx.env.soc_ev[st._ei]) - _target - _v2g_margin_frac * _cap)
                if _surplus > 1e-9:
                    _surplus_norm = min(1.0, _surplus / max(0.10 * _cap, 1.0))
                    _desired_dis = min(1.0, _surplus_norm)
                    _dis_shortfall = max(0.0, _desired_dis - _actual_dis_norm)
                    st.baseline_ev_v2g_service_credit += _v2g_w * _surplus_norm * _actual_dis_norm
                    st.baseline_ev_action_tracking += _v2g_track_w * (_dis_shortfall ** 2)

        # [spec:carbon][spec:comfort] 碳项 st.carbon_obj 与舒适项分别经
        # measure_carbon / step_comfort_violation 的口径进入本式其余分项。
        obj = (ctx.cfg.V_medium * cn
               + st.curtail_obj
               + baseline_instant_carbon
               + baseline_instant_comfort
               + baseline_bes_running
               + st.baseline_ev_user_service
               + st.baseline_ev_action_tracking
               + st.baseline_ev_carbon_action_bias
               - st.baseline_ev_v2g_service_credit
               + sp
               + deg_cost
               + st.grid_peak_soft + st.grid_ramp_soft)
    else:
        obj = (ctx.cfg.V_medium * cn
               + st.curtail_obj
               + (st.d_coupled if ctx.env.cfg.lyapunov_enabled else 0.0) / st.drift_scale
               + ev_price_signal * getattr(ctx.cfg, 'ev_price_signal_mult', 1.0)
               + ctx.cfg.soc_instant_w * (st.be / max(ctx.cfg.soc_scale, 1))**2
               + sp + st.ev_asym_pen + opp_cost
               + (st.carbon_obj if ctx.cfg.carbon_load_core else (st.cc_tax - st.r_ev_carbon + st.carbon_synergy))
               + st.dissat + gta_bonus
               + deg_cost
               + st.ev_safety_every_step
               + ev_recover_cost
               + st.ev_deadline_cost
               + st.grid_peak_soft + st.grid_ramp_soft
               + st.hvac_soc_drift_cost
               + float((st._coord_trim_pen if st._coord_trim_pen is not _UNSET else 0.0)))

    # EV service cost: urgency-weighted every-step deficit signal
    st.ev_service_cost = 0.0
    for st._ei in range(ctx.env.ev.n_types):
        _cap = ctx.env.ev.cap_by_type[st._ei]
        _ref_kwh = ctx.env.ev.ref_kwh_by_type[st._ei]
        _deficit = max(0.0, _ref_kwh - ctx.env.soc_ev[st._ei])
        if _deficit > 0:
            _remaining_avail = max(1.0, float(np.sum(ctx.env.ev_avail[st._ei, ctx.t:])))
            _urgency = 1.0 / _remaining_avail
            # When available, penalize deficit weighted by urgency
            # When unavailable, use recover_deficit (includes future drive)
            if ctx.env.ev_avail[st._ei, ctx.t]:
                st.ev_service_cost += _deficit * _urgency * 1.0
            else:
                # Use resource-aware recover deficit from EVController.
                _st = ctx.env.ev_ctrl.state(ctx.env, ctx.t, st._ei)
                _rec_def = max(0.0, _st.target + _st.future_drive - _st.soc - _st.future_recover)
                st.ev_service_cost += _rec_def * 1.0
    st.ev_service_cost *= ctx.cfg.ev_service_cost_w
    if ((not bool(ctx.cfg.lyapunov_enabled))
            and bool(ctx.cfg.baseline_disable_reward_shaping)):
        st.ev_service_cost = 0.0
    if ctx.cfg.ev_core_objective:
        st.ev_service_cost *= getattr(ctx.cfg, "ev_core_service_keep", 0.0)
    obj += st.ev_service_cost

    # EV departure and BES terminal recovery are long-horizon service
    # conditions.  RPCD-LyDDPG handles them with Q_EV/Q_BES.  Ordinary
    # instant-control baselines do not train on these terminal penalties;
    # they are evaluated post-hoc through EV_TerminalGap/BES_FinalSOCDev.
    # [spec:ev_service] 离站缺口终端惩罚：st.terminal_gap = measure_ev_service(...)
    # [spec:bes_terminal] 终端恢复惩罚：st.bes_terminal_dev = measure_bes_terminal(...)
    if not st._instant_baseline_reward:
        obj += st.c_terminal * st.terminal_gap
        if ctx.t == ctx.cfg.horizon - 1:
            # BES 终端恢复惩罚：直接复用阶段 6 算好的 bes_terminal_dev，
            # 与阶段 13 的 BES_FinalSOCDev 同值同基准（单一真源）。
            obj += 2.0 * st.bes_terminal_dev

    # ---- 8. 输出当步奖励 ----
    st.reward = -float(obj)

def _phase_13(st: StepState, ctx: StepContext) -> dict:
    """阶段 13：记录。把本步所有中间量、动作三层（raw/coord/executed）、安全审计与队列状态写成 info 字段返回。

    """
    # === 13. Record info ===
    # ==== 1. 状态推进：动作/购电/步数 ====
    ctx.env.prev_action = ctx.action.copy()[:ctx.cfg.action_dim]
    ctx.env.prev_grid_buy = float(st.gb)
    ctx.env.t += 1

    # BES metrics
    # ==== 2. BES 终端偏差与 SOC 违规统计 ====
    bes_init = ctx.env.bes_soc_init
    bes_end = ctx.env.soc
    bes_min = ctx.env.bes_soc_min_reached
    # BES_FinalSOCDev 直接取阶段 6 的 bes_terminal_dev（相对 bes_soc_ref 度量），
    # 与奖励侧终端惩罚同值同基准：此前指标按 bes_init、惩罚按 bes_soc_ref 各算一遍，
    # 造成 P0-1 的口径错配。
    bes_deviation = st.bes_terminal_dev
    bes_soc_violation = max(0, ctx.cfg.bes_soc_min - bes_min) + max(0, bes_end - ctx.cfg.bes_soc_max)

    # EV metrics
    # ==== 3. EV 终端缺口与安全审计 ====
    ev_terminal_violation = float(ctx.env.ev_departure_gap)
    ev_departure_gap_current = float(st.terminal_gap)
    ev_safety_violation = st.safety_gap
    ev_soc_end_str = ",".join([str(round(float(x),1)) for x in ctx.env.soc_ev])
    ev_soc_min_str = ",".join([str(round(float(x),1)) for x in ctx.env.ev_soc_min_reached])

    # Extra trajectory diagnostics for paper-ready daily traces.  These do
    # not affect control or reward.
    try:
        _temp_by_cluster = ctx.env.ges.cluster_mean(ctx.env, ctx.env.temp)
        _esoc_by_cluster = st.hvac_ges_metrics.esoc_by_cluster
        _base_by_cluster = []
        for _ci in range(st.nq):
            _mask = (ctx.env.cl == _ci)
            _base_by_cluster.append(float(np.asarray(st.hvac_ges_metrics.baseline_power)[_mask].sum()) if np.sum(_mask) > 0 else 0.0)
    except Exception:
        _temp_by_cluster = np.asarray([], dtype=float)
        _esoc_by_cluster = np.asarray([], dtype=float)
        _base_by_cluster = []

    # ==== 4. info 字段组装 ====
    info = dict(
        t=ctx.t, mode="lyddpg" if ctx.env.cfg.lyapunov_enabled else "ddpg",
        price=ctx.price, pv=st.pv, wt=st.wt, tout=ctx.data["tout"][ctx.t],
        temp_mean=round(float(np.mean(ctx.env.temp)), 4),
        temp_min=round(float(np.min(ctx.env.temp)), 4),
        temp_max=round(float(np.max(ctx.env.temp)), 4),
        temp_by_cluster=','.join([f'{x:.3f}' for x in _temp_by_cluster]),
        grid_buy=st.gb, base_load=float(st.bs), hvac_total=float(st.hp.sum()),
        hvac_base_power=round(float(np.sum(st.hvac_ges_metrics.baseline_power)), 4),
        hvac_base_power_by_cluster=','.join([f'{x:.3f}' for x in _base_by_cluster]),
        bes_ch=float(st.bc), bes_dis=float(st.bd),
        ev_ch=float(st.ec), ev_dis=float(st.ed),
        ev_ch_by_type=','.join([f'{x:.1f}' for x in st.ec_pt]),
        ev_dis_by_type=','.join([f'{x:.1f}' for x in st.ed_pt]),
        # EV audit diagnostics.  These identify whether a fixed
        # terminal gap comes from actor EV_flex collapse, must-charge underestimation,
        # V2G after recoverability, or carbon-GSAOM trimming.
        EV_DepartureGapByTypeStep=ctx.env._diag_vec_str((st._ev_departure_gap_by_type_step if st._ev_departure_gap_by_type_step is not _UNSET else np.zeros(ctx.env.ev.n_types))),
        EV_DepartureGapByTypeCum=ctx.env._diag_vec_str(np.asarray(getattr(ctx.env, "ev_departure_gap_by_type", np.zeros(ctx.env.ev.n_types)), dtype=float)),
        ev_recover_deficit=round(st.recover_deficit_sum, 1),
        ev_departure_gap_current=round(ev_departure_gap_current, 1),
        ev_ref_gap_snapshot=round(st.ev_ref_gap_snapshot, 1),
        ev_deadline_cost=round(st.ev_deadline_cost, 3),
        ev_service_cost=round(st.ev_service_cost, 1),
        soc=float(ctx.env.soc), soc_ev=np.array(ctx.env.soc_ev, dtype=float, copy=True),
        soc_error=st.be, soc_ev_error=st.ee,
        ele_cost=st.ecost, carbon_cost=st.cc, peak_grid=float(ctx.env.peak_grid),
        reward=st.reward, comfort_violation=float(st.cv.sum()),
        q_soc=float(ctx.env.queues.bes), q_hvac=np.array(ctx.env.queues.comfort, dtype=float, copy=True),
        q_ev_demand=list(ctx.env.queues.ev_demand), q_ev_deadline=list(ctx.env.queues.ev_deadline), q_subsidy=float(ctx.env.queues.subsidy),
        q_carbon=float(ctx.env.queues.carbon), q_peak=float(ctx.env.queues.peak), q_grid=float(ctx.env.queues.grid),
        bes_dynamic_floor=round(float(st._bes_dynamic_floor), 3),
        bes_future_recover=round(float(st._bes_future_recover), 3),
        bes_required_charge_now=round(float(st._bes_required_now), 3),
        grid_peak_soft=round(float(st.grid_peak_soft), 6),
        grid_ramp_soft=round(float(st.grid_ramp_soft), 6),
        hvac_soc_drift_cost=round(float(st.hvac_soc_drift_cost), 6),
        coord_trim_pen=round(float((st._coord_trim_pen if st._coord_trim_pen is not _UNSET else 0.0)), 6),
        coord_trim_kw=round(float(st._coord_diag.get("coord_trim_kw", 0.0)), 3),
        coord_hvac_release_kw=round(float(st._coord_diag.get("coord_hvac_release_kw", 0.0)), 3),
        coord_surplus_absorb_kw=round(float(st._coord_diag.get("coord_surplus_absorb_kw", 0.0)), 3),
        coord_bes_support_kw=round(float(st._coord_diag.get("coord_bes_support_kw", 0.0)), 3),
        coord_queue_release_kw=round(float(st._coord_diag.get("coord_queue_release_kw", 0.0)), 3),
        ges_hvac_ch_max=round(float(st._coord_diag.get("ges_hvac_ch_max", 0.0)), 3),
        ges_hvac_dis_max=round(float(st._coord_diag.get("ges_hvac_dis_max", 0.0)), 3),
        ges_bes_ch_max=round(float(st._coord_diag.get("ges_bes_ch_max", 0.0)), 3),
        ges_bes_dis_max=round(float(st._coord_diag.get("ges_bes_dis_max", 0.0)), 3),
        ges_bes_carbon_value=round(float(st._coord_diag.get("ges_bes_carbon_value", 0.0)), 5),
        ges_ev_must_ch=round(float(st._coord_diag.get("ges_ev_must_ch", 0.0)), 3),
        ges_ev_flex_ch_max=round(float(st._coord_diag.get("ges_ev_flex_ch_max", 0.0)), 3),
        ges_ev_dis_max=round(float(st._coord_diag.get("ges_ev_dis_max", 0.0)), 3),
        ges_ev_deadline_pressure=round(float(st._coord_diag.get("ges_ev_deadline_pressure", 0.0)), 5),
        ges_ev_recoverability_pressure=round(float(st._coord_diag.get("ges_ev_recoverability_pressure", 0.0)), 6),
        ges_ev_laxity_min=round(float(st._coord_diag.get("ges_ev_laxity_min", 0.0)), 3),
        ges_ev_laxity_mean=round(float(st._coord_diag.get("ges_ev_laxity_mean", 0.0)), 3),
        ges_ev_carbon_value=round(float(st._coord_diag.get("ges_ev_carbon_value", 0.0)), 5),
        ges_ev_flexibility=round(float(st._coord_diag.get("ges_ev_flexibility", 0.0)), 5),
        ges_ev_soft_pressure=round(float(st._coord_diag.get("ges_ev_soft_pressure", 0.0)), 6),
        ges_ev_soft_pressure_max=round(float(st._coord_diag.get("ges_ev_soft_pressure_max", 0.0)), 6),
        EV_GlobalV2GBlockedByQ=int(st._coord_diag.get("EV_GlobalV2GBlockedByQ", 0)),
        EV_TypeV2GBlockedByMust=int(st._coord_diag.get("EV_TypeV2GBlockedByMust", 0)),
        EV_TypeV2GBlockedByPressure=int(st._coord_diag.get("EV_TypeV2GBlockedByPressure", 0)),
        EV_FlexBudgetUsed=round(float(st._coord_diag.get("EV_FlexBudgetUsed", 0.0)), 3),
        EV_V2GBudgetUsed=round(float(st._coord_diag.get("EV_V2GBudgetUsed", 0.0)), 3),
        EV_ActionFlexIntent=round(float(st._coord_diag.get("EV_ActionFlexIntent", 0.0)), 5),
        EV_ActionV2GIntent=round(float(st._coord_diag.get("EV_ActionV2GIntent", 0.0)), 5),
        EV_V2GOppScore=round(float(st._coord_diag.get("EV_V2GOppScore", 0.0)), 5),
        EV_V2GFutureOpp=round(float(st._coord_diag.get("EV_V2GFutureOpp", 0.0)), 5),
        EV_V2GOpportunityFloorKW=round(float(st._coord_diag.get("EV_V2GOpportunityFloorKW", 0.0)), 3),
        EV_V2GGlobalBudgetScale=round(float(st._coord_diag.get("EV_V2GGlobalBudgetScale", 1.0)), 5),
        EV_V2GRecoveryDebtKWh=round(float(st._coord_diag.get("EV_V2GRecoveryDebtKWh", 0.0)), 3),
        RawPhysicalOnly=int(st._coord_diag.get("RawPhysicalOnly", int(not bool(ctx.cfg.long_term_service_projector)))),
        LongTermProjectorActive=int(st._coord_diag.get("LongTermProjectorActive", int(bool(ctx.cfg.long_term_service_projector)))),
        EVDeadlineGuardActive=int(st._coord_diag.get("EVDeadlineGuardActive", int(bool(ctx.cfg.ev_deadline_recoverability_guard)))),
        BESRecoverabilityGuardActive=int(st._coord_diag.get("BESRecoverabilityGuardActive", int(bool(ctx.cfg.bes_recoverability_guard)))),
        HVACInteriorGuardActive=int(bool(ctx.cfg.hvac_esoc_interior_guard)),
        HVACNeutralBaselineStart=int(bool((st._hvac_neutral_start_used if st._hvac_neutral_start_used is not _UNSET else False))),
        HVACComfortProjectionDisabled=int(bool(ctx.cfg.baseline_disable_comfort_projection) and bool(ctx.cfg.baseline_strict_physical_only)),
        DirectPhysicalHVACAction=int(bool(ctx.cfg.baseline_direct_physical_hvac_action) and bool(ctx.cfg.baseline_strict_physical_only)),
        # Safety-diagnostic instrumentation.  RawToCoordCorrection
        # captures actor -> GES coordinator changes, while CoordToSafeCorrection
        # captures GES coordinator -> GSAOM carbon-guard changes.
        raw_action=ctx.env._diag_vec_str(ctx.action[:ctx.cfg.action_dim]),
        decoded_actor_action=ctx.env._diag_vec_str((st._phase1_decoded_actor_dispatch_kw if st._phase1_decoded_actor_dispatch_kw is not _UNSET else np.zeros(6))),
        legacy_pre_coord_action=ctx.env._diag_vec_str((st._phase1_legacy_pre_coord_dispatch_kw if st._phase1_legacy_pre_coord_dispatch_kw is not _UNSET else np.zeros(6))),
        coord_action=ctx.env._diag_vec_str((st._phase2_coord_dispatch_kw if st._phase2_coord_dispatch_kw is not _UNSET else (st._phase1_executed_dispatch_kw if st._phase1_executed_dispatch_kw is not _UNSET else np.zeros(6)))),
        executed_action=ctx.env._diag_vec_str((st._phase1_executed_dispatch_kw if st._phase1_executed_dispatch_kw is not _UNSET else np.zeros(6))),
        # Canonical Unified-GSAOM input/output contract for paper-facing logs.
        GSAOMInputCoordAction=str((st._gsaom_report_diag if st._gsaom_report_diag is not _UNSET else {}).get("GSAOM_CoordAction", ctx.env._diag_vec_str((st._phase2_coord_dispatch_kw if st._phase2_coord_dispatch_kw is not _UNSET else (st._phase1_executed_dispatch_kw if st._phase1_executed_dispatch_kw is not _UNSET else np.zeros(6)))))),
        GSAOMOutputSafeAction=str((st._gsaom_report_diag if st._gsaom_report_diag is not _UNSET else {}).get("GSAOM_SafeAction", ctx.env._diag_vec_str((st._phase1_executed_dispatch_kw if st._phase1_executed_dispatch_kw is not _UNSET else np.zeros(6))))),
        GSAOMDeltaAction=str((st._gsaom_report_diag if st._gsaom_report_diag is not _UNSET else {}).get("GSAOM_DeltaAction", "")),
        # Inverse map support: capacities used to convert physical
        # GSAOM actions back to actor-space budget targets.
        GSAOMActorCapacityVector=ctx.env._diag_vec_str(np.asarray([
            float(st._coord_diag.get("ges_hvac_ch_max", 0.0)),
            float(st._coord_diag.get("ges_hvac_dis_max", 0.0)),
            float(st._coord_diag.get("ges_bes_ch_max", 0.0)),
            float(st._coord_diag.get("ges_bes_dis_max", 0.0)),
            float(st._coord_diag.get("ges_ev_flex_ch_max", 0.0)),
            float(st._coord_diag.get("ges_ev_dis_max", 0.0)),
        ], dtype=float)),
        GSAOMCorrectionMagnitude=round(float((st._gsaom_report_diag if st._gsaom_report_diag is not _UNSET else {}).get("GSAOM_CorrectionMagnitude", (st._phase1_coord_to_safe if st._phase1_coord_to_safe is not _UNSET else 0.0))), 6),
        GSAOMCoordFinalViolationFOM=round(float((st._gsaom_violation_diag if st._gsaom_violation_diag is not _UNSET else {}).get("CoordFinalViolationFOM", 0.0)), 8),
        GSAOMExecutedFinalViolationFOM=round(float((st._gsaom_violation_diag if st._gsaom_violation_diag is not _UNSET else {}).get("ExecutedFinalViolationFOM", 0.0)), 8),
        GSAOMCoordPathViolationFOM=round(float((st._gsaom_violation_diag if st._gsaom_violation_diag is not _UNSET else {}).get("CoordPathViolationFOM", 0.0)), 8),
        GSAOMExecutedPathViolationFOM=round(float((st._gsaom_violation_diag if st._gsaom_violation_diag is not _UNSET else {}).get("ExecutedPathViolationFOM", 0.0)), 8),
        GSAOMCoordFinalActiveConstraintFlags=str((st._gsaom_violation_diag if st._gsaom_violation_diag is not _UNSET else {}).get("CoordFinalActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")),
        GSAOMExecutedFinalActiveConstraintFlags=str((st._gsaom_violation_diag if st._gsaom_violation_diag is not _UNSET else {}).get("ExecutedFinalActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")),
        GSAOMActiveConstraintFlags=str((st._gsaom_report_diag if st._gsaom_report_diag is not _UNSET else {}).get("GSAOM_ActiveConstraintFlags", "comfort=0;bes=0;ev=0;carbon=0")),
        RawToCoordCorrection=round(float((st._phase1_raw_to_coord if st._phase1_raw_to_coord is not _UNSET else 0.0)), 6),
        CoordToSafeCorrection=round(float((st._phase1_coord_to_safe if st._phase1_coord_to_safe is not _UNSET else 0.0)), 6),
        ActionCorrectionMagnitude=round(float((st._phase1_action_correction if st._phase1_action_correction is not _UNSET else 0.0)), 6),
        SafetyProjectionDistance=round(float((st._phase1_coord_to_safe if st._phase1_coord_to_safe is not _UNSET else 0.0)), 6),
        CorrectionRate=round(float((st._phase1_correction_rate if st._phase1_correction_rate is not _UNSET else 0.0)), 6),
        GSAOMActive=int(st._coord_diag.get("GSAOMActive", 0)),
        GSAOMCarbonGuardActive=int(st._coord_diag.get("GSAOMCarbonGuardActive", 0)),
        GSAOMCarbonGuardTriggered=int(st._coord_diag.get("GSAOMCarbonGuardTriggered", 0)),
        CarbonGuardAllowedEmission=round(float(st._coord_diag.get("CarbonGuardAllowedEmission", 0.0)), 6),
        CarbonGuardPredEmissionBefore=round(float(st._coord_diag.get("CarbonGuardPredEmissionBefore", 0.0)), 6),
        CarbonGuardPredEmissionAfter=round(float(st._coord_diag.get("CarbonGuardPredEmissionAfter", 0.0)), 6),
        CarbonGuardEmissionReduction=round(float(st._coord_diag.get("CarbonGuardEmissionReduction", 0.0)), 6),
        CarbonGuardGridReductionKW=round(float(st._coord_diag.get("CarbonGuardGridReductionKW", 0.0)), 6),
        CarbonGuardEVFlexTrimKW=round(float(st._coord_diag.get("CarbonGuardEVFlexTrimKW", 0.0)), 6),
        CarbonGuardBESChargeTrimKW=round(float(st._coord_diag.get("CarbonGuardBESChargeTrimKW", 0.0)), 6),
        CarbonGuardResidualExcessKW=round(float(st._coord_diag.get("CarbonGuardResidualExcessKW", 0.0)), 6),
        CarbonGuardMode=str(st._coord_diag.get("CarbonGuardMode", "inactive")),
        CarbonGuardPathStrict=int(st._coord_diag.get("CarbonGuardPathStrict", 0)),
        # EV next-departure GSAOM diagnostics.
        GSAOMEVGuardActive=int(st._coord_diag.get("GSAOMEVGuardActive", 0)),
        GSAOMEVGuardTriggered=int(st._coord_diag.get("GSAOMEVGuardTriggered", 0)),
        EVGuardChargeAddKW=round(float(st._coord_diag.get("EVGuardChargeAddKW", 0.0)), 6),
        EVGuardDischargeTrimKW=round(float(st._coord_diag.get("EVGuardDischargeTrimKW", 0.0)), 6),
        EVGuardRequiredChargeKWByType=str(st._coord_diag.get("EVGuardRequiredChargeKWByType", "")),
        EVGuardRecoverMarginKWhByType=str(st._coord_diag.get("EVGuardRecoverMarginKWhByType", "")),
        EVGuardTriggeredByType=str(st._coord_diag.get("EVGuardTriggeredByType", "")),
        EVGuardDepartureSlotByType=str(st._coord_diag.get("EVGuardDepartureSlotByType", "")),
        EVGuardActionBeforeByType=str(st._coord_diag.get("EVGuardActionBeforeByType", "")),
        EVGuardActionAfterByType=str(st._coord_diag.get("EVGuardActionAfterByType", "")),
        # Unified device-side GSAOM diagnostics: BES + HVAC.
        GSAOMBESGuardActive=int(st._coord_diag.get("GSAOMBESGuardActive", 0)),
        GSAOMBESGuardTriggered=int(st._coord_diag.get("GSAOMBESGuardTriggered", 0)),
        BESGuardSocBefore=round(float(st._coord_diag.get("BESGuardSocBefore", 0.0)), 6),
        BESGuardSocAfterBefore=round(float(st._coord_diag.get("BESGuardSocAfterBefore", 0.0)), 6),
        BESGuardSocAfterAfter=round(float(st._coord_diag.get("BESGuardSocAfterAfter", 0.0)), 6),
        BESGuardRecoverableLower=round(float(st._coord_diag.get("BESGuardRecoverableLower", 0.0)), 6),
        BESGuardRecoverableUpper=round(float(st._coord_diag.get("BESGuardRecoverableUpper", 0.0)), 6),
        BESGuardFutureChargeKWh=round(float(st._coord_diag.get("BESGuardFutureChargeKWh", 0.0)), 6),
        BESGuardFutureDischargeKWh=round(float(st._coord_diag.get("BESGuardFutureDischargeKWh", 0.0)), 6),
        BESGuardRequiredChargeKW=round(float(st._coord_diag.get("BESGuardRequiredChargeKW", 0.0)), 6),
        BESGuardRequiredDischargeKW=round(float(st._coord_diag.get("BESGuardRequiredDischargeKW", 0.0)), 6),
        BESGuardChargeAddKW=round(float(st._coord_diag.get("BESGuardChargeAddKW", 0.0)), 6),
        BESGuardChargeTrimKW=round(float(st._coord_diag.get("BESGuardChargeTrimKW", 0.0)), 6),
        BESGuardDischargeAddKW=round(float(st._coord_diag.get("BESGuardDischargeAddKW", 0.0)), 6),
        BESGuardDischargeTrimKW=round(float(st._coord_diag.get("BESGuardDischargeTrimKW", 0.0)), 6),
        GSAOMHVACGuardActive=int(st._coord_diag.get("GSAOMHVACGuardActive", 0)),
        GSAOMHVACGuardTriggered=int(st._coord_diag.get("GSAOMHVACGuardTriggered", 0)),
        HVACGuardCorrectionKW=round(float(st._coord_diag.get("HVACGuardCorrectionKW", 0.0)), 6),
        HVACGuardPowerBeforeKW=round(float(st._coord_diag.get("HVACGuardPowerBeforeKW", 0.0)), 6),
        HVACGuardPowerAfterKW=round(float(st._coord_diag.get("HVACGuardPowerAfterKW", 0.0)), 6),
        HVACGuardESOCMin=round(float(st._coord_diag.get("HVACGuardESOCMin", 0.0)), 6),
        HVACGuardESOCMax=round(float(st._coord_diag.get("HVACGuardESOCMax", 0.0)), 6),
        HVACGuardESOCMean=round(float(st._coord_diag.get("HVACGuardESOCMean", 0.0)), 6),
        BaselineInstantReward=int(bool((st._instant_baseline_reward if st._instant_baseline_reward is not _UNSET else False))),
        BaselineRewardMode=str(ctx.cfg.baseline_reward_mode),
        EVUserServiceCost=round(float((st.baseline_ev_user_service if st.baseline_ev_user_service is not _UNSET else 0.0)), 6),
        EVUserServiceActive=int(abs(float((st.baseline_ev_user_service if st.baseline_ev_user_service is not _UNSET else 0.0))) > 1e-12),
        EVV2GServiceCredit=round(float((st.baseline_ev_v2g_service_credit if st.baseline_ev_v2g_service_credit is not _UNSET else 0.0)), 6),
        EVV2GServiceActive=int(abs(float((st.baseline_ev_v2g_service_credit if st.baseline_ev_v2g_service_credit is not _UNSET else 0.0))) > 1e-12),
        EVActionTrackingCost=round(float((st.baseline_ev_action_tracking if st.baseline_ev_action_tracking is not _UNSET else 0.0)), 6),
        EVCarbonActionBias=round(float((st.baseline_ev_carbon_action_bias if st.baseline_ev_carbon_action_bias is not _UNSET else 0.0)), 6),
        EVTerminalPenaltyActive=int((not bool((st._instant_baseline_reward if st._instant_baseline_reward is not _UNSET else False))) and float(st.c_terminal) > 1e-12),
        EVSafetyRewardActive=int(abs(float(st.ev_safety_every_step)) > 1e-12),
        BESTerminalPenaltyActive=int((not bool((st._instant_baseline_reward if st._instant_baseline_reward is not _UNSET else False))) and ctx.t == ctx.cfg.horizon - 1),
        EVAsymPenaltyActive=int(abs(float(st.ev_asym_pen)) > 1e-12),
        LongTermProjectionEnergy=round(float(st._coord_diag.get("LongTermProjectionEnergy", 0.0)), 3),
        ActionProjectionEnergy=round(float(st._coord_diag.get("ActionProjectionEnergy", 0.0)), 3),
        mv_candidate_count=int(st._coord_diag.get("mv_candidate_count", 0)),
        mv_charge_kw=round(float(st._coord_diag.get("mv_charge_kw", 0.0)), 3),
        mv_discharge_kw=round(float(st._coord_diag.get("mv_discharge_kw", 0.0)), 3),
        ev_need_by_type=','.join([f'{getattr(st, "need", st.service_deficit):.1f}' for st in st._ev_states_post]),
        ev_future_recover_by_type=','.join([f'{getattr(st, "future_recover", 0.0):.1f}' for st in st._ev_states_post]),
        ev_deadline_recover_by_type=','.join([f'{getattr(st, "deadline_recover", getattr(st, "future_recover", 0.0)):.1f}' for st in st._ev_states_post]),
        ev_laxity_by_type=','.join([f'{getattr(st, "laxity", 0.0):.1f}' for st in st._ev_states_post]),
        ev_laxity_norm_by_type=','.join([f'{getattr(st, "laxity_norm", 0.0):.5f}' for st in st._ev_states_post]),
        ev_recoverability_pressure_by_type=','.join([f'{getattr(st, "recoverability_pressure", 0.0):.6f}' for st in st._ev_states_post]),
        ev_deadline_deficit_by_type=','.join([f'{getattr(st, "deadline_deficit", 0.0):.1f}' for st in st._ev_states_post]),
        coord_ev_v2g_kw=round(float(st._coord_diag.get("coord_ev_v2g_kw", 0.0)), 3),
        coord_ev_charge_kw=round(float(st._coord_diag.get("coord_ev_charge_kw", 0.0)), 3),
        hvac_coord_delta_kw=round(float(st._hvac_coord_diag.get("hvac_coord_delta_kw", 0.0)), 3),
        hvac_esoc_target_mean=round(float(st._hvac_coord_diag.get("hvac_esoc_target_mean", 0.0)), 4),
        hvac_esoc_queue_pressure=','.join([f'{x:.4f}' for x in (st._hvac_queue_pressure if st._hvac_queue_pressure is not _UNSET else np.zeros(0))]),
        bes_queue_pressure=round(float((st._bes_pressure if st._bes_pressure is not _UNSET else 0.0)), 6),
        cum_emission=ctx.env.cum_emission, mu_grid=st.mu,
        carbon_tax=st.cc_tax,
        d_coupled=st.d_coupled,
        d_components=np.array([st.dcomfort,st.dbes,st.dev,st.dca,st.dg,st.dpeak],dtype=np.float32),  # first four are main Lyapunov queues
        r_ev_carbon=st.r_ev_carbon, dissat_cost=st.dissat,
        # BES metrics
        bes_init=bes_init, bes_end=bes_end, bes_min=bes_min,
        bes_deviation=bes_deviation, bes_soc_violation=bes_soc_violation,
        bes_charge_total=float(st.bc), bes_discharge_total=float(st.bd),
        # EV metrics
        ev_terminal_violation=ev_terminal_violation,
        ev_safety_violation=ev_safety_violation,
        ev_soc_end=ev_soc_end_str,
        ev_soc_min=ev_soc_min_str,
        ev_green_bank=",".join([f"{x:.1f}" for x in ctx.env.ev_green_bank]),
        # Renewable
        ren_absorb=st._ren_absorb,
        p_ren_surplus=st.p_ren_surplus,
        ren_available=round(st.ren_available, 1),
        ren_used_total=round(st.ren_used_total, 1),
        ren_curtail=round(st.ren_curtail, 1),
        ren_absorb_flex=round(st.ren_absorb_flex, 1),
        renewable_utilization=round(float(st.renewable_utilization), 4),
        curtail_cost=round(float(st.curtail_cost_raw), 4),
        curtail_obj=round(float(st.curtail_obj), 4),
        # GES/HVAC virtual-storage metrics
        hvac_esoc_mean=round(float(st.hvac_ges_metrics.esoc_mean), 4),
        hvac_esoc_std=round(float(st.hvac_ges_metrics.esoc_std), 4),
        hvac_esoc_by_cluster=','.join([f'{x:.3f}' for x in _esoc_by_cluster]),
        hvac_virtual_charge=round(float(st.hvac_ges_metrics.virtual_charge_energy), 4),
        hvac_virtual_discharge=round(float(st.hvac_ges_metrics.virtual_discharge_energy), 4),
        hvac_virtual_charge_cum=round(float(ctx.env.hvac_virtual_charge_cum), 4),
        hvac_virtual_discharge_cum=round(float(ctx.env.hvac_virtual_discharge_cum), 4),
        hvac_carbon_shift=round(float(st.hvac_ges_metrics.carbon_shift), 4),
        hvac_carbon_shift_cum=round(float(ctx.env.hvac_carbon_shift_cum), 4),
        # Storage carbon ledger metrics
        bes_mu_bank=round(ctx.env.bes_mu_bank, 3),
        ev_mu_bank=','.join([f"{x:.3f}" for x in ctx.env.ev_mu_bank]),
        bes_carbon_saving=round(st.bes_carbon_saving, 4),
        bes_avoided_emission_cum=round(float(ctx.env.bes_avoided_emission_cum), 4),
        ev_avoided_emission=round(float(st.ev_avoided_emission), 4),
        ev_avoided_emission_cum=round(float(ctx.env.ev_avoided_emission_cum), 4),
        ev_carbon_aware_charge_ratio=round(float(ctx.env.carbon_ledger.carbon_aware_charge_ratio(
            st.ev_charge_energies, st.ev_charge_mus, getattr(st.carbon_sig, "mu_low", 0.5))), 4),
        ev_low_carbon_charge_ratio=round(float(ctx.env.ev_low_carbon_charge_cum / max(ctx.env.ev_charge_energy_cum_for_ratio, 1e-9)), 4),
        ev_high_carbon_discharge_ratio=round(float(ctx.env.ev_high_carbon_discharge_cum / max(ctx.env.ev_discharge_energy_cum_for_ratio, 1e-9)), 4),
        ev_low_carbon_charge_cum=round(float(ctx.env.ev_low_carbon_charge_cum), 4),
        ev_high_carbon_discharge_cum=round(float(ctx.env.ev_high_carbon_discharge_cum), 4),
        ec_price=round(float(getattr(st.carbon_sig, "ec_price", ctx.price)), 4),
        # Carbon detail
        carbon_tax_detail=st.cc_tax,
        carbon_trade=st.cc,
        carbon_queue_quota_step=round(float((st.carbon_queue_quota_t if st.carbon_queue_quota_t is not _UNSET else st.carbon_quota_t)), 4),
        v2g_credit=st.r_ev_carbon,
    )
    # ==== 5. 追加碳负荷字段并返回 ====
    info.update(ctx.env.carbon_load.info_dict(
        st.carbon_sig, st.carbon_quota_t, st.em, st.cc, st.cc_tax, st.carbon_obj))
    info["cum_carbon_quota"] = float(ctx.env.cum_carbon_quota)
    return ctx.env._state(), st.reward, ctx.t == ctx.cfg.horizon - 1, info



def run_step(self, action):
    """执行一个调度步：13 个阶段顺序执行，返回 (obs, reward, done, info)。

    13 个阶段是模块级函数：跨阶段共享量集中在 StepState、只读上下文集中在
    StepContext（见 parkies/model/phases_state.py），不再依赖闭包 nonlocal。
    """
    _action = np.asarray(action, dtype=float).reshape(-1)
    _cfg = self.cfg
    _t = self.t
    _data = self.data
    ctx = StepContext(
        env=self,
        action=_action,
        cfg=_cfg,
        t=_t,
        data=_data,
        price=float(_data["price"][_t]),
        n_buildings=_cfg.n_buildings,
        n_clusters=_cfg.n_clusters if self.use_clusters else _cfg.n_buildings,
    )
    st = StepState()
    _phase_1(st, ctx)
    _phase_2(st, ctx)
    _phase_3(st, ctx)
    _phase_4(st, ctx)
    _phase_5(st, ctx)
    _phase_6(st, ctx)
    _phase_7(st, ctx)
    _phase_8(st, ctx)
    _phase_9(st, ctx)
    _phase_10(st, ctx)
    _phase_11(st, ctx)
    _phase_12(st, ctx)
    return _phase_13(st, ctx)
