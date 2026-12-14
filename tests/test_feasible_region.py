# -*- coding: utf-8 -*-
"""统一可行域契约测试：包络 / 协调器 / 安全层只共用一份物理边界与唯一裁剪点。

锁定的契约：
1. ``physics.feasible`` 的 HVAC 投影与 ``resources.hvac`` 的物理投影逐位一致，
   带出的物理带就是 ``physical_ratio_bounds`` 的结果；
2. 包络导出物理带与 BES 终端带；安全层复用同一份带，裕度不同时才另算；
3. 主路径上协调器不再重复 HVAC 物理投影：每步只有阶段 1 的输入归一与安全层
   最终守卫（且守卫在输入已可行时只做恒等判定），物理带只算 2 次；
4. EV 强制充电/V2G 功率由 ``feasible.ev_power_bounds`` 单一换算，安全层守卫在
   动作已可行时逐位保持原动作；碳守卫复用包络的 EV 必需充电量；
5. 协调器吸收入参后与旧「协调器投影 + 安全层守卫」链逐位一致；
6. GSAOM 报文的 coord→safe 残差过滤掉比例归一舍入噪声。
"""
import numpy as np
import pytest

from parkies.framework.setup import make_env
from parkies.model.constraints import safety as S
from parkies.model.coordination import marginal as M
from parkies.model.physics import feasible as F
from parkies.model.resources import bes as B
from parkies.model.resources import ev as E
from parkies.model.resources import hvac as H


def _env(**overrides):
    cfg, env = make_env(2024, lyapunov_enabled=True, ly_safety_layer=True,
                        overrides=overrides or None, allow_constant_overrides=True)
    env.reset()
    return cfg, env


# ---------------------------------------------------------------------------
# 1. 唯一 HVAC 投影：feasible 与 resources 逐位一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("hvac_enabled", [True, False])
@pytest.mark.parametrize("comfort_on", [True, False])
@pytest.mark.parametrize("hvac_min", [0.0, 0.13, 0.15])
def test_feasible_hvac_projector_matches_resource_bitwise(hvac_enabled, comfort_on, hvac_min):
    cfg, e = _env()
    rng = np.random.default_rng(7)
    n_b = int(cfg.n_buildings)
    for t in (0, 6, 10, 17, 22):
        band = F.hvac_ratio_band(e, t, comfort_on) if hvac_enabled else None
        for _ in range(5):
            ratio = rng.uniform(-0.5, 1.5, n_b)
            expected = H._project_hvac_physical_ratio(e, t, ratio, hvac_enabled, comfort_on, hvac_min)
            got = F.project_hvac_ratio(e, t, ratio, hvac_enabled, comfort_on, hvac_min)
            got_band = F.project_hvac_ratio(e, t, ratio, hvac_enabled, comfort_on, hvac_min,
                                            band=band)
            assert np.array_equal(got, expected)
            assert np.array_equal(got_band, expected)
            # 恒等判定为真时，投影必须逐位等于输入。
            if F.hvac_projection_is_identity(e, t, ratio, hvac_enabled, comfort_on,
                                             hvac_min, band=band):
                assert np.array_equal(got, ratio)


def test_feasible_hvac_limits_match_resource_ratio_limits():
    cfg, e = _env()
    for t, enabled, comfort, hmin in ((0, False, False, 0.0), (6, True, False, 0.15),
                                       (10, True, True, 0.13), (22, False, False, 0.0)):
        low, high, band = F.hvac_ratio_limits(e, t, enabled, comfort, hmin)
        old_low, old_high = H.ratio_limits(e, t, enabled, comfort, hmin)
        assert np.array_equal(low, old_low)
        assert np.array_equal(high, old_high)
        if enabled:
            assert band is not None
            raw_lo, raw_hi = F.hvac_ratio_band(e, t, comfort)
            assert np.array_equal(
                band[0], np.broadcast_to(np.asarray(raw_lo, dtype=float), (int(cfg.n_buildings),)))
            assert np.array_equal(
                band[1], np.broadcast_to(np.asarray(raw_hi, dtype=float), (int(cfg.n_buildings),)))
        else:
            assert band is None


# ---------------------------------------------------------------------------
# 2. 包络导出统一可行域：HVAC 物理带 + BES 终端带
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("t,enabled,comfort,hmin", [
    (0, False, False, 0.0), (6, True, False, 0.15), (10, True, True, 0.13), (22, False, False, 0.0),
])
def test_envelope_exports_hvac_band_and_bes_terminal_band(t, enabled, comfort, hmin):
    cfg, e = _env()
    for _ in range(t):
        e.step(np.zeros(cfg.action_dim))
    envlp = e.ges_env.compute(e, t, np.zeros(int(cfg.n_buildings)),
                              hvac_enabled=enabled, comfort_on=comfort, hvac_min=hmin)
    if enabled:
        assert envlp.hvac_band is not None
        raw_lo, raw_hi = F.hvac_ratio_band(e, t, comfort)
        n_b = int(cfg.n_buildings)
        assert np.array_equal(envlp.hvac_band[0],
                              np.broadcast_to(np.asarray(raw_lo, dtype=float), (n_b,)))
        assert np.array_equal(envlp.hvac_band[1],
                              np.broadcast_to(np.asarray(raw_hi, dtype=float), (n_b,)))
    else:
        assert envlp.hvac_band is None
    low, high, fch, fdis = B.recovery_band(cfg, t, cfg.bes_recoverability_margin)
    assert envlp.bes_low == float(low) and envlp.bes_high == float(high)
    assert envlp.bes_future_charge == float(fch)
    assert envlp.bes_future_discharge == float(fdis)
    assert envlp.bes_band_margin == float(cfg.bes_recoverability_margin)


# ---------------------------------------------------------------------------
# 3. 主路径：每步物理带只算 2 次，协调器不再重复投影
# ---------------------------------------------------------------------------
def test_step_owns_hvac_projection_once_and_computes_band_twice(monkeypatch):
    cfg, e = _env()
    calls = {"bounds": 0, "resource_project": 0, "feasible_project": 0}
    orig_bounds = H.physical_ratio_bounds
    orig_rp = H._project_hvac_physical_ratio
    orig_fp = F.project_hvac_ratio

    def bounds(*a, **k):
        calls["bounds"] += 1
        return orig_bounds(*a, **k)

    def rp(*a, **k):
        calls["resource_project"] += 1
        return orig_rp(*a, **k)

    def fp(*a, **k):
        calls["feasible_project"] += 1
        return orig_fp(*a, **k)

    monkeypatch.setattr(H, "physical_ratio_bounds", bounds)
    monkeypatch.setattr(H, "_project_hvac_physical_ratio", rp)
    monkeypatch.setattr(F, "project_hvac_ratio", fp)

    enabled_steps = 0
    for t in range(cfg.horizon):
        tmin, tmax = H.comfort_bounds(e, t)
        enabled, comfort, hmin = H.operating_schedule(
            cfg.hvac, t * cfg.dt, e.data["work"][t], e.data["tout"][t],
            cfg.thermal_chi, tmin, tmax)
        before = dict(calls)
        e.step(np.zeros(cfg.action_dim))
        delta = {k: calls[k] - before[k] for k in calls}
        # 协调器（_dispatch_result）与安全层都不再调用底层资源投影器；
        # 只有阶段 1 的输入归一化调用一次。
        assert delta["resource_project"] == 1, f"t={t}: {delta}"
        if enabled:
            enabled_steps += 1
            # 阶段 1 投影 + 包络导出物理带各一次；安全层复用包络带。
            assert delta["bounds"] == 2, f"t={t}: {delta}"
            assert delta["feasible_project"] <= 1, f"t={t}: {delta}"
        else:
            assert delta["bounds"] == 0, f"t={t}: {delta}"
            assert delta["feasible_project"] == 0, f"t={t}: {delta}"
    assert enabled_steps == 16


# ---------------------------------------------------------------------------
# 4. 安全层吸收协调器投影后，与旧「协调器投影 + 安全层守卫」链逐位一致
# ---------------------------------------------------------------------------
def test_safety_absorbs_coordinator_and_matches_legacy_chain():
    cfg, e = _env()
    t = 10
    for _ in range(t):
        e.step(np.zeros(cfg.action_dim))
    hmin = 0.13
    envlp = e.ges_env.compute(e, t, np.zeros(int(cfg.n_buildings)),
                              hvac_enabled=True, comfort_on=True, hvac_min=hmin)
    pmax = np.maximum(np.asarray(cfg.hvac_p_max, dtype=float), 1e-6)
    rng = np.random.default_rng(11)
    for _ in range(12):
        raw = rng.uniform(-20.0, 160.0, int(cfg.n_buildings))
        got, diag = S.project_hvac(
            e, t, raw, hvac_enabled=True, comfort_on=True, hvac_min=hmin,
            hvac_band=envlp.hvac_band, absorbs_coordinator=True)
        # 旧链：协调器先投影，安全层再投影 + 内部 ESOC 守卫 + 再投影。
        hp0 = np.maximum(raw, 0.0)
        hp_c = H._project_hvac_physical_ratio(e, t, hp0 / pmax, True, True, hmin) * pmax
        hr = hp_c / pmax
        hr1 = H._project_hvac_physical_ratio(e, t, hr, True, True, hmin)
        hr2, _esoc = H.interior_ratio(e, t, hr1, hmin, cfg.gsaom_hvac_guard_interior_gain,
                                      clip_esoc=True)
        hr3 = H._project_hvac_physical_ratio(e, t, hr2, True, True, hmin)
        expected = hr3 * pmax
        assert np.array_equal(got, expected)
        assert diag["HVACGuardPowerBeforeKW"] == pytest.approx(float(np.sum(hp_c)), abs=1e-9)
        corr = float(np.sum(np.abs(expected - hp_c)))
        assert diag["HVACGuardCorrectionKW"] == pytest.approx(corr, abs=1e-9)


def test_dispatch_result_without_guard_keeps_nonnegative_power_only():
    cfg, e = _env()
    e.reset()
    t = 10
    hp = np.full(int(cfg.n_buildings), 500.0)
    diag = {}
    hp_raw, bc, bd, _ev, _ = M._dispatch_result(
        e, t, hp.copy(), -1.0, -2.0, [0.0] * e.ev.n_types, diag, True, True, 0.13,
        guard_hvac=False)
    assert np.array_equal(hp_raw, hp)  # 只有非负保护，不再裁剪
    assert bc == 0.0 and bd == 0.0
    hp_guard, *_ = M._dispatch_result(
        e, t, hp.copy(), 0.0, 0.0, [0.0] * e.ev.n_types, diag, True, True, 0.13,
        guard_hvac=True)
    low, high = F.hvac_ratio_limits(e, t, True, True, 0.13)[:2]
    assert np.allclose(hp_guard / np.asarray(cfg.hvac_p_max), high)
    assert np.all(hp_guard >= low * np.asarray(cfg.hvac_p_max) - 1e-9)


# ---------------------------------------------------------------------------
# 5. BES：安全层复用包络终端带；裕度不同时必须按自己的裕度另算
# ---------------------------------------------------------------------------
def test_bes_guard_reuses_envelope_band_and_honors_own_margin(monkeypatch):
    cfg, e = _env()
    envlp = e.ges_env.compute(e, 0, np.zeros(int(cfg.n_buildings)))
    calls = {"guard_band": 0}
    orig = F.bes_guard_band

    def guard_band(*a, **k):
        calls["guard_band"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(F, "bes_guard_band", guard_band)
    bc_u, bd_u, diag_u = S.project_bes(e, 0, 0.0, 200.0, envelope=envlp)
    assert calls["guard_band"] == 0  # 默认两处裕度同为 0，直接复用包络带
    bc_s, bd_s, diag_s = S.project_bes(e, 0, 0.0, 200.0)
    assert calls["guard_band"] == 1  # 独立调用仍需自己算一次
    assert (bc_u, bd_u) == (bc_s, bd_s)
    assert diag_u == diag_s

    # 安全层守卫裕度与包络可恢复裕度不同：不得复用，必须按守卫裕度计算。
    cfg2, e2 = make_env(
        2024, lyapunov_enabled=True, ly_safety_layer=True,
        overrides={"gsaom_bes_guard_margin_kwh": 25.0}, allow_constant_overrides=True)
    e2.reset()
    envlp2 = e2.ges_env.compute(e2, 0, np.zeros(int(cfg2.n_buildings)))
    assert envlp2.bes_band_margin == float(cfg2.bes_recoverability_margin)
    assert float(cfg2.gsaom_bes_guard_margin_kwh) != envlp2.bes_band_margin
    low25, high25, _fch, _fdis = B.recovery_band(cfg2, 0, 25.0)
    bc2, bd2, diag2 = S.project_bes(e2, 0, 0.0, 0.0, envelope=envlp2)
    assert diag2["BESGuardRecoverableLower"] == pytest.approx(float(low25))
    assert diag2["BESGuardRecoverableUpper"] == pytest.approx(float(high25))


# ---------------------------------------------------------------------------
# 6. EV：统一 E_low 边界 → 功率换算单一来源；守卫对可行动作逐位恒等
# ---------------------------------------------------------------------------
def test_ev_power_bounds_and_project_ev_guard_identity():
    cfg, e = _env()
    t = 10
    states = e.ev_ctrl.all_states(e, t)
    charge, v2g = F.ev_power_bounds(states, e.ev.eta_dis, cfg.dt)
    assert np.array_equal(charge, np.asarray([st.urgent_kw for st in states]))
    expected_v2g = np.asarray(
        [max(0.0, st.v2g_margin) * e.ev.eta_dis / cfg.dt for st in states])
    assert np.array_equal(v2g, expected_v2g)

    envlp = e.ges_env.compute(e, t, np.zeros(int(cfg.n_buildings)), ev_states=states)
    assert np.array_equal(envlp.ev_must_ch_by_type, charge)

    actions = []
    for i, st in enumerate(states):
        if not st.available:
            actions.append(0.0)
        else:
            kw = envlp.ev_must_ch_by_type[i] + 0.5 * envlp.ev_flex_ch_max_by_type[i]
            actions.append(min(1.0, kw / max(st.p_ch, 1e-6)))
    projected, _diag = S.project_ev(e, t, actions, states=states)
    assert projected == actions  # 已可行：守卫逐位保持原动作

    # 越界动作仍被统一边界裁剪：V2G 受 v2g_margin 限幅，缺口时翻转为充电。
    projected_neg, _diag_neg = S.project_ev(e, t, [-1.0] * len(states), states=states)
    for i, st in enumerate(states):
        if not st.available:
            assert projected_neg[i] == 0.0
        elif st.urgent_kw > float(cfg.gsaom_ev_guard_eps_kw):
            assert projected_neg[i] == pytest.approx(
                min(1.0, st.urgent_kw / max(st.p_ch, 1e-9)))
        else:
            assert projected_neg[i] == pytest.approx(-min(
                1.0, v2g[i] / max(st.p_dis, 1e-9)))


# ---------------------------------------------------------------------------
# 7. 碳守卫复用包络的 EV 必需充电量（跨时段预算本身保留在安全层）
# ---------------------------------------------------------------------------
def test_carbon_guard_reuses_envelope_ev_must(monkeypatch):
    cfg, e = _env()
    t = 10
    tmin, tmax = H.comfort_bounds(e, t)
    hp0 = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    bs = float(e.data["base"][:, t].sum())
    pv = float(e.data["pv"][t])
    wt = float(e.wt_power[t])
    states = e.ev_ctrl.all_states(e, t)
    envlp = e.ges_env.compute(e, t, hp0, ev_states=states)
    e.cum_emission = float(cfg.carbon_daily_quota) - 5.0

    calls = {"must": 0}
    orig = E._ev_must_charge_power_by_type

    def spy(*a, **k):
        calls["must"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(E, "_ev_must_charge_power_by_type", spy)
    kw = dict(bes_required_now=50.0, price=1.12, mu=0.6, states=states)
    ev_all = [1.0] * e.ev.n_types
    hp_u, bc_u, bd_u, ev_u, diag_u = S.project_carbon(
        e, t, bs, hp0, pv, wt, 0.0, 200.0, ev_all, envelope=envlp, **kw)
    assert calls["must"] == 0
    assert int(diag_u["GSAOMCarbonGuardTriggered"]) == 1
    hp_s, bc_s, bd_s, ev_s, diag_s = S.project_carbon(
        e, t, bs, hp0, pv, wt, 0.0, 200.0, ev_all, envelope=None, **kw)
    assert calls["must"] == 1
    assert np.array_equal(np.asarray(ev_u), np.asarray(ev_s))
    assert bc_u == bc_s and bd_u == bd_s
    assert np.array_equal(np.asarray(hp_u), np.asarray(hp_s))
    assert diag_u == diag_s


# ---------------------------------------------------------------------------
# 8. GSAOM 报文：coord→safe 残差过滤比例归一舍入噪声
# ---------------------------------------------------------------------------
def test_gsaom_report_filters_only_roundtrip_noise():
    rep = S.UnifiedGSAOM.build_report([1.0, 2.0], [1.0 + 1e-15, 2.0 - 2e-15])
    assert np.array_equal(rep.delta_action, np.zeros(2))
    assert rep.correction_magnitude == 0.0
    rep_real = S.UnifiedGSAOM.build_report([1.0], [1.0 + 1e-9])
    assert rep_real.delta_action[0] == pytest.approx(1e-9)
    assert rep_real.correction_magnitude == pytest.approx(1e-9)
