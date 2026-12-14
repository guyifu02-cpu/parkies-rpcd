# -*- coding: utf-8 -*-
"""协调器职责契约：经济决策归 Actor，协调器只做分配与可行性裁剪。

本文件锁定 W3 的三条改动（对应 docs/协调器职责.md）：

1. ``v2g.cycle_margin`` 的预算清零门槛已删除——V2G 是否划算由 Actor 学，
   协调器不得再用收益/损耗门槛改变方向或清零预算；
2. 候选排序键改为"紧迫度 × 剩余预算份额"，紧迫度只取包络里的物理/服务量，
   价格、碳价、队列影子价不参与；没有正边际门槛，priority=0 的请求也要执行；
3. ``hvac_esoc_targets`` 是固定日程参考点，不再按 RPCD 信号抬高/压低，也不再
   进入包络门限（``ges_envelope_respect_esoc_target`` 与 deadband 分支已删除）。

旧断言对应哪条被删规则，逐条写在测试 docstring 里。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from experiments import time_overrides  # noqa: E402
from parkies.framework.setup import make_env  # noqa: E402
from parkies.model.coordination import marginal as M  # noqa: E402
from parkies.model.coordination import v2g  # noqa: E402
from parkies.model.coordination.ev_bids import add_candidates as add_ev_candidates  # noqa: E402
from parkies.model.coordination.marginal import CandidateCollector, allocate  # noqa: E402
from parkies.model.resources import hvac as H  # noqa: E402
from specs.scenes import e1_medium_conflict_overrides  # noqa: E402

_STEP_MINUTES = 60


def _make_scene_env():
    return make_env(
        2024,
        overrides={**e1_medium_conflict_overrides(2024), **time_overrides(_STEP_MINUTES)},
    )


@pytest.fixture(scope="module")
def base_env():
    cfg, proto = _make_scene_env()
    proto.reset()
    proto.__dict__.pop("_resource_mods", None)
    return cfg, proto


@pytest.fixture()
def env(base_env):
    cfg, proto = base_env
    e = copy.deepcopy(proto)
    e.cfg = cfg
    for name in ("ev_ctrl", "carbon_load", "ges", "queues", "ges_env", "carbon_ledger", "carbon"):
        getattr(e, name).cfg = cfg
    e.reset()
    return cfg, e


def _advance_to(e, t: int):
    for _ in range(int(t)):
        e.step(np.zeros(int(e.cfg.action_dim)))


def _marginal_at(e, t: int, *, intent: dict):
    """在 t 时刻用给定 Actor 预算直接调用协调器，返回 (diag, ev_actions)。"""
    d = e.data
    bs = float(d["base"][:, t].sum())
    pv = float(d["pv"][t])
    wt = float(e.wt_power[t])
    tmin, tmax = H.comfort_bounds(e, t)
    hp0 = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    mu = float(e._grid_mu(t, pv, wt, bs + 1.0))
    sig = e.carbon_load.signal(
        e, t, price=float(d["price"][t]), mu=mu, base_load=bs,
        hvac_load=float(hp0.sum()), renewable=pv + wt)
    e._aggregate_resource_intent = dict(intent)
    out = M.marginal_algorithm(
        e, t, bs, hp0, pv, wt, 0.0, 0.0, [0.0] * e.ev.n_types,
        signal=sig, hvac_enabled=True, comfort_on=True, hvac_min=0.0)
    return out[-1], out[3]


# ---------------------------------------------------------------------------
# 1. V2G 收益门槛已删除
# ---------------------------------------------------------------------------
def test_coordinator_has_no_v2g_economic_gate(env):
    """V2G 是否划算归 Actor 学习：协调器不设收益门槛，cycle_margin 已删除。

    旧规则（已删）：``if budgets["ev_v2g"] > 0 and cycle_margin(...) <= 0:
    budgets["ev_v2g"] = 0``。这是 V2G 响应塌缩的直接原因；现在整条门槛连同
    其函数一起删除（``v2g`` 模块只剩 PureLyap 用的 future_opportunity）。
    """
    cfg, e = env
    assert not hasattr(v2g, "cycle_margin"), "V2G 收益门槛函数应已删除"
    _advance_to(e, 22)
    # W2 的离站前能量边界在日末自然收紧，t=22 的物理可放余量可能为 0。
    # 本用例锁的是"协调器不看收益门槛"，因此先把 SOC 抬到高位，保证存在可放余量。
    e.soc_ev = np.asarray(e.ev.cap_by_type, dtype=float) * 0.92
    diag, _ev = _marginal_at(
        e, 22, intent={"hvac_ch": 0., "hvac_dis": 0., "bes_ch": 0., "bes_dis": 0.,
                       "ev_flex": 0., "ev_v2g": 0.9})
    assert diag["coord_ev_v2g_kw"] > 0.0, "Actor 请求 V2G 时协调器必须按预算放电"


def test_v2g_dispatch_ignores_negative_price_spread(env):
    """价格差不覆盖往返损耗/磨损时 V2G 仍然执行：t=22 放电量 > 0。

    旧规则会按"最低补能价 + 磨损"算出负的周期收益并清零预算；新契约是
    Actor 通过 ev_v2g 预算表达方向与幅度，协调器只做物理与净负荷裁剪。
    """
    cfg, e = env
    _advance_to(e, 22)
    t = 22
    prices = e.data["price"]
    width = max(1, int(cfg.ev_v2g_lookahead_window / cfg.dt))
    window = slice(min(t + 1, cfg.horizon - 1), min(t + 1 + width, cfg.horizon))
    refill = (float(np.min(prices[window])) + float(cfg.ev_deg_cost_ch)) / (cfg.ev_eta_ch * cfg.ev_eta_dis)
    spread = float(prices[t]) - float(cfg.ev_deg_cost_dis) - refill
    assert spread < 0.0, "该时刻价格差不覆盖往返损耗与磨损（旧门槛会清零）"
    # 把 SOC 抬到高位，让该时刻存在物理可放余量。
    e.soc_ev = np.asarray(e.ev.cap_by_type, dtype=float) * 0.92
    action = np.zeros(int(cfg.action_dim))
    action[5] = 0.9
    _obs, _reward, _done, info = e.step(action)
    assert float(info["coord_ev_v2g_kw"]) > 0.0
    assert float(info["ev_dis"]) > 0.0


# ---------------------------------------------------------------------------
# 2. 排序键 = 紧迫度 × 剩余预算份额（无经济权重、无正边际门槛）
# ---------------------------------------------------------------------------
def test_ev_priority_is_service_gap_times_budget_share():
    """EV 候选优先级只由服务缺口 / SOC 余量与 Actor 预算份额组成。"""
    state = SimpleNamespace(available=True, cap=100.0, need=50.0, v2g_margin=30.0)
    envelope = SimpleNamespace(
        ev_flex_ch_max=100.0, ev_dis_max=100.0,
        ev_flex_ch_max_by_type=[100.0], ev_dis_max_by_type=[100.0])
    cand = CandidateCollector()
    add_ev_candidates(cand, envelope, {"ev_flex": 50.0, "ev_v2g": 20.0}, [state], [0.0])
    charge, discharge = cand.items
    assert charge["dir"] == "ch" and discharge["dir"] == "dis"
    # 紧迫度 = need/cap=0.5、v2g_margin/cap=0.3；份额 = budget/包络容量。
    assert charge["priority"] == pytest.approx(0.5 * 0.5)
    assert discharge["priority"] == pytest.approx(0.3 * 0.2)


def test_zero_priority_requests_still_consume_budget():
    """没有正边际门槛：priority=0 的候选仍按预算执行。

    旧规则（已删）：``mv > mv_low_positive_threshold`` 才入池，低价值请求被丢弃、
    预算留空。新契约下这会让调度吞吐量上升——预算是 Actor 的请求，不是协调器的
    经济判断，必须按序用满物理可行的那部分。
    """
    bids = [dict(kind="bes", idx=0, dir="ch", group="bes_ch", priority=0.0, pmax=40.0)]
    _, bc, bd, _ev, p_net, left, _diag = allocate(
        bids, env=None, cfg=None, envlp=None, ev_states=[], t=0, hp=np.zeros(1),
        bc=0., bd=0., ev_actions=[], ch=np.zeros(0), dis=np.zeros(0), must=np.zeros(0),
        p_net=0.0, group_left={"bes_ch": 40.0},
        diag={"coord_surplus_absorb_kw": 0.0, "coord_bes_support_kw": 0.0,
              "coord_hvac_release_kw": 0.0, "mv_charge_kw": 0.0, "mv_discharge_kw": 0.0,
              "mv_candidate_count": 0})
    assert bc == pytest.approx(40.0) and bd == pytest.approx(0.0)
    assert p_net == pytest.approx(40.0)
    assert left["bes_ch"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. HVAC 目标退化为固定日程参考点，不进入包络门限
# ---------------------------------------------------------------------------
def test_hvac_esoc_target_is_fixed_schedule_reference(env):
    """HVAC 目标 = 固定日程 + 舒适带内的参考值，不再随 RPCD 信号移动。

    旧规则（已删）：``hvac_esoc_target_lowcarbon_boost`` / ``_release_drop`` 按
    charge/discharge 信号抬高/压低目标。现在目标是日程常量，只给 Lyapunov qT
    与分配权重当参考。
    """
    import inspect

    cfg, e = env
    n_cl = int(cfg.n_clusters) if getattr(e, "use_clusters", False) else int(cfg.n_buildings)
    params = inspect.signature(e.ges.hvac_esoc_targets).parameters
    assert "signal" not in params, "目标函数不得再接收 RPCD 信号"
    for t, expected, lo, hi in (
        (7, cfg.hvac_esoc_target_prework, cfg.hvac_esoc_min_work, cfg.hvac_esoc_max_work),
        (10, cfg.hvac_esoc_target_work, cfg.hvac_esoc_min_work, cfg.hvac_esoc_max_work),
        (23, cfg.hvac_esoc_target_off, cfg.hvac_esoc_min_off, cfg.hvac_esoc_max_off),
    ):
        target = np.asarray(e.ges.hvac_esoc_targets(e, t), dtype=float)
        assert target.shape == (n_cl,)
        assert np.allclose(target, np.clip(expected, lo, hi))


def test_esoc_target_gate_and_params_are_gone(env):
    """包络门限只由物理舒适带决定：目标 deadband 分支与其开关参数已删除。

    旧规则（已删）：``ges_envelope_respect_esoc_target`` 在 compute() 里按目标
    上下 deadband 把充/放能力清零；``coord_hvac_keepaway_margin`` 收紧目标带宽。
    """
    cfg, _e = env
    for name in ("ges_envelope_respect_esoc_target", "coord_hvac_keepaway_margin",
                 "coord_hvac_charge_gain", "coord_hvac_release_gain",
                 "coord_hvac_scarcity_release_gain", "coord_hvac_surplus_absorb_gain",
                 "hvac_esoc_target_lowcarbon_boost", "hvac_esoc_target_release_drop"):
        assert name not in cfg.flat_values(), f"{name} 应已删除"
