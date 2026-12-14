# -*- coding: utf-8 -*-
"""Lyapunov 队列职责单测：队列只承担跨时段累积约束。

背景（算法减法 P1）
-------------------
"部分职责可能与物理安全约束重叠，仅保留跨时段累积约束"。本文件把这条约定
写成可执行的不变量：

1. 能在同一时刻由物理/投影直接保证的约束不再设虚拟队列（舒适队列已删除，
   舒适带由安全层 GSAOM 每步投影保证）。
2. 保留的队列按原数学定义更新，其积压仍进入观测、影子价仍进协调器，
   漂移里仍只有这几项跨时段累积约束。
3. 指标列名一律不变（q_hvac 等列仍在，只是舒适队列恒为 0）。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from helpers import make_env as _make_env  # noqa: E402
from parkies.model.constraints.queues import (  # noqa: E402
    CORE_QUEUES,
    DIAG_QUEUES,
    QUEUE_OBS_NORM,
    REMOVED_QUEUES,
)


@pytest.fixture(scope="module")
def base_env():
    """模块级原型环境（深拷贝给每个测试，避免重复构造开销）。"""
    cfg, proto = _make_env(True, {})
    proto.reset()
    proto.__dict__.pop("_resource_mods", None)
    return cfg, proto


@pytest.fixture()
def env(base_env):
    """每个测试一份独立、已 reset 的真实环境。"""
    cfg, proto = base_env
    e = copy.deepcopy(proto)
    e.cfg = cfg
    for name in ("ev_ctrl", "carbon_load", "ges", "queues", "ges_env", "carbon_ledger", "carbon"):
        getattr(e, name).cfg = cfg
    e.reset()
    return cfg, e


def _obs_with_queue(e, **values):
    """改写队列积压后取一次观测，随后恢复原值。"""
    saved = {k: getattr(e.queues, k) for k in values}
    try:
        for k, v in values.items():
            setattr(e.queues, k, v)
        return e._state().copy()
    finally:
        for k, v in saved.items():
            setattr(e.queues, k, v)


def test_core_queues_are_only_cross_period_accumulations():
    """核心队列只剩跨时段累积约束：恢复债务 / 服务欠账 / 碳预算累计。"""
    assert CORE_QUEUES == ("bes", "ev_deadline", "carbon")
    assert REMOVED_QUEUES == ("comfort",)
    assert set(CORE_QUEUES) | set(DIAG_QUEUES) | set(REMOVED_QUEUES) == {
        "bes", "ev_deadline", "carbon", "ev_demand", "grid", "peak", "subsidy", "comfort",
    }
    # 舒适队列的观测尺度必须一起删掉，避免留下无人引用的魔数。
    assert "comfort" not in QUEUE_OBS_NORM


def test_removed_comfort_queue_stays_zero(env):
    """舒适队列已删除：字段只作恒 0 占位，不更新、不进快照、影子价为 0。"""
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    for _ in range(3):
        e.step(a)
    assert np.all(np.asarray(e.queues.comfort, dtype=float) == 0.0)
    assert e.queues.shadow_prices()["qT"] == 0.0
    assert "comfort" not in e.queues.snapshot()


def test_observation_drops_comfort_backlog_but_keeps_cross_period_queues(env):
    """观测里不再有舒适积压；保留队列的积压仍必须可见（否则方法失效）。"""
    cfg, e = env
    e.reset()
    nq = cfg.n_clusters if e.use_clusters else cfg.n_buildings
    base = e._state().copy()
    assert np.array_equal(base, _obs_with_queue(e, comfort=np.full(nq, 7.0))), (
        "舒适积压不得再进入观测"
    )
    assert not np.array_equal(base, _obs_with_queue(e, bes=50.0)), (
        "保留的 BES 恢复债务必须仍在观测里"
    )
    assert not np.array_equal(base, _obs_with_queue(e, carbon=100.0)), (
        "保留的碳预算积压必须仍在观测里"
    )
    assert not np.array_equal(base, _obs_with_queue(e, ev_deadline=[30.0] * e.ev.n_types)), (
        "保留的 EV 截止服务欠账必须仍在观测里"
    )


def test_drift_only_contains_cross_period_queues(env):
    """漂移里只剩跨时段累积项：舒适漂移恒为 0 且不计入聚合。"""
    cfg, e = env
    e.reset()
    prev = {"bes": 80.0, "carbon": 100.0, "grid": 0.0, "peak": 0.0,
            "ev_deadline": [40.0, 0.0, 0.0, 0.0]}
    common = dict(n_ev_types=e.ev.n_types, ev_deadline_norm_mean=0.02,
                  hvac_arrival=np.zeros(3), bes_pressure=0.5, bes_eps_eff=0.02,
                  em=300.0, carbon_queue_quota=500.0,
                  inflex_gb=100.0, bs=600.0, carbon_load=e.carbon_load)
    d = e.queues.drift(prev, cfg=cfg, **common)
    assert d["dcomfort"] == 0.0
    assert d["d_coupled"] == pytest.approx(d["dbes"] + d["dev"] + d["dca"], abs=1e-12)


def test_retained_shadow_prices_reach_coordinator(env):
    """保留队列的影子价仍进协调器；删除队列的影子价恒为 0。"""
    from parkies.model.coordination.signals import build_signals

    cfg, e = env
    e.reset()
    e.queues.bes = 100.0
    e.queues.ev_deadline = [40.0] * e.ev.n_types
    e.queues.carbon = 500.0
    sp = e.queues.shadow_prices()
    assert sp["qB"] > 0.0 and sp["qE"] > 0.0 and sp["qC"] > 0.0
    assert sp["qT"] == 0.0

    t = 0
    d = e.data
    bs = float(d["base"][:, t].sum())
    pv = float(d["pv"][t])
    wt = float(e.wt_power[t])
    mu = float(e._grid_mu(t, pv, wt, bs + 1.0))
    sig = e.carbon_load.signal(e, t, price=float(d["price"][t]), mu=mu,
                               base_load=bs, hvac_load=0.0, renewable=pv + wt)
    hp = np.zeros(cfg.n_buildings)
    envlp = e.ges_env.compute(e, t, hp, signal=sig)
    coord = build_signals(e, sig, bs=bs, hp=hp, pv=pv, wt=wt, envlp=envlp)
    assert coord.qB == pytest.approx(sp["qB"])
    assert coord.qE == pytest.approx(sp["qE"])
    assert coord.qC == pytest.approx(sp["qC"])
    assert coord.qT == 0.0


def test_metric_columns_keep_queue_names(env):
    """指标列名一律不变：q_hvac 等列仍在（舒适队列恒为 0）。"""
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    _obs, _r, _d, info = e.step(a)
    for name in ("q_hvac", "q_soc", "q_carbon", "q_ev_deadline", "q_ev_demand"):
        assert name in info, f"指标列 {name} 不得删除"
    assert float(np.max(np.asarray(info["q_hvac"], dtype=float))) == 0.0
