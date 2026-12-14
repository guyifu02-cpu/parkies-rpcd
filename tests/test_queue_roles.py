# -*- coding: utf-8 -*-
"""Lyapunov 队列职责单测：队列只承担跨时段累积约束。

背景（算法减法 P1）
-------------------
"部分职责可能与物理安全约束重叠，仅保留跨时段累积约束"。本文件把这条约定
写成可执行的不变量：

1. 能在同一时刻由物理/投影直接保证的约束不再设虚拟队列（舒适队列已删除，
   舒适带由安全层 GSAOM 每步投影保证）。
2. 保留的队列按原数学定义更新；进入决策的 4 个队列（bes/grid/ev_deadline/carbon）
   积压仍进观测，漂移里仍只有这几项跨时段累积约束。ev_demand/peak 只留指标/诊断，
   不再进观测；协调器不再消费队列影子价（影子价层已删除）。
3. 指标列名一律不变（q_hvac 等列仍在，只是舒适队列恒为 0；补贴队列已整体删除）。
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
    assert REMOVED_QUEUES == ("comfort", "ev_demand")
    assert DIAG_QUEUES == ("grid", "peak")
    assert set(CORE_QUEUES) | set(DIAG_QUEUES) | set(REMOVED_QUEUES) == {
        "bes", "ev_deadline", "carbon", "ev_demand", "grid", "peak", "comfort",
    }
    # 补贴队列已随补贴机制整体删除；舒适队列只留恒 0 占位，观测尺度一起删掉。
    assert "comfort" not in QUEUE_OBS_NORM and "subsidy" not in QUEUE_OBS_NORM
    # ev_demand 队列已删除（恒 0 幽灵队列），peak 只作指标与诊断：都不进观测。
    assert "ev_demand" not in QUEUE_OBS_NORM and "peak" not in QUEUE_OBS_NORM
    assert {"bes", "carbon_queue", "ev_deadline", "grid"} == set(QUEUE_OBS_NORM)


def test_removed_comfort_queue_stays_zero(env):
    """舒适队列已删除：字段只作恒 0 占位，不更新、不进快照；影子价层也已删除。"""
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    for _ in range(3):
        e.step(a)
    assert np.all(np.asarray(e.queues.comfort, dtype=float) == 0.0)
    assert "comfort" not in e.queues.snapshot()
    assert not hasattr(e.queues, "shadow_prices"), "影子价只读视图应已删除"
    assert not hasattr(e.queues, "subsidy"), "补贴队列应已整体删除"


def test_observation_keeps_only_decision_queues(env):
    """观测只保留 4 个进决策的队列：bes/grid/ev_deadline/carbon。

    舒适（已删）、ev_demand、peak 不进决策，其积压不得改变观测，否则策略会被
    与决策无关的积压干扰；而保留的 4 个队列必须可见（否则闭环反馈失效）。
    """
    cfg, e = env
    e.reset()
    nq = cfg.n_clusters if e.use_clusters else cfg.n_buildings
    base = e._state().copy()
    assert np.array_equal(base, _obs_with_queue(e, comfort=np.full(nq, 7.0))), (
        "舒适积压不得再进入观测"
    )
    assert np.array_equal(base, _obs_with_queue(e, ev_demand=[30.0] * e.ev.n_types)), (
        "ev_demand 只留诊断，不得进入观测"
    )
    assert np.array_equal(base, _obs_with_queue(e, peak=40.0)), (
        "peak 只留诊断，不得进入观测"
    )
    for kwargs in (dict(bes=50.0), dict(carbon=100.0), dict(grid=30.0),
                   dict(ev_deadline=[30.0] * e.ev.n_types)):
        assert not np.array_equal(base, _obs_with_queue(e, **kwargs)), (
            f"进入决策的队列积压必须在观测里可见：{list(kwargs)}"
        )


def test_drift_only_contains_cross_period_queues(env):
    """漂移里只剩跨时段累积项：舒适漂移恒为 0 且不计入聚合。"""
    cfg, e = env
    e.reset()
    prev = {"bes": 80.0, "carbon": 100.0, "grid": 0.0, "peak": 0.0,
            "ev_deadline": [40.0, 0.0, 0.0, 0.0]}
    common = dict(n_ev_types=e.ev.n_types, ev_deadline_norm_mean=0.02,
                  hvac_arrival=np.zeros(3), bes_pressure=0.5, bes_eps_eff=0.02,
                  em=300.0, carbon_queue_quota=500.0, carbon_load=e.carbon_load)
    d = e.queues.drift(prev, cfg=cfg, **common)
    assert d["dcomfort"] == 0.0
    assert "dg" not in d and "dpeak" not in d, "电网/峰值漂移扩展已删除"
    assert d["d_coupled"] == pytest.approx(d["dbes"] + d["dev"] + d["dca"], abs=1e-12)


def test_coordinator_does_not_consume_queue_backlog(env):
    """协调器不再消费队列影子价：改队列积压不得改变同预算下的分配结果。

    旧实现由 build_signals 把 qB/qC/qE 影子价塞进候选打分；W3 之后协调器只做
    "紧迫度 × 预算份额"排序与物理投影，影子价层（queues.shadow_prices /
    build_signals）已删除。本用例把这条契约变成可执行断言。
    """
    from parkies.model.coordination import marginal as M
    from parkies.model.resources import hvac as H

    cfg, e = env
    e.reset()
    t = 0
    d = e.data
    bs = float(d["base"][:, t].sum())
    pv = float(d["pv"][t])
    wt = float(e.wt_power[t])
    tmin, tmax = H.comfort_bounds(e, t)
    hp = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    mu = float(e._grid_mu(t, pv, wt, bs + 1.0))
    sig = e.carbon_load.signal(e, t, price=float(d["price"][t]), mu=mu,
                               base_load=bs, hvac_load=float(hp.sum()), renewable=pv + wt)
    intent = {"hvac_ch": 0.3, "hvac_dis": 0.0, "bes_ch": 0.4, "bes_dis": 0.0,
              "ev_flex": 0.3, "ev_v2g": 0.2}

    def run():
        out = M.marginal_algorithm(
            e, t, bs, hp, pv, wt, 0.0, 0.0, [0.0] * e.ev.n_types,
            signal=sig, hvac_enabled=True, comfort_on=True, hvac_min=0.0,
            intent=dict(intent),
        )
        return np.asarray(out[0], dtype=float), float(out[1]), float(out[2]), [float(x) for x in out[3]]

    e.queues.bes, e.queues.carbon = 0.0, 0.0
    e.queues.ev_deadline = [0.0] * e.ev.n_types
    base = run()
    e.queues.bes, e.queues.carbon = 100.0, 500.0
    e.queues.ev_deadline = [40.0] * e.ev.n_types
    altered = run()
    for x, y in zip(base, altered):
        np.testing.assert_allclose(x, y, atol=1e-12)
    assert not hasattr(e.queues, "shadow_prices"), "影子价只读视图应已删除"
    import parkies.model.coordination.signals as sig_mod
    assert not hasattr(sig_mod, "build_signals"), "协调信号层应只剩 RPCD 信号本身"


def test_metric_columns_keep_queue_names(env):
    """指标列名一律不变：q_hvac 等列仍在（舒适队列恒为 0）。"""
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    _obs, _r, _d, info = e.step(a)
    for name in ("q_hvac", "q_soc", "q_carbon", "q_ev_deadline", "q_ev_demand"):
        assert name in info, f"指标列 {name} 不得删除"
    assert float(np.max(np.asarray(info["q_hvac"], dtype=float))) == 0.0
