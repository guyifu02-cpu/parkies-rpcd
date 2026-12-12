# -*- coding: utf-8 -*-
"""核心模块级单测：把"改错能秒级定位"落到具体的不变量上。

覆盖范围（论文第 4 章 H 部分此前没有直接单测的模块）：

* ``parkies/model/resources/{hvac,bes,ev}.py`` —— 纯函数、候选边际价值、SOC/热模型
* ``parkies/model/constraints/{queues,safety}.py`` —— 队列更新/漂移/影子价；四个安全投影
* ``parkies/model/coordination/{signals,marginal}.py`` —— RPCD 四分量、候选收集与分配
* ``parkies/model/phases.py`` —— 13 个阶段里可独立验证的量（温度、SOC、功率平衡、碳、漂移）

写法约定
--------
1. 通过 ``parkies.framework.setup.make_env(2024, ...)`` 构造**真实环境**，不 mock 物理；
   测试之间用 ``copy.deepcopy`` 隔离状态（见 ``env`` fixture），同一 seed 结果可复现。
2. 每个测试的 docstring / 断言注释都写清"这条断言防的是什么回归"，而不是"不报错"。
3. 优先测边界值（空输入/零长度/单车型）、守恒量（能量平衡、SOC 上下限）、
   符号正确性（充放两侧异号、V2G 碳项随 mu 递增）、可复现性（同输入两次同输出）。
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
from parkies.model.coordination import marginal as _coord  # noqa: E402
from parkies.model.resources import ev as _ev, hvac as _hvac  # noqa: E402


# ===========================================================================
# 统一的真实环境构造（风格沿用 tests/test_invariants.py）
# ===========================================================================
from helpers import make_env as _make_env  # noqa: E402


def _fresh(base):
    """从模块级原型 env 深拷贝出一份干净环境（避免 40 次重复 make_env 的 1s 级开销）。

    原型 env 不能缓存 ``_resource_mods``（模块对象不可 pickle），因此 fixture 会先
    把它从 ``__dict__`` 里摘掉；拷贝后把各子控制器的 ``cfg`` 指回同一个配置对象，
    保证测试里读到的 cfg 与 env.cfg 是同一个。
    """
    cfg, proto = base
    e = copy.deepcopy(proto)
    e.cfg = cfg
    for name in ("ev_ctrl", "carbon_load", "ges", "queues", "ges_env", "carbon_ledger", "carbon"):
        getattr(e, name).cfg = cfg
    return cfg, e


@pytest.fixture(scope="module")
def base_env():
    cfg, proto = _make_env(True, {})
    proto.reset()
    proto.__dict__.pop("_resource_mods", None)
    return cfg, proto


@pytest.fixture()
def env(base_env):
    """每个测试一份独立、已 reset 的真实环境。"""
    cfg, e = _fresh(base_env)
    e.reset()
    return cfg, e


@pytest.fixture(scope="module")
def phase_env():
    """HVAC 安全投影关掉的环境：让阶段 5 的 hp 严格等于阶段 1 的中性基线。

    只用于"温度演化公式"这类需要精确反推 HVAC 功率的测试；物理热模型仍是真实实现。
    """
    cfg, proto = _make_env(True, {"hvac_esoc_interior_guard": False,
                                  "gsaom_hvac_guard_enabled": False},
                           allow_constant_overrides=True)
    proto.reset()
    proto.__dict__.pop("_resource_mods", None)
    return cfg, proto


@pytest.fixture()
def env_no_hvac_guard(phase_env):
    cfg, e = _fresh(phase_env)
    e.reset()
    return cfg, e


@pytest.fixture(scope="module")
def single_ev_env():
    """单车型（n_types=1）边界环境：防"逐车型广播"在单车型下退化成标量运算。"""
    single = (("private", 120, 50, 7, 5, 0.7, 0.80, 0.2, 0.95, 1.5, 1.2, -1.0, 0.8, 1.0),)
    return _make_env(True, {"ev_types": single})


def _neutral_baseline_power(e, t: int) -> np.ndarray:
    """复算阶段 1 的中性 HVAC 基线（与 phases._phase_1 同口径，供温度反推使用）。"""
    from parkies.model.resources import hvac as H

    cfg = e.cfg
    d = e.data
    t = int(min(t, cfg.horizon - 1))
    is_work = bool(d["work"][t] > 0.5)
    seg = None
    for s in cfg.hvac_schedule:
        if s[0] <= t < s[1]:
            seg = s
            break
    hvac_min = seg[4] if seg else cfg.hvac_min_ratio_work
    hvac_enabled = bool(seg[2]) if seg else True
    comfort_on = bool(seg[3]) if seg else True
    tmin = cfg.temp_min_work if is_work else cfg.temp_min_off
    tmax = cfg.temp_max_work if is_work else cfg.temp_max_off
    pmax = np.maximum(np.asarray(cfg.hvac_p_max, dtype=float), 1e-6)
    p_base = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    hr = np.asarray(_hvac._project_hvac_physical_ratio(e, 
        t, p_base / pmax, hvac_enabled, comfort_on, float(hvac_min)))
    return hr * pmax


# ===========================================================================
# 1. HVAC 资源模块（parkies/model/resources/hvac.py）
# ===========================================================================
@pytest.mark.parametrize("t,is_work", [(10, True), (22, False)])
def test_comfort_bounds_follow_work_schedule(env, t, is_work):
    """舒适区间必须按"工作/非工作"切换；这条防的是上下限接反导致舒适违约判反。"""
    from parkies.model.resources import hvac as H

    cfg, e = env
    tmin, tmax = H.comfort_bounds(e, int(t))
    if is_work:
        expected_min, expected_max = np.asarray(cfg.temp_min_work), np.asarray(cfg.temp_max_work)
    else:
        # 工作时段由 data["work"] 决定（8-18 点为 1），t=22 必须落到非工作区间。
        assert float(e.data["work"][t]) == 0.0
        expected_min, expected_max = np.asarray(cfg.temp_min_off), np.asarray(cfg.temp_max_off)
    assert np.allclose(tmin, expected_min)
    assert np.allclose(tmax, expected_max)
    assert np.all(tmin < tmax), "舒适下限必须严格小于上限"


def test_hvac_esoc_band_mapping_and_degenerate_span(env):
    """ESOC 必须把舒适带端点映射成 0/1，且零跨度不得产生 NaN。

    防的回归：thermal_chi 符号分支写反（制冷/制热颠倒）、tmax==tmin 时除零。
    """
    from parkies.model.resources import hvac as H

    cfg, e = env
    tmin, tmax = H.comfort_bounds(e, 10)
    # 制冷模式（thermal_chi<0）：越靠温度上限 ESOC 越小。
    esoc = np.asarray(H.hvac_esoc(cfg, np.asarray(tmax, dtype=float), tmin, tmax))
    assert np.allclose(esoc, 0.0, atol=1e-9)
    esoc = np.asarray(H.hvac_esoc(cfg, np.asarray(tmin, dtype=float), tmin, tmax))
    assert np.allclose(esoc, 1.0, atol=1e-9)
    # 越界温度必须裁到 [0,1]，不得把"超调"当成负储能/超储能。
    esoc = np.asarray(H.hvac_esoc(cfg, np.asarray(tmax, dtype=float) + 5.0, tmin, tmax))
    assert np.allclose(esoc, 0.0)
    esoc = np.asarray(H.hvac_esoc(cfg, np.asarray(tmin, dtype=float) - 5.0, tmin, tmax))
    assert np.allclose(esoc, 1.0)
    # 制热模式：热储能方向相反（越靠上限 ESOC 越大）。
    cfg_heat = copy.copy(cfg)
    cfg_heat.thermal_chi = 1.0
    mid = 0.5 * (np.asarray(tmin) + np.asarray(tmax))
    esoc = np.asarray(H.hvac_esoc(cfg_heat, mid, tmin, tmax))
    assert np.allclose(esoc, 0.5, atol=1e-9)
    # 退化跨度：span 地板 1e-6 保证有限且仍在 [0,1]。
    degenerate = np.asarray(H.hvac_esoc(cfg, np.full_like(mid, 24.0),
                                        np.full_like(mid, 24.0), np.full_like(mid, 24.0)))
    assert np.all(np.isfinite(degenerate))
    assert np.all((degenerate >= 0.0) & (degenerate <= 1.0))


def test_cluster_mean_preserves_building_energy(env):
    """楼栋→簇聚合必须保能量：sum(簇均值×楼栋数)==sum(楼栋值)，均值/求和不得混淆。"""
    from parkies.model.resources import hvac as H

    cfg, e = env
    n_b = int(cfg.n_buildings)
    n_cl = int(cfg.n_clusters if e.use_clusters else cfg.n_buildings)
    values = np.asarray(e.temp, dtype=float)
    mean_by_cluster = np.asarray(H.cluster_mean(e, values), dtype=float)
    sum_by_cluster = np.asarray(H.cluster_reduce(e, values, "sum"), dtype=float)
    counts = np.zeros(n_cl)
    for ci in range(n_cl):
        mask = e.cl == ci
        counts[ci] = int(np.sum(mask))
        assert mask.sum() > 0
        assert mean_by_cluster[ci] == pytest.approx(float(np.mean(values[mask])))
        assert sum_by_cluster[ci] == pytest.approx(float(np.sum(values[mask])))
    # 守恒：均值×计数之和、按簇求和之和都等于总楼栋值之和。
    assert float(np.sum(mean_by_cluster * counts)) == pytest.approx(float(np.sum(values)))
    assert float(np.sum(sum_by_cluster)) == pytest.approx(float(np.sum(values)))
    # 常数列聚合后应仍为常数（归一化尺度不受簇大小影响）。
    assert np.allclose(H.cluster_mean(e, np.ones(n_b)), 1.0)


def test_hvac_projections_and_weighted_delta_respect_physical_bounds(env):
    """HVAC 投影必须落在物理区间；加权增量分配不得把某楼栋推到其潜力之外。

    防的回归：物理投影返回越界/NaN；``_apply_hvac_weighted_delta`` 的溢出重分配
    迭代写错导致"总增量守恒但单楼栋超潜力"（历史 bug 会悄悄多给功率）。
    """
    from parkies.model.resources import hvac as H

    cfg, e = env
    n_b = int(cfg.n_buildings)
    t = 10
    tmin, tmax = H.comfort_bounds(e, t)
    base = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    assert base.shape == (n_b,)
    assert np.all(np.isfinite(base))
    assert np.all(base >= -1e-12) and np.all(base <= np.asarray(cfg.hvac_p_max) + 1e-9)
    assert float(np.sum(base)) > 0.0, "工作时段中性 HVAC 基线不应恒为 0"

    hr_hi = np.asarray(_hvac._project_hvac_physical_ratio(e, t, np.full(n_b, 1.5), True, True, 0.0))
    hr_lo = np.asarray(_hvac._project_hvac_physical_ratio(e, t, np.full(n_b, -0.5), True, True, 0.0))
    hr_off = np.asarray(_hvac._project_hvac_physical_ratio(e, t, np.full(n_b, 0.5), True, False, 0.0))
    for hr in (hr_hi, hr_lo, hr_off):
        assert hr.shape == (n_b,)
        assert np.all(np.isfinite(hr))
        assert np.all((hr >= 0.0) & (hr <= 1.0))
    # HVAC 关闭时投影必须给出全零（不是"照抄输入"）。
    hr_disabled = np.asarray(_hvac._project_hvac_physical_ratio(e, t, np.full(n_b, 0.7), False, True, 0.0))
    assert np.all(hr_disabled == 0.0)

    hp0 = base.copy()
    potential = np.full(n_b, 5.0, dtype=float)
    hp1, used = _hvac._apply_hvac_weighted_delta(e, hp0, potential, 1.0e6, "charge", t)
    hp1 = np.asarray(hp1)
    assert used == pytest.approx(float(np.sum(potential)))
    assert np.all(hp1 - hp0 <= potential + 1e-8)
    assert np.all(hp1 - hp0 >= -1e-12)
    # 释放方向：总量不得超过潜力且功率不得为负。
    hp2, used2 = _hvac._apply_hvac_weighted_delta(e, hp0, potential, 1.0e6, "discharge", t)
    hp2 = np.asarray(hp2)
    assert used2 == pytest.approx(float(np.sum(potential)))
    assert np.all(hp2 >= -1e-12)
    # 零增量必须是严格 no-op。
    hp3, used3 = _hvac._apply_hvac_weighted_delta(e, hp0, potential, 0.0, "charge", t)
    assert used3 == 0.0
    assert np.allclose(hp3, hp0)


def test_hvac_allocation_direction_and_budget(env):
    """HVAC 候选的方向/预算必须由 qT 与 ESOC 一致性决定。

    三个不变量：
    (a) 充侧权重偏向低 ESOC（更暖）楼栋，放侧偏向高 ESOC 楼栋——防"预冷已经很冷的楼"；
    (b) 舒适队列影子价 qT 在充/放两侧异号：qT>0 抬高充电边际价值、qT<0 抬高放电值；
    (c) 候选 pmax 必须同时受包络与 actor 预算封顶——防预算被忽略。
    """
    from parkies.model.coordination.signals import CoordSignals
    from parkies.model.coordination.marginal import CandidateCollector
    from parkies.model.resources import hvac as H

    cfg, e = env
    n_b = int(cfg.n_buildings)
    d = e.data
    t10, t18 = 10, 18
    sig10 = e.carbon_load.signal(
        e, t10, price=0.38, mu=0.4,
        base_load=float(d["base"][:, t10].sum()), hvac_load=0.0, renewable=3000.0)
    envlp10 = e.ges_env.compute(e, t10, np.full(n_b, 60.0), signal=sig10)
    sig18 = e.carbon_load.signal(
        e, t18, price=1.12, mu=0.65,
        base_load=float(d["base"][:, t18].sum()), hvac_load=0.0, renewable=0.0)
    envlp18 = e.ges_env.compute(e, t18, np.full(n_b, 60.0), signal=sig18)

    def _sig(qt: float) -> CoordSignals:
        return CoordSignals(
            charge=0.0, discharge=0.0, renewable=0.0, price=1.0, mu_norm=0.5,
            lowcarbon=0.0, highcarbon=1.0, p_net0=0.0, surplus=0.0, scarcity=0.9,
            d=0.0, qC=0.9, qT=0.0, qB=0.0, qE=0.0,
            qT_arr=np.array([qt], dtype=float))

    def _mk(qt: float) -> CoordSignals:
        return CoordSignals(
            charge=0.0, discharge=0.0, renewable=0.0, price=0.0, mu_norm=0.5,
            lowcarbon=0.5, highcarbon=0.5, p_net0=0.0, surplus=0.0, scarcity=0.0,
            d=0.0, qC=0.0, qT=0.0, qB=0.0, qE=0.0,
            qT_arr=np.array([qt], dtype=float))

    # (b1) 充电侧：只有 qT 时，qT>0 应产生 ch 候选；qT<0 应低于正边际门槛而无候选。
    cand_pos = CandidateCollector(cfg)
    H.add_candidates(cand_pos, cfg, _mk(20.0), envlp10, {}, 1e9, 1e9)
    assert len(cand_pos) > 0
    assert all(it["dir"] == "ch" for it in cand_pos.items)
    cand_neg = CandidateCollector(cfg)
    H.add_candidates(cand_neg, cfg, _mk(-20.0), envlp10, {}, 1e9, 1e9)
    assert len(cand_neg) == 0, "qT 为负不应抬高充电边际价值"

    # (b2) 放电侧：t=18 只有放热潜力；qT 越负，放电边际价值应恰好高 2*mv_hvac_q_w。
    w_q = float(cfg.mv_hvac_q_w)
    cand_dis_pos = CandidateCollector(cfg)
    H.add_candidates(cand_dis_pos, cfg, _sig(+20.0), envlp18, {}, 1e9, 1e9)
    cand_dis_neg = CandidateCollector(cfg)
    H.add_candidates(cand_dis_neg, cfg, _sig(-20.0), envlp18, {}, 1e9, 1e9)
    assert len(cand_dis_pos) > 0 and len(cand_dis_neg) == len(cand_dis_pos)
    assert all(it["dir"] == "dis" for it in cand_dis_pos.items)
    mv_pos = {int(it["idx"]): float(it["mv"]) for it in cand_dis_pos.items}
    mv_neg = {int(it["idx"]): float(it["mv"]) for it in cand_dis_neg.items}
    for idx in mv_pos:
        assert mv_neg[idx] - mv_pos[idx] == pytest.approx(2.0 * w_q, abs=1e-9), (
            "qT 必须在充/放两侧异号：放侧 -mv_hvac_q_w*qT")

    # (c) 预算封顶：包络很大时，候选 pmax 应等于给定预算。
    cand_budget = CandidateCollector(cfg)
    H.add_candidates(cand_budget, cfg, _mk(20.0), envlp10, {}, 3.0, 1.0)
    assert len(cand_budget) == int(cfg.n_clusters)
    assert all(it["pmax"] == pytest.approx(3.0) for it in cand_budget.items)

    # (a) ESOC 一致性权重：同一簇内，更暖（制冷 ESOC 更低）的楼栋充电权重更大。
    cluster_sizes = np.bincount(np.asarray(e.cl, dtype=int))
    ci = int(np.argmax(cluster_sizes))
    idx = np.where(e.cl == ci)[0]
    assert len(idx) >= 2
    tmin, tmax = H.comfort_bounds(e, t10)
    e.temp = np.array(e.temp, copy=True)
    mid = 0.5 * (np.asarray(tmin) + np.asarray(tmax))
    e.temp[idx] = mid[idx]
    warm, cold = int(idx[0]), int(idx[1])
    e.temp[warm] = float(tmax[warm])   # 制冷模式下最暖 => ESOC=0
    e.temp[cold] = float(tmin[cold])   # 最冷 => ESOC=1
    w_ch = np.asarray(_hvac._hvac_esoc_consistency_weights(e, t10, "charge"))
    w_dis = np.asarray(_hvac._hvac_esoc_consistency_weights(e, t10, "discharge"))
    assert w_ch[warm] > w_ch[cold], "充电权重应偏向低 ESOC 楼栋"
    assert w_dis[cold] > w_dis[warm], "放电权重应偏向高 ESOC 楼栋"


# ===========================================================================
# 2. BES 资源模块（parkies/model/resources/bes.py）
# ===========================================================================
def test_bes_recoverability_floor_monotone_and_bounded(env):
    """BES 可恢复下限必须随剩余时间收窄单调不降，且永不高于终端参考带。

    防的回归：剩余步数差一（floor 该收紧却没收）、band 符号写反（下限反而高于 ref）、
    或 required_now 出现负充电功率。
    """
    from parkies.model.resources import bes as B

    cfg, e = env
    e.reset()
    band = (float(cfg.bes_recoverability_margin)
            + max(float(cfg.bes_recovery_tolerance or 0.0), 0.0))
    floors, futures = [], []
    for t in (0, 5, 12, 18, 23):
        floor, future, required = B._bes_recoverability_limits(e, t)
        floors.append(floor)
        futures.append(future)
        assert floor >= float(cfg.bes_soc_min) - 1e-9
        assert future >= 0.0
        assert required >= 0.0
        expected_floor = max(float(cfg.bes_soc_min),
                             float(cfg.bes_soc_ref) - band - future)
        assert floor == pytest.approx(expected_floor, abs=1e-9)
    assert futures == sorted(futures, reverse=True), "未来可恢复能量应随剩余步数递减"
    assert floors == sorted(floors), "动态下限应随剩余步数收窄单调不降"
    # 最后一步已无未来可充：下限回到终端参考带（并被物理下限托底）。
    t_last = int(cfg.horizon) - 1
    floor_last, _future_last, _req_last = B._bes_recoverability_limits(e, t_last)
    assert floor_last == pytest.approx(max(float(cfg.bes_soc_min),
                                           float(cfg.bes_soc_ref) - band), abs=1e-9)


def test_bes_step_energy_balance_and_soc_bounds(env):
    """BES 一步 SOC 必须严格等于 clip(soc + ηc·bc·dt − bd·dt/ηd)，且不越物理边界。

    防的回归：效率放错侧、充放同时被计入、SOC 越限未裁剪（会污染后续所有队列/指标）。
    """
    from parkies.model.resources import bes as B

    cfg, e = env
    e.reset()
    dt, eta_ch, eta_dis = float(cfg.dt), float(cfg.eta_ch), float(cfg.eta_dis)
    e.soc = 500.0
    e.bes_mu_bank = 0.3
    soc_pre, be, saving = B.step(e, 100.0, 0.0, 0.2, 0.6)
    assert soc_pre == pytest.approx(500.0)
    assert e.soc == pytest.approx(np.clip(500.0 + eta_ch * 100.0 * dt, cfg.bes_soc_min, cfg.bes_soc_max))
    assert be == pytest.approx(abs(e.soc - cfg.bes_soc_ref))
    assert saving == pytest.approx(0.0)  # 不放电则无避免排放

    # 放电：SOC 下降，仍在下限之上。
    e.soc = 500.0
    e.bes_mu_bank = 0.3
    soc_pre, be, saving = B.step(e, 0.0, 100.0, 0.0, 0.7)
    expected = np.clip(500.0 - 100.0 * dt / eta_dis, cfg.bes_soc_min, cfg.bes_soc_max)
    assert e.soc == pytest.approx(expected)
    assert e.soc >= float(cfg.bes_soc_min) - 1e-9
    # 越界充电必须被上限截断，越界放电必须被下限托底。
    e.soc = float(cfg.bes_soc_max)
    B.step(e, 300.0, 0.0, 0.0, 0.6)
    assert e.soc <= float(cfg.bes_soc_max) + 1e-9
    e.soc = float(cfg.bes_soc_min)
    B.step(e, 0.0, 300.0, 0.0, 0.6)
    assert e.soc >= float(cfg.bes_soc_min) - 1e-9


def test_bes_step_carbon_saving_sign_and_accumulation(env):
    """放电阻抗碳信用必须 = max(0, mu − 存储碳强度)·放电量，并累加到避免排放账户。

    防的回归：符号写反（高碳时段放电变成负收益）、累计账户漏加/重复加。
    """
    from parkies.model.resources import bes as B
    from parkies.model.physics.carbon import CarbonLedger

    cfg, e = env
    e.reset()
    dt = float(cfg.dt)
    # 存储比电网干净（0.3 < 0.7）：放电应产生正碳信用。
    e.soc = 500.0
    e.bes_mu_bank = 0.3
    e.bes_avoided_emission_cum = 0.0
    _pre, _be, saving = B.step(e, 0.0, 100.0, 0.0, 0.7)
    expected = CarbonLedger.avoided_emission(0.7, 0.3, 100.0 * dt)
    assert expected > 0.0
    assert saving == pytest.approx(expected, abs=1e-12)
    assert e.bes_avoided_emission_cum == pytest.approx(expected, abs=1e-12)
    # 存储比电网更脏：不得产生负信用（避免排放下限为 0）。
    e.soc = 500.0
    e.bes_mu_bank = 0.9
    _pre, _be, saving_dirty = B.step(e, 0.0, 100.0, 0.0, 0.7)
    assert saving_dirty == pytest.approx(0.0)
    assert e.bes_avoided_emission_cum == pytest.approx(expected, abs=1e-12)  # 不变


def test_bes_candidate_shadow_price_flips_direction_and_budget(env):
    """BES 候选：qB>0 选充电、qB<0 选放电，且充放两侧系数异号；pmax 受预算封顶。

    防的回归：qB 在充/放两侧同号（二选一时精确抵消，队列影子价永远到不了资源层）。
    """
    from parkies.model.coordination.marginal import CandidateCollector
    from parkies.model.coordination.signals import CoordSignals
    from parkies.model.resources import bes as B

    cfg, e = env
    e.reset()
    t = 10
    sig_base = e.carbon_load.signal(
        e, t, price=0.7, mu=0.5, base_load=900.0, hvac_load=0.0, renewable=0.0)
    envlp = e.ges_env.compute(e, t, np.zeros(int(cfg.n_buildings)), signal=sig_base)

    def _sig(qb: float) -> CoordSignals:
        return CoordSignals(
            charge=0.0, discharge=0.0, renewable=0.0, price=0.0, mu_norm=0.5,
            lowcarbon=0.5, highcarbon=0.5, p_net0=0.0, surplus=0.0, scarcity=0.0,
            d=0.0, qC=0.0, qT=0.0, qB=float(qb), qE=0.0)

    def _collect(qb: float, ch_budget: float = 1e9):
        cand = CandidateCollector(cfg)
        B.add_candidates(cand, cfg, 500.0, _sig(qb), envlp, {},
                         ch_budget, 1e9)
        return cand.items

    items_pos = _collect(+2.0)
    items_neg = _collect(-2.0)
    assert len(items_pos) == 1 and items_pos[0]["dir"] == "ch"
    assert len(items_neg) == 1 and items_neg[0]["dir"] == "dis"
    # 充侧 +w*qB、放侧 −w*qB：qB 每增加 1，充电 mv 增加 w、放电 mv 减少 w。
    w_q = float(cfg.mv_bes_q_w)
    mv_ch_2 = _collect(+2.0)[0]["mv"]
    mv_ch_3 = _collect(+3.0)[0]["mv"]
    mv_dis_2 = _collect(-2.0)[0]["mv"]
    mv_dis_3 = _collect(-3.0)[0]["mv"]
    assert mv_ch_3 - mv_ch_2 == pytest.approx(w_q, abs=1e-9)
    assert mv_dis_3 - mv_dis_2 == pytest.approx(w_q, abs=1e-9)
    # 预算封顶：p_max 取 min(包络, 预算)。
    items_capped = _collect(+2.0, ch_budget=42.0)
    assert len(items_capped) == 1
    assert items_capped[0]["pmax"] == pytest.approx(42.0)


# ===========================================================================
# 3. EV 资源模块（parkies/model/resources/ev.py）
# ===========================================================================
def test_ev_control_state_gap_identities(env):
    """EV 控制状态各缺口必须自洽：need/target/deadline_deficit/v2g_margin 同源。

    防的回归：服务目标、截止缺口与 V2G 下限各算一套（会导致"放完电才发现不可恢复"）。
    """
    cfg, e = env
    e.reset()
    for t in (0, 16):
        states = e.ev_ctrl.all_states(e, int(t))
        assert len(states) == e.ev.n_types
        for i, st in enumerate(states):
            cap = float(e.ev.cap_by_type[i])
            assert st.cap == pytest.approx(cap)
            assert st.soc_min <= st.soc <= st.soc_max + 1e-6
            assert st.soc_min <= st.target <= st.soc_max + 1e-9
            assert st.service_deficit == pytest.approx(st.need)
            assert st.need == pytest.approx(max(0.0, st.target - st.soc))
            assert st.deadline_deficit == pytest.approx(max(0.0, st.need - st.deadline_recover))
            assert st.recoverability_pressure == pytest.approx(
                st.deadline_deficit / cap)
            assert st.v2g_safe_floor >= st.soc_min - 1e-9
            assert st.v2g_margin == pytest.approx(max(0.0, st.soc - st.v2g_safe_floor))
            assert st.flexible_soc == pytest.approx(st.v2g_margin)
            assert st.v2g_margin >= 0.0


def test_ev_must_charge_zero_when_recoverable_and_positive_when_depleted(env):
    """必须充电量只能在"确实不可恢复"时为正。

    防的回归：v7.2a 把软服务裕度当强制充电，导致每个小时都强制充电、锁死 V2G。
    """
    cfg, e = env
    e.reset()
    # t=10：所有车型都在可恢复范围内 => 必须充电量为 0。
    must = np.asarray(e.ev_ctrl.must_charge_power_by_type(e, 10), dtype=float)
    assert len(must) == e.ev.n_types
    assert np.allclose(must, 0.0, atol=1e-9)
    assert np.allclose(np.asarray(_ev._ev_must_charge_power_by_type(e, 10), dtype=float), 0.0)
    # t=16 把 private 放到硬下限：截止缺口不可恢复 => 必须充电量应等于物理上限。
    e.soc_ev[0] = float(e.ev.min_kwh_by_type[0])
    st = e.ev_ctrl.state(e, 16, 0)
    assert st.urgent_deficit > 0.0
    must0 = float(e.ev_ctrl.must_charge_power(e, 16, 0))
    expected = min(st.p_ch, st.urgent_deficit / max(e.ev.eta_ch * cfg.dt, 1e-6))
    assert must0 == pytest.approx(expected, abs=1e-9)
    assert 0.0 < must0 <= st.p_ch + 1e-9
    # 不可用的车型不得被强制充电。
    must_all = np.asarray(e.ev_ctrl.must_charge_power_by_type(e, 16), dtype=float)
    for i in range(e.ev.n_types):
        if not bool(e.ev_ctrl.state(e, 16, i).available):
            assert must_all[i] == 0.0


def test_ev_deadline_queue_rises_only_on_unrecoverable_deficit(env):
    """EV 截止队列只在"剩余窗口内不可恢复"时上升；否则应按衰减递减。

    防的回归：队列按剩余时间粗糙上升（会对可恢复的 EV 产生假截止压力）。
    """
    cfg, e = env
    e.reset()
    decay = float(cfg.ev_deadline_queue_decay)
    gain = float(cfg.ev_deadline_queue_gain)
    eps = float(cfg.ev_deadline_queue_eps)
    # t=10：deadline_deficit==0 => 压力为 0，队列只能衰减。
    st10 = e.ev_ctrl.state(e, 10, 0)
    assert st10.recoverability_pressure == pytest.approx(0.0)
    assert e.ev_ctrl.deadline_queue_next(0.0, st10) == pytest.approx(0.0)
    assert e.ev_ctrl.deadline_queue_next(10.0, st10) == pytest.approx(
        max(0.0, decay * 10.0 - eps), abs=1e-12)
    # t=16：private 进入最后一个可用窗口 => 不可恢复，队列按 gain*pressure 上升。
    st16 = e.ev_ctrl.state(e, 16, 0)
    assert st16.recoverability_pressure > 0.0
    q16 = e.ev_ctrl.deadline_queue_next(0.0, st16)
    assert q16 == pytest.approx(max(0.0, gain * st16.recoverability_pressure - eps), abs=1e-9)
    assert q16 > 0.0
    # 队列恒非负（max(0,·) 不能丢）。
    assert e.ev_ctrl.deadline_queue_next(0.0, st10) >= 0.0
    # deadline_norm_mean 对空输入必须返回 0（零长度边界）。
    assert e.ev_ctrl.deadline_norm_mean([]) == 0.0


def test_ev_fleet_step_and_power_estimate_respect_physical_limits(env):
    """EV 车队一步必须预留本步行驶能耗、SOC 落在物理区间，功率估计同口径。

    防的回归：P0-6 幽灵放电（放电量超过扣掉行驶能耗后的可交付量）、
    功率估计与真实车队 step 口径不一致（碳守卫/协调器据此估算会失真）。
    """
    cfg, e = env
    e.reset()
    dt = float(cfg.dt)
    fleet = e.ev
    soc0 = np.asarray(fleet.soc, dtype=float).copy()
    drive = np.asarray(e.ev_drive_by_type[:, 0], dtype=float).copy()

    # 充电极值：ec = min(ch_max, 剩余空间折算)。
    soc_new, ec, ed, ec_pt, ed_pt = fleet.step(
        [1.0] * fleet.n_types, 0.0, 1.12, drive, dt, 0.5)
    for i in range(fleet.n_types):
        room = max((fleet.soc_max[i] - soc0[i]) / max(fleet.eta_ch * dt, 1e-6), 0.0)
        assert ec_pt[i] == pytest.approx(min(fleet.ch_max[i], room), abs=1e-9)
        assert ec_pt[i] <= fleet.ch_max[i] + 1e-9
        assert soc_new[i] >= fleet.min_kwh_by_type[i] - 1e-9
        assert soc_new[i] <= fleet.soc_max[i] + 1e-9
        assert ed_pt[i] == 0.0
    assert float(ec) == pytest.approx(float(np.sum(ec_pt)))

    # 放电极值：放电量 <= 扣掉行驶能耗后的可交付量，SOC 不低于硬下限。
    fleet.soc = list(soc0)
    soc_new2, ec2, ed2, ec_pt2, ed_pt2 = fleet.step(
        [-1.0] * fleet.n_types, 0.0, 1.12, drive, dt, 0.5)
    for i in range(fleet.n_types):
        available = max(0.0, soc0[i] - drive[i] - fleet.min_kwh_by_type[i])
        assert ed_pt2[i] <= available * fleet.eta_dis / max(dt, 1e-9) + 1e-9
        assert ed_pt2[i] <= fleet.dis_max[i] + 1e-9
        assert soc_new2[i] >= fleet.min_kwh_by_type[i] - 1e-9

    # 动作功率估计：充放均非负、受硬件上限；SOC 已在硬下限时负动作被清零。
    ch_est, dis_est = _coord._estimate_ev_step_power_by_type(e, 0, [-1.0] * fleet.n_types, 1.12, 0.5)
    assert np.all(np.asarray(ch_est) >= 0.0)
    assert np.all(np.asarray(dis_est) >= 0.0)
    assert np.all(np.asarray(dis_est) <= np.asarray(fleet.dis_max) + 1e-9)
    for i in range(fleet.n_types):
        e.soc_ev[i] = float(fleet.min_kwh_by_type[i])
    _ch_min, dis_min = _coord._estimate_ev_step_power_by_type(e, 0, [-1.0] * fleet.n_types, 1.12, 0.5)
    assert np.allclose(np.asarray(dis_min), 0.0, atol=1e-9), "SOC 在硬下限时不得估计出 V2G 放电"


# ===========================================================================
# 4. 虚拟队列（parkies/model/constraints/queues.py）
# ===========================================================================
def test_queues_reset_snapshot_and_shadow_prices(env):
    """队列复位、快照隔离与影子价口径必须一致。

    防的回归：(a) episode 间队列残留；(b) snapshot 返回视图导致漂移用到被改写的 q；
    (c) 影子价归一化/上限（3.0）漂移，或空 EV 队列时除零。
    """
    from parkies.model.constraints.queues import LyapunovQueues

    cfg, e = env
    e.reset()
    q = e.queues
    q.comfort = np.array([5.0, 6.0, 7.0])
    q.bes, q.carbon, q.grid, q.peak, q.subsidy = 8.0, 9.0, 1.0, 2.0, 3.0
    q.ev_deadline = [4.0, 5.0]
    q.ev_demand = [6.0]
    snap = q.snapshot()
    snap["comfort"][0] = 999.0
    assert q.comfort[0] == 5.0, "snapshot 必须返回副本，不能是队列视图"
    assert isinstance(snap["bes"], float) and snap["bes"] == 8.0

    # 复位：按新的 n_clusters / n_ev_types 重建，全部归零。
    q.reset(n_clusters=2, n_ev_types=3)
    assert q.comfort.shape == (2,) and np.all(q.comfort == 0.0)
    for name in ("bes", "carbon", "grid", "peak", "subsidy"):
        assert float(getattr(q, name)) == 0.0, f"{name} 复位后应为 0"
    assert q.ev_deadline == [0.0, 0.0, 0.0]
    assert q.ev_demand == [0.0, 0.0, 0.0]
    assert q.n_clusters == 2 and q.n_ev_types == 3

    # 碳队列暖启动：仅 lyapunov 模式下按配置注入，不改变结算口径。
    cfg_ws = copy.copy(cfg)
    cfg_ws.lyapunov_enabled = True
    cfg_ws.rpcd_carbon_queue_warm_start = 7.5
    q_ws = LyapunovQueues(cfg_ws)
    q_ws.reset(n_clusters=1, n_ev_types=0)
    assert q_ws.carbon == pytest.approx(7.5)
    cfg_off = copy.copy(cfg)
    cfg_off.lyapunov_enabled = False
    q_off = LyapunovQueues(cfg_off)
    q_off.reset(n_clusters=1, n_ev_types=0)
    assert q_off.carbon == 0.0

    # 影子价口径：min(均值/尺度, 3.0)，四个分量各自独立。
    q.reset(n_clusters=3, n_ev_types=4)
    q.comfort = np.array([40.0, 0.0, 10.0])
    q.bes, q.carbon = 160.0, 1000.0
    q.ev_deadline = [80.0, 40.0, 0.0, 0.0]
    sp = q.shadow_prices()
    assert sp["qC"] == pytest.approx(min(1000.0 / float(cfg.coord_qc_norm), 3.0))
    assert sp["qT"] == pytest.approx(min(float(np.mean([40.0, 0.0, 10.0])) / float(cfg.coord_qt_norm), 3.0))
    assert sp["qB"] == pytest.approx(min(160.0 / float(cfg.coord_qb_norm), 3.0))
    assert sp["qE"] == pytest.approx(min(30.0 / float(cfg.coord_qev_norm), 3.0))
    # 上限 3.0：任意大积压都不得越界。
    q.comfort = np.full(3, 1e6)
    q.bes = q.carbon = 1e6
    q.ev_deadline = [1e6] * 4
    sp_cap = q.shadow_prices()
    assert all(v == pytest.approx(3.0) for v in sp_cap.values())
    # 空 EV 车型列表：qE 必须为 0 而不是除零/NaN。
    q.ev_deadline = []
    assert q.shadow_prices()["qE"] == 0.0


def test_queue_update_formula_nonnegative(env):
    """四类核心队列的统一更新式 q←max(0, η·q+a−ε) 必须逐项成立且恒非负。

    防的回归：漏掉 max(0,·)（队列可负、漂移变"奖励"）、衰减系数/松弛项用错。
    """
    cfg, e = env
    e.reset()
    t = 0
    d = e.data
    bs = float(d["base"][:, t].sum())
    pv = float(d["pv"][t])
    wt = float(e.wt_power[t])
    mu = float(e._grid_mu(t, pv, wt, bs + 1.0))
    sig = e.carbon_load.signal(e, t, price=float(d["price"][t]), mu=mu,
                               base_load=bs, hvac_load=0.0, renewable=pv + wt)
    nq = int(cfg.n_clusters if e.use_clusters else cfg.n_buildings)
    cv = np.zeros(int(cfg.n_buildings), dtype=float)
    hp = np.zeros(int(cfg.n_buildings), dtype=float)
    zeros_ev = np.zeros(e.ev.n_types, dtype=float)

    out = e.queues.update(
        e, t, cv=cv, be=0.0, em=0.0, carbon_sig=sig, subsidy_level=0.0,
        ed=0.0, bs=bs, hp=hp, pv=pv, wt=wt, gb=bs,
        ec_pt=zeros_ev, ed_pt=zeros_ev, cum_quota_after=500.0, carbon_quota_t=500.0)
    expected_comfort = np.maximum(
        0.0, float(cfg.hvac_esoc_queue_decay) * np.zeros(nq)
        + np.asarray(out["hvac_arrival"]) - float(cfg.hvac_esoc_queue_eps))
    assert np.allclose(e.queues.comfort, expected_comfort)
    expected_bes = max(0.0, float(cfg.bes_queue_decay) * 0.0
                       + float(out["bes_pressure"]) - float(out["bes_eps_eff"]))
    assert e.queues.bes == pytest.approx(expected_bes)
    assert e.queues.carbon == pytest.approx(0.0)
    assert e.cum_carbon_quota == pytest.approx(500.0)
    assert out["em_norm"] == pytest.approx(0.0)
    for name in ("comfort", "bes", "carbon", "grid", "peak", "subsidy"):
        values = np.asarray(getattr(e.queues, name), dtype=float)
        assert np.all(values >= 0.0), f"{name} 队列出现负值"

    # 第二步：排放超配额 100 => 碳队列 = max(0, η·q_prev + em − quota)。
    out2 = e.queues.update(
        e, t, cv=cv, be=0.0, em=600.0, carbon_sig=sig, subsidy_level=1.0,
        ed=10.0, bs=bs, hp=hp, pv=pv, wt=wt, gb=bs + 10.0,
        ec_pt=zeros_ev, ed_pt=zeros_ev, cum_quota_after=1000.0, carbon_quota_t=500.0)
    expected_carbon = max(0.0, float(cfg.carbon_queue_decay) * 0.0
                          + 600.0 - float(out2["carbon_queue_quota"]))
    assert e.queues.carbon == pytest.approx(expected_carbon)
    assert e.queues.carbon > 0.0
    # 诊断队列同样非负；补贴队列按 1 元/kWh·10kW·1h/10 − 0.5 = 0.5 上升。
    assert e.queues.subsidy == pytest.approx(0.5)
    assert e.queues.grid >= 0.0 and e.queues.peak >= 0.0
    assert e.cum_carbon_quota == pytest.approx(1000.0)


def test_carbon_queue_accounting_matches_step(env):
    """真实 step 里碳队列必须用"本步排放 − 本步队列配额"记账。

    防的回归：队列用结算配额之外的另一套配额（em 与 quota 不同源会使 Q_C 变成假信号）。
    """
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    _obs1, _r1, _d1, info1 = e.step(a)
    _obs2, _r2, _d2, info2 = e.step(a)
    em2 = float(info2["cum_emission"]) - float(info1["cum_emission"])
    assert em2 >= 0.0
    expected = max(0.0, float(cfg.carbon_queue_decay) * float(info1["q_carbon"])
                   + em2 - float(info2["carbon_queue_quota_step"]))
    assert float(info2["q_carbon"]) == pytest.approx(expected, abs=1e-9)
    assert float(info2["q_carbon"]) >= 0.0
    # 结算配额累计必须单调不降（每天 12000 kWh 额度按步摊分）。
    assert float(info2["cum_carbon_quota"]) >= float(info1["cum_carbon_quota"]) - 1e-9


def test_drift_signs_aggregation_and_queue_scaling(env):
    """Lyapunov 漂移：分量符号、聚合守恒、以及"用 q(t) 而非 q(t+1)"。

    防的回归：(a) 碳预算有余量时 dca 为正（漂移符号反了会奖励超排）；
    (b) d_coupled 与各分量重复/漏加；(c) 漂移不乘上一步队列（常数项）。
    """
    cfg, e = env
    e.reset()
    prev = {"comfort": np.zeros(3), "bes": 0.0, "carbon": 0.0, "grid": 0.0,
            "peak": 0.0, "ev_deadline": [0.0, 0.0, 0.0, 0.0]}
    cfg_nogrid = copy.copy(cfg)
    cfg_nogrid.use_grid_queue_in_core = False
    common = dict(n_ev_types=4, ev_deadline_norm_mean=0.02,
                  hvac_arrival=np.array([5.0, 0.0, 1.0]),
                  bes_pressure=0.5, bes_eps_eff=0.02,
                  em=300.0, carbon_queue_quota=500.0,
                  inflex_gb=100.0, bs=600.0, carbon_load=e.carbon_load)
    # 全零队列 => 所有漂移项必须为 0（漂移是 q·(a−ε)，不能有常数项）。
    drift_zero = e.queues.drift(prev, cfg=cfg_nogrid, **common)
    for key in ("dcomfort", "dbes", "dev", "dca", "dg", "dpeak", "d_coupled"):
        assert drift_zero[key] == pytest.approx(0.0, abs=1e-12), f"{key} 不应有常数项"

    prev2 = dict(prev)
    prev2["comfort"] = np.array([40.0, 10.0, 20.0])
    prev2["bes"] = 80.0
    prev2["carbon"] = 100.0
    drift = e.queues.drift(prev2, cfg=cfg_nogrid, **common)
    assert drift["dcomfort"] > 0.0, "舒适到达压力高于松弛时漂移应为正"
    assert drift["dca"] < 0.0, "排放低于配额（预算有余量）时碳漂移必须为负"
    assert drift["dg"] == 0.0 and drift["dpeak"] == 0.0
    assert drift["d_coupled"] == pytest.approx(
        sum(drift[k] for k in ("dcomfort", "dbes", "dev", "dca")), abs=1e-9)
    # 超配额时碳漂移符号必须翻转。
    over = dict(common)
    over["em"] = 700.0
    drift_over = e.queues.drift(prev2, cfg=cfg_nogrid, **over)
    assert drift_over["dca"] > 0.0
    assert drift_over["dca"] == pytest.approx(-drift["dca"], abs=1e-9)
    # 漂移必须线性于上一步队列：队列翻倍 => 漂移翻倍。
    prev3 = dict(prev2)
    prev3["bes"] = 160.0
    prev3["carbon"] = 200.0
    drift3 = e.queues.drift(prev3, cfg=cfg_nogrid, **common)
    assert drift3["dbes"] == pytest.approx(2.0 * drift["dbes"], abs=1e-9)
    assert drift3["dca"] == pytest.approx(2.0 * drift["dca"], abs=1e-9)
    # 电网/峰值队列进核心时，聚合必须把 dg+dpeak 也加上。
    cfg_grid = copy.copy(cfg)
    cfg_grid.use_grid_queue_in_core = True
    prev_grid = dict(prev2)
    prev_grid["grid"] = 10.0
    prev_grid["peak"] = 20.0
    drift_grid = e.queues.drift(prev_grid, cfg=cfg_grid, **common)
    assert drift_grid["dg"] != 0.0 and drift_grid["dpeak"] != 0.0
    assert drift_grid["d_coupled"] == pytest.approx(
        sum(drift_grid[k] for k in ("dcomfort", "dbes", "dev", "dca", "dg", "dpeak")),
        abs=1e-9)


# ===========================================================================
# 5. 协调信号（parkies/model/coordination/signals.py）
# ===========================================================================
def test_mu_norm_clipping_and_carbon_flag_partition(env):
    """碳因子归一化 C 的 [0,1.5] 裁剪与 low/high_carbon 互斥划分。

    防的回归：归一化上下界写错、低/高碳标志同时为真（会让同一时刻既"鼓励充"又"鼓励放"）。
    """
    from parkies.model.coordination.signals import _mu_norm

    cfg, e = env
    e.reset()
    lo, hi = 0.45, 0.65
    assert _mu_norm(0.40, lo, hi) == 0.0
    assert _mu_norm(lo, lo, hi) == pytest.approx(0.0)
    assert _mu_norm(hi, lo, hi) == pytest.approx(1.0)
    assert _mu_norm(0.90, lo, hi) == pytest.approx(1.5)
    assert _mu_norm(-1.0, lo, hi) == 0.0
    # 退化阈值（lo==hi）不得除零。
    degenerate = _mu_norm(0.50, 0.50, 0.50)
    assert np.isfinite(degenerate) and 0.0 <= degenerate <= 1.5
    # 单调不减。
    values = [_mu_norm(m, lo, hi) for m in np.linspace(0.3, 0.9, 13)]
    assert values == sorted(values)

    # 用真实 RPCD 信号核对 C 与 low/high_carbon 的划分。
    t = 10
    d = e.data
    sig0 = e.carbon_load.signal(
        e, t, price=0.7, mu=0.5, base_load=float(d["base"][:, t].sum()),
        hvac_load=0.0, renewable=0.0)
    assert sig0.mu_low < sig0.mu_high
    sig_low = e.carbon_load.signal(
        e, t, price=0.7, mu=float(sig0.mu_low), base_load=float(d["base"][:, t].sum()),
        hvac_load=0.0, renewable=0.0)
    assert sig_low.low_carbon is True
    assert sig_low.high_carbon is False
    assert sig_low.C == pytest.approx(0.0)
    assert sig_low.lowcarbon == pytest.approx(1.0)
    sig_high = e.carbon_load.signal(
        e, t, price=0.7, mu=float(sig0.mu_high) + 1.0, base_load=float(d["base"][:, t].sum()),
        hvac_load=0.0, renewable=0.0)
    assert sig_high.high_carbon is True
    assert sig_high.low_carbon is False
    assert sig_high.C == pytest.approx(1.5)
    assert sig_high.highcarbon == pytest.approx(1.5)
    # lowcarbon/highcarbon 与 C 同源（C 被裁剪后 highcarbon 可为 1.5）。
    for sig in (sig_low, sig_high):
        assert sig.lowcarbon == pytest.approx(max(0.0, 1.0 - float(sig.C)))
        assert sig.highcarbon == pytest.approx(max(0.0, float(sig.C)))


@pytest.mark.parametrize("renewable,expect_surplus", [(3000.0, True), (0.0, False)])
def test_rpcd_renewable_absorption_balance(env, renewable, expect_surplus):
    """R 分量必须由"净可再生余量"决定：surplus/deficit 互补，零可再生时 R=0。

    防的回归：只看原始风光出力不看净负荷（高 PV 高负荷时误判富余）、
    surplus/deficit 符号错、供需比与富余度混用。
    """
    cfg, e = env
    e.reset()
    t = 10
    base_load, hvac_load = 600.0, 200.0
    sig = e.carbon_load.signal(
        e, t, price=0.38, mu=0.45, base_load=base_load, hvac_load=hvac_load,
        renewable=float(renewable))
    flex = base_load + hvac_load  # ev_must_charge=0；默认 rpcd_net_renewable_enabled=True
    assert sig.renewable_available == pytest.approx(max(float(renewable), 0.0))
    assert sig.renewable_ratio == pytest.approx(sig.renewable_available / flex, rel=1e-9)
    assert sig.renewable_net_margin == pytest.approx(
        sig.renewable_available - flex, abs=1e-9)
    # 互补恒等式：surplus − deficit == net_margin（两者不能同时为正）。
    assert sig.renewable_surplus - sig.renewable_deficit == pytest.approx(
        sig.renewable_net_margin, abs=1e-9)
    assert 0.0 <= float(sig.renewable_score) <= 1.0
    if expect_surplus:
        assert sig.renewable_surplus > 0.0
        assert sig.renewable_deficit == 0.0
        assert sig.high_renewable is True
        assert float(sig.renewable_score) > 0.0
        # 显式购电时 grid_pressure 直接取购电量，而不是净负荷推算值。
        sig_buy = e.carbon_load.signal(
            e, t, price=0.38, mu=0.45, base_load=base_load, hvac_load=hvac_load,
            renewable=float(renewable), grid_buy=123.0)
        assert sig_buy.grid_pressure == pytest.approx(123.0)
    else:
        assert sig.renewable_surplus == 0.0
        assert sig.renewable_deficit > 0.0
        assert sig.renewable_score == pytest.approx(0.0)
        assert sig.low_renewable is True


def test_components_and_normalize_are_consistent(env):
    """RPCD 四分量与 normalize 的映射必须与 RPCDSignals 的属性同源。

    防的回归：协调器用的两套归一化实现漂移（C/D 一处改了另一处没改），
    或 qE=0/None 时 D 分量缺失。
    """
    from parkies.model.coordination.signals import components, normalize

    cfg, e = env
    e.reset()
    t = 10
    d = e.data
    sig = e.carbon_load.signal(
        e, t, price=0.7, mu=0.5, base_load=float(d["base"][:, t].sum()),
        hvac_load=0.0, renewable=0.0)
    comp = components(sig, 1.5)
    assert comp.R == pytest.approx(float(sig.R))
    assert comp.P == pytest.approx(float(sig.P))
    assert comp.C == pytest.approx(float(sig.C))
    assert comp.D == pytest.approx(0.5)
    # D = clip(qE,0,3)/3：边界必须饱和。
    assert components(sig, 0.0).D == pytest.approx(0.0)
    assert components(sig, 3.0).D == pytest.approx(1.0)
    assert components(sig, 99.0).D == pytest.approx(1.0)
    assert components(sig, -5.0).D == pytest.approx(0.0)
    # None 信号：R/P=0、C 取中性 0.5（不是 0，避免"无碳信息=最干净"）。
    none_comp = components(None, 0.0)
    assert none_comp.R == 0.0 and none_comp.P == 0.0
    assert none_comp.C == pytest.approx(0.5)
    assert none_comp.lowcarbon == pytest.approx(0.5)
    assert none_comp.highcarbon == pytest.approx(0.5)

    norm = normalize(sig)
    assert norm["mu_norm"] == pytest.approx(float(sig.C))
    assert norm["price_norm"] == pytest.approx(min(max(float(sig.P), 0.0), 1.5))
    assert norm["charge_score"] == pytest.approx(float(sig.charge_score))
    assert norm["discharge_score"] == pytest.approx(float(sig.discharge_score))
    assert norm["renewable_score"] == pytest.approx(float(sig.renewable_score))
    assert norm["lowcarbon"] == pytest.approx(max(0.0, 1.0 - float(sig.C)))
    assert norm["highcarbon"] == pytest.approx(max(0.0, float(sig.C)))
    for key, attr in (("high_ren", "high_renewable"), ("low_carbon", "low_carbon"),
                      ("high_carbon", "high_carbon"), ("high_price", "high_price"),
                      ("low_ren", "low_renewable")):
        assert norm[key] is bool(getattr(sig, attr))
    # None 信号的规范值：C=0.5，其余为 0/False（不得抛异常）。
    norm_none = normalize(None)
    assert norm_none["mu_norm"] == pytest.approx(0.5)
    assert norm_none["lowcarbon"] == pytest.approx(0.5)
    assert norm_none["high_ren"] is False


def test_build_signals_power_balance_conservation(env):
    """协调信号的净负荷必须等于"基荷+HVAC+EV 必须充电−风光"，富余/缺电互斥。

    防的回归：p_net0 漏掉 EV 必须充电项、surplus/scarcity 同时为正、
    或信号里的队列影子价与 queues.shadow_prices() 不同源。
    """
    from parkies.model.coordination.signals import build_signals

    cfg, e = env
    e.reset()
    t = 10
    d = e.data
    bs = float(d["base"][:, t].sum())
    pv = float(d["pv"][t])
    wt = float(e.wt_power[t])
    from parkies.model.resources import hvac as H

    tmin, tmax = H.comfort_bounds(e, t)
    hp = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    mu = float(e._grid_mu(t, pv, wt, bs + 1.0))
    sig = e.carbon_load.signal(e, t, price=float(d["price"][t]), mu=mu,
                               base_load=bs, hvac_load=float(hp.sum()),
                               renewable=pv + wt)
    envlp = e.ges_env.compute(e, t, hp, signal=sig)
    coord = build_signals(e, sig, bs=bs, hp=hp, pv=pv, wt=wt, envlp=envlp)
    expected_pnet = float(bs + np.sum(hp) + envlp.ev_must_ch_total - pv - wt)
    assert coord.p_net0 == pytest.approx(expected_pnet, abs=1e-9)
    cap_scale = max(float(cfg.grid_contract_cap), 1.0)
    assert coord.surplus == pytest.approx(min(max(-coord.p_net0 / cap_scale, 0.0), 1.0))
    assert coord.scarcity == pytest.approx(min(max(coord.p_net0 / cap_scale, 0.0), 1.0))
    assert coord.surplus * coord.scarcity == pytest.approx(0.0)
    # 影子价必须与队列只读视图一致（不能有第二套尺度）。
    qp = e.queues.shadow_prices()
    assert coord.qC == pytest.approx(qp["qC"])
    assert coord.qT == pytest.approx(qp["qT"])
    assert coord.qB == pytest.approx(qp["qB"])
    assert coord.qE == pytest.approx(qp["qE"])
    assert coord.qT_arr.shape == e.queues.comfort.shape
    assert coord.qE_arr.shape == (e.ev.n_types,)


# ===========================================================================
# 6. 安全投影（parkies/model/constraints/safety.py）
# ===========================================================================
def test_project_ev_caps_v2g_and_forces_charge(env):
    """GSAOM EV 投影：不可用车型清零、V2G 后仍可恢复、截止缺口下强制充电。

    防的回归：幽灵 V2G（放完电到不了离站目标）、可恢复时被多余强制充电、
    以及守卫静默失效（Active 标志为 0 却宣称安全）。
    """
    from parkies.model.constraints.safety import project_ev

    cfg, e = env
    e.reset()
    n = int(e.ev.n_types)
    dt, eta_dis = float(cfg.dt), float(e.ev.eta_dis)
    margin_kwh = float(cfg.gsaom_ev_guard_charge_margin_kwh)

    # t=0：只有可用车型参与；无截止缺口时不得凭空添加充电功率。
    projected, diag = project_ev(e, 0, [-1.0] * n)
    assert int(diag["GSAOMEVGuardActive"]) == 1
    assert len(projected) == n
    req_kw = [float(x) for x in str(diag["EVGuardRequiredChargeKWByType"]).split(",")]
    for i in range(n):
        assert -1.0 - 1e-12 <= projected[i] <= 1.0 + 1e-12
        if not bool(e.ev_avail[i, 0]):
            assert projected[i] == 0.0, "不可用车型必须被清零"
        elif req_kw[i] <= float(cfg.gsaom_ev_guard_eps_kw):
            assert projected[i] <= 0.0, "无截止缺口时不得强制充电"

    # t=11：taxi 进入最后可恢复窗口，-1 必须被裁到"离站前仍可恢复"的功率。
    projected11, _diag11 = project_ev(e, 11, [-1.0] * n)
    st_taxi = e.ev_ctrl.state(e, 11, 1)
    assert st_taxi.available
    dep = _ev._ev_next_departure_slot(e, 1, 11)
    assert dep is not None
    future_slots = sum(1.0 for k in range(11 + 1, int(dep) + 1) if bool(e.ev_avail[1, k]))
    drive_to_dep = float(np.sum(e.ev_drive_by_type[1, 11:int(dep) + 1]))
    future_charge = st_taxi.p_ch * e.ev.eta_ch * future_slots * dt
    margin_before = (st_taxi.soc + future_charge - drive_to_dep
                     - st_taxi.target - margin_kwh)
    assert margin_before > 0.0
    ed_grid = abs(float(projected11[1])) * st_taxi.p_dis  # 电网侧放电功率
    assert 0.0 < abs(float(projected11[1])) < 1.0, "靠近离站时 V2G 必须被裁剪"
    # 放电后仍满足离站目标：允许的余量不得被透支。
    assert margin_before - ed_grid * dt / eta_dis >= -1e-6

    # t=16：private 处于最后窗口且截止缺口不可恢复 => 负动作必须翻成充电。
    projected16, diag16 = project_ev(e, 16, [-1.0] * n)
    st16 = e.ev_ctrl.state(e, 16, 0)
    req16 = [float(x) for x in str(diag16["EVGuardRequiredChargeKWByType"]).split(",")]
    assert st16.urgent_deficit > 0.0
    assert req16[0] > 0.0
    # 守卫公式：required_e = target + 离站前行驶 − soc − 窗口内可充，再折成功率。
    dep16 = _ev._ev_next_departure_slot(e, 0, 16)
    assert dep16 == 16  # 当前就是最后一个可用时隙
    drive16 = float(np.sum(e.ev_drive_by_type[0, 16:int(dep16) + 1]))
    required_e = max(0.0, st16.target + drive16 + margin_kwh - st16.soc)
    required_kw = min(st16.p_ch, required_e / max(e.ev.eta_ch * dt, 1e-9))
    expected_norm = min(1.0, required_kw / max(st16.p_ch, 1e-9))
    assert projected16[0] == pytest.approx(expected_norm, abs=1e-9)
    assert projected16[0] > 0.0, "截止缺口下 V2G 意图必须被翻转为充电"
    assert int(diag16["GSAOMEVGuardActive"]) == 1
    # 不可用车型（此处 taxi/bus/logistic）依旧清零。
    for i in range(1, n):
        assert projected16[i] == 0.0


def test_project_bes_respects_recoverable_band_and_mutual_exclusion(env):
    """GSAOM BES 投影：SOC 落在可恢复带内、充放互斥、功率不越界。

    防的回归：终端恢复带 low>high 被静默吞掉（守卫失效）、同时充放造成无效循环。
    """
    from parkies.model.constraints.safety import project_bes

    cfg, e = env
    e.reset()
    eta_ch, eta_dis, dt = float(cfg.eta_ch), float(cfg.eta_dis), float(cfg.dt)
    pmax = float(cfg.bes_p_max)

    # 下界违规：SOC=200 时放 300kW 会跌破动态下限 => 放电被裁（或改成充电）。
    e.soc = 200.0
    bc, bd, diag = project_bes(e, 0, 0.0, 300.0)
    assert int(diag["GSAOMBESGuardActive"]) == 1
    assert int(diag["GSAOMBESGuardTriggered"]) == 1
    assert 0.0 <= bc <= pmax + 1e-9 and 0.0 <= bd <= pmax + 1e-9
    assert not (bc > 1e-9 and bd > 1e-9), "投影后不得同时充放"
    soc_after = 200.0 + eta_ch * bc * dt - bd * dt / eta_dis
    assert soc_after >= float(diag["BESGuardRecoverableLower"]) - 1e-6

    # 上界违规：SOC=840 时多充 300kW 会超过终端可恢复上限 => 充电被裁。
    e.soc = 840.0
    bc_hi, bd_hi, diag_hi = project_bes(e, 0, 300.0, 0.0)
    assert int(diag_hi["GSAOMBESGuardTriggered"]) == 1
    assert bc_hi <= pmax + 1e-9 and bd_hi <= pmax + 1e-9
    soc_after_hi = 840.0 + eta_ch * bc_hi * dt - bd_hi * dt / eta_dis
    assert soc_after_hi <= float(diag_hi["BESGuardRecoverableUpper"]) + 1e-6
    # 回退到 inactive 分支时也必须返回非负功率。
    bc_off, bd_off, _d = project_bes(e, 0, -5.0, -7.0)
    assert bc_off == 0.0 and bd_off == 0.0


def test_project_hvac_bounded_and_reports_correction(env):
    """GSAOM HVAC 投影：输出在 [0, p_max]，并向报告写入一致的触发标志。

    防的回归：HVAC 守卫空转（Active=0 但承诺了安全）、修正量与标志不同步。
    """
    from parkies.model.constraints.safety import project_hvac

    cfg, e = env
    e.reset()
    n_b = int(cfg.n_buildings)
    pmax = np.asarray(cfg.hvac_p_max, dtype=float)
    hp0 = np.full(n_b, 50.0)
    hp1, diag = project_hvac(e, 10, hp0)
    assert int(diag["GSAOMHVACGuardActive"]) == 1
    hp1 = np.asarray(hp1, dtype=float)
    assert hp1.shape == (n_b,)
    assert np.all(np.isfinite(hp1))
    assert np.all(hp1 >= -1e-12)
    assert np.all(hp1 <= pmax + 1e-9)
    corr = float(np.sum(np.abs(hp1 - hp0)))
    assert float(diag["HVACGuardCorrectionKW"]) == pytest.approx(corr, abs=1e-9)
    assert int(diag["GSAOMHVACGuardTriggered"]) == int(corr > float(cfg.gsaom_hvac_guard_eps_kw))
    assert float(diag["HVACGuardPowerAfterKW"]) == pytest.approx(float(np.sum(hp1)), abs=1e-6)
    # HVAC 关闭时投影必须全零（而不是把输入的 50kW 原样放行）。
    hp_off, diag_off = project_hvac(e, 10, hp0, hvac_enabled=False)
    assert np.allclose(np.asarray(hp_off, dtype=float), 0.0)
    assert int(diag_off["GSAOMHVACGuardActive"]) == 1


def test_project_carbon_trims_flex_but_protects_service_charge(env):
    """GSAOM 碳守卫：预算超额时削减柔性充电，但不得削减 BES/EV 的必需服务充电。

    防的回归：碳守卫把 EV 必须充电/BES 终端恢复充电也削掉（用安全预算换短时碳指标）。
    """
    from parkies.model.constraints.safety import project_carbon
    from parkies.model.resources import hvac as H

    cfg, e = env
    e.reset()
    t = 10
    tmin, tmax = H.comfort_bounds(e, t)
    hp0 = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    bs = float(e.data["base"][:, t].sum())
    pv = float(e.data["pv"][t])
    zeros_hp = np.zeros(int(cfg.n_buildings))

    # 预算充足（净购电为 0）：不得触发，输出原样返回。
    e.cum_emission = 0.0
    _hp, bc_same, bd_same, ev_same, diag_ok = project_carbon(
        e, t, 100.0, zeros_hp, 600.0, 0.0, 0.0, 0.0, [0.0] * e.ev.n_types,
        bes_required_now=0.0, price=0.5, mu=0.5)
    assert int(diag_ok["GSAOMCarbonGuardActive"]) == 1
    assert int(diag_ok["GSAOMCarbonGuardTriggered"]) == 0
    assert bc_same == pytest.approx(0.0) and bd_same == pytest.approx(0.0)
    assert np.allclose(np.asarray(ev_same, dtype=float), 0.0)

    # 预算几乎耗尽：必须触发；排放下降、BES 充电不低于必需量、EV 柔性被削。
    e.cum_emission = float(cfg.carbon_daily_quota) - 5.0
    ev_actions = [1.0] * e.ev.n_types
    hp_out, bc_out, bd_out, ev_out, diag = project_carbon(
        e, t, bs, hp0, pv, 0.0, 200.0, 0.0, ev_actions,
        bes_required_now=50.0, price=1.12, mu=0.6)
    assert int(diag["GSAOMCarbonGuardTriggered"]) == 1
    assert 0.0 <= float(diag["CarbonGuardPredEmissionAfter"]) <= float(
        diag["CarbonGuardPredEmissionBefore"]) + 1e-9
    assert float(diag["CarbonGuardEmissionReduction"]) > 0.0
    assert bc_out >= 50.0 - 1e-9, "碳守卫不得削减 BES 终端恢复必需充电"
    assert bc_out <= 200.0 + 1e-9
    assert bd_out >= 0.0
    ev_out = np.asarray(ev_out, dtype=float)
    assert np.all(ev_out >= 0.0) and np.all(ev_out <= 1.0 + 1e-12)
    assert float(diag["CarbonGuardEVFlexTrimKW"]) > 0.0


def test_gsaom_report_delta_contract(env):
    """GSAOM 报告契约：delta=safe−coord、correction=Σ|delta|、长度不齐时补零对齐。

    防的回归：论文面报告与实际动作修正量不一致（审计列不可信）。
    """
    from parkies.model.constraints.safety import UnifiedGSAOM

    cfg, e = env
    rep = UnifiedGSAOM.build_report([1.0, 2.0], [1.5, 1.0],
                                    coord_violation_report={}, executed_violation_report={})
    assert np.allclose(rep.delta_action, np.array([0.5, -1.0]))
    assert rep.correction_magnitude == pytest.approx(1.5)
    assert rep.active_constraint_flags == "comfort=0;bes=0;ev=0;carbon=0"
    # 长度不齐：按 max 长度右侧补零后相减。
    rep_pad = UnifiedGSAOM.build_report([1.0], [1.0, 2.0, 3.0])
    assert np.allclose(rep_pad.delta_action, np.array([0.0, 2.0, 3.0]))
    assert rep_pad.correction_magnitude == pytest.approx(5.0)
    diag = rep.as_diag()
    assert diag["GSAOM_CorrectionMagnitude"] == pytest.approx(1.5)
    assert "GSAOM_DeltaAction" in diag


# ===========================================================================
# 7. 边际协调（parkies/model/coordination/marginal.py）
# ===========================================================================
def test_candidate_collector_threshold_filter(env):
    """候选收集器只放行 pmax>0 且 mv 严格大于正门槛的候选。

    防的回归：零/负边际候选进入排序（会挤占预算、制造无谓动作）。
    """
    from parkies.model.coordination.marginal import CandidateCollector

    cfg, e = env
    c = CandidateCollector(cfg)
    threshold = float(cfg.mv_low_positive_threshold)
    c.add("bes", 0, "ch", threshold - 1e-9, 10.0)   # 低于门槛
    c.add("bes", 1, "ch", threshold, 10.0)          # 恰好等于门槛（不算 >）
    c.add("bes", 2, "ch", threshold + 1e-9, 0.0)    # pmax=0
    assert len(c) == 0
    c.add("bes", 3, "ch", threshold + 1e-3, 10.0, "g")
    assert len(c) == 1
    item = c.items[0]
    assert item["kind"] == "bes" and item["idx"] == 3
    assert item["dir"] == "ch" and item["group"] == "g"
    assert item["mv"] == pytest.approx(threshold + 1e-3)
    assert item["pmax"] == pytest.approx(10.0)


def test_allocate_orders_by_marginal_value_within_budget(env):
    """分配必须按边际价值从高到低，且总量不超过组预算。

    防的回归：排序漏掉/反向（低价值动作先吃掉预算），或组预算被突破。
    """
    from parkies.model.coordination.marginal import allocate

    cfg, e = env
    e.reset()
    t = 10
    states = e.ev_ctrl.all_states(e, t)
    n = e.ev.n_types
    ev_actions = [0.0] * n
    ch = np.zeros(n)
    dis = np.zeros(n)
    must = np.zeros(n)
    diag = {k: 0.0 for k in (
        "coord_trim_kw", "coord_hvac_release_kw", "coord_surplus_absorb_kw",
        "coord_bes_support_kw", "coord_ev_v2g_kw", "coord_ev_charge_kw",
        "coord_queue_release_kw", "EV_FlexBudgetUsed", "EV_V2GBudgetUsed",
        "mv_charge_kw", "mv_discharge_kw")}
    candidates = [
        {"kind": "ev", "idx": 2, "dir": "ch", "mv": 0.5, "pmax": 6.0, "group": "ev_ch"},
        {"kind": "ev", "idx": 0, "dir": "ch", "mv": 0.9, "pmax": 6.0, "group": "ev_ch"},
    ]
    group_left = {"ev_ch": 10.0}
    p_net0 = 1000.0
    hp, bc, bd, out_actions, p_net, group_left, diag = allocate(
        candidates, env=e, cfg=cfg, envlp=None, ev_states=states, t=t, signal=None,
        hp=np.zeros(int(cfg.n_buildings)), bc=0.0, bd=0.0, ev_actions=ev_actions,
        ch=ch, dis=dis, must=must, p_net=p_net0, group_left=group_left, diag=diag,
        renewable_score=0.0, qC_norm=0.0)
    # idx=0 的 mv 更高，应先拿到 6kW；组预算 10kW 剩 4kW 给 idx=2。
    assert diag["EV_FlexBudgetUsed"] == pytest.approx(10.0)
    assert group_left["ev_ch"] == pytest.approx(0.0)
    assert out_actions[0] == pytest.approx(min(1.0, 6.0 / states[0].p_ch), abs=1e-12)
    assert out_actions[2] == pytest.approx(min(1.0, 4.0 / states[2].p_ch), abs=1e-12)
    assert out_actions[0] > out_actions[2] > 0.0
    assert p_net == pytest.approx(p_net0 + 10.0)
    assert np.all(np.asarray(out_actions) <= 1.0 + 1e-12)


def test_allocate_keeps_charge_discharge_mutually_exclusive(env):
    """同一 BES 的充/放候选只能执行一个方向（后执行方向覆盖先执行方向）。

    防的回归：充放同时执行（无效循环损耗，供电侧仍按净值记账）。
    """
    from parkies.model.coordination.marginal import allocate

    cfg, e = env
    e.reset()
    t = 10
    states = e.ev_ctrl.all_states(e, t)
    n = e.ev.n_types
    diag = {k: 0.0 for k in (
        "coord_trim_kw", "coord_hvac_release_kw", "coord_surplus_absorb_kw",
        "coord_bes_support_kw", "coord_ev_v2g_kw", "coord_ev_charge_kw",
        "coord_queue_release_kw", "EV_FlexBudgetUsed", "EV_V2GBudgetUsed",
        "mv_charge_kw", "mv_discharge_kw")}
    candidates = [
        {"kind": "bes", "idx": 0, "dir": "ch", "mv": 0.9, "pmax": 50.0, "group": "bes_ch"},
        {"kind": "bes", "idx": 0, "dir": "dis", "mv": 0.8, "pmax": 50.0, "group": "bes_dis"},
    ]
    p_net0 = 1000.0
    hp, bc, bd, out_actions, p_net, group_left, diag = allocate(
        candidates, env=e, cfg=cfg, envlp=None, ev_states=states, t=t, signal=None,
        hp=np.zeros(int(cfg.n_buildings)), bc=0.0, bd=0.0,
        ev_actions=[0.0] * n, ch=np.zeros(n), dis=np.zeros(n), must=np.zeros(n),
        p_net=p_net0, group_left={"bes_ch": 100.0, "bes_dis": 100.0}, diag=diag,
        renewable_score=0.0, qC_norm=0.0)
    assert not (bc > 1e-9 and bd > 1e-9), "同一 BES 不得同时充放"
    assert max(bc, bd) == pytest.approx(50.0)
    assert bc == pytest.approx(0.0) and bd == pytest.approx(50.0)
    # 净负荷先 +50 再 −50，应回到初始值（互斥不是叠加）。
    assert p_net == pytest.approx(p_net0)


def test_marginal_algorithm_dispatch_bounded_and_reproducible(env):
    """论文边际协调器：输出有界、充放互斥、且同输入两次调用完全一致。

    防的回归：协调器写入/读取隐藏状态导致不可复现；分配结果越界或同时充放。
    """
    from parkies.model.coordination import marginal as M
    from parkies.model.resources import hvac as H

    cfg, e = env
    e.reset()
    t = 10
    d = e.data
    bs = float(d["base"][:, t].sum())
    pv = float(d["pv"][t])
    wt = float(e.wt_power[t])
    tmin, tmax = H.comfort_bounds(e, t)
    hp0 = np.asarray(H.comfort_neutral_baseline_power(e, t, np.asarray(tmin), np.asarray(tmax)))
    mu = float(e._grid_mu(t, pv, wt, bs + 1.0))
    sig = e.carbon_load.signal(e, t, price=float(d["price"][t]), mu=mu,
                               base_load=bs, hvac_load=float(hp0.sum()),
                               renewable=pv + wt)
    e._aggregate_resource_intent = {
        "hvac_ch": 0.5, "hvac_dis": 0.0, "bes_ch": 0.5, "bes_dis": 0.0,
        "ev_flex": 0.3, "ev_v2g": 0.0}
    args = dict(bs=bs, hp=hp0, pv=pv, wt=wt, bc=0.0, bd=0.0,
                ev_actions=[0.0] * e.ev.n_types, bes_required_now=0.0,
                signal=sig, hvac_enabled=True, comfort_on=True, hvac_min=0.0)
    out1 = M.marginal_algorithm(e, t, **args)
    out2 = M.marginal_algorithm(e, t, **args)
    hp1, bc1, bd1, ev1, diag1 = out1
    hp2, bc2, bd2, ev2, diag2 = out2
    # 可复现：同输入两次调用逐值一致。
    assert np.array_equal(np.asarray(hp1), np.asarray(hp2))
    assert bc1 == pytest.approx(bc2) and bd1 == pytest.approx(bd2)
    assert np.array_equal(np.asarray(ev1), np.asarray(ev2))
    for key in ("mv_candidate_count", "mv_charge_kw", "mv_discharge_kw"):
        assert diag1[key] == pytest.approx(diag2[key])
    # 有界与互斥。
    hp1 = np.asarray(hp1, dtype=float)
    assert hp1.shape == (int(cfg.n_buildings),)
    assert np.all(np.isfinite(hp1))
    assert np.all(hp1 >= -1e-12) and np.all(hp1 <= np.asarray(cfg.hvac_p_max) + 1e-9)
    assert 0.0 <= bc1 <= float(cfg.bes_p_max) + 1e-9
    assert 0.0 <= bd1 <= float(cfg.bes_p_max) + 1e-9
    assert not (bc1 > 1e-9 and bd1 > 1e-9)
    assert len(ev1) == e.ev.n_types
    assert np.all(np.asarray(ev1, dtype=float) >= -1.0 - 1e-12)
    assert np.all(np.asarray(ev1, dtype=float) <= 1.0 + 1e-12)
    assert int(diag1["mv_candidate_count"]) > 0
    assert float(diag1["mv_charge_kw"]) >= 0.0


# ===========================================================================
# 8. 阶段量（parkies/model/phases.py）
# ===========================================================================
def test_step_temperature_and_power_balance_identities(env, env_no_hvac_guard):
    """阶段 4/5：功率平衡恒等式 + 室内温度热平衡公式。

    防的回归：电网购电漏项（如漏减放电）或热模型系数写错（thermal_a/internal_gain_b/chi 耦合）。
    """
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    _obs, _reward, _done, info = e.step(a)
    # 功率平衡：gb = max(0, 基荷 + HVAC + BES 充 + EV 充 − 风光 − BES 放 − EV 放)
    gb_expected = max(0.0, float(info["base_load"] + info["hvac_total"] + info["bes_ch"]
                                + info["ev_ch"] - info["pv"] - info["wt"]
                                - info["bes_dis"] - info["ev_dis"]))
    assert float(info["grid_buy"]) == pytest.approx(gb_expected, abs=1e-9)
    assert float(info["grid_buy"]) >= 0.0

    # 温度演化：用关掉 HVAC 安全投影的环境反推阶段 1 的 hp（真实热模型，不 mock）。
    cfg2, e2 = env_no_hvac_guard
    e2.reset()
    t = 10
    for _ in range(t):
        e2.step(np.zeros(int(cfg2.action_dim), dtype=float))
    assert e2.t == t
    d = e2.data
    hp_pre = _neutral_baseline_power(e2, t)
    temp0 = np.asarray(e2.temp, dtype=float).copy()
    _o, _r, _done, info2 = e2.step(np.zeros(int(cfg2.action_dim), dtype=float))
    assert float(info2["hvac_total"]) == pytest.approx(float(np.sum(hp_pre)), abs=1e-6)
    expected = (np.asarray(cfg2.thermal_a) * temp0
                + (1.0 - np.asarray(cfg2.thermal_a)) * d["tout"][t]
                + np.asarray(cfg2.internal_gain_b) * d["internal"][:, t]
                + float(cfg2.thermal_chi) * np.asarray(cfg2.hvac_b) * hp_pre)
    assert np.allclose(np.asarray(e2.temp, dtype=float), expected, atol=1e-9), (
        "室内温度必须严格等于一阶热平衡式，否则热模型系数/耦合项被改动")


def test_step_soc_updates_match_dispatch(env):
    """阶段 6：BES/EV 的 SOC 更新必须严格等于本步充放电能量（含行驶能耗）。

    防的回归：阶段 6 与资源 step 两套口径（重复扣行驶能耗、漏乘效率、缺裁剪）。
    """
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    for _ in range(7):  # 推进到 t=7：此时 private 有 480kWh 行驶能耗，能暴露漏减/重复减
        e.step(a)
    assert e.t == 7
    dt = float(cfg.dt)
    soc0 = float(e.soc)
    soc_ev0 = np.asarray(e.soc_ev, dtype=float).copy()
    _obs, _r, _done, info = e.step(a)
    # BES 恒等式（精确）。
    expected_bes = float(np.clip(
        soc0 + cfg.eta_ch * float(info["bes_ch"]) * dt
        - float(info["bes_dis"]) * dt / cfg.eta_dis,
        cfg.bes_soc_min, cfg.bes_soc_max))
    assert float(e.soc) == pytest.approx(expected_bes, abs=1e-9)
    assert cfg.bes_soc_min - 1e-9 <= float(e.soc) <= cfg.bes_soc_max + 1e-9
    # EV 恒等式：info 的功率字符串保留 0.1kW，故用 0.2kWh 容差。
    ec_pt = np.array([float(x) for x in str(info["ev_ch_by_type"]).split(",")])
    ed_pt = np.array([float(x) for x in str(info["ev_dis_by_type"]).split(",")])
    assert ec_pt.shape == (e.ev.n_types,) and ed_pt.shape == (e.ev.n_types,)
    drive = np.asarray(e.ev_drive_by_type[:, 7], dtype=float)
    expected_ev = np.clip(
        soc_ev0 + e.ev.eta_ch * ec_pt * dt - ed_pt * dt / e.ev.eta_dis - drive,
        np.asarray(e.ev.min_kwh_by_type, dtype=float),
        np.asarray(e.ev.soc_max, dtype=float))
    actual_ev = np.asarray(e.soc_ev, dtype=float)
    assert np.allclose(actual_ev, expected_ev, atol=0.2), (
        f"SOC 更新与充放电/行驶能耗不守恒: actual={actual_ev} expected={expected_ev}")
    for i in range(e.ev.n_types):
        assert e.ev.min_kwh_by_type[i] - 1e-6 <= actual_ev[i] <= e.ev.soc_max[i] + 1e-6


def test_step_emission_and_renewable_identities(env):
    """阶段 4/9：碳排放 = mu·购电·dt；可再生能源消纳/弃电分解必须守恒。

    防的回归：碳排单位/系数错（累积排放虚高/虚低）、弃电与消纳重复或漏计。
    """
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    prev_cum = 0.0
    info = None
    for _ in range(13):  # 推进到白天（t=12）以获得非零风光
        _obs, _r, _done, info = e.step(a)
        em_step = float(info["cum_emission"]) - prev_cum
        assert em_step == pytest.approx(float(info["mu_grid"]) * float(info["grid_buy"]) * cfg.dt,
                                       abs=1e-9)
        assert em_step >= 0.0
        prev_cum = float(info["cum_emission"])
    # 阶段 9 的分解恒等式（info 对可再生量保留 1 位小数，故用 0.06 容差）。
    ren_available = float(info["ren_available"])
    assert ren_available == pytest.approx(float(info["pv"] + info["wt"]), abs=0.06)
    assert ren_available > 0.0, "t=12 应有非零风光出力"
    demand = (float(info["base_load"]) + float(info["hvac_total"])
              + float(info["bes_ch"]) + float(info["ev_ch"]))
    used = min(ren_available, demand)
    curtail = max(0.0, ren_available - demand)
    assert float(info["ren_used_total"]) == pytest.approx(used, abs=0.06)
    assert float(info["ren_curtail"]) == pytest.approx(curtail, abs=0.06)
    assert float(info["renewable_utilization"]) == pytest.approx(used / ren_available, abs=1e-3)
    assert used + float(info["ren_curtail"]) == pytest.approx(ren_available, abs=0.1)


def test_step_drift_components_match_info(env):
    """阶段 11/13：info 里的漂移分量必须与耦合漂移同源、且所有队列非负。

    防的回归：报告用一套漂移、奖励用另一套（审计列与训练目标脱节）；
    队列最大值/裁剪丢了导致负积压进入观测。
    """
    cfg, e = env
    e.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    _obs, reward, _done, info = e.step(a)
    dcomp = np.asarray(info["d_components"], dtype=float)
    assert dcomp.shape == (6,)
    assert np.all(np.isfinite(dcomp))
    assert float(info["d_coupled"]) == pytest.approx(float(np.sum(dcomp[:4])), abs=1e-6), (
        "默认配置下电网/峰值队列不进核心，d_coupled 必须等于前四项之和")
    assert reward == pytest.approx(float(info["reward"]))
    assert np.isfinite(reward)
    # 所有队列（核心+诊断）都必须非负。
    assert np.all(np.asarray(info["q_hvac"], dtype=float) >= 0.0)
    for key in ("q_soc", "q_carbon", "q_peak", "q_grid", "q_subsidy"):
        assert float(info[key]) >= 0.0, f"{key} 出现负值"
    assert np.all(np.asarray(info["q_ev_deadline"], dtype=float) >= 0.0)
    assert np.all(np.asarray(info["q_ev_demand"], dtype=float) >= 0.0)


def test_step_reproducible_across_identical_envs(base_env):
    """同 seed 的两个环境、同一动作序列必须给出逐位相同的观测/奖励/关键状态。

    防的回归：step 里引入未播种的随机数或与调用顺序相关的隐藏状态。
    """
    cfg, e1 = _fresh(base_env)
    _cfg2, e2 = _fresh(base_env)
    e1.reset()
    e2.reset()
    np.random.seed(12345)
    actions = [np.zeros(int(cfg.action_dim), dtype=float),
               np.full(int(cfg.action_dim), 0.3, dtype=float),
               np.full(int(cfg.action_dim), -0.2, dtype=float)]
    for act in actions:
        obs1, r1, done1, info1 = e1.step(act)
        obs2, r2, done2, info2 = e2.step(act)
        assert np.array_equal(np.asarray(obs1), np.asarray(obs2))
        assert done1 == done2
        assert r1 == pytest.approx(r2, abs=1e-12)
        assert np.array_equal(np.asarray(info1["soc_ev"], dtype=float),
                              np.asarray(info2["soc_ev"], dtype=float))
        for key in ("soc", "cum_emission", "grid_buy", "d_coupled", "temp_mean"):
            assert float(info1[key]) == pytest.approx(float(info2[key]), abs=1e-12)


def test_single_ev_type_end_to_end(single_ev_env):
    """单车型（n_types=1）边界：观测维度、队列长度、SOC 边界与一步演化都必须正常。

    防的回归：逐车型数组在 n=1 时被压缩成标量/广播错误；state_dim 与真实观测不一致。
    """
    cfg, e = single_ev_env
    obs = e.reset()
    assert e.ev.n_types == 1
    assert cfg.state_dim == len(obs), "单车型下 state_dim 必须等于实际观测长度"
    assert len(e.queues.ev_deadline) == 1
    assert len(e.queues.ev_demand) == 1
    states = e.ev_ctrl.all_states(e, 0)
    assert len(states) == 1
    before = float(e.soc_ev[0])
    a = np.zeros(int(cfg.action_dim), dtype=float)
    _obs, reward, _done, info = e.step(a)
    assert np.isfinite(reward)
    assert len(str(info["ev_ch_by_type"]).split(",")) == 1
    assert len(str(info["ev_dis_by_type"]).split(",")) == 1
    assert e.ev.min_kwh_by_type[0] - 1e-6 <= float(e.soc_ev[0]) <= e.ev.soc_max[0] + 1e-6
    # 零动作 + 无必须充电时，SOC 变化只能来自行驶能耗/物理裁剪。
    assert abs(float(e.soc_ev[0]) - before) <= float(e.ev.cap_by_type[0]) + 1e-6