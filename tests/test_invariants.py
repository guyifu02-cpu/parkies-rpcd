# -*- coding: utf-8 -*-
"""结构不变量：重构过程中必须始终成立。

每个阶段完成后会在此追加对应的不变量，失败即表示该阶段引入了回归。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


from helpers import make_env as _make_env  # noqa: E402


# ---------------------------------------------------------------------------
# 环境维度
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lyapunov", [True, False])
@pytest.mark.parametrize("overrides", [
    {},
    {"hvac_esoc_in_state": False},
    {"ev_enabled": False},
    {"n_buildings": 6, "n_clusters": 2},
])
def test_state_dim_matches_observation(lyapunov, overrides):
    """cfg.state_dim 必须等于实际观测长度，否则网络第一层维度错配。"""
    cfg, env = _make_env(lyapunov, overrides)
    obs = env.reset()
    assert cfg.state_dim == len(obs), (
        f"state_dim={cfg.state_dim} 与观测长度 {len(obs)} 不一致（overrides={overrides}）"
    )


@pytest.mark.parametrize("lyapunov", [True, False])
def test_action_dim_is_positive_and_consistent(lyapunov):
    cfg, env = _make_env(lyapunov, {})
    env.reset()
    assert cfg.action_dim > 0
    assert env.prev_action.shape == (cfg.action_dim,)


# ---------------------------------------------------------------------------
# 智能体
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["lyddpg", "ddpg", "td3", "sac"])
def test_agent_action_shape_and_range(algo):
    """act() 必须返回 [-1,1] 内、长度等于 action_dim 的 float32 向量。"""
    from parkies.agents.registry import build_agent

    cfg, env = _make_env(algo == "lyddpg", {})
    s = env.reset()
    agent = build_agent(algo, cfg, len(s), device="cpu")
    a = np.asarray(agent.act(s, explore=False))
    assert a.shape == (cfg.action_dim,)
    assert a.dtype == np.float32
    assert np.all(a >= -1.0) and np.all(a <= 1.0)


@pytest.mark.parametrize("algo", ["lyddpg", "ddpg", "td3", "sac"])
def test_agent_interface_is_uniform(algo):
    """所有算法必须实现同一套 act/update/save/load 契约，训练循环不得按算法名分支。"""
    import inspect

    from parkies.agents.registry import build_agent

    cfg, env = _make_env(algo == "lyddpg", {})
    s = env.reset()
    agent = build_agent(algo, cfg, len(s), device="cpu")

    assert list(inspect.signature(agent.act).parameters) == ["state", "explore"]
    assert list(inspect.signature(agent.update).parameters) == []
    assert agent.algo == algo
    for name in ("_act", "_update", "_state_dict", "_load_state_dict", "push",
                 "save", "load", "random_action", "decay_noise", "set_episode",
                 "update_stats", "soft_update"):
        assert hasattr(agent, name), f"{algo} 缺少统一接口成员 {name}"


@pytest.mark.parametrize("algo", ["lyddpg", "ddpg", "td3", "sac"])
def test_noise_scales_cover_action_dim(algo):
    """探索噪声尺度不得短于动作维度（否则广播报错）。"""
    from parkies.agents.registry import build_agent

    cfg, env = _make_env(algo == "lyddpg", {})
    s = env.reset()
    agent = build_agent(algo, cfg, len(s), device="cpu")
    scales = getattr(agent, "noise_scales", None)
    if scales is not None:
        assert len(scales) >= cfg.action_dim, (
            f"{algo}: noise_scales 长度 {len(scales)} < action_dim {cfg.action_dim}"
        )


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
def test_registry_exposes_expected_algorithms():
    from parkies.agents.registry import available

    assert set(available()) == {"ddpg", "lyddpg", "sac", "td3"}


def test_unknown_algorithm_raises_with_available_list():
    from parkies.agents.registry import build_agent

    cfg, env = _make_env(True, {})
    env.reset()
    with pytest.raises(ValueError, match="Available"):
        build_agent("not-an-algo", cfg, cfg.state_dim, device="cpu")


# ---------------------------------------------------------------------------
# 可行性口径：全库只允许一套阈值
# ---------------------------------------------------------------------------
def test_single_feasibility_threshold_source():
    """宽松的 SuccessThresholds 与重复实现必须已删除。"""
    from parkies.metrics import compute, schema

    assert hasattr(schema, "FeasibilityThresholds")
    assert not hasattr(schema, "SuccessThresholds")
    assert not hasattr(schema, "SafeRLThresholds")
    assert not hasattr(compute, "_success_metrics")
    assert not hasattr(compute, "safe_success_flags")
    assert hasattr(compute, "feasibility_flags")


def test_checkpoint_and_metrics_share_thresholds():
    """检查点选择与指标计算必须对同一行给出同一个可行结论。"""
    from parkies.framework.checkpoint import checkpoint_feasibility_metrics
    from parkies.metrics.compute import feasibility_flags

    # BES 终端偏差 60 kWh：严格阈值 80 判通过，旧宽松阈值 50 会判失败
    row = {"ComfortViolation": 0.0, "BES_FinalSOCDev": 60.0,
           "EV_TerminalGap": 0.0, "CO2": 100.0, "CarbonQuota": 200.0}
    flags = feasibility_flags(row)
    ckpt = checkpoint_feasibility_metrics(row)
    assert flags["BESSuccess"] == 1.0
    assert flags["OverallFeasible"] == ckpt["CheckpointOverallFeasible"] == 1.0


def test_metrics_no_longer_emit_legacy_success_columns():
    """SuccessRate / OverallSuccess 已合并进 OverallFeasible。"""
    from parkies.framework.evaluate import compute_metrics, rollout_policy
    from parkies.framework.policies import rule_policy

    cfg, env = _make_env(True, {})
    m = compute_metrics(rollout_policy(env, rule_policy), cfg, env)
    assert "OverallFeasible" in m
    for legacy in ("SuccessRate", "OverallSuccess", "success_rate"):
        assert legacy not in m, f"仍残留旧口径列 {legacy}"


# ---------------------------------------------------------------------------
# 指标列一致性：生产者 / schema 登记表 / 绘图层三方对齐
# ---------------------------------------------------------------------------
def test_metric_columns_aligned():
    """指标列必须三方对齐，且绘图层不得硬编码可行阈值（P0-3 回归守卫）。"""
    import subprocess
    import sys

    gate = ROOT / "tools" / "check_metric_columns.py"
    r = subprocess.run([sys.executable, str(gate)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout


# ---------------------------------------------------------------------------
# CSV 落盘：不得出现重复列名
# ---------------------------------------------------------------------------
def test_write_rows_csv_dedupes_explicit_fieldnames(tmp_path):
    """显式列名含重复时必须去重（曾导致 E1_by_seed.csv 出现重复表头）。"""
    from parkies.framework.io import write_rows_csv

    out = tmp_path / "dup.csv"
    write_rows_csv(out, [{"a": 1, "b": 2}], fieldnames=["a", "b", "a"])
    assert out.read_text(encoding="utf-8-sig").splitlines()[0] == "a,b"


def test_write_rows_csv_union_has_no_duplicate_columns(tmp_path):
    from parkies.framework.io import write_rows_csv

    out = tmp_path / "union.csv"
    write_rows_csv(out, [{"a": 1}, {"b": 2}, {"a": 3, "c": 4}])
    cols = out.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert cols == ["a", "b", "c"]

# ---------------------------------------------------------------------------
# 跨阶段数据流：13 个阶段共享 152 个局部变量，靠 docstring 数据流表导航。
# 该表此前是手工粘贴的静态文本、已出现漂移且无人发现；这里把它变成可回归的门禁。
# ---------------------------------------------------------------------------
def _phase_flow_module():
    import importlib.util

    p = ROOT / "tools" / "check_phase_flow.py"
    spec = importlib.util.spec_from_file_location("check_phase_flow", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _phase_tree():
    import ast

    src = (ROOT / "parkies" / "model" / "phases.py").read_text(encoding="utf-8")
    return ast.parse(src)


def test_phase_flow_table_matches_code():
    """docstring 里的阶段数据流表必须与代码实际一致（AST 重算后逐项比对）。"""
    import ast

    mod = _phase_flow_module()
    tree = _phase_tree()
    _ph, owned, _reads = mod.analyze(tree)
    doc = ast.get_docstring(tree, clean=False) or ""
    claimed, _titles = mod.parse_claimed(doc)
    for i in sorted(owned):
        assert i in claimed, f"阶段 {i} 缺少数据流条目"
        miss = sorted(owned[i] - claimed.get(i, set()))
        extra = sorted(claimed.get(i, set()) - owned[i])
        assert not miss and not extra, (
            f"阶段 {i} 数据流表与代码漂移: 缺={miss} 多={extra}"
        )


def test_no_forward_reference_between_phases():
    """任何阶段不得消费“只由更晚阶段写入”的共享变量（否则阶段顺序无意义）。"""
    mod = _phase_flow_module()
    tree = _phase_tree()
    ph, writes, reads = mod.analyze(tree)
    bad = mod.forward_refs(ph, writes, reads)
    assert not bad, "前向引用: " + ", ".join(f"阶段{i}读阶段{j}写的{v}" for i, v, j in bad)


def test_bes_terminal_deviation_uses_reference_not_initial():
    """BES 终端偏差必须相对 bes_soc_ref 度量（P0-1 回归守卫）。

    机制（BES 队列 / 边缘协调器 / GSAOM 守卫 / 状态特征）把 BES 推向 bes_soc_ref，
    指标若按 bes_soc_init 度量，会在扫描 bes_soc_ref 时制造假的“失效边界”。
    """
    from parkies.framework.evaluate import rollout_policy
    from parkies.framework.policies import purelyap_policy

    cfg, env = _make_env(True, {"bes_soc_ref": 600.0})
    traj = rollout_policy(env, purelyap_policy)
    last = traj[-1]
    dev = float(last["bes_deviation"])
    end = float(last["bes_end"])
    assert abs(dev - abs(end - cfg.bes_soc_ref)) < 1e-6, (
        f"BES_FinalSOCDev={dev} 不是 |末值 {end} - ref {cfg.bes_soc_ref}|"
    )
    assert dev <= 80.0, f"偏差 {dev} 超过严格阈值 80 kWh（BES 终端恢复被判不可行）"


def test_ev_discharge_reserves_driving_energy():
    """V2G 放电上限必须预留本步行驶能耗（P0-6 回归守卫）。

    否则会出现“幽灵放电”：电网按请求量收电、碳信用按满额计，
    但电池 SOC 被硬地板截断，车里根本没有那么多电。
    """
    from parkies.model.physics.devices import HeterogeneousEVFleet

    cfg, env = _make_env(True, {})
    fleet = HeterogeneousEVFleet(cfg)
    t = fleet.types[0]
    cap = t[1] * t[2]
    soc_min = t[7] * cap
    start_soc = soc_min + 60.0
    drive = 40.0
    fleet.soc[0] = start_soc
    actions = [-1.0] + [0.0] * (fleet.n_types - 1)
    drives = [drive] + [0.0] * (fleet.n_types - 1)
    _soc_new, _ec, _ed, _ec_pt, ed_pt = fleet.step(actions, 0.0, 1.12, drives, cfg.dt, 0.5)
    raw = start_soc - ed_pt[0] * cfg.dt / fleet.eta_dis - drive
    assert raw >= soc_min - 1e-6, (
        f"放电后 SOC={raw:.2f} 低于下限 {soc_min:.2f}：放电量未预留行驶能耗"
    )
    avail = max(0.0, start_soc - drive - soc_min)
    assert ed_pt[0] <= avail * fleet.eta_dis / cfg.dt + 1e-6, (
        f"放电量 {ed_pt[0]:.2f} 超过物理可交付量"
    )


# ---------------------------------------------------------------------------
# 安全层：不允许静默失效
# ---------------------------------------------------------------------------
def test_guard_failures_clean_on_normal_run():
    """正常运行时，守卫不应出现任何降级记录。"""
    from parkies.core.diagnostics import failure_counts
    from parkies.model.constraints.safety import gsaom_failure_counts

    cfg, env = _make_env(True, {})
    env.reset()
    for _ in range(3):
        env.step(np.zeros(cfg.action_dim, dtype=float))
    assert gsaom_failure_counts(env) == {}, f"正常运行时守卫降级: {gsaom_failure_counts(env)}"
    # 全库统一的降级计数器也必须为空：任何静默降级都要在这里暴露。
    assert failure_counts(env) == {}, f"正常运行时出现静默降级: {failure_counts(env)}"


def test_guard_failure_recorder_counts():
    """降级记录器必须真的累加，且默认返回空。"""
    from parkies.model.constraints.safety import _record_guard_failure, gsaom_failure_counts

    import warnings

    cfg, env = _make_env(True, {})
    assert gsaom_failure_counts(env) == {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _record_guard_failure(env, "probe")
        _record_guard_failure(env, "probe")
    assert gsaom_failure_counts(env) == {"probe": 2}


def test_no_silent_guard_failures():
    """safety.py 的每个 project_* 里，异常分支都必须调用降级记录器。"""
    import ast

    src = (ROOT / "parkies/model/constraints/safety.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    offenders = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("project_")]:
        for try_ in [n for n in ast.walk(fn) if isinstance(n, ast.Try)]:
            for h in try_.handlers:
                body = [ast.unparse(x) for x in h.body]
                if not any("_record_guard_failure" in b for b in body):
                    offenders.append(f"{fn.name}:L{h.lineno} -> {body}")
    assert not offenders, "发现静默失效的守卫分支:\n" + "\n".join(offenders)


def test_regression_checkpoint_digest_uses_basename():
    from tools.regression import _clean, _digest

    first = {"checkpoint": "a/ddpg.pt", "time": 1.0}
    moved = {"checkpoint": "b/ddpg.pt", "time": 2.0}
    assert _clean(first) == _clean(moved) == {"checkpoint": "ddpg.pt"}
    assert _digest(first) == _digest(moved)
    assert _digest(first) != _digest({"checkpoint": "b/sac.pt"})
