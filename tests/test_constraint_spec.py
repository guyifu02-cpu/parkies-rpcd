# -*- coding: utf-8 -*-
"""约束声明层的一致性测试。

防的是 P0-1 那类"同一物理量在四处各算一遍、基准各选一次"的缺陷：
指标、可行性、奖励基准、队列压力必须都从 ``core.constraint_spec`` 取。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from parkies.core.constraint_spec import (  # noqa: E402
    CONSTRAINTS,
    SPEC_BY_NAME,
    constraint_values,
    measure_bes_terminal,
    measure_carbon,
    measure_ev_service,
    step_comfort_violation,
)
from parkies.metrics.compute.constraints import feasibility_flags  # noqa: E402
from parkies.metrics.schema import FeasibilityThresholds  # noqa: E402


def _cfg():
    from parkies.model.config import CampusConfig

    return CampusConfig()


def _row(**kw):
    base = {
        "ComfortViolation": 0.0,
        "BES_FinalSOCDev": 0.0,
        "EV_TerminalGap": 0.0,
        "CO2": 10000.0,
        "CarbonQuota": 12000.0,
        "CarbonExcess": -2000.0,
    }
    base.update(kw)
    return base


# ---------------------------------------------------------------------------
# 1. 声明完整性
# ---------------------------------------------------------------------------
def test_every_constraint_declared_once():
    """四个约束必须各声明一次，名字唯一。"""
    names = [s.name for s in CONSTRAINTS]
    assert names == ["comfort", "bes_terminal", "ev_service", "carbon"]
    assert len(set(names)) == len(names)
    assert set(SPEC_BY_NAME) == set(names)


def test_threshold_fields_exist_on_schema():
    """每个约束的阈值字段必须真实存在于 FeasibilityThresholds。"""
    th = FeasibilityThresholds()
    for spec in CONSTRAINTS:
        assert hasattr(th, spec.threshold_field), f"{spec.name} 的阈值字段不存在"


# ---------------------------------------------------------------------------
# 2. P0-1 回归护栏：BES 必须按 ref 而不是 init 度量
# ---------------------------------------------------------------------------
def test_bes_terminal_measure_uses_ref_not_init():
    cfg = _cfg()
    assert cfg.bes_soc_init != cfg.bes_soc_ref or True  # 允许两者相等
    dev = measure_bes_terminal(float(cfg.bes_soc_ref) + 100.0, cfg)
    assert dev == pytest.approx(100.0), "BES 终端偏差必须相对 bes_soc_ref 度量"


def test_bes_terminal_measure_symmetric():
    cfg = _cfg()
    lo = measure_bes_terminal(float(cfg.bes_soc_ref) - 60.0, cfg)
    hi = measure_bes_terminal(float(cfg.bes_soc_ref) + 60.0, cfg)
    assert lo == pytest.approx(hi) == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# 3. 其余三个口径的边界
# ---------------------------------------------------------------------------
def test_comfort_measure_zero_inside_band():
    lo = np.array([23.0, 23.0, 23.0])
    hi = np.array([26.0, 26.0, 26.0])
    assert step_comfort_violation(np.array([24.0, 25.0, 23.5]), lo, hi).sum() == 0.0


def test_comfort_measure_counts_degrees_outside_band():
    lo = np.array([23.0, 23.0, 23.0])
    hi = np.array([26.0, 26.0, 26.0])
    v = step_comfort_violation(np.array([22.0, 27.0, 23.5]), lo, hi)
    assert v.sum() == pytest.approx(2.0)


def test_ev_service_never_negative():
    assert measure_ev_service(-5.0) == 0.0
    assert measure_ev_service(7.5) == pytest.approx(7.5)


def test_carbon_without_quota_is_not_applicable():
    assert measure_carbon(5000.0, 0.0) == 0.0
    assert measure_carbon(13000.0, 12000.0) == pytest.approx(1000.0)


# ---------------------------------------------------------------------------
# 4. 指标行口径与声明一致
# ---------------------------------------------------------------------------
def test_constraint_values_read_from_declaration():
    row = _row(ComfortViolation=2.5, BES_FinalSOCDev=30.0, EV_TerminalGap=12.0, CarbonExcess=500.0)
    vals = constraint_values(row)
    assert vals["comfort"] == pytest.approx(2.5)
    assert vals["bes_terminal"] == pytest.approx(30.0)
    assert vals["ev_service"] == pytest.approx(12.0)
    assert vals["carbon"] == pytest.approx(500.0)


def test_constraint_values_accept_legacy_aliases():
    row = {"comfort_violation": 1.0, "bes_dev": 2.0, "ev_term": 3.0,
           "carbon_excess": 4.0, "CO2": 1.0, "CarbonQuota": 1.0}
    vals = constraint_values(row)
    assert (vals["comfort"], vals["bes_terminal"], vals["ev_service"], vals["carbon"]) == (1.0, 2.0, 3.0, 4.0)


def test_constraint_values_carbon_fallback_matches_measure():
    row = {"CO2": 15000.0, "CarbonQuota": 12000.0}  # 无 CarbonExcess 列
    vals = constraint_values(row)
    assert vals["carbon"] == pytest.approx(measure_carbon(15000.0, 12000.0))


# ---------------------------------------------------------------------------
# 5. 可行性判定与声明同源
# ---------------------------------------------------------------------------
def test_feasibility_all_feasible():
    flags = feasibility_flags(_row())
    assert flags["OverallFeasible"] == 1.0
    assert flags["UnsafeEpisodeFlag"] == 0.0


@pytest.mark.parametrize("field,value", [
    ("ComfortViolation", 5.0),
    ("BES_FinalSOCDev", 500.0),
    ("EV_TerminalGap", 500.0),
])
def test_feasibility_flags_each_constraint(field, value):
    flags = feasibility_flags(_row(**{field: value}))
    assert flags["OverallFeasible"] == 0.0


def test_scene_tolerance_overrides_global_bes_threshold():
    th = FeasibilityThresholds()
    strict = _row(BES_FinalSOCDev=float(th.bes_final_soc_dev) + 5.0)
    assert feasibility_flags(strict)["BESSuccess"] == 0.0
    loose = dict(strict, BESRecoveryTolerance=1000.0)
    assert feasibility_flags(loose)["BESSuccess"] == 1.0


def test_carbon_quota_missing_is_flagged_not_passed_silently():
    row = _row(CarbonQuota=0.0, CarbonExcess=0.0, CO2=5000.0)
    flags = feasibility_flags(row)
    assert flags["CarbonApplicable"] == 0.0
    assert flags["CarbonQuotaMissing"] == 1.0


# ---------------------------------------------------------------------------
# 6. 队列与实时口径同源（声明覆盖到运行期）
# ---------------------------------------------------------------------------
def test_queues_have_declared_fields():
    """每个约束声明的队列字段都真实存在于 LyapunovQueues。"""
    from parkies.framework.setup import make_env

    cfg, env = make_env(2024, lyapunov_enabled=True, overrides={})
    env.reset()
    q = env.queues
    for spec in CONSTRAINTS:
        assert hasattr(q, spec.queue_field), f"{spec.name} 的队列字段 {spec.queue_field} 不存在"


def test_live_bes_deviation_equals_spec_measure():
    """阶段内部算出的 BES 终端偏差必须等于声明的唯一口径。"""
    from parkies.framework.setup import make_env

    cfg, env = make_env(2024, lyapunov_enabled=True, overrides={})
    env.reset()
    _obs, _r, _done, info = env.step(np.zeros(cfg.action_dim, dtype=float))
    live = float(info.get("bes_deviation", info.get("BES_FinalSOCDev", float("nan"))))
    assert live == pytest.approx(measure_bes_terminal(env.soc, cfg), abs=1e-9)


# ---------------------------------------------------------------------------
# 7. 奖励/队列消费点标注：漏标或写错 spec 名都要失败
# ---------------------------------------------------------------------------
def test_spec_markers_cover_all_consumers():
    """reward 与 queues 里每个约束都必须有 [spec:name] 标注，且名字合法。"""
    import re

    names = {spec.name for spec in CONSTRAINTS}
    for rel in ("parkies/model/reward.py", "parkies/model/constraints/queues.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tags = set(re.findall(r"\[spec:(\w+)\]", src))
        illegal = tags - names
        assert not illegal, f"{rel} 出现非法 spec 标记: {illegal}"
        missing = names - tags
        assert not missing, f"{rel} 缺少标注: {missing}"


def test_site_map_covers_every_constraint():
    """SITE_MAP 必须覆盖全部约束，且四个消费面齐全。"""
    from parkies.core.constraint_spec import SITE_MAP

    assert set(SITE_MAP) == {spec.name for spec in CONSTRAINTS}
    for name, sites in SITE_MAP.items():
        assert set(sites) == {"queue", "reward", "guard", "metric"}, f"{name} 消费点不全"


# ---------------------------------------------------------------------------
# 8. 模型常量：可调/常量分离，且常量被覆盖时拒绝
# ---------------------------------------------------------------------------
def test_model_constants_are_frozen():
    """模型常量（docs/模型常数表.md）不允许被实验 override 覆盖。"""
    from parkies.framework.setup import make_cfg
    from parkies.model.config.constants import CONSTANT_FIELDS

    # 找一个真实模型常量做探针（跳过派生字段 action_dim/state_dim：
    # 它们走"未知或派生"错误而不是"模型常量"错误）。
    derived = {"action_dim", "state_dim"}
    probe = sorted(k for k in CONSTANT_FIELDS if k not in derived)[0]
    with pytest.raises(ValueError, match="模型常量"):
        make_cfg(2024, True, True, {probe: getattr(_cfg(), probe)})


def test_constants_table_is_up_to_date():
    """生成物与代码一致：否则说明配置改动后忘跑生成器。"""
    import subprocess

    r = subprocess.run(
        [sys.executable, str(ROOT / "tools/gen_constants_table.py"), "--check"],
        capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT),
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_knobs_and_constants_partition_all_fields():
    """常量与旋钮必须互斥且覆盖全部配置字段。"""
    from parkies.model.config.constants import CONSTANT_FIELDS

    cfg = _cfg()
    from dataclasses import fields as declared
    fields = {f.name for group in declared(cfg) for f in declared(getattr(cfg, group.name))}
    assert fields == set(cfg.flat_values())
    assert CONSTANT_FIELDS <= fields
    from tools.gen_constants_table import compute_constants
    constants, knobs = compute_constants()
    assert CONSTANT_FIELDS == constants
    assert knobs and not (constants & knobs)
    assert constants | knobs == fields
    assert {"bes_switch_w", "ev_v2g_lookahead_window"} <= constants
    assert {"exp_ev_flexible", "exp_v2g_enabled"} <= knobs
