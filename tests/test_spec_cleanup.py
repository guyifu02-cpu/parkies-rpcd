# -*- coding: utf-8 -*-
"""第六轮第 1 批瘦身的不变量：规格/配置/工具清理后仍然自洽。

本文件把本批的四类清理写成可执行断言：

1. **no-op 规格覆盖已删除**：被删的覆盖取值必须等于实验默认值（DEFAULTS+_PAPER），
   删除不改变任何配置；消融网格的"开启集合"仍然互不相同（消融没被抹平）。
2. **ev_types 补贴列已删除**：元组 14 列 -> 13 列，列名与 devices.py 的读取位置
   一一对应（位置相关，删错列会静默取到相邻列）。
3. **ev_demand 幽灵队列与 ev_queue_arrival_base 已删除**：队列不再更新、
   配置字段与族登记同步移除、占位字段恒 0 且不进观测。
4. **check_dead_code 的装饰器盲区已修**：只豁免真正做注册的装饰器，
   @staticmethod/@classmethod/@property 照常参与死代码判定。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from helpers import make_env as _make_env  # noqa: E402

# ---------------------------------------------------------------------------
# 1. no-op 规格覆盖
# ---------------------------------------------------------------------------
#: 被删掉的覆盖项 -> 其取值（必须等于实验默认，即"删了不改变任何配置"）
REMOVED_NOOP_OVERRIDES = {
    "carbon_load_core": True,
    "carbon_tax_enabled": False,
    "ev_enabled": True,
    "hvac_esoc_in_state": True,
    "marginal_ges_coord_enabled": True,
    "use_external_carbon_factor": True,
}


def _effective_defaults() -> dict:
    """实验默认值 = CampusConfig 默认 + framework/setup.py 的 _PAPER 协议层。"""
    from parkies.framework.setup import _PAPER
    from parkies.model.config import DEFAULTS

    return {**DEFAULTS, **_PAPER}


def test_removed_noop_overrides_are_really_redundant():
    """被删的覆盖项取值必须等于实验默认值，否则删除就改了行为。"""
    ref = _effective_defaults()
    for key, value in REMOVED_NOOP_OVERRIDES.items():
        assert ref[key] == value, f"{key} 的默认值不是 {value}，不能当 no-op 删"


def test_scenes_no_longer_carry_noop_overrides():
    """场景基线里不再出现这批与默认值相同的覆盖（避免"有覆盖"的错觉）。"""
    from specs.scenes import e1_medium_conflict_overrides, normal_base_overrides

    for ov in (normal_base_overrides(), e1_medium_conflict_overrides()):
        for key in REMOVED_NOOP_OVERRIDES:
            assert key not in ov, f"{key} 仍以 no-op 形式出现在场景覆盖里"


def test_mechanism_ablation_rows_keep_distinct_switch_sets():
    """M 系列：M0/M1 关闭协调器，M2/M3 用默认值开启（协调开关默认 True）。"""
    from specs.e_series import safe_mechanism_ablation_specs

    ref = _effective_defaults()
    rows = {c.label: c.overrides for c in safe_mechanism_ablation_specs()}
    coord = ("marginal_ges_coord_enabled", "unified_ges_coord_enabled")
    on = {label: frozenset(k for k in coord if ov.get(k, ref[k]))
          for label, ov in rows.items()}
    assert on["M0_ActorOnly"] == frozenset()
    assert on["M1_AddQueues"] == frozenset()
    assert on["M2_AddMarginalCoordinator"] == frozenset(coord)
    assert on["M3_Full_QueueCoordSafety"] == frozenset(coord)


def test_resource_ablation_rows_keep_distinct_switch_sets():
    """E6 资源消融：每行"保持灵活的资源集合"必须互不相同，删 no-op 不抹平消融。"""
    from specs.e_series import resource_ablation_specs

    ref = _effective_defaults()
    keys = ("exp_hvac_flexible", "exp_bes_flexible", "exp_ev_flexible", "exp_v2g_enabled")
    on = {c.label: frozenset(k for k in keys if c.overrides.get(k, ref[k]))
          for c in resource_ablation_specs()}
    assert on["R0_NoFlexibleGES"] == frozenset()
    assert on["R6_FullGES"] == frozenset(keys)
    assert len(set(on.values())) == len(on), "资源消融网格退化成重复行"


# ---------------------------------------------------------------------------
# 2. ev_types 补贴列
# ---------------------------------------------------------------------------
def test_ev_types_columns_dropped_subsidy():
    """ev_types 由 14 列变 13 列：补贴列删除，碳权重列前移到第 13 位。"""
    from parkies.model.config import DEFAULTS
    from parkies.model.config.meta import STRUCTURED

    meta = STRUCTURED["ev_types"]
    assert meta["inner_arity"] == 13
    assert meta["columns"][-1] == "carbon_w"
    assert "subsidy_w" not in meta["columns"]
    assert all(len(row) == 13 for row in DEFAULTS["ev_types"])


def test_spec_ev_fleet_rows_have_13_columns():
    """specs 里的每个车型元组都必须是 13 列（否则车队解析会错位）。"""
    import specs.ev as EV
    from specs.scenes import e1_medium_conflict_overrides

    makers = (EV.make_ev_types(), EV._ev_profile_private_dominant(),
              EV._ev_profile_taxi_like(), EV._ev_profile_public_service())
    for fleet in makers:
        assert all(len(row) == 13 for row in fleet)
    for row in e1_medium_conflict_overrides()["ev_types"]:
        assert len(row) == 13


def test_devices_reads_carbon_weight_at_last_column():
    """devices.py 的 V2G 意愿函数读最后一列（carbon_w），不得再读已删的补贴列。"""
    src = (ROOT / "parkies" / "model" / "physics" / "devices.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    idx = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == "t" and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, int)):
            idx.add(node.slice.value)
    assert 13 not in idx, "仍在读第 14 列（补贴列已删，碳权重已前移到索引 12）"
    assert 12 in idx, "V2G 碳权重必须读第 13 列（索引 12）"


# ---------------------------------------------------------------------------
# 3. ev_demand 幽灵队列与 ev_queue_arrival_base
# ---------------------------------------------------------------------------
def test_ev_queue_arrival_base_field_is_gone():
    """配置字段与族登记都必须删干净。"""
    from parkies.model.config import DEFAULTS
    from parkies.model.config.meta import all_fields

    assert "ev_queue_arrival_base" not in DEFAULTS
    assert "ev_queue_arrival_base" not in all_fields()


def test_no_source_reads_ev_queue_arrival_base():
    """全仓代码不得再引用 ev_queue_arrival_base（只允许文档提及历史）。"""
    hits = []
    for folder in ("parkies", "specs", "tools", "tests"):
        for p in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(p.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "ev_queue_arrival_base":
                    hits.append(f"{p.relative_to(ROOT).as_posix()}:{node.lineno}")
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                      and node.func.id == "getattr"
                      and any(isinstance(a, ast.Constant) and a.value == "ev_queue_arrival_base"
                              for a in node.args)):
                    hits.append(f"{p.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert not hits, f"仍有人读取 ev_queue_arrival_base: {hits}"


def test_ev_demand_queue_removed_from_diag_but_placeholder_is_zero():
    """ev_demand 队列已删：不再列入诊断队列，只留恒 0 占位（供诊断键 q_ev_demand）。"""
    import numpy as np

    from parkies.model.constraints.queues import DIAG_QUEUES, REMOVED_QUEUES

    assert "ev_demand" not in DIAG_QUEUES
    assert "ev_demand" in REMOVED_QUEUES

    cfg, env = _make_env(True, {})
    env.reset()
    a = np.zeros(int(cfg.action_dim), dtype=float)
    for _ in range(3):
        env.step(a)
    assert np.all(np.asarray(env.queues.ev_demand, dtype=float) == 0.0)


# ---------------------------------------------------------------------------
# 4. check_dead_code 的装饰器盲区
# ---------------------------------------------------------------------------
def _load_dead_code_tool():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_check_dead_code_under_test", ROOT / "tools" / "check_dead_code.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _first_def(src: str):
    """返回片段里第一个带装饰器的定义（装饰器判定只看它）。"""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.decorator_list):
            return node
    raise AssertionError("no decorated def found in snippet")


def test_check_dead_code_exempts_only_registration_decorators():
    """只豁免真正做注册的装饰器；透明型装饰器照常参与死代码判定。"""
    mod = _load_dead_code_tool()

    transparent = [
        "class A:\n    @staticmethod\n    def f():\n        pass\n",
        "class A:\n    @classmethod\n    def f(cls):\n        pass\n",
        "class A:\n    @property\n    def f(self):\n        pass\n",
    ]
    for src in transparent:
        assert mod._is_registered(_first_def(src)) is False, src

    registering = [
        "class A:\n    @register\n    def f():\n        pass\n",
        "import pytest\n@pytest.mark.parametrize('x', [1])\ndef f(x):\n    pass\n",
        "import pytest\n@pytest.fixture\ndef f():\n    pass\n",
        "from x import as_cases\n@as_cases('pair')\ndef f():\n    pass\n",
    ]
    for src in registering:
        assert mod._is_registered(_first_def(src)) is True, src


def test_check_dead_code_reports_dead_decorated_method():
    """回归：透明型装饰器下的死方法必须能被工具报出来（此前的盲区）。"""
    mod = _load_dead_code_tool()

    src = "\n".join(["class A:", "    @staticmethod", "    def dead_static():",
                     "        return 1", ""])
    node = ast.parse(src).body[0].body[0]
    assert node.name == "dead_static"
    assert mod._is_registered(node) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
