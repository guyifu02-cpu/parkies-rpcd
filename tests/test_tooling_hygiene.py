# -*- coding: utf-8 -*-
"""工程整洁回归（第六轮 · 工具 / 文档层）。

守住四类约定，任何一条被破坏都会在这里失败：

1. 已确认"全仓无人引用"的工具与死函数不得复活；
2. tools/check_dead_code.py 自身不得回退：
   - 注册型装饰器（@register / @as_cases / @pytest.mark.parametrize）豁免；
   - 透明型装饰器（@staticmethod / @property）不豁免；
   - "from x import y as z" 里的 y 算一次引用
     （否则被别名导入的活函数会被误报成死代码）；
3. docs/ 的两层分类（现状权威 / 历史轮次报告）与判定规则必须写在
   docs/README.md 里，且不能漏登记文档；
4. 现状权威文档里"当前单测数量"必须唯一、不得是历史过期值，
   并且与本次实测收集到的用例数一致。

本文件只做静态解析（AST + 文本）与纯文本比对，不导入 parkies 运行时，秒级完成。
"""
from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

#: 现状权威文档：改代码时必须同步（见 docs/README.md 第一节）
AUTHORITATIVE_DOCS = (
    "第四章实验.md", "参数手册.md", "模型常数表.md", "状态表示.md",
    "模块化与时间尺度.md", "奖励函数说明.md", "协调器职责.md", "队列职责.md",
    "安全投影统一.md", "ev_边界统一.md", "论文修订清单_第四章.md",
)

#: 历史轮次报告：过程留档，数字是当时的快照（见 docs/README.md 第二节）
HISTORICAL_DOCS = (
    "算法减法_设计说明.md", "算法减法_第三轮结果.md", "算法减法_第四轮结果.md",
    "算法减法_第五轮结果.md", "优化分析_第五轮.md", "优化分析_第六轮.md",
    "第一性原理与删减空间.md", "策略贡献验证.md", "SafeBC评估.md",
    "调度重构与验证.md", "代码质量清单.md", "代码复杂度检测.md",
)

#: 已确认过期、不得再作为"当前计数"出现的单测数量
FROZEN_STALE_COUNTS = frozenset({29, 217, 222, 223, 254, 257, 269, 273, 275, 278})

#: 现状权威文档里"当前单测数量"的统一写法：当前 **N passed**
CURRENT_COUNT_RE = re.compile(r"当前\s*\*{0,2}\s*(\d+)\s+passed")

#: 扫描"可执行引用"用的后缀（文档 .md 里的提及是历史记录，不算引用）
CODE_SUFFIXES = {".py", ".ps1", ".toml", ".cfg", ".ini", ".yml", ".yaml", ".bat", ".cmd"}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _load_check_dead_code():
    """按路径加载 tools/check_dead_code.py（不污染 sys.path）。"""
    spec = importlib.util.spec_from_file_location("_cdc_tooling_hygiene",
                                                  ROOT / "tools" / "check_dead_code.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _defined_names(path: Path) -> set:
    tree = ast.parse(_read(path))
    return {n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


# ------------------------------------------------------------------ 1. 工具清理
def test_pack_for_figures_tool_removed():
    """pack_for_figures.py 全仓无人引用（代码 / 文档 / README / demo.ps1 / pyproject），
    已删除，不得复活。"""
    for rel in ("pack_for_figures.py", "tools/pack_for_figures.py"):
        assert not (ROOT / rel).exists(), f"{rel} 已删除，不得复活"


def test_no_executable_reference_to_pack_for_figures():
    """删除后，任何可执行文件里都不得再引用 pack_for_figures
    （docs 里的提及属历史报告，允许保留）。"""
    needle = "pack_for_" + "figures"      # 拆开写：本文件自身也会被扫到
    here = Path(__file__).resolve()
    offenders = []
    for p in ROOT.rglob("*"):
        if p.suffix.lower() not in CODE_SUFFIXES or not p.is_file():
            continue
        if "__pycache__" in p.parts or ".regression_scratch" in p.parts:
            continue
        if p.resolve() == here:
            continue
        if needle in _read(p):
            offenders.append(p.relative_to(ROOT).as_posix())
    assert not offenders, f"仍有可执行文件引用 {needle}：{offenders}"


def test_dead_functions_removed():
    """已确认无人调用的死函数不得复活（含字符串动态调用核实后的结论）。"""
    targets = {
        "parkies/model/constraints/queues.py": ("QueueSpec",),
        "parkies/model/physics/devices.py": ("carbon_tax",),
        "plotting/code/pfig/io.py": ("apply_grid", "minmax_score"),
    }
    for rel, names in targets.items():
        defined = _defined_names(ROOT / rel)
        for name in names:
            assert name not in defined, f"{rel} 的死函数 {name} 已删除，不得复活"


def test_first_num_is_alive_not_dead():
    """core.numeric.first_num 被多个模块以别名导入，是活代码。
    死代码工具曾因只统计 ast.Name、不统计 ast.alias 而误报它。"""
    from parkies.core.numeric import first_num  # noqa: F401

    importers = []
    for p in (ROOT / "parkies").rglob("*.py"):
        tree = ast.parse(_read(p))
        for node in ast.walk(tree):
            if (isinstance(node, ast.ImportFrom)
                    and node.module == "parkies.core.numeric"
                    and any(a.name == "first_num" for a in node.names)):
                importers.append(p.relative_to(ROOT).as_posix())
    assert len(importers) >= 2, f"first_num 应至少被 2 个模块导入，实际 {importers}"


def test_fact_eval_harnesses_keep_kernel_structure():
    """两个 fact-eval harness 保持"kernel + 驱动"结构，不复制数值口径：
    check_policy_effect 复用 measure_round3 的实现。"""
    driver = _read(ROOT / "tools" / "check_policy_effect.py")
    kernel = _read(ROOT / "tools" / "measure_round3.py")
    assert "import measure_round3 as kernel" in driver
    assert "def run_sensitivity" in kernel
    assert "def render_sensitivity" in kernel


# --------------------------------------------------- 2. check_dead_code 自身不回退
def test_dead_code_tool_counts_aliased_imports(tmp_path):
    """"from pkg.mod import helper as _h" 里的 helper 算一次引用，
    否则被别名导入的活函数会被误报成死代码。"""
    cdc = _load_check_dead_code()
    sample = tmp_path / "sample.py"
    sample.write_text("from pkg.mod import helper as _h\n\n"
                      "def helper():\n    return 1\n", encoding="utf-8")
    defs, refs, _strs, _un = cdc._collect(sample)
    assert "helper" in {d[0] for d in defs}
    assert "helper" in refs, "别名导入必须计入引用"


def test_dead_code_tool_exempts_registration_decorators(tmp_path):
    """注册型装饰器（@register）会把被装饰者登记进注册表，不能据此判死。"""
    cdc = _load_check_dead_code()
    sample = tmp_path / "sample.py"
    sample.write_text("def register(f):\n    return f\n\n"
                      "@register\ndef registered():\n    return 1\n", encoding="utf-8")
    defs, _refs, _strs, _un = cdc._collect(sample)
    assert "registered" not in {d[0] for d in defs}


def test_dead_code_tool_keeps_transparent_decorators_checked(tmp_path):
    """透明型装饰器（@staticmethod / @property）不做豁免，照常参与死代码判定。"""
    cdc = _load_check_dead_code()
    sample = tmp_path / "sample.py"
    sample.write_text("class C:\n"
                      "    @staticmethod\n"
                      "    def helper():\n"
                      "        return 1\n", encoding="utf-8")
    defs, _refs, _strs, _un = cdc._collect(sample)
    assert "helper" in {d[0] for d in defs}


# ------------------------------------------------------------ 3. docs 分层与数字
def test_docs_readme_states_the_two_layers_and_the_rule():
    """docs/README.md 必须写明"现状权威 / 历史轮次报告"两类与判定规则。"""
    text = _read(DOCS / "README.md")
    assert "现状权威" in text
    assert "历史" in text
    assert "判定规则" in text
    assert "过期" in text


def test_docs_readme_registers_every_document():
    """README 的两张表必须覆盖 docs/ 下的全部文档，避免新增文档漏登记。"""
    text = _read(DOCS / "README.md")
    listed = set(re.findall(r"\[([^\]]+\.md)\]", text))
    actual = {p.name for p in DOCS.glob("*.md")} - {"README.md"}
    missing = sorted(actual - listed)
    assert not missing, f"docs/README.md 未登记：{missing}"
    unknown = sorted(listed - actual)
    assert not unknown, f"docs/README.md 登记了不存在的文档：{unknown}"


def test_historical_docs_do_not_claim_a_current_count():
    """历史轮次报告保留当时的数字快照，不得被改写成"当前计数"。"""
    offenders = []
    for name in HISTORICAL_DOCS:
        if CURRENT_COUNT_RE.search(_read(DOCS / name)):
            offenders.append(name)
    assert not offenders, f"历史报告不应带「当前 N passed」标记：{offenders}"


def test_current_count_is_unique_and_not_stale():
    """现状权威文档的"当前 N passed"必须唯一，且不是历史过期计数。"""
    per_doc = {}
    for name in AUTHORITATIVE_DOCS:
        hits = {int(m.group(1)) for m in CURRENT_COUNT_RE.finditer(_read(DOCS / name))}
        if hits:
            per_doc[name] = hits
    assert per_doc, "现状权威文档里应至少有一处「当前 N passed」标记"

    flat = {n for hits in per_doc.values() for n in hits}
    assert len(flat) == 1, f"现状权威文档的当前计数不一致：{per_doc}"

    count = flat.pop()
    assert count not in FROZEN_STALE_COUNTS, f"{count} 是已确认过期的计数"


def test_current_count_matches_collected(request):
    """文档里的当前计数必须与实测收集到的用例数一致（否则文档已过期）。"""
    readme = _read(DOCS / "README.md")
    hits = {int(m.group(1)) for m in CURRENT_COUNT_RE.finditer(readme)}
    assert len(hits) == 1, f"docs/README.md 的当前计数应唯一：{hits}"
    doc_count = hits.pop()

    collected = int(getattr(request.session, "testscollected", 0) or 0)
    if collected < 100:
        pytest.skip(f"只收集到 {collected} 条用例（非全量运行），跳过与全量计数比对")
    assert doc_count == collected, (
        "docs 里的当前单测计数已过期：文档写 %d，实测 %d。"
        "请同步更新 docs/README.md 与现状权威文档里的「当前 N passed」。"
        % (doc_count, collected)
    )
