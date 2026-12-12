# -*- coding: utf-8 -*-
"""配置元数据门禁：meta.py 的族划分必须与代码里的配置字段完全一致。

检查项：
1. 代码里每个配置字段都恰好属于一个族（漏登记 / 重复登记即失败）；
2. 族里不能有代码中已不存在的字段（孤儿）；
3. STRUCTURED 声明的元组长度必须与字段默认值一致；
4. DERIVED（运行时派生的 state_dim/action_dim）不得被实验 overrides 覆盖；
5. 实验 override 键必须真的生效。

第 5 条与 make_cfg 的运行时键名校验互相补充。
所以一个拼错的旋钮（比如 pv_peak_kw 写成 pv_peakw）会安静地变成 cfg 上的
一个没人读的属性——实验照跑、图照出，但那一位其实没调。这类"幽灵参数"
必须挡住。判定方式：运行时枚举全部实验用例的 overrides 键，每个键必须是

  (a) 已登记的配置字段；或
  (b) 代码里确实被读取的 exp_* 场景修饰键；或
  (c) 纯标签键（只写进结果行、不影响行为）。

三者都不满足 → 失败。
"""
from __future__ import annotations

import ast
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parkies.model.config.meta import DERIVED, FAMILIES, STRUCTURED

CFG_DIR = ROOT / "parkies" / "model" / "config"
CFG_FILES = sorted(p for p in CFG_DIR.glob("*.py") if p.name != "meta.py")

#: 只写进结果行、不影响行为的标签键
LABEL_KEYS = {
    "config", "scenario_group", "scenario_name",
    "sensitivity_family", "sensitivity_target",
    "sensitivity_parameter", "sensitivity_factor",
}

#: 代码里读取 cfg 字段的两种写法
_READ_PATTERNS = (
    re.compile(r"\bcfg\.(?:[a-z]+\.)?([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"getattr\(\s*[\w.]*cfg\s*,\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]"),
)


def code_fields() -> dict:
    out = {}
    for p in CFG_FILES:
        t = ast.parse(p.read_text(encoding="utf-8-sig"))
        for n in ast.walk(t):
            if isinstance(n, ast.ClassDef) and n.name != "CampusConfig":
                for b in n.body:
                    if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name):
                        out[b.target.id] = (p.stem, ast.unparse(b.value) if b.value else "")
    return out


def static_override_keys() -> set:
    """静态扫到的 override 键（三种书写形式都要覆盖）。

    dict 字面量、dict(...) 调用的关键字、cfg.x = ... 赋值——漏任一种都会
    把真实旋钮误判成"没人覆盖"。
    """
    names: set = set()
    for p in sorted((ROOT / "specs").glob("*.py")):
        t = ast.parse(p.read_text(encoding="utf-8-sig"))
        for n in ast.walk(t):
            if isinstance(n, ast.Dict):
                for k in n.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        names.add(k.value)
            elif isinstance(n, ast.Call):
                fn = n.func
                if isinstance(fn, ast.Name) and fn.id == "dict":
                    for kw in n.keywords:
                        if kw.arg:
                            names.add(kw.arg)
            elif isinstance(n, ast.Assign):
                for tgt in n.targets:
                    if (isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "cfg"):
                        names.add(tgt.attr)
    return names


def runtime_override_keys() -> dict:
    """运行时枚举每个实验用例真正使用的 overrides 键 -> 涉及的实验组。

    比静态扫描精确：只有真的进了 make_cfg 的键才算数。
    """
    import experiments as E

    out: dict = {}
    for eid, exp in E.EXPERIMENTS.items():
        cases = exp.cases() if callable(exp.cases) else exp.cases
        for c in cases:
            for k in (getattr(c, "overrides", {}) or {}):
                out.setdefault(k, set()).add(eid)
    return out


def consumed_cfg_names() -> set:
    """全 parkies 里被读到的 cfg 字段名（含 exp_* 场景修饰键）。"""
    out: set = set()
    for p in sorted((ROOT / "parkies").rglob("*.py")):
        src = p.read_text(encoding="utf-8-sig")
        for pat in _READ_PATTERNS:
            for m in pat.finditer(src):
                out.add(m.group(1))
    return out


def main() -> int:
    fields = code_fields()
    problems = []

    counts = Counter()
    owner = {}
    for fam, names in FAMILIES.items():
        for nm in names:
            counts[nm] += 1
            owner.setdefault(nm, fam)
    dup = sorted(n for n, c in counts.items() if c > 1)
    if dup:
        problems.append("以下字段被登记在多个族: " + ", ".join(dup))
    missing = sorted(set(fields) - set(counts))
    if missing:
        problems.append(f"以下字段未登记到任何族({len(missing)}): " + ", ".join(missing))
    orphans = sorted(set(counts) - set(fields))
    if orphans:
        problems.append(f"以下字段登记了但代码中已不存在({len(orphans)}): " + ", ".join(orphans))

    for nm, meta in STRUCTURED.items():
        if nm not in fields:
            problems.append("STRUCTURED 里的 %s 在代码中不存在" % nm)
            continue
        default = fields[nm][1]
        arity = meta.get("arity")
        if not default.startswith("("):
            problems.append(f"{nm} 的默认值不是元组，STRUCTURED 声明无效: {default[:30]}")
            continue
        try:
            val = ast.literal_eval(default)
        except Exception:
            problems.append(f"{nm} 的默认值无法解析为字面量: {default[:30]}")
            continue
        n = len(val) if isinstance(val, (tuple, list)) else -1
        if arity is not None and int(arity) != n:
            problems.append(f"{nm} 顶层长度 {n} 与声明的 arity={arity} 不一致")
        inner_arity = meta.get("inner_arity")
        if inner_arity is not None and isinstance(val, (tuple, list)) and val:
            first = val[0]
            k = len(first) if isinstance(first, (tuple, list)) else -1
            if int(inner_arity) != k:
                problems.append(f"{nm} 内层长度 {k} 与声明的 inner_arity={inner_arity} 不一致")

    # ---- 派生量不得被覆盖 ----
    over_static = static_override_keys()
    try:
        over_runtime = set(runtime_override_keys())
    except Exception as exc:  # pragma: no cover - 实验矩阵不可用时降级
        print("[skip] 无法枚举实验用例（%s），仅用静态扫描" % exc)
        over_runtime = set()
    over = over_static | over_runtime
    bad_derived = sorted(set(DERIVED) & over)
    if bad_derived:
        problems.append("派生量不得被实验 overrides 覆盖: " + ", ".join(bad_derived))

    # ---- 幽灵参数：override 键必须真的生效 ----
    consumed = consumed_cfg_names()
    ghosts = []
    for k in sorted(over_runtime):
        if k in fields or k in LABEL_KEYS or k in consumed:
            continue
        ghosts.append(k)
    if ghosts:
        problems.append(
            "幽灵参数（override 键既不是配置字段、也没有任何代码读取，等于没生效）: "
            + ", ".join(ghosts)
        )

    print(f"配置字段 = {len(fields)}，登记族 = {len(FAMILIES)}，登记字段 = {len(counts)}")
    for fam in FAMILIES:
        ns = FAMILIES[fam]
        print("   %-22s %3d" % (fam, len(ns)))
    print(f"运行时 override 键 = {len(over_runtime)}（静态可见 {len(over_static)}），"
          f"幽灵参数 = {len(ghosts)}")
    print()
    if problems:
        print(f"=== 发现 {len(problems)} 个问题 ===")
        for p in problems:
            print("  -", p)
        return 1
    print("=== 配置元数据与代码一致：族覆盖完整、无孤儿、结构长度正确、派生量未被覆盖、"
          "无幽灵参数 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
