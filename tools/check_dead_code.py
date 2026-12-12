# -*- coding: utf-8 -*-
"""死代码检测：未被引用的函数/方法/类 + 不可达语句。

用法
----
    python tools/check_dead_code.py
    python tools/check_dead_code.py --json

判定规则
--------
1. 收集全仓库所有 def / class 的名字。
2. 收集所有引用：ast.Name（直接调用）与 ast.Attribute（obj.method()）。
3. 名字只出现在字符串字面量里、不出现在引用里的，单独列为「疑似动态分发」，
   需要人工确认（例如 _MOD 注册表、getattr 分发、图表注册表）。
4. 跳过 dunder 方法、main、被装饰器修饰的定义（装饰器可能完成注册）。

注意：这是静态近似。真正的动态分发（getattr 拼名字）仍可能漏判，
删除前必须跑 tests 与 tools/regression.py。
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_TERMINATORS = (ast.Return, ast.Raise, ast.Break, ast.Continue)


def _py_files() -> list[Path]:
    return [p for p in sorted(ROOT.rglob("*.py"))
            if "__pycache__" not in p.parts and ".regression_scratch" not in p.parts]


def _collect(path: Path):
    """返回 (定义列表, 引用集合, 字符串里的标识符集合, 不可达列表)。"""
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [], set(), set(), []

    defs = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            if name.startswith("__") and name.endswith("__"):
                continue
            if path.name.startswith("test_") and name.startswith("test_"):
                continue  # pytest 按约定发现测试，无需显式调用
            if name == "main":
                continue
            if node.decorator_list:
                continue
            defs.append((name, node.lineno, type(node).__name__))

    refs: set[str] = set()
    strs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strs.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value))

    unreachable = []
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for i, stmt in enumerate(block[:-1]):
                if isinstance(stmt, _TERMINATORS):
                    unreachable.append((stmt.lineno, block[i + 1].lineno))
    return defs, refs, strs, unreachable


def main(argv: list[str]) -> int:
    files = _py_files()
    per_file = {p: _collect(p) for p in files}

    all_refs: set[str] = set()
    all_strs: set[str] = set()
    for _, refs, strs, _ in per_file.values():
        all_refs |= refs
        all_strs |= strs

    dead: list[dict] = []
    dynamic: list[dict] = []
    for path, (defs, _, _, _) in per_file.items():
        for name, lineno, kind in defs:
            if name in all_refs:
                continue
            rec = {"file": path.relative_to(ROOT).as_posix(),
                   "line": lineno, "name": name, "kind": kind}
            (dynamic if name in all_strs else dead).append(rec)

    unreachable = []
    for path, (_, _, _, un) in per_file.items():
        for lo, hi in un:
            unreachable.append({"file": path.relative_to(ROOT).as_posix(),
                                "after": lo, "dead_from": hi})

    if "--json" in argv:
        print(json.dumps({"dead": dead, "dynamic": dynamic,
                          "unreachable": unreachable}, ensure_ascii=False, indent=2))
        return 0

    print(f"扫描 {len(files)} 个文件")
    print()
    print(f"=== 完全未被引用（{len(dead)}）===")
    for r in dead:
        print(f"  {r['file']}:{r['line']}  {r['kind']} {r['name']}")
    print()
    print(f"=== 只在字符串里出现，疑似动态分发（{len(dynamic)}）===")
    for r in dynamic:
        print(f"  {r['file']}:{r['line']}  {r['kind']} {r['name']}")
    print()
    print(f"=== 不可达语句（{len(unreachable)}）===")
    for r in unreachable:
        print(f"  {r['file']}: 第 {r['dead_from']} 行起不可达（第 {r['after']} 行已 return/raise/break/continue）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
