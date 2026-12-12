# -*- coding: utf-8 -*-
"""输出当前代码结构：目录树 + 行数 + parkies 内部依赖分层。

用法
----
    python tools/structure_report.py
"""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def line_count(p: Path) -> int:
    return len(p.read_text(encoding="utf-8").splitlines())


def main() -> int:
    files = [p for p in sorted(ROOT.rglob("*.py"))
             if "__pycache__" not in p.parts and ".regression_scratch" not in p.parts]

    by_dir: dict[str, list[tuple[str, int]]] = defaultdict(list)
    total = 0
    for p in files:
        rel = p.relative_to(ROOT)
        n = line_count(p)
        total += n
        top = rel.parts[0] if len(rel.parts) > 1 else "(根目录)"
        by_dir[top].append((rel.as_posix(), n))

    print(f"=== Python 源码共 {len(files)} 个文件、{total} 行 ===")
    for d in sorted(by_dir, key=lambda k: -sum(n for _, n in by_dir[k])):
        rows = sorted(by_dir[d], key=lambda r: -r[1])
        print(f"\n[{d}]  {sum(n for _, n in rows)} 行 / {len(rows)} 文件")
        for rel, n in rows[:12]:
            print(f"    {n:5d}  {rel}")
        if len(rows) > 12:
            print(f"    ... 另有 {len(rows) - 12} 个文件")

    print("\n=== parkies 内部依赖（被依赖层 <- 依赖它的模块）===")
    edges: dict[str, set[str]] = defaultdict(set)
    for p in files:
        if "parkies" not in p.parts:
            continue
        src = p.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            mod = None
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("parkies"):
                mod = node.module
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("parkies"):
                        mod = a.name
            if mod:
                parts = mod.split(".")
                layer = ".".join(parts[1:3]) if len(parts) > 2 else (parts[1] if len(parts) > 1 else "?")
                edges[layer].add(src.split("/")[1] if src.count("/") > 1 else src)
    for layer in sorted(edges):
        print(f"    {layer:26s} <- {sorted(edges[layer])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
