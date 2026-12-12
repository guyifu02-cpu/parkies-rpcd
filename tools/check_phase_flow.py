# -*- coding: utf-8 -*-
"""phases.py 阶段数据流检查器：校验 docstring 数据流表与代码一致 + 无前向引用。

表语义（唯一定义）：阶段 N 的条目 = 本阶段写入的 分组字段。
共享关系现在是显式的（状态对象.字段），不再依赖闭包 nonlocal。

用法: python tools/check_phase_flow.py [--fix]
"""
from __future__ import annotations
import argparse
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "parkies" / "model" / "phases.py"
BLOCK_HEAD = "阶段数据流（由 AST 提取，反映每个阶段写入的分组状态字段）："
HEADER_RE = re.compile(r"^\s*阶段 (\d+)\s+(.*?)（写入 (\d+) 个）\s*$")


def _phase_funcs(tree):
    return sorted([n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and re.fullmatch(r"_phase_\d+", n.name)],
                  key=lambda n: int(n.name.split("_")[-1]))


def _st_fields(node, store):
    groups = {arg.arg for arg in node.args.args if arg.annotation
              and ast.unparse(arg.annotation).endswith("State")}
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in groups:
            if isinstance(n.ctx, ast.Store) == store:
                out.add(f"{n.value.id}.{n.attr}")
    return out


def _phase_helpers(tree):
    """跟踪阶段的直接导入和模块内调用，拆分文件后仍校验实际的读写点。"""
    modules = {"parkies.model.dispatch", "parkies.model.reward", "parkies.model.step_info"}
    helpers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
               and not n.name.startswith("_phase_")}
    for imp in tree.body:
        if isinstance(imp, ast.ImportFrom) and imp.module in modules:
            path = TARGET.with_name(imp.module.split(".")[-1] + ".py")
            nodes = ast.parse(path.read_text(encoding="utf-8")).body
            for node in nodes:
                if isinstance(node, ast.FunctionDef):
                    if node.name in helpers:
                        raise ValueError(f"Ambiguous phase helper {node.name}")
                    helpers[node.name] = node
    return helpers


def _reachable(phase, helpers):
    pending = [phase]
    seen = set()
    while pending:
        node = pending.pop()
        if node.name in seen:
            continue
        seen.add(node.name)
        yield node
        for call in ast.walk(node):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                if call.func.id in helpers:
                    pending.append(helpers[call.func.id])


def analyze(tree):
    ph = _phase_funcs(tree)
    helpers = _phase_helpers(tree)
    writes, reads = {}, {}
    for i, phase in enumerate(ph, 1):
        nodes = list(_reachable(phase, helpers))
        writes[i] = set().union(*(_st_fields(n, True) for n in nodes))
        reads[i] = set().union(*(_st_fields(n, False) for n in nodes))
    return ph, writes, reads


def forward_refs(ph, writes, reads):
    bad = []
    for i in range(1, len(ph) + 1):
        for v in sorted(reads[i] - writes[i]):
            owners = [j for j in writes if v in writes[j]]
            if owners and min(owners) > i:
                bad.append((i, v, min(owners)))
    return bad


def parse_claimed(doc):
    claimed = {}
    titles = {}
    cur = None
    for line in doc.splitlines():
        m = HEADER_RE.match(line)
        if m:
            cur = int(m.group(1))
            titles[cur] = m.group(2).strip()
            claimed[cur] = set()
            continue
        if cur is None:
            continue
        if line.startswith("        ") and line.strip():
            claimed[cur].update(t.strip() for t in line.strip().split(",") if t.strip())
        elif not line.strip():
            cur = None
    return claimed, titles


def render(writes, titles):
    out = ["    " + BLOCK_HEAD, ""]
    for i in sorted(writes):
        names = sorted(writes[i])
        title = titles.get(i, "阶段 %d" % i)
        out.append("    阶段 %d  %s（写入 %d 个）" % (i, title, len(names)))
        if not names:
            continue
        line = "        "
        for nm in names:
            piece = nm + ", "
            if len(line) + len(piece) > 92:
                out.append(line.rstrip())
                line = "        "
            line += piece
        out.append(line.rstrip().rstrip(","))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8-sig")
    tree = ast.parse(src)
    ph, writes, reads = analyze(tree)
    doc = ast.get_docstring(tree, clean=False) or ""
    claimed, titles = parse_claimed(doc)
    problems = []
    for i in sorted(writes):
        got = claimed.get(i)
        if got is None:
            problems.append("阶段 %d: docstring 无该阶段条目" % i)
            continue
        miss = sorted(writes[i] - got)
        extra = sorted(got - writes[i])
        if miss or extra:
            problems.append("阶段 %d: 数据流表漂移 缺=%s 多=%s" % (i, miss, extra))
    for i, v, j in forward_refs(ph, writes, reads):
        problems.append("阶段 %d 读取了只由阶段 %d 写入的字段 %s（前向引用）" % (i, j, v))
    unused = set.union(*writes.values()) - set.union(*reads.values())
    if unused:
        problems.append("仅写入、未消费的阶段字段 " + ", ".join(sorted(unused)))
    if a.fix:
        if BLOCK_HEAD not in doc:
            print("docstring 里找不到数据流表标题，未改动"); return 2
        start = doc.index(BLOCK_HEAD)
        hs = doc.rfind(chr(10), 0, start) + 1
        new_doc = doc[:hs] + render(writes, titles) + chr(10)
        TARGET.write_text(src.replace(doc, new_doc, 1), encoding="utf-8")
        print("[phase_flow] 已重写数据流表（%d 个阶段）" % len(writes))
        return 0
    total = sum(len(v) for v in writes.values())
    print("阶段函数 = %d，累计写入字段次数 = %d" % (len(ph), total))
    if problems:
        print("")
        print("=== 发现 %d 个问题 ===" % len(problems))
        for p in problems:
            print("  -", p)
        print("")
        print("用 python tools/check_phase_flow.py --fix 可重写数据流表")
        return 1
    print("=== 数据流表与代码一致，且无前向引用 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())