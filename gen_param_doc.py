"""生成参数手册：docs/参数手册.md

按 parkies/model/config/meta.py 登记的**族**组织（族 = 语义域），并统计每个参数
在代码里被谁读、怎么用。族划分与结构化字段说明由 meta.py 提供，门禁
tools/check_config_meta.py 保证它与代码字段集合完全一致。
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter, defaultdict

from parkies.model.config import DOMAINS, FIELD_DOMAIN
from parkies.model.config.meta import is_derived, FAMILIES, STRUCTURED, FAMILY_UNITS

ROOT = pathlib.Path(__file__).resolve().parent
CFG_DIR = ROOT / "parkies" / "model" / "config"
CFG_FILES = [CFG_DIR / "plant.py", CFG_DIR / "control.py", CFG_DIR / "protocol.py"]
OUT = ROOT / "docs" / "参数手册.md"

SRC_FILES = sorted((ROOT / "parkies").rglob("*.py")) + [ROOT / "experiments.py"]


def fields_of(path: pathlib.Path):
    src = path.read_text(encoding="utf-8-sig")
    t = ast.parse(src)
    L = src.splitlines()
    out = []
    for cls in [n for n in t.body if isinstance(n, ast.ClassDef)]:
        for s in cls.body:
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                default = ast.unparse(s.value) if s.value is not None else ""
                comment = L[s.lineno - 1].split("#", 1)[1].strip() if "#" in L[s.lineno - 1] else ""
                out.append((cls.name, s.target.id, default, comment))
    return out


def usages(name: str, texts):
    pat = re.compile(
        rf"\bcfg\.(?:[a-z]+\.)?{re.escape(name)}\b"
        rf"|getattr\(\s*[\w.]*cfg\s*,\s*['\"]{re.escape(name)}['\"]"
    )
    hits = []
    for p, lines in texts.items():
        for i, line in enumerate(lines, 1):
            if pat.search(line):
                hits.append((p.relative_to(ROOT).as_posix(), i, line.strip()[:110]))
    return hits


def main() -> int:
    fields = []
    for cfg_file in CFG_FILES:
        fields.extend(fields_of(cfg_file))
    texts = {p: p.read_text(encoding="utf-8-sig").splitlines() for p in SRC_FILES if p.exists()}

    code_fields = {f[1]: f for f in fields}
    registered = {}
    for fam, names in FAMILIES.items():
        for nm in names:
            registered[nm] = fam

    unregistered = sorted(set(code_fields) - set(registered))
    orphans = sorted(set(registered) - set(code_fields))

    rows = []
    for fam, names in FAMILIES.items():
        for name in names:
            cls, nm, default, comment = code_fields.get(name, ("", name, "", ""))
            hits = usages(name, texts)
            where = Counter(h[0] for h in hits)
            main_where = ", ".join(f"{k}({v})" for k, v in where.most_common(3)) or "**未被读取**"
            rows.append(dict(fam=fam, name=name, default=default, comment=comment,
                             n=len(hits), where=main_where, unit=FAMILY_UNITS.get(fam, "")))

    lines = [
        "# 参数手册",
        "",
        f"由 `gen_param_doc.py` 自动生成，共 **{len(rows)}** 个参数，分 **{len(FAMILIES)}** 个语义族",
        "（族划分见 `parkies/model/config/meta.py`，门禁 `tools/check_config_meta.py`）。",
        "",
        "## 配置入口",
        "",
        "使用分组属性或原有扁平字段可以访问同一参数。`cfg.flat_values()` 可列出全部登记值。",
        "",
        "| 分组 | 配置类型 | 参数数 | 职责 |",
        "|---|---|---|---|",
    ]
    counts = Counter(FIELD_DOMAIN.values())
    for key, cls in DOMAINS.items():
        lines.append(f"| `cfg.{key}` | `{cls.__name__}` | {counts[key]} | {cls.__doc__} |")
    lines += [
        "",
        "## 语义族总览",
        "",
        "读取列统计模型及实验脚本中通过 cfg 访问该字段的代码行，包括分组属性和 getattr。"
        "主要位置列出出现次数最多的三个文件。动态访问可能未被识别。派生字段由运行时填写。",
        "",
        "| 族 | 参数数 | 未使用 | 单位 |",
        "|---|---|---|---|",
    ]
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["fam"]].append(r)
    for g in FAMILIES:
        rs = by_fam.get(g, [])
        unused = sum(1 for r in rs if r["n"] == 0)
        lines.append(f"| {g} | {len(rs)} | {unused} | {FAMILY_UNITS.get(g, '')} |")

    for g in FAMILIES:
        rs = by_fam.get(g, [])
        if not rs:
            continue
        lines += ["", f"## {g}", "", "| 参数 | 分组 | 默认值 | 单位 | 读取 | 主要位置 | 注释 |", "|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda x: (-x["n"], x["name"])):
            d = r["default"].replace("|", "\\|")[:22]
            cm = r["comment"].replace("|", "\\|")[:40]
            if is_derived(r["name"]):
                cm = ("派生：" + cm).strip("：")
            lines.append(f"| `{r['name']}` | {FIELD_DOMAIN[r['name']]} | `{d}` | {r['unit']} | {r['n']} | {r['where']} | {cm} |")

    if STRUCTURED:
        lines += ["", "## 结构化字段（元组/列表的列义）", "", "| 参数 | 元组长度 | 每列含义 |", "|---|---|---|"]
        for nm, meta in sorted(STRUCTURED.items()):
            cols = "、".join(str(c) for c in meta.get("columns", []))
            lines.append(f"| `{nm}` | {meta.get('arity', '?')} | {cols} |")

    unused = [r for r in rows if r["n"] == 0]
    if unused:
        lines += ["", f"## 疑似未使用（{len(unused)} 个）", ""]
        lines += ["`" + r["name"] + "`" for r in unused]
    if orphans:
        lines += ["", f"## 登记了但代码中不存在（{len(orphans)} 个）", ""]
        lines += ["`" + n + "`" for n in orphans]
    if unregistered:
        lines += ["", f"## 未在 meta.py 登记（{len(unregistered)} 个）", ""]
        lines += ["`" + n + "`" for n in unregistered]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已生成 {OUT.relative_to(ROOT)}：{len(rows)} 个参数 / {len(FAMILIES)} 族，疑似未使用 {len(unused)}，未登记 {len(unregistered)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())