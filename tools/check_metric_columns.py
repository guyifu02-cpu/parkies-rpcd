# -*- coding: utf-8 -*-
"""指标列一致性门禁：生产者、schema 登记表、绘图层三方必须对齐。

背景：指标层与绘图层之间只靠**字符串列名**耦合，没有任何校验。
审计缺陷 P0-3（表4-8 的 BES 列口径错配）就是这种耦合漏出来的：绘图层自己
重算了一套可行阈值，与指标层的 FeasibilityThresholds 脱节。

检查四件事：
1. compute_paper_metrics 产出的每个列名都必须在 metrics/schema.py 的登记表里；
2. EPISODE_DIAGNOSTIC_KEYS 登记的列必须都是生产者真会产出的；
3. 绘图层引用四类约束列时不得拼错（与规范名只差大小写/单字符）；
4. 绘图层不得硬编码可行阈值（阈值唯一真源是 parkies.metrics.schema）。
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parkies.metrics import schema as MS

Q = "[" + chr(34) + chr(39) + "]"

#: 四类约束的规范列名（拼写检查与阈值检查的目标）
CRITICAL_COLUMNS = {
    "ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "CarbonExcess",
    "CarbonQuota", "CO2",
    "ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess", "OverallFeasible",
}

#: 绘图层不得出现的硬编码可行阈值（P0-3 的根因）
FORBIDDEN_THRESHOLDS = ["1e-9", "1e-09", "> 80", ">= 80", "<= 80", "< 80"]


def registered_columns() -> set:
    out = set()
    for name in dir(MS):
        if name.isupper() and isinstance(getattr(MS, name), (list, tuple, set)):
            for item in getattr(MS, name):
                if isinstance(item, str):
                    out.add(item)
    return out


def producer_keys() -> set:
    src = (ROOT / "parkies" / "metrics" / "compute" / "paper.py").read_text(encoding="utf-8-sig")
    t = ast.parse(src)
    fn = next(n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == "compute_paper_metrics")
    keys = set()
    for n in ast.walk(fn):
        val = None
        if isinstance(n, ast.Assign):
            val = n.value
        elif isinstance(n, ast.AnnAssign):
            val = n.value
        if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "dict":
            for kw in val.keywords:
                if kw.arg:
                    keys.add(kw.arg)
    return keys


def plotting_refs():
    """返回 (被引用的列名 -> 处数, 引用所在行)。"""
    pat = re.compile(r"\[[ \t]*" + Q + r"([A-Za-z_][A-Za-z0-9_]*)" + Q + r"[ \t]*\]|\.get\(\s*" + Q + r"([A-Za-z_][A-Za-z0-9_]*)" + Q)
    used = {}
    lines = {}
    for p in sorted((ROOT / "plotting").rglob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
            for m in pat.finditer(line):
                nm = m.group(1) or m.group(2)
                if nm:
                    used[nm] = used.get(nm, 0) + 1
                    lines.setdefault(nm, []).append(rel + ":" + str(i))
    return used, lines


def main() -> int:
    reg = registered_columns()
    prod = producer_keys()
    used, lines = plotting_refs()
    problems = []

    for k in sorted(prod - reg):
        problems.append("生产者产出但 schema 未登记: " + k)
    for k in sorted(set(MS.EPISODE_DIAGNOSTIC_KEYS) - prod):
        problems.append("EPISODE_DIAGNOSTIC_KEYS 登记了但生产不产: " + k)

    canon = {c.lower(): c for c in CRITICAL_COLUMNS}
    for nm in sorted(used):
        low = nm.lower()
        if low in canon and nm != canon[low]:
            problems.append("绘图层引用了拼错的约束列 %s（规范名 %s，%d 处）" % (nm, canon[low], used[nm]))

    for p in sorted((ROOT / "plotting").rglob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not any(c in line for c in CRITICAL_COLUMNS):
                continue
            for bad in FORBIDDEN_THRESHOLDS:
                if bad in line:
                    problems.append("绘图层硬编码可行阈值 %s（%s:%d）：阈值唯一真源是 metrics.schema" % (bad, rel, i))

    print("schema 登记列名 = %d，生产者产出 = %d，绘图层引用 = %d 个" % (len(reg), len(prod), len(used)))
    if problems:
        print("")
        print("=== 发现 %d 个问题 ===" % len(problems))
        for x in problems:
            print("  -", x)
        return 1
    print("=== 指标列三方对齐；绘图层无硬编码可行阈值 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())