# -*- coding: utf-8 -*-
"""配置读取纪律门禁。

规则 A：算法配置类（DDPGConfig / SACConfig / TD3Config）里已声明的字段，
         不允许再用 getattr(self.cfg, "x", default) 读取——字段一定存在，
         这种写法只是冗余防御，且拼错字段名不会报错。
规则 B：CampusConfig 已登记的字段（见 parkies/model/config/meta.py），
         不允许再以字符串形式读取。

允许的例外：getattr(cfg, "x", d) 且 x 不在 CampusConfig 登记里 —— 这是
         "校园配置可选覆盖算法参数"的既定钩子（如 exp_* / safe_bc_*）。
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parkies.model.config.meta import all_fields

CAMPUS = set(all_fields())
AGENTS = ROOT / "parkies" / "agents"

Q = "[" + chr(34) + chr(39) + "]"
GETATTR = re.compile(r"getattr\(\s*self\.cfg\s*,\s*" + Q + r"([A-Za-z_][A-Za-z0-9_]*)" + Q)
GETATTR_CFG = re.compile(r"getattr\(\s*cfg\s*,\s*" + Q + r"([A-Za-z_][A-Za-z0-9_]*)" + Q)


def algo_fields() -> set:
    out = set()
    for p in sorted(AGENTS.glob("*.py")):
        t = ast.parse(p.read_text(encoding="utf-8-sig"))
        for n in ast.walk(t):
            if isinstance(n, ast.ClassDef):
                for b in n.body:
                    if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name):
                        out.add(b.target.id)
    return out


def main() -> int:
    fields = algo_fields()
    problems = []
    optional = 0
    for p in sorted(ROOT.rglob("*.py")):
        if ".git" in p.parts or ".regression_scratch" in p.parts:
            continue
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        src = p.read_text(encoding="utf-8-sig")
        for m in GETATTR.finditer(src):
            nm = m.group(1)
            if nm in fields:
                ln = src[:m.start()].count(chr(10)) + 1
                problems.append(f"{rel}:{ln} 算法配置已声明字段 {nm} 仍用 getattr 读取")
        for m in GETATTR_CFG.finditer(src):
            nm = m.group(1)
            if nm in CAMPUS:
                ln = src[:m.start()].count(chr(10)) + 1
                problems.append(f"{rel}:{ln} CampusConfig 登记字段 {nm} 仍用 getattr 读取")
            elif nm not in fields:
                optional += 1
    print("CampusConfig 登记字段 = %d，算法配置字段 = %d" % (len(CAMPUS), len(fields)))
    print("保留的校园级可选覆盖钩子（getattr(cfg, 未登记名)）= %d 处" % optional)
    if problems:
        print("")
        print("=== 发现 %d 个问题 ===" % len(problems))
        for x in problems:
            print("  -", x)
        return 1
    print("=== 配置读取纪律达标：已声明字段一律直读 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())