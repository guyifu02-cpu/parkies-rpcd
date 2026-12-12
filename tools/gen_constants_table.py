# -*- coding: utf-8 -*-
"""生成"模型常数表"：区分「实验可调旋钮」与「模型常量」。

判定规则
--------
一个配置字段如果在 ``specs/``、``experiments.py``、``framework/setup.py``、
``framework/cases.py`` 中**从未被赋值**，它就是模型常量（物理/规模/协议固定值），
而不是可调旋钮。

产物
----
* ``parkies/model/config/constants.py`` —— ``CONSTANT_FIELDS``（运行时冻结校验用）
* ``docs/模型常数表.md`` —— 按语义族分组的表格（字段 / 默认值 / 单位）

用法
----
    python tools/gen_constants_table.py            # 生成
    python tools/gen_constants_table.py --check    # 只校验，不写文件（CI 门禁）
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parkies.model.config import CampusConfig  # noqa: E402
from parkies.model.config.meta import FAMILIES, field_family, unit_of  # noqa: E402

SCAN_TARGETS = (
    list((ROOT / "specs").rglob("*.py"))
    + list((ROOT / "tools").glob("regression.py"))
    + [ROOT / "experiments.py", ROOT / "parkies/framework/setup.py", ROOT / "parkies/framework/cases.py"]
)


# 允许使用的模型变体显式登记，避免新增测试无意解冻物理常量。
VARIANT_KEYS = {"dt", "hvac_schedule", "gsaom_hvac_guard_enabled",
                "rpcd_carbon_queue_warm_start", "thermal_chi"}


def _format_value(v) -> str:
    import numpy as np

    if isinstance(v, np.ndarray):
        return "(" + ", ".join(f"{float(x):g}" for x in v.ravel()[:4]) + (", …)" if v.size > 4 else ")")
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(str(x) for x in v[:4]) + (", …)" if len(v) > 4 else ")")
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _dynamic_override_keys() -> set:
    """实际遍历全部实验用例，收集真实出现过的 override 键。

    静态正则扫不到"通过元组/字典动态拼出来"的 override（例如 E9 的
    ``("V_comfort", 1.00)``），必须以运行时用例为准。
    """
    import experiments as E

    keys = set()
    for _eid, exp in E.EXPERIMENTS.items():
        cases = exp.cases() if callable(exp.cases) else exp.cases
        for c in cases:
            keys.update((getattr(c, "overrides", {}) or {}).keys())
    return keys


def compute_constants() -> tuple[set, set]:
    """返回 (常量字段集合, 旋钮字段集合)。

    判定 = 静态扫描(specs/experiments/setup/cases 里从未赋值)
          且 运行时扫描(238 个实验用例的 overrides 里从未出现)。
    """
    cfg = CampusConfig()
    fields = {k for k in vars(cfg) if not k.startswith("_")}
    src = "\n".join(p.read_text(encoding="utf-8-sig", errors="ignore") for p in SCAN_TARGETS)
    static_knobs = {k for k in fields if re.search(rf"[\"']?{re.escape(k)}[\"']?\s*[=:]", src)}
    try:
        dyn_knobs = _dynamic_override_keys()
    except Exception as exc:  # pragma: no cover - 生成器自检
        print(f"[warn] 无法遍历实验用例({exc})，仅用静态扫描")
        dyn_knobs = set()
    knobs = (static_knobs | dyn_knobs | VARIANT_KEYS | set(FAMILIES["场景修饰与消融"])) & fields
    return fields - knobs, knobs


CONSTANTS_HEADER = '''# -*- coding: utf-8 -*-
"""模型常量集合（由 tools/gen_constants_table.py 生成，勿手改）。

这些字段是物理/规模/协议固定值，**任何实验都不应覆盖**。
``framework.setup.make_cfg`` 会拒绝把 `overrides` 里出现这些名字的调用，
避免"以为在调参、实际改了物理常数"。
"""
from __future__ import annotations

CONSTANT_FIELDS = frozenset({
'''

CONSTANTS_FOOTER = '''})
'''


def render_constants_module(constants: set) -> str:
    lines = [CONSTANTS_HEADER]
    for name in sorted(constants):
        lines.append(f'    "{name}",\n')
    lines.append(CONSTANTS_FOOTER)
    return "".join(lines)


def render_doc(constants: set) -> str:
    cfg = CampusConfig()
    by_family = defaultdict(list)
    for name in sorted(constants):
        by_family[field_family(name)].append(name)

    total = len([k for k in vars(cfg) if not k.startswith("_")])
    out = [
        "# 模型常数表\n\n",
        f"> 由 `tools/gen_constants_table.py` 生成 · 共 **{len(constants)}** 个模型常量"
        f"（配置字段总数 {total}，其余 {total - len(constants)} 个为实验可调旋钮）\n\n",
        "## 与「可调旋钮」的区别\n\n",
        "| 类别 | 数量 | 含义 | 能否被实验覆盖 |\n|---|---|---|---|\n",
        f"| 模型常量 | {len(constants)} | 物理/规模/协议固定值（论文表 3-2） | ❌ `make_cfg` 会拒绝 |\n",
        f"| 实验旋钮 | {total - len(constants)} | 消融/敏感性实验会扫描的参数 | ✅ |\n\n",
    ]
    for fam in FAMILIES:
        names = by_family.get(fam, [])
        if not names:
            continue
        out.append(f"## {fam}（{len(names)}）\n\n")
        out.append("| 字段 | 默认值 | 单位 |\n|---|---|---|\n")
        for name in names:
            val = _format_value(getattr(cfg, name))
            unit = unit_of(name) or "—"
            out.append(f"| `{name}` | `{val}` | {unit} |\n")
        out.append("\n")
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验生成物是否最新")
    args = ap.parse_args()

    constants, knobs = compute_constants()
    mod_path = ROOT / "parkies/model/config/constants.py"
    doc_path = ROOT / "docs/模型常数表.md"

    if args.check:
        expected_mod = render_constants_module(constants)
        if not mod_path.exists() or mod_path.read_text(encoding="utf-8") != expected_mod:
            print("[FAIL] constants.py 不是最新，请运行 python tools/gen_constants_table.py")
            return 1
        print(f"[OK] 模型常量 {len(constants)} / 可调旋钮 {len(knobs)}，表格为最新")
        return 0

    mod_path.write_text(render_constants_module(constants), encoding="utf-8")
    doc_path.write_text(render_doc(constants), encoding="utf-8")
    print(f"已生成 {mod_path.relative_to(ROOT)}（{len(constants)} 个常量）")
    print(f"已生成 {doc_path.relative_to(ROOT)}（{len(knobs)} 个可调旋钮）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
