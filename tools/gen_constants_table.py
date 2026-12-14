# -*- coding: utf-8 -*-
"""生成"模型常数表"：区分「实验可调旋钮」与「模型常量」。

判定规则
--------
一个配置字段只要满足以下任一条件，就是**实验可调旋钮**：

1. 出现在任一实验的 base 覆盖或某个 case 的 overrides 里，且取值**不同于默认值**；
2. 出现在论文协议层 `_PAPER` / 基线协议 `_BASELINE` 里，且取值不同于默认值；
3. 属于「场景修饰与消融」族（`exp_*` 等场景开关）；
4. 步长协议（`--step-minutes`）动态注入的 `dt` / `horizon`。

显式写出默认值的 no-op 覆盖不算旋钮（也不应留在 specs 里，`make_cfg` 会拒绝
常量覆盖）。其余字段是**模型常量**（物理/规模/协议固定值）——即使 tests/tools
为了隔离物理而在夹具里覆盖它们，也不改变其"非实验旋钮"定位（夹具显式传
`allow_constant_overrides=True`）。这样可调旋钮只保留真正被实验扫描的字段。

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


def _format_value(v) -> str:
    import numpy as np

    if isinstance(v, np.ndarray):
        return "(" + ", ".join(f"{float(x):g}" for x in v.ravel()[:4]) + (", …)" if v.size > 4 else ")")
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(str(x) for x in v[:4]) + (", …)" if len(v) > 4 else ")")
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _override_samples() -> dict:
    """收集实验 base/case、协议层、步长协议对每个字段实际给出的取值。"""
    import experiments as E
    from parkies.framework.setup import _BASELINE, _PAPER

    out: dict = {}
    for exp in E.EXPERIMENTS.values():
        for k, v in (exp.base(None) or {}).items():
            out.setdefault(k, []).append(v)
        for case in exp.resolve_cases():
            for k, v in (case.overrides or {}).items():
                out.setdefault(k, []).append(v)
    for layer in (_PAPER, _BASELINE):
        for k, v in layer.items():
            out.setdefault(k, []).append(v)
    for minutes in (15, 60):
        for k, v in E.time_overrides(minutes).items():
            out.setdefault(k, []).append(v)
    return out


def compute_constants() -> tuple[set, set]:
    """返回 (常量字段集合, 旋钮字段集合)。

    旋钮 = 被实验 base/case、协议层或步长协议以**非默认值**覆盖的字段
          ∪ 「场景修饰与消融」族；
    显式写默认值的 no-op 覆盖不算旋钮。其余全部冻结为模型常量；测试/工具
    若要覆盖常量，须显式传 ``allow_constant_overrides=True``（生产路径默认拒绝）。
    """
    from parkies.model.config import DEFAULTS

    cfg = CampusConfig()
    fields = set(cfg.flat_values())
    samples = _override_samples()
    scen = set(FAMILIES["场景修饰与消融"]) & fields
    knobs = ({k for k, vals in samples.items()
              if k in fields and k in DEFAULTS and any(v != DEFAULTS[k] for v in vals)}
             | scen) & fields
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

    total = len(cfg.flat_values())
    out = [
        "# 模型常数表\n\n",
        f"> 由 `tools/gen_constants_table.py` 生成 · 共 **{len(constants)}** 个模型常量"
        f"（配置字段总数 {total}，其余 {total - len(constants)} 个为实验可调旋钮："
        "实验 base/case override ∪ `_PAPER`/`_BASELINE` ∪ 场景修饰族）\n\n",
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
