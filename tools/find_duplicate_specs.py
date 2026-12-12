# -*- coding: utf-8 -*-
"""找出有效 override 完全相同的实验配置（重复运行）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def norm(v) -> str:
    try:
        return json.dumps(v, sort_keys=True, default=str)
    except Exception:
        return repr(v)


def label_of(it) -> str:
    if isinstance(it, tuple):
        return f"{it[0]}/{it[1]}"
    name = getattr(it, "name", None) or getattr(it, "label", "?")
    group = getattr(it, "group", "")
    return f"{group}/{name}" if group else str(name)


#: 只是标签/分组的元数据键，不影响行为，比较时排除
META_KEYS = {"config", "scenario_group", "sensitivity_family",
             "sensitivity_target", "sensitivity_factor", "sensitivity_parameter"}
#: Case.flags 里只被写进输出行当标签的键（experiments.py 只做 row[...] = ...），
#: 不影响环境或策略，比较行为是否重复时应排除
LABEL_ONLY_FLAGS = {"stress_level"}


def overrides_of(it) -> dict:
    if isinstance(it, tuple):
        ov = dict(it[3])
    else:
        ov = dict(getattr(it, "overrides", {}) or {})
    # Case 把安全层开关放在 flags、是否单独训练放在 train，都会影响行为
    if hasattr(it, "flags"):
        ov["__flags__"] = {k: v for k, v in (it.flags or {}).items()
                           if k not in LABEL_ONLY_FLAGS}
    if hasattr(it, "train"):
        ov["__train__"] = bool(it.train)
    return {k: v for k, v in ov.items() if k not in META_KEYS}


def _catalog():
    import specs

    groups = {
        "E3 generalization (论文图4-6)": specs.generalization_scenario_specs(False),
        "E4 robustness (论文图4-7)": specs.robustness_extended_specs(),
        "E5 pressure (论文图4-8)": specs.constraint_pressure_specs(),
        "E6 resource ablation (论文图4-10)": specs.resource_ablation_specs(),
        "E6b mechanism ablation (论文图4-9)": specs.safe_mechanism_ablation_specs(),
        "A5 signal ablation (论文图4-11/12)": specs.r_signal_definition_specs(),
        "A1 hvac variants": specs.hvac_variants(),
        "A3 ev fleet (full)": specs.selected_ev_specs(mode="full"),
    }

    return groups


def _active():
    from experiments import EXPERIMENTS
    from main import _parse

    args = _parse([])
    return {name: list(exp.resolve_cases(args)) for name, exp in EXPERIMENTS.items()}


def duplicates(items, key):
    seen = {}
    for i, item in enumerate(items):
        seen.setdefault(norm(key(i, item)), []).append(label_of(item))
    return [group for group in seen.values() if len(group) > 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", action="store_true", help="按命令行默认实验解析场景")
    parser.add_argument("--trace", type=Path, help="同时比较 check_scenarios --write-trace 输出的完整轨迹")
    args = parser.parse_args()
    traces = json.loads(args.trace.read_text(encoding="utf-8")) if args.trace else None
    groups = _active() if args.active or args.trace else _catalog()
    for title, items in groups.items():
        print("=" * 74)
        print(f"{title}（{len(items)} 个配置）")
        repeated = duplicates(items, lambda i, case: overrides_of(case))
        print(f"有效 override 完全相同的组数 {len(repeated)}")
        for labels in repeated:
            print("    " + "  ==  ".join(labels))
        if traces is not None:
            identical = duplicates(items, lambda i, case: traces[f"{title}-{i}-{case.label}"])
            print(f"本次输入下逐步轨迹完全相同的组数 {len(identical)}")
            for labels in identical:
                print("    " + "  ==  ".join(labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
