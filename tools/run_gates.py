# -*- coding: utf-8 -*-
"""一键跑必跑门禁（Tier 1）。

Tier 1 的入选标准：能挡住**论文级错误**，且判定确定（不产生启发式误报）。
任何一条不过就返回非零退出码。

    1. pytest tests                     单元 / 不变量 / 约束声明层
    2. tools/regression.py verify       行为基线：6 个探针输出必须逐位一致
    3. tools/check_config_meta.py       配置族登记 + 幽灵参数 + 派生量保护
    4. tools/check_cfg_reads.py         配置读取纪律（已声明字段不得 getattr）
    5. tools/check_metric_columns.py    指标列三方对齐（生产者/schema/绘图层）
    6. tools/check_phase_flow.py        阶段流字段一致性
    7. tools/check_bes_reference.py     BES 终端偏差口径
    8. tools/check_v2g_carbon.py        V2G 碳项符号

Tier 2 是**报告型**工具，判定有启发式成分，只供人工查看，不阻断：
    check_dead_code.py / structure_report.py / find_duplicate_specs.py
    gen_constants_table.py --check（它同时被 pytest 引用，实际是阻断门禁）

用法：
    python tools/run_gates.py            # 全跑
    python tools/run_gates.py --fast     # 只跑静态门禁（跳过 pytest 与回归探针）
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: (名称, 命令)
STATIC_GATES = [
    ("配置元数据", [sys.executable, "tools/check_config_meta.py"]),
    ("配置读取纪律", [sys.executable, "tools/check_cfg_reads.py"]),
    ("指标列对齐", [sys.executable, "tools/check_metric_columns.py"]),
    ("阶段流一致性", [sys.executable, "tools/check_phase_flow.py"]),
    ("BES 终端偏差", [sys.executable, "tools/check_bes_reference.py"]),
    ("V2G 碳符号", [sys.executable, "tools/check_v2g_carbon.py"]),
    ("模型常数表", [sys.executable, "tools/gen_constants_table.py", "--check"]),
]

HEAVY_GATES = [
    ("pytest", [sys.executable, "-m", "pytest", "tests", "-q", "--no-header"]),
    ("回归探针", [sys.executable, "tools/regression.py", "verify"]),
]


def run(name: str, cmd: list) -> tuple:
    t0 = time.time()
    print("=" * 72)
    print(">> " + name + "  (" + " ".join(cmd[1:]) + ")")
    print("=" *72)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    tail = [ln for ln in out.splitlines() if ln.strip()][-6:]
    for ln in tail:
        print("   " + ln)
    dt = time.time() - t0
    print("   -> %s（%.1fs）" % ("通过" if proc.returncode == 0 else "失败", dt))
    return name, proc.returncode == 0, dt


def main(argv: list) -> int:
    fast = "--fast" in argv
    gates = STATIC_GATES + ([] if fast else HEAVY_GATES)
    results = []
    for name, cmd in gates:
        results.append(run(name, cmd))
    print()
    print("=" * 72)
    print("门禁汇总（%d 条）" % len(results))
    for name, ok, dt in results:
        print("   %-14s %s  %.1fs" % (name, "通过" if ok else "失败", dt))
    failed = [n for n, ok, _ in results if not ok]
    print()
    if failed:
        print("=== 失败：" + "、".join(failed) + " ===")
        return 1
    print("=== 全部必跑门禁通过 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
