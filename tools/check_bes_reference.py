# -*- coding: utf-8 -*-
"""BES 终端参考 / 恢复容差口径门禁。

修复前：机制（BES 队列 / 边缘协调器 / GSAOM 守卫 / 状态特征）把 BES 推向
bes_soc_ref，而指标 BES_FinalSOCDev 与奖励终端惩罚按 bes_soc_init 度量，
两者在 E5 扫描 bes_soc_ref 时口径错配，制造出假的“参考升高即失效”边界；
同时 bes_recovery_tolerance 全库无读取点，E5 恢复容差轴实为 5 次相同运行。

本脚本逐条断言修复后的口径（任一断言失败返回 1）：
1. BES_FinalSOCDev 相对 bes_soc_ref 度量，等于 |末值 - ref|；
2. 扫描 bes_soc_ref 时 BES 终端恢复不再出现假的失效边界；
3. bes_recovery_tolerance 同时进入机制目标带与可行性判定（行内 BESRecoveryTolerance），
   且容差收紧确实把终端 SOC 拉进更窄的带内（轴有效，不是 5 次相同运行）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REFS = (500.0, 550.0, 580.0, 600.0, 630.0, 650.0)
TOLS = (80.0, 50.0, 30.0, 20.0, 10.0)


def main() -> int:
    from parkies.framework.evaluate import rollout_policy
    from parkies.framework.policies import purelyap_policy
    from parkies.framework.setup import make_env
    from parkies.metrics.compute.paper import compute_paper_metrics

    failures = []
    print("=== 1/2. bes_soc_ref 扫描：BES_FinalSOCDev 必须相对 ref 度量 ===")
    print(f"{'bes_soc_ref':>12} {'BES_FinalSOC':>13} {'BES_FinalSOCDev':>16} {'期望|末值-ref|':>16} {'BESSuccess':>12}")
    for ref in REFS:
        cfg, env = make_env(2024, lyapunov_enabled=True, ly_safety_layer=True,
                            overrides={"bes_soc_ref": ref})
        traj = rollout_policy(env, purelyap_policy)
        m = compute_paper_metrics(traj, cfg=cfg, env=env)
        dev = float(m["BES_FinalSOCDev"])
        end = float(m["BES_FinalSOC"])
        expect = abs(end - ref)
        print(f"{ref:>12.0f} {end:>13.1f} {dev:>16.1f} {expect:>16.1f} {m['BESSuccess']:>12}")
        if abs(dev - expect) > 1e-6:
            failures.append(f"bes_soc_ref={ref}: BES_FinalSOCDev={dev} != |末值-ref|={expect}")
        if float(m["BESSuccess"]) < 0.5:
            failures.append(f"bes_soc_ref={ref}: BES 终端恢复被判失败（修复后应恒可行）")

    print()
    print("=== 3. bes_recovery_tolerance：容差必须同时进机制与判定，且轴必须有效 ===")
    print(f"{'tolerance':>10} {'BESRecoveryTolerance':>22} {'BES_FinalSOC':>13} {'Dev':>8} {'BES_Throughput':>15} {'BESSuccess':>12}")
    ends = []
    devs = []
    for tol in TOLS:
        cfg, env = make_env(2024, lyapunov_enabled=True, ly_safety_layer=True,
                            overrides={"bes_soc_ref": 500.0, "bes_recovery_tolerance": tol})
        traj = rollout_policy(env, purelyap_policy)
        m = compute_paper_metrics(traj, cfg=cfg, env=env)
        row_tol = float(m.get("BESRecoveryTolerance", 0.0))
        end = float(m["BES_FinalSOC"])
        dev = float(m["BES_FinalSOCDev"])
        ends.append(round(end, 6))
        devs.append(round(dev, 6))
        print(f"{tol:>10.0f} {row_tol:>22.1f} {end:>13.2f} {dev:>8.3f} {m['BES_Throughput']:>15.3f} {m['BESSuccess']:>12}")
        if abs(row_tol - tol) > 1e-9:
            failures.append(f"tolerance={tol}: 指标行未携带 BESRecoveryTolerance（读到 {row_tol}）")
        if dev > tol + 1e-6:
            failures.append(f"tolerance={tol}: 终端偏差 {dev} 超出容差 {tol}")
        if float(m["BESSuccess"]) < 0.5:
            failures.append(f"tolerance={tol}: BES 终端恢复被判失败")

    uniq = len(set(ends))
    print()
    print(f"  5 个容差配置 -> {uniq} 种不同终端 SOC: {ends}")
    print(f"  对应终端偏差: {devs}")
    if uniq < 2:
        failures.append("恢复容差轴无效：5 个配置的终端 SOC 完全相同（字段仍未生效）")
    if devs[-1] > devs[0]:
        failures.append(f"容差收紧后终端偏差未变小（{devs[0]} -> {devs[-1]}）")

    print()
    if failures:
        print("=== 门禁未通过 ===")
        for f in failures:
            print("   -", f)
        return 1
    print("=== 门禁通过：BES 终端口径已与机制同源，恢复容差轴有效 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())