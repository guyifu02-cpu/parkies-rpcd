"""把一次实验的输出目录，摆成论文绘图管线认识的归档布局。

原绘图管线 plotting/code/figures.py 读取归档结构::

    results/
    ├─ E01_E1_main_compare/tables/E1_by_seed.csv
    ├─ E02_E2_training_curves/
    │     ├─ raw/train_episode_logs/*.csv
    │     ├─ tables/E2_train_episode_log.csv
    │     └─ tables/E2_constraint_cost_log.csv
    └─ E07_E7_queue_action_trace/tables/E7_trace_timeseries_绘图版.csv

而实验跑出来的是::

    demo_e1/E1_main_feasibility/E1_episode_metrics.csv
    demo_e2/E2_training_safety/E2_training_safety_log.csv
    demo_e7/E7_queue_trace/E7_trace_timeseries.csv

本脚本只做「文件摆放 + 列改名」，不改任何数值。用法::

    python pack_for_figures.py demo_e1 --with-archive "E:\\CHAPTER4_CLEAN\\results"
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import subprocess
import sys

META_DEFAULTS = {
    "experiment": "",
    "config": "",
    "stage": "",
    "queue_stage": "",
    "ablation_group": "",
    "order": "0",
    "scenario_seed": "",
    "carbon_quota": "",
    "LogType": "episode",
}

# 我们的列名 -> 论文归档列名
ALGO2NAME = {"lyddpg": "RPCD-LyDDPG", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}

RENAME_E2 = {
    "ViolationFOM": "ConstraintCost_Total",
    "CumulativeViolationFOM": "CumulativeConstraintCost_Total",
}


def _read(path: pathlib.Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def _write(path: pathlib.Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen, uniq = set(), []
    for c in fields:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=uniq, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fill_meta(fields: list[str], rows: list[dict], experiment: str) -> list[str]:
    out = list(fields)
    for c in META_DEFAULTS:
        if c not in out:
            out.append(c)
    for i, r in enumerate(rows):
        for c, v in META_DEFAULTS.items():
            r.setdefault(c, v)
        r["experiment"] = experiment
        if not r.get("order"):
            r["order"] = str(i)
        if not r.get("scenario_seed"):
            r["scenario_seed"] = r.get("seed", "")
    return out


def _find(run_dir: pathlib.Path, name: str) -> pathlib.Path | None:
    hits = sorted(run_dir.rglob(name))
    return hits[0] if hits else None


# ---------------------------------------------------------------- E1
def pack_e1(run_dir: pathlib.Path) -> bool:
    src = _find(run_dir, "E1_episode_metrics.csv")
    if src is None:
        return False
    fields, rows = _read(src)
    fields = _fill_meta(fields, rows, "E1")
    out = run_dir / "E01_E1_main_compare" / "tables" / "E1_by_seed.csv"
    _write(out, fields, rows)
    print(f"  E1 : {src.name} -> {out.relative_to(run_dir)}  ({len(rows)} 行)")
    return True


# ---------------------------------------------------------------- E7
def pack_e7(run_dir: pathlib.Path) -> bool:
    src = _find(run_dir, "E7_trace_timeseries.csv")
    if src is None:
        return False
    fields, rows = _read(src)
    out = run_dir / "E07_E7_queue_action_trace" / "tables" / "E7_trace_timeseries_绘图版.csv"
    _write(out, fields, rows)
    print(f"  E7 : {src.name} -> {out.relative_to(run_dir)}  ({len(rows)} 行)")
    return True


# ---------------------------------------------------------------- E2
def pack_e2(run_dir: pathlib.Path) -> bool:
    """E2：逐轮日志 -> raw/，并从逐轮日志派生逐回合的约束成本表。"""
    base = run_dir / "E02_E2_training_curves"

    # 只取本次输出目录里的 E2_* 产物（避免混入 junction 指向的归档）
    logs: list[pathlib.Path] = []
    for d in run_dir.glob("E2_*"):
        if d.is_dir():
            logs.extend(sorted(d.rglob("*_train_episode_log.csv")))
    if not logs:
        return False

    dst = base / "raw" / "train_episode_logs"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.csv"):   # 清掉上一次打包的残留
        old.unlink()
    all_rows: list[dict] = []
    fields: list[str] = []
    cost_rows: list[dict] = []
    for p in logs:
        f_, r_ = _read(p)
        fields = fields or f_
        for row in r_:
            row["method"] = ALGO2NAME.get(str(row.get("method", "")).lower(), row.get("method", ""))
        _write(dst / p.name, f_, r_)
        all_rows.extend(r_)

        # 逐回合约束成本（ConstraintCost_Total = ViolationFOM）
        cum = 0.0
        for row in sorted(r_, key=lambda x: int(float(x.get("episode", 0) or 0))):
            v = float(row.get("ViolationFOM", 0.0) or 0.0)
            cum += v
            c = dict(row)
            c["ConstraintCost_Total"] = v
            c["CumulativeConstraintCost_Total"] = cum
            c["CheckpointViolationFOM"] = row.get("CheckpointViolationFOM", row.get("ViolationFOM", 0.0))
            cost_rows.append(c)

    _write(base / "tables" / "E2_train_episode_log.csv", fields, all_rows)
    print(f"  E2 : {len(logs)} 个逐轮日志 -> raw/train_episode_logs/  ({len(all_rows)} 行)")

    if cost_rows:
        cf = list(cost_rows[0].keys())
        cf = _fill_meta(cf, cost_rows, "E2")
        _write(base / "tables" / "E2_constraint_cost_log.csv", cf, cost_rows)
        print(f"  E2 : 派生逐回合约束成本 -> tables/E2_constraint_cost_log.csv  ({len(cost_rows)} 行)")
    return True


# ---------------------------------------------------------------- 归档联接
def link_archive(run_dir: pathlib.Path, archive: pathlib.Path) -> None:
    """缺的实验目录用 junction 指向论文归档（不复制数据）。"""
    if not archive.exists():
        print(f"  归档不存在，跳过: {archive}")
        return
    linked = 0
    for sub in sorted(archive.iterdir()):
        if not sub.is_dir():
            continue
        target = run_dir / sub.name
        if target.exists() or target.is_symlink():
            continue
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(target), str(sub)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            linked += 1
    print(f"  用目录联接补入 {linked} 个归档实验目录")


PACKERS = [("E1", pack_e1), ("E2", pack_e2), ("E7", pack_e7)]
FIG_CODE = {"E1": "4-03", "E2": "4-05", "E7": "4-04"}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--exp", default="")
    ap.add_argument("--with-archive", default="")
    a = ap.parse_args(argv)

    run_dir = pathlib.Path(a.run_dir).expanduser().resolve()
    if not run_dir.exists():
        print(f"目录不存在: {run_dir}")
        return 2

    print(f"整理归档布局: {run_dir}")
    done = []
    todo = PACKERS if not a.exp else [x for x in PACKERS if x[0].lower() == a.exp.lower()]
    for name, fn in todo:
        try:
            if fn(run_dir):
                done.append(name)
        except Exception as e:  # noqa: BLE001
            print(f"  [{name}] 失败: {e}")

    if not done:
        print("没有可转换的实验输出。")
        return 1

    if a.with_archive:
        link_archive(run_dir, pathlib.Path(a.with_archive).expanduser().resolve())

    print(f"\n已就绪: {', '.join(done)}")
    print("接下来（PowerShell）:")
    print(f'  $env:CHAPTER4_DATA_ROOT = "{run_dir}"')
    for name in done:
        print(f"  python plotting/code/figures.py {FIG_CODE[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
