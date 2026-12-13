"""用独立物理场景比较学习策略和固定预算。"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import time_overrides
from parkies.agents.registry import build_agent
from parkies.framework.setup import make_env
from parkies.framework.evaluate import compute_metrics, rollout_policy
from parkies.framework.checkpoint import validation_summary
from parkies.framework.io import write_rows_csv
from parkies.framework.train import train_agent_final
from specs.methods import EPISODES, EVAL_MAIN, SEEDS_FIVE
from specs.scenes import e1_medium_conflict_overrides

CHANNELS = ("hvac_ch", "hvac_dis", "bes_ch", "bes_dis", "ev_flex", "ev_v2g")
PRIMARY = ("OverallFeasible", "NetCost", "CO2")
METRICS = PRIMARY + ("CarbonExcess", "EV_TerminalGap", "ComfortViolation",
           "BES_FinalSOCDev", "EV_V2G_Discharge", "PeakGrid", "PaperScore")
TRAIN_SCENE = 2024
VALIDATION = (1001, 1002, 1003)
TEST = tuple(range(2001, 2011))


def scene(seed):
    return {**e1_medium_conflict_overrides(seed), **time_overrides(60)}


def train(root, seed):
    train_agent_final("lyddpg", seed, EPISODES, root / str(seed), eval_every=EVAL_MAIN,
                      cfg_overrides=scene(TRAIN_SCENE), validation_scenes=VALIDATION, device="cpu", record_curve=False)


def fixed_candidates():
    """30 个预先确定的常数动作，和 300 回合中每 10 回合选一次的候选数相同。"""
    yield np.zeros(6)
    yield np.full(6, .5)
    for direction in np.eye(6):
        for size in (.5, 1.):
            yield direction * size
    rng = np.random.default_rng(771)
    for _ in range(16):
        h, b = rng.uniform(-1, 1, 2)
        yield np.array([max(h, 0), max(-h, 0), max(b, 0), max(-b, 0), *rng.random(2)])


def evaluate(policy, scenario):
    cfg, env = make_env(scenario, overrides=scene(scenario))
    trajectory = rollout_policy(env, lambda state, *_: policy(state))
    if len(trajectory) != cfg.horizon:
        raise RuntimeError("Incomplete day")
    return compute_metrics(trajectory, cfg, env)


def select_fixed(root):
    rows = []
    for i, action in enumerate(fixed_candidates()):
        metrics = [evaluate(lambda _: action, v) for v in VALIDATION]
        summary = validation_summary(metrics)
        rows.append(dict(candidate=i, **dict(zip(CHANNELS, action)), **{
            k: summary[k] for k in ("CheckpointScore", "CheckpointOverallFeasible", "NetCost", "CO2")}))
    write_rows_csv(root / "fixed_validation.csv", rows)
    return min(rows, key=lambda r: r["CheckpointScore"])


def validate_record(agent, record, seed):
    """从磁盘恢复后重算选型分数，防止混入其他协议的权重。"""
    episode = record["episode"]
    if episode not in range(EVAL_MAIN, EPISODES + 1, EVAL_MAIN):
        raise ValueError(f"Unexpected checkpoint episode {episode}")
    metrics = record["metrics"]
    score = validation_summary([evaluate(agent.act, v) for v in VALIDATION])
    keys = ("CheckpointScore", "CheckpointOverallFeasible", "NetCost", "CO2")
    if metrics["CheckpointSelectionMode"] != "validation_3seed" or any(
            not np.isclose(score[k], metrics[k], rtol=0, atol=1e-6) for k in keys):
        raise ValueError(f"Validation mismatch for seed {seed}")
    return dict(train_seed=seed, episode=episode, **{k: score[k] for k in keys})


def compare(root):
    best = select_fixed(root)
    fixed = np.array([best[k] for k in CHANNELS])
    rows, selected = [], []

    def run(name, policy, seed="", episode=""):
        for scenario in TEST:
            m = evaluate(policy, scenario)
            rows.append(dict(policy=name, train_seed=seed, episode=episode, scenario=scenario,
                             **{k: m[k] for k in METRICS}))

    run("zero", lambda _: np.zeros(6))
    run("fixed", lambda _: fixed)
    cfg, _ = make_env(TRAIN_SCENE, overrides=scene(TRAIN_SCENE))
    for seed in SEEDS_FIVE:
        agent = build_agent("lyddpg", cfg, cfg.state_dim, device="cpu")
        path = root / str(seed) / "checkpoints"
        if agent.load(path / f"last_lyddpg_s{seed}.pth")["episode"] != EPISODES:
            raise ValueError(f"Seed {seed} is incomplete")
        record = agent.load(path / f"best_lyddpg_s{seed}.pth")
        selected.append(validate_record(agent, record, seed))
        run("learned", agent.act, seed, record["episode"])
    write_rows_csv(root / "selected.csv", selected)
    write_rows_csv(root / "test_days.csv", rows)
    summarize(root, rows)


def summarize(root, rows):
    """按训练种子和场景分别重抽样，避免把同一天的五次评估当作独立场景。"""
    index = {(r["policy"], r["train_seed"], r["scenario"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != (len(SEEDS_FIVE) + 2) * len(TEST):
        raise ValueError("Expected exactly one observation per policy, seed and test day")

    def matrix(name, key):
        group = SEEDS_FIVE if name == "learned" else ("",)
        return np.array([[index[name, seed, day][key] for day in TEST] for seed in group])

    rng = np.random.default_rng(1207)
    seeds = rng.integers(len(SEEDS_FIVE), size=(10000, len(SEEDS_FIVE), 1))
    days = rng.integers(len(TEST), size=(10000, 1, len(TEST)))
    results = []
    for key in METRICS:
        learned = matrix("learned", key)
        for label in ("zero", "fixed"):
            baseline = matrix(label, key)
            delta = learned - baseline
            boot = delta[seeds, days].mean(axis=(1, 2))
            low, high = np.quantile(boot, [.025, .975])
            results.append(dict(metric=key, baseline=label, learned=learned.mean(), reference=baseline.mean(),
                                difference=delta.mean(), lower95=low, upper95=high,
                                lower_count=int((delta < 0).sum()), equal_count=int((delta == 0).sum()),
                                higher_count=int((delta > 0).sum())))
    write_rows_csv(root / "paired.csv", results)
    print("指标             固定预算     学习预算     差值")
    for r in results:
        if r["baseline"] == "fixed" and r["metric"] in PRIMARY:
            print(f"{r['metric']:16s} {r['reference']:10.2f} {r['learned']:10.2f} {r['difference']:+10.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/actor"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=SEEDS_FIVE)
    group.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.seed is not None:
        train(args.out, args.seed)
    else:
        if not args.compare:
            for seed in SEEDS_FIVE:
                train(args.out, seed)
        compare(args.out)
