"""E1 对照：固定预算与策略比较，并量化各维预算对当步调度的影响。"""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import EXPERIMENTS, time_overrides
from parkies.agents.registry import build_agent
from parkies.core.numeric import parse_floats
from parkies.framework.evaluate import compute_metrics
from parkies.framework.policies import apply_action_experiment_constraints
from parkies.framework.setup import make_env, set_global_seed

STAGES = ("decoded_actor_action", "coord_action", "executed_action")
BUDGETS = ("HVAC_ch", "HVAC_dis", "BES_ch", "BES_dis", "EV_flex", "EV_v2g")


def _step(env, action):
    return env.step(apply_action_experiment_constraints(action, env))


def endpoint_changes(env, action):
    """只改变当前维度，其他预算和起始状态不变。比较整个功率向量。"""
    changes = np.zeros((len(action), len(STAGES)), dtype=int)
    for j in range(len(action)):
        rows = []
        for value in (0., 1.):
            probe = action.copy()
            probe[j] = value
            rows.append(_step(deepcopy(env), probe)[3])
        for k, key in enumerate(STAGES):
            diff = np.subtract(*(parse_floats(row[key]) for row in rows))
            changes[j, k] = np.max(np.abs(diff)) > 1e-4
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="与步长对应的可信 RPCD-LyDDPG E1 权重")
    parser.add_argument("--step-minutes", type=int, choices=(15, 60), required=True)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    set_global_seed(args.seed)
    exp = EXPERIMENTS["E1"]
    overrides = {**exp.base(None), **exp.resolve_cases()[0].overrides, **time_overrides(args.step_minutes)}
    cfg, _ = make_env(args.seed, overrides=overrides)
    if not cfg.aggregate_resource_action or cfg.action_dim != len(BUDGETS):
        raise ValueError("Expected six aggregate budgets")
    agent = build_agent("lyddpg", cfg, cfg.state_dim, device="cpu")
    print("episode", agent.load(args.checkpoint)["episode"])
    changes = np.zeros((cfg.action_dim, len(STAGES)), dtype=int)
    for fixed in (0., .5, 1., None):
        cfg, env = make_env(args.seed, overrides=overrides)
        state = env.reset()
        trajectory = []
        for _ in range(cfg.horizon):
            if fixed is None:
                action = agent.act(state)
                changes += endpoint_changes(env, action)
            else:
                action = np.full(cfg.action_dim, fixed)
            state, _, done, info = _step(env, action)
            trajectory.append(info)
            if done:
                break
        metrics = compute_metrics(trajectory, cfg, env)
        print("policy" if fixed is None else fixed,
              {key: metrics[key] for key in ("NetCost", "CO2", "OverallFeasible")})
    print("budget", *STAGES)
    for name, counts in zip(BUDGETS, changes):
        print(name, *counts)


if __name__ == "__main__":
    main()
