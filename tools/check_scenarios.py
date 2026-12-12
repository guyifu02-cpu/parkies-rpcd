"""逐场景执行一整天的确定性随机动作，检查配置、观测与物理边界。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import EXPERIMENTS, _merge
from main import _parse
from parkies.framework.policies import apply_action_experiment_constraints
from parkies.framework.setup import make_env
from parkies.model.constraints.safety import gsaom_failure_counts


def check_case(case, base, seed):
    cfg, env = make_env(
        seed, lyapunov_enabled=case.flags.get("lyapunov", True),
        ly_safety_layer=case.flags.get("safety", True), overrides=_merge(base, case.overrides))
    rng = np.random.default_rng(seed)
    if cfg.horizon * cfg.dt != 24:
        raise ValueError("expected a full 24 hour day")
    for t in range(cfg.horizon):
        action = apply_action_experiment_constraints(rng.uniform(-1., 1., cfg.action_dim), env)
        obs, reward, done, _ = env.step(action)
        if done != (t == cfg.horizon - 1):
            raise ValueError(f"unexpected done at step {t}")
        if np.shape(obs) != (cfg.state_dim,) or not np.isfinite(obs).all() or not np.isfinite(reward):
            raise ValueError(f"invalid observation or reward at step {t}")
        if not cfg.bes_soc_min - 1e-6 <= env.soc <= cfg.bes_soc_max + 1e-6:
            raise ValueError(f"BES SOC out of bounds at step {t}")
        ev_soc = np.asarray(env.soc_ev)
        if not ((ev_soc >= np.asarray(env.ev.soc_min) - 1e-6)
                & (ev_soc <= np.asarray(env.ev.soc_max) + 1e-6)).all():
            raise ValueError(f"EV SOC out of bounds at step {t}")
    if gsaom_failure_counts(env):
        raise ValueError(f"guard failures {gsaom_failure_counts(env)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2024)
    seed = parser.parse_args().seed
    args = _parse([])
    total = 0
    for name, exp in EXPERIMENTS.items():
        cases = exp.resolve_cases(args)
        base = exp.base(args)
        for case in cases:
            try:
                check_case(case, base, seed)
            except Exception as exc:
                raise RuntimeError(f"{name} {case.label} seed={seed}") from exc
            total += 1
        print(f"{name}  {len(cases)} cases passed", flush=True)
    print(f"{len(EXPERIMENTS)} experiments, {total} full days passed")


if __name__ == "__main__":
    main()
