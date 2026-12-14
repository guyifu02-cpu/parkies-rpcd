"""逐场景执行一整天的确定性随机动作，检查配置、观测与物理边界。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import EXPERIMENTS, _merge, _experiment_base, time_overrides
from main import _parse
from parkies.framework.grid import Case
from parkies.framework.policies import apply_action_experiment_constraints
from parkies.framework.setup import make_env
from parkies.model.constraints.safety import gsaom_failure_counts


def _serialize(value):
    if isinstance(value, np.ndarray):
        return [str(value.dtype), value.shape, value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _digest(value):
    # 保留 info 插入顺序、数组类型和形状，不对浮点数做额外舍入。
    data = json.dumps(value, default=_serialize, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _boundaries():
    variants = [{}, {"n_buildings": 12}, {"ev_enabled": False}, {"ev_stochastic": True},
                {"thermal_chi": 1.0}, {"exp_flat_price": True}, {"n_clusters": 0}]
    for i, overrides in enumerate(variants):
        for enabled in (True, False):
            yield Case(f"extra-{i}-{enabled}", overrides, flags={"lyapunov": enabled, "safety": enabled})


def check_case(case, base, seed, *, capture=False):
    steps = []
    cfg, env = make_env(
        seed, lyapunov_enabled=case.flags.get("lyapunov", True),
        ly_safety_layer=case.flags.get("safety", True), overrides=_merge(base, case.overrides),
        allow_constant_overrides=True)
    rng = np.random.default_rng(seed)
    if cfg.horizon * cfg.dt != 24:
        raise ValueError("expected a full 24 hour day")
    for t in range(cfg.horizon):
        action = apply_action_experiment_constraints(rng.uniform(-1., 1., cfg.action_dim), env)
        obs, reward, done, info = env.step(action)
        if capture:
            steps.append([_digest(obs), float(reward).hex(), bool(done), _digest(info),
                          _digest(env.queues.snapshot()), _digest([env.soc, env.soc_ev, env.temp])])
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

    return steps


def _compare(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError(f"scenario mismatch {reference.keys() ^ actual.keys()}")
    columns = ("obs", "reward", "done", "info", "queues", "SOC/temperature")
    for name, steps in actual.items():
        for t, (a, b) in enumerate(zip(reference[name], steps, strict=True)):
            diff = [k for k, x, y in zip(columns, a, b, strict=True) if x != y]
            if diff:
                raise ValueError(f"{name} step {t} mismatch {diff}")
    print(f"Exact match for {len(actual)} days and {sum(map(len, actual.values()))} steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--step-minutes", type=int, choices=[15, 60], default=60)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-trace", type=Path, help="保存逐步摘要，含 14 组边界用例")
    group.add_argument("--verify-trace", type=Path, help="与另一版本生成的逐步摘要严格比较")
    options = parser.parse_args()
    seed = options.seed
    capture = bool(options.write_trace or options.verify_trace)
    traces = {}
    args = _parse(["--step-minutes", str(options.step_minutes)])
    total = 0
    for name, exp in EXPERIMENTS.items():
        cases = exp.resolve_cases(args)
        base = _experiment_base(exp, args)
        for index, case in enumerate(cases):
            try:
                steps = check_case(case, base, seed, capture=capture)
                if capture:
                    traces[f"{name}-{index}-{case.label}"] = steps
            except Exception as exc:
                raise RuntimeError(f"{name} {case.label} seed={seed}") from exc
            total += 1
        print(f"{name}  {len(cases)} cases passed", flush=True)
    print(f"{len(EXPERIMENTS)} experiments, {total} full days passed")

    if capture:
        for case in _boundaries():
            traces[case.label] = check_case(case, time_overrides(args.step_minutes), seed, capture=True)
        if options.write_trace:
            options.write_trace.write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
        else:
            _compare(json.loads(options.verify_trace.read_text(encoding="utf-8")), traces)


if __name__ == "__main__":
    main()
