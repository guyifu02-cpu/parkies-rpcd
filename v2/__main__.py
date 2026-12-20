"""python -m v2 smoke | train | evaluate | figures"""
import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .env import CampusEnv
from .evaluate import rollout


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "figures":
        # 成图入口在分析层，本文件只做转发，参数原样交给它。
        from .analysis.figures import main as figures_main
        raise SystemExit(figures_main(sys.argv[2:]))
    parser = argparse.ArgumentParser(description="RPCD-LyDDPG V2")
    parser.add_argument("mode", choices=["smoke", "train", "evaluate", "figures"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--path", type=Path)
    parser.add_argument("--quota", type=float, default=Config.quota)
    args = parser.parse_args()
    cfg = Config(quota=args.quota)
    env = CampusEnv(cfg)
    path = args.path or Path(f"runs/v2/15min_s{args.seed}.pt")
    if args.mode == "smoke":
        result = {name: rollout(env, lambda obs: [a] * 3, args.seed)
                  for name, a in (("neutral", 0.), ("release", -1.), ("absorb", 1.))}
    else:
        import torch
        from .train import train, DDPG
        torch.set_num_threads(1)
        if args.mode == "train":
            agent = train(cfg, args.episodes, args.seed, path)
            result = dict(checkpoint=str(path), validation=agent.validation)
        else:
            agent = DDPG(len(env.reset()), args.seed).load(path)
            rows = [rollout(env, agent.act, day) for day in range(2001, 2011)]
            result = dict(validation=agent.validation, feasible_days=sum(r["safe"] for r in rows),
                          mean_cost=sum(r["cost"] for r in rows) / len(rows), days=rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
