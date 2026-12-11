"""Collect continuous-action PushT demonstrations from the geometry teacher."""

import argparse
from pathlib import Path

import numpy as np

from train_sac import Config, collect_demos, make_sac_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20_076)
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--observation", choices=("state", "pixels"), default="state")
    parser.add_argument("--min-distance", type=float, default=30.0)
    parser.add_argument("--max-distance", type=float, default=50.0)
    parser.add_argument("--min-angle", type=float, default=15.0)
    parser.add_argument("--max-angle", type=float, default=30.0)
    args = parser.parse_args()
    config = Config(
        seed=args.seed,
        demo_episodes=args.episodes,
        frame_stack=args.frame_stack,
        observation=args.observation,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
    )
    env = make_sac_env(config, args.seed)
    try:
        data = collect_demos(config, env, args.output.resolve(), args.seed)
    finally:
        env.close()
    records = __import__("json").loads(str(data["records"]))
    print(
        f"Saved {len(data['actions']):,} continuous transitions from "
        f"{len(records)} episodes; teacher success="
        f"{np.mean([r['success'] for r in records]):.1%}; file={args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
