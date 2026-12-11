"""Evaluate the geometry teacher used to sanity-check the reward/observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from env_setup import make_env
from expert_policy import heuristic_action
from param import params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=70000)
    parser.add_argument("--speed-fraction", type=float, default=1.0)
    parser.add_argument("--clearance-margin", type=float, default=12.0)
    parser.add_argument("--waypoint-extra", type=float, default=20.0)
    parser.add_argument("--contact-threshold", type=float, default=25.0)
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--gif", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    hp = params()
    hp.reward_mode = "progress"
    hp.observation_mode = "goal_relative"
    if args.min_distance is not None:
        hp.initial_min_dist = args.min_distance
    if args.max_distance is not None:
        hp.initial_max_dist = args.max_distance
    if args.min_angle is not None:
        hp.initial_min_angle = args.min_angle
    if args.max_angle is not None:
        hp.initial_max_angle = args.max_angle
    env = make_env(
        hp, seed=args.seed, action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len, framestack_obs_wrapper=False,
    )()
    records = []
    try:
        for episode in range(args.episodes):
            observation, info = env.reset(seed=args.seed + episode)
            start_block = np.asarray(info["block_pose"], dtype=float)
            frames = [env.render()] if args.gif is not None and episode == 0 else None
            elapsed = 0
            terminated = truncated = False
            while elapsed < hp.max_episode_len and not (terminated or truncated):
                action = heuristic_action(
                    env, info, speed_fraction=args.speed_fraction,
                    clearance_margin=args.clearance_margin,
                    waypoint_extra=args.waypoint_extra,
                    contact_threshold=args.contact_threshold,
                )
                observation, reward, terminated, truncated, info = env.step(action)
                elapsed += int(info.get("action_repeat_steps", 1))
                if frames is not None:
                    frames.append(env.render())
            coverage = float(env.unwrapped._get_coverage())
            records.append({
                "seed": args.seed + episode,
                "success": bool(terminated and float(info.get("episode_end_reward", 0)) > 0),
                "coverage": coverage,
                "goal_distance": float(info.get("object_goal_distance", np.nan)),
                "goal_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "start_block": start_block.tolist(),
                "final_block": np.asarray(info["block_pose"], dtype=float).tolist(),
                "length": elapsed,
            })
            if frames is not None:
                images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB") for frame in frames]
                args.gif.parent.mkdir(parents=True, exist_ok=True)
                images[0].save(args.gif, save_all=True, append_images=images[1:], duration=120, loop=0)
    finally:
        env.close()

    result = {
        "episodes": args.episodes,
        "speed_fraction": args.speed_fraction,
        "clearance_margin": args.clearance_margin,
        "waypoint_extra": args.waypoint_extra,
        "contact_threshold": args.contact_threshold,
        "reset_distribution": {
            "min_distance": hp.initial_min_dist,
            "max_distance": hp.initial_max_dist,
            "min_angle_degrees": hp.initial_min_angle,
            "max_angle_degrees": hp.initial_max_angle,
        },
        "success_rate": float(np.mean([r["success"] for r in records])),
        "mean_coverage": float(np.mean([r["coverage"] for r in records])),
        "median_goal_distance": float(np.median([r["goal_distance"] for r in records])),
        "records": records,
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
