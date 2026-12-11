"""Evaluate a SAC checkpoint on deterministic held-out PushT reset seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_sac import Config, SAC, make_sac_env, save_policy_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=120_000)
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--agent-start-clearance", type=float, default=None,
                        help="Override pusher clearance for block-perimeter starts")
    parser.add_argument("--max-episode-steps", type=int, default=None,
                        help="Override the episode limit in physics steps")
    parser.add_argument("--natural-starts", action="store_true",
                        help="Evaluate using the base PushT environment's native randomized starts")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--gif-dir", type=Path, default=None)
    parser.add_argument(
        "--trajectory-image", type=Path, default=None,
        help="Save one deterministic rollout as a PNG/JPG with periodic block poses",
    )
    parser.add_argument(
        "--trajectory-snapshot-interval", type=int, default=10,
        help="Overlay the block every N policy decisions in the trajectory image",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    saved = checkpoint["config"]
    allowed = set(Config.__dataclass_fields__)
    config = Config(**{key: value for key, value in saved.items() if key in allowed})
    for name in ("min_distance", "max_distance", "min_angle", "max_angle"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    if args.agent_start_clearance is not None:
        config.agent_start_clearance = args.agent_start_clearance
    if args.max_episode_steps is not None:
        config.max_episode_steps = args.max_episode_steps
    if args.natural_starts:
        config.natural_starts = True
        config.curriculum = False
    pixel = config.observation == "pixels"
    raw_shape = tuple(saved["observation_shape"])
    network_shape = (config.frame_stack * 3, 64, 64) if pixel else raw_shape
    agent = SAC(network_shape, pixel, config, device)
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.actor.eval()

    env = make_sac_env(config, args.seed)
    records = []
    try:
        for episode in range(args.episodes):
            obs, info = env.reset(seed=args.seed + episode)
            frames = []
            if args.gif_dir is not None:
                frames.append(np.asarray(env.render(), dtype=np.uint8))
            total_reward = 0.0
            elapsed = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                elapsed += int(info.get("action_repeat_steps", 1))
                if args.gif_dir is not None:
                    frames.append(np.asarray(env.render(), dtype=np.uint8))
            success = bool(info.get("episode_end_reward", 0.0) > 0)
            record = {
                "seed": args.seed + episode,
                "success": success,
                "return": total_reward,
                "coverage": float(env.unwrapped._get_coverage()),
                "goal_distance": float(info.get("object_goal_distance", np.nan)),
                "goal_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "length": elapsed,
            }
            records.append(record)
            if args.gif_dir is not None:
                args.gif_dir.mkdir(parents=True, exist_ok=True)
                label = "success" if success else "failure"
                path = args.gif_dir / f"{label}_seed{args.seed + episode}.gif"
                images = [Image.fromarray(frame).convert("RGB") for frame in frames]
                images[0].save(path, save_all=True, append_images=images[1:], duration=80, loop=0)
            if (episode + 1) % 25 == 0:
                print(f"evaluated {episode + 1}/{args.episodes}", flush=True)
    finally:
        env.close()

    trajectory_result = None
    if args.trajectory_image is not None:
        trajectory_result = save_policy_trajectory(
            agent,
            config,
            args.seed,
            args.trajectory_image,
            args.trajectory_snapshot_interval,
            checkpoint_step=int(checkpoint.get("step", 0)),
        )
        print(f"saved trajectory image: {trajectory_result['image']}")

    successes = sum(record["success"] for record in records)
    total = len(records)
    p = successes / max(total, 1)
    z = 1.96
    denominator = 1.0 + z * z / max(total, 1)
    center = (p + z * z / (2 * max(total, 1))) / denominator
    margin = z * np.sqrt(p * (1 - p) / max(total, 1) + z * z / (4 * max(total, 1) ** 2)) / denominator
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "episodes": total,
        "successes": successes,
        "success_rate": p,
        "wilson_95_ci": [max(0.0, center - margin), min(1.0, center + margin)],
        "mean_coverage": float(np.mean([r["coverage"] for r in records])),
        "median_goal_distance": float(np.median([r["goal_distance"] for r in records])),
        "mean_return": float(np.mean([r["return"] for r in records])),
        "seed_start": args.seed,
        "reset_distribution": {
            "mode": "native PushT reset" if config.natural_starts else "distance-angle curriculum",
            "min_distance": None if config.natural_starts else config.min_distance,
            "max_distance": None if config.natural_starts else config.max_distance,
            "min_angle_degrees": None if config.natural_starts else config.min_angle,
            "max_angle_degrees": None if config.natural_starts else config.max_angle,
            "max_episode_steps_physics": config.max_episode_steps,
        },
        "records": records,
    }
    if trajectory_result is not None:
        result["trajectory_image"] = trajectory_result
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
