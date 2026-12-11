"""Evaluate episode-recurrent Gaussian-mixture PPO on PushT starts."""

from __future__ import annotations

import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import argparse
import json
import math
from dataclasses import fields

import numpy as np
import torch
from PIL import Image

from ppo_mixture_recurrent_native import (
    Config, RecurrentMixtureActorCritic, make_env_config,
)
from sac.train_sac import make_sac_env


@torch.no_grad()
def evaluate(checkpoint_path: Path, seed: int, episodes: int, start_mode: str,
             gif_dir: Path | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    saved = checkpoint["config"]
    config_fields = {field.name for field in fields(Config)}
    config = Config(**{key: value for key, value in saved.items() if key in config_fields})
    natural = start_mode == "native"
    if start_mode == "narrow":
        config.max_distance, config.max_angle = 50.0, 30.0
    elif start_mode == "wide":
        config.max_distance, config.max_angle = 80.0, 60.0

    policy = RecurrentMixtureActorCritic(
        int(np.prod(saved["observation_shape"])),
        config.hidden_dim,
        config.mixture_components,
        config.initial_std,
        config.min_std,
    ).to(device)
    policy.load_state_dict(checkpoint["actor_critic"])
    policy.eval()
    env_config = make_env_config(config, seed, natural_starts=natural)
    env = make_sac_env(env_config, seed)
    if not natural:
        env._reset_curriculum_wrapper.max_distance = config.max_distance
        env._reset_curriculum_wrapper.max_angle = math.radians(config.max_angle)
        env._reset_curriculum_wrapper.set_natural_start_probability(0.0)

    records = []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            obs, info = env.reset(seed=episode_seed)
            actor_hidden, _ = policy.initial_hidden(1, device)
            frames = [np.asarray(env.render(), dtype=np.uint8)] if gif_dir is not None else None
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action, actor_hidden = policy.deterministic_step(state, actor_hidden)
                obs, reward, terminated, truncated, info = env.step(
                    action.squeeze(0).cpu().numpy().astype(np.float32)
                )
                if frames is not None:
                    frames.append(np.asarray(env.render(), dtype=np.uint8))
                total_reward += float(reward)
                length += int(info.get("action_repeat_steps", 4))
            record = {
                "seed": episode_seed,
                "success": bool(info.get("episode_end_reward", 0.0) > 0.0),
                "return": total_reward,
                "length_physics_steps": length,
                "initial_goal_distance": float(info.get("initial_goal_distance", np.nan)),
                "initial_angle_error": float(info.get("initial_angle_error", np.nan)),
                "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
                "final_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "coverage": float(info.get("coverage", env.unwrapped._get_coverage())),
            }
            if frames is not None:
                gif_dir.mkdir(parents=True, exist_ok=True)
                gif_path = gif_dir / f"{record['success'] and 'success' or 'failure'}_seed{episode_seed}.gif"
                images = [Image.fromarray(frame).convert("RGB") for frame in frames]
                images[0].save(gif_path, save_all=True, append_images=images[1:], duration=80, loop=0)
                record["gif"] = str(gif_path.resolve())
            records.append(record)
            if (episode + 1) % 25 == 0:
                print(f"evaluated {episode + 1}/{episodes}", flush=True)
    finally:
        env.close()

    successes = sum(row["success"] for row in records)
    rate = successes / max(episodes, 1)
    z = 1.96
    denominator = 1.0 + z * z / max(episodes, 1)
    center = (rate + z * z / (2 * max(episodes, 1))) / denominator
    margin = z * math.sqrt(
        rate * (1.0 - rate) / max(episodes, 1)
        + z * z / (4 * max(episodes, 1) ** 2)
    ) / denominator
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_step": int(checkpoint["step"]),
        "start_mode": start_mode,
        "episodes": episodes,
        "successes": successes,
        "success_rate": rate,
        "wilson_95_ci": [max(0.0, center - margin), min(1.0, center + margin)],
        "mean_return": float(np.mean([row["return"] for row in records])),
        "mean_coverage": float(np.mean([row["coverage"] for row in records])),
        "median_goal_distance": float(np.median([row["final_goal_distance"] for row in records])),
        "seed_start": seed,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--start-mode", choices=("native", "narrow", "wide"), default="native")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gif-dir", type=Path)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.seed, args.episodes, args.start_mode, args.gif_dir)
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "checkpoint_step", "start_mode", "episodes", "successes", "success_rate",
        "wilson_95_ci", "mean_coverage", "median_goal_distance", "seed_start",
    )}, indent=2))


if __name__ == "__main__":
    main()
