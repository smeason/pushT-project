"""Evaluate a PPO checkpoint with a Gaussian-mixture action policy."""

from __future__ import annotations

import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import argparse
import ctypes
import faulthandler
import json
import math
import os
from dataclasses import fields

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch

from ppo_mixture_native import PPOConfig, MixtureGaussianActorCritic, make_env_config
from sac.train_sac import make_sac_env


def evaluate(checkpoint_path: Path, *, seed: int, episodes: int, start_mode: str,
             min_distance: float | None, max_distance: float | None,
             min_angle: float | None, max_angle: float | None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    saved = checkpoint["config"]
    config_fields = {field.name for field in fields(PPOConfig)}
    config = PPOConfig(**{key: value for key, value in saved.items() if key in config_fields})
    if min_distance is not None:
        config.min_distance = min_distance
    if max_distance is not None:
        config.max_distance = max_distance
    if min_angle is not None:
        config.min_angle = min_angle
    if max_angle is not None:
        config.max_angle = max_angle

    policy = MixtureGaussianActorCritic(
        int(np.prod(saved["observation_shape"])),
        int(np.prod(saved["action_shape"])),
        config.hidden_dim,
        config.initial_std,
        config.min_std,
        config.architecture,
        config.frame_stack,
        config.mixture_components,
    ).to(device)
    policy.load_state_dict(checkpoint["actor_critic"])
    policy.eval()

    natural = start_mode == "native"
    env_config = make_env_config(config, seed, natural_starts=natural)
    env = make_sac_env(env_config, seed)
    successes, returns, coverages, distances, records = [], [], [], [], []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            obs, info = env.reset(seed=episode_seed)
            initial_distance = float(info.get("initial_goal_distance", np.nan))
            initial_angle = float(info.get("initial_angle_error", np.nan))
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    action = policy.act_deterministic(state).squeeze(0).cpu().numpy()
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                length += int(info.get("action_repeat_steps", 4))

            success = bool(info.get("episode_end_reward", 0.0) > 0)
            coverage = float(info.get("coverage", env.unwrapped._get_coverage()))
            distance = float(info.get("object_goal_distance", np.nan))
            successes.append(success)
            returns.append(total_reward)
            coverages.append(coverage)
            distances.append(distance)
            records.append({
                "seed": episode_seed,
                "success": success,
                "return": total_reward,
                "length_physics_steps": length,
                "initial_goal_distance": initial_distance,
                "initial_angle_error": initial_angle,
                "final_goal_distance": distance,
                "final_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "coverage": coverage,
            })
    finally:
        env.close()

    rate = float(np.mean(successes))
    z = 1.96
    denominator = 1.0 + z * z / episodes
    center = (rate + z * z / (2 * episodes)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / episodes + z * z / (4 * episodes**2)) / denominator
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_step": int(checkpoint["step"]),
        "start_mode": start_mode,
        "episodes": episodes,
        "successes": int(sum(successes)),
        "success_rate": rate,
        "wilson_95_ci": [max(0.0, center - margin), min(1.0, center + margin)],
        "mean_return": float(np.mean(returns)),
        "mean_coverage": float(np.mean(coverages)),
        "median_goal_distance": float(np.median(distances)),
        "seed_start": seed,
        "reset_range": {
            "min_distance": config.min_distance,
            "max_distance": config.max_distance,
            "min_angle_degrees": config.min_angle,
            "max_angle_degrees": config.max_angle,
        },
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=800000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--start-mode", choices=("native", "curriculum"), default="native")
    parser.add_argument("--min-distance", type=float)
    parser.add_argument("--max-distance", type=float)
    parser.add_argument("--min-angle", type=float)
    parser.add_argument("--max-angle", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint, seed=args.seed, episodes=args.episodes,
        start_mode=args.start_mode, min_distance=args.min_distance,
        max_distance=args.max_distance, min_angle=args.min_angle,
        max_angle=args.max_angle,
    )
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
