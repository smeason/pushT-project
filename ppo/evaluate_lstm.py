"""Deterministic held-out evaluation for recurrent PushT checkpoints."""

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
import os

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch
from PIL import Image, ImageDraw

from env_setup import make_env
from param import params
from ppo_lstm import PPO


def _uses_frame_stack(hp, state_dim):
    raw_dim = {
        "world": 8,
        "world_v1": 5,
        "goal_relative": 8,
        "goal_relative_v1": 6,
    }[hp.observation_mode]
    return state_dim == raw_dim * hp.frame_stack_size


def evaluate_model(model, hp, episodes=20, seed=10000, device="cpu", gif_path=None):
    env = make_env(
        hp,
        seed=seed,
        action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len,
        discount_gamma=hp.discount_gamma,
        framestack_obs_wrapper=_uses_frame_stack(hp, model.state_dim),
        natural_starts=bool(getattr(hp, "natural_starts", False)),
        agent_start_mode=getattr(hp, "agent_start_mode", "workspace"),
        agent_start_clearance=float(getattr(hp, "agent_start_clearance", 5.0)),
    )()
    model.policy_old.eval()
    records = []
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + episode)
            start_block = np.asarray(info.get("block_pose", [np.nan] * 3), dtype=float)
            goal_pose = np.asarray(info.get("goal_pose", [np.nan] * 3), dtype=float)
            start_agent = np.asarray(info.get("pos_agent", [np.nan] * 2), dtype=float)
            frames = [env.render()] if gif_path is not None and episode == 0 else None
            hidden = model.policy_old.initial_hidden(device=device)
            elapsed = 0
            episode_return = 0.0
            terminated = truncated = False
            while elapsed < model.MAX_EPISODE_LEN and not (terminated or truncated):
                state = model._observation_tensor(observation, model.policy_old)
                with torch.inference_mode():
                    features, next_hidden = model.policy_old._encode(state, hidden)
                    distribution = model.policy_old._distributions(features[:, 0, :])
                    action = distribution.logits.argmax(dim=-1)
                hidden = tuple(t.detach() for t in next_hidden)
                observation, reward, terminated, truncated, info = env.step(
                    model._to_environment_action(action)
                )
                elapsed += int(info.get("action_repeat_steps", 1))
                episode_return += float(info.get("undiscounted_reward", reward))
                if frames is not None:
                    frames.append(env.render())

            base = env.unwrapped
            coverage = float(base._get_coverage())
            wrapper_success = float(info.get("episode_end_reward", 0.0)) > 0
            records.append({
                "seed": seed + episode,
                "success": bool(terminated and wrapper_success),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "coverage": coverage,
                "goal_distance": float(info.get("object_goal_distance", np.nan)),
                "goal_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "start_block": start_block.tolist(),
                "final_block": np.asarray(info.get("block_pose", [np.nan] * 3), dtype=float).tolist(),
                "goal_pose": goal_pose.tolist(),
                "start_agent": start_agent.tolist(),
                "episode_return": episode_return,
                "length": elapsed,
            })
            if frames is not None:
                images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB") for frame in frames]
                for frame_index, image in enumerate(images):
                    image.thumbnail((256, 256), Image.Resampling.BILINEAR)
                    draw = ImageDraw.Draw(image)
                    label = f"Step {min(frame_index * hp.action_every_n_steps, elapsed)}"
                    draw.rectangle((2, 2, 86, 20), fill=(0, 0, 0))
                    draw.text((6, 4), label, fill=(255, 255, 255))
                gif_path.parent.mkdir(parents=True, exist_ok=True)
                images[0].save(
                    gif_path, save_all=True, append_images=images[1:],
                    duration=120, loop=0, optimize=False,
                )
    finally:
        env.close()

    return {
        "episodes": episodes,
        "success_rate": float(np.mean([r["success"] for r in records])),
        "mean_coverage": float(np.mean([r["coverage"] for r in records])),
        "median_goal_distance": float(np.median([r["goal_distance"] for r in records])),
        "median_angle_error_rad": float(np.median([r["goal_angle_error"] for r in records])),
        "mean_return": float(np.mean([r["episode_return"] for r in records])),
        "records": records,
    }


def load_policy(
    checkpoint, hp, device, *, reward_mode=None, observation_mode=None,
    environment_overrides=None,
):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    weights = payload.get("policy_state", payload)
    input_dim = int(weights["fc1.weight"].shape[1])
    saved_hyperparameters = payload.get("hyperparameters", {})
    for key, value in saved_hyperparameters.items():
        if hasattr(type(hp), key):
            setattr(hp, key, value)
    if observation_mode is not None:
        hp.observation_mode = observation_mode
    elif hp.observation_mode == "world" and input_dim in (
        5, 5 * hp.frame_stack_size
    ):
        # Older world-state checkpoints did not include the goal pose.
        hp.observation_mode = "world_v1"
    elif not saved_hyperparameters:
        hp.observation_mode = {
            5: "world_v1", 6: "goal_relative_v1", 8: "goal_relative",
            40: "world_v1", 48: "goal_relative_v1", 64: "goal_relative",
        }.get(input_dim, "world")
    if reward_mode is not None:
        hp.reward_mode = reward_mode
    for key, value in (environment_overrides or {}).items():
        if value is not None and hasattr(type(hp), key):
            setattr(hp, key, value)
    hp.joint_action_space = bool(payload.get(
        "joint_action_space", saved_hyperparameters.get("joint_action_space", False)
    ))
    actor_outputs = int(weights["fc_actor.weight"].shape[0])
    if hp.joint_action_space:
        bins = int(round(actor_outputs ** (1.0 / hp.action_dim)))
        if bins ** hp.action_dim != actor_outputs:
            raise ValueError(f"Invalid joint action head with {actor_outputs} outputs")
        hp.action_bins = bins
    else:
        hp.action_bins = int(actor_outputs // hp.action_dim)
    use_frame_stack = _uses_frame_stack(hp, input_dim)
    env = make_env(
        hp,
        seed=hp.seed,
        action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len,
        discount_gamma=hp.discount_gamma,
        framestack_obs_wrapper=use_frame_stack,
    )()
    try:
        model = PPO(env, hp=hp, seed=hp.seed)
        model.policy.to(device)
        model.policy_old.to(device)
        model.policy.load_state_dict(weights)
        model.policy_old.load_state_dict(weights)
        model.policy_old.eval()
        return model
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--reward-mode", choices=("legacy", "progress"), default=None)
    parser.add_argument(
        "--observation-mode",
        choices=("world", "world_v1", "goal_relative", "goal_relative_v1"),
        default=None,
    )
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--gif", type=Path, default=None, help="Save the first evaluated rollout as a GIF")
    args = parser.parse_args()

    hp = params()
    device = torch.device(args.device)
    model = load_policy(
        args.checkpoint, hp, device,
        reward_mode=args.reward_mode,
        observation_mode=args.observation_mode,
        environment_overrides={
            "initial_min_dist": args.min_distance,
            "initial_max_dist": args.max_distance,
            "initial_min_angle": args.min_angle,
            "initial_max_angle": args.max_angle,
        },
    )
    result = evaluate_model(model, hp, args.episodes, args.seed, device, gif_path=args.gif)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
