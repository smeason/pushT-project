"""Render a deterministic or sampled trajectory from a continuous Gaussian PPO checkpoint."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch

PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PPO_DIR))

from ppo_perimeter_continuous_history import (  # noqa: E402
    Config,
    ContinuousActorCritic,
    make_env_config,
)
from sac.train_sac import save_policy_trajectory  # noqa: E402


class ContinuousPPOAdapter:
    """Expose the recurrent PPO actor through the trajectory renderer API."""

    def __init__(self, policy: ContinuousActorCritic, device: torch.device,
                 stochastic: bool = False):
        self.policy = policy
        self.device = device
        self.stochastic = stochastic
        self.actor_state = policy.initial_state(1, device)
        self.critic_state = policy.initial_state(1, device)
        self.actions = []

    @torch.no_grad()
    def act(self, observation, deterministic=True):
        state = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        action, _, _, _, _, self.actor_state, self.critic_state = self.policy.step(
            state, self.actor_state, self.critic_state,
            deterministic=not self.stochastic,
        )
        action = action.squeeze(0).cpu().numpy().astype(np.float32)
        self.actions.append(action.copy())
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=800_000)
    parser.add_argument("--snapshot-interval", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--stochastic", action="store_true",
        help="Sample from the learned Gaussian instead of using its mean",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=True
    )
    saved = checkpoint["config"]
    config_fields = {field.name for field in fields(Config)}
    config = Config(**{
        key: value for key, value in saved.items() if key in config_fields
    })
    observation_dim = int(np.prod(saved["observation_shape"]))
    policy = ContinuousActorCritic(observation_dim, config).to(device)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()

    env_config = make_env_config(config, args.seed)
    output = args.output or args.checkpoint.resolve().parent / "trajectories" / (
        f"trajectory_step{int(checkpoint['step']):09d}_seed{args.seed}_"
        f"{'stochastic' if args.stochastic else 'deterministic'}.jpg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = ContinuousPPOAdapter(policy, device, stochastic=args.stochastic)
    result = save_policy_trajectory(
        adapter,
        env_config,
        args.seed,
        output,
        snapshot_interval=args.snapshot_interval,
        checkpoint_step=int(checkpoint["step"]),
    )
    sampled_actions = np.asarray(adapter.actions, dtype=np.float64)
    if len(sampled_actions):
        result["action_summary"] = {
            "absolute_mean_by_dimension": np.mean(np.abs(sampled_actions), axis=0).tolist(),
            "rms_magnitude": float(np.sqrt(np.mean(np.square(sampled_actions)))),
            "mean_decision_to_decision_change": float(
                np.mean(np.linalg.norm(np.diff(sampled_actions, axis=0), axis=1))
            ) if len(sampled_actions) > 1 else 0.0,
        }
    result["action_mode"] = "stochastic_sample" if args.stochastic else "deterministic_mean"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
