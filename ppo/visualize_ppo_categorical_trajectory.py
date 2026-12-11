"""Render one deterministic recurrent-categorical PPO PushT trajectory."""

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

from ppo_categorical_recurrent_native import (  # noqa: E402
    Config,
    RecurrentCategoricalActorCritic,
    make_env_config,
    stage_settings,
)
from sac.train_sac import save_policy_trajectory  # noqa: E402


class RecurrentPolicyAdapter:
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.actor_hidden, _ = policy.initial_hidden(1, device)

    @torch.no_grad()
    def act(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError("trajectory rendering requires deterministic actions")
        state = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        action, self.actor_hidden = self.policy.deterministic_step(
            state, self.actor_hidden
        )
        return action.squeeze(0).cpu().numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=700016)
    parser.add_argument("--stage", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--snapshot-interval", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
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
    policy = RecurrentCategoricalActorCritic(
        observation_dim, config.hidden_dim, config.action_bins
    ).to(device)
    policy.load_state_dict(checkpoint["actor_critic"])
    policy.eval()

    max_distance, max_angle, natural_starts, clearance = stage_settings(
        config, args.stage
    )
    env_config = make_env_config(
        config, args.seed, natural_starts=natural_starts
    )
    env_config.max_distance = max_distance
    env_config.max_angle = max_angle
    env_config.agent_start_clearance = clearance
    env_config.curriculum = False

    output = args.output or args.checkpoint.resolve().parent / (
        f"trajectory_step{int(checkpoint['step']):09d}_seed{args.seed}_"
        f"{'success' if args.seed == 700016 else 'sample'}.png"
    )
    result = save_policy_trajectory(
        RecurrentPolicyAdapter(policy, device),
        env_config,
        args.seed,
        output,
        snapshot_interval=args.snapshot_interval,
        checkpoint_step=int(checkpoint["step"]),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
