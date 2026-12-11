"""Held-out evaluation for recurrent factorized-categorical PPO checkpoints."""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PPO_DIR))

import numpy as np
import torch

from ppo_categorical_recurrent_native import (
    Config,
    RecurrentCategoricalActorCritic,
    evaluate,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=700_000)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--stage", type=int, choices=(0, 1, 2), default=0,
                        help="0 evaluates the narrow perimeter distribution")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    saved = checkpoint["config"]
    config_fields = {field.name for field in fields(Config)}
    config = Config(**{key: value for key, value in saved.items() if key in config_fields})
    observation_dim = int(np.prod(saved["observation_shape"]))
    policy = RecurrentCategoricalActorCritic(
        observation_dim, config.hidden_dim, config.action_bins
    ).to(device)
    policy.load_state_dict(checkpoint["actor_critic"])
    policy.eval()

    result = evaluate(
        policy, config, args.seed, args.episodes, device, stage=args.stage
    )
    result["checkpoint"] = str(args.checkpoint.resolve())
    result["checkpoint_step"] = int(checkpoint["step"])
    result["checkpoint_curriculum_stage"] = int(checkpoint.get("curriculum_stage", 0))
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "checkpoint_step", "checkpoint_curriculum_stage", "reset_distribution",
        "episodes", "successes", "success_rate", "wilson_95_ci",
        "mean_coverage", "median_goal_distance", "seed_start",
    )}, indent=2))


if __name__ == "__main__":
    main()
