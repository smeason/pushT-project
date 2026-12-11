"""Find and cache one deterministic PPO failure on narrow PushT starts."""

from __future__ import annotations

import json

import numpy as np
import torch

from generate_poster_trajectories import (
    OUTPUT_DIR,
    PPO_CHECKPOINT,
    SUCCESS_RANGE,
    clean_json,
    load_models,
    run_episode,
)


def main() -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    _, _, _, ppo_payload, ppo_config, ppo = load_models(device)

    start_seed = 810_000
    max_seeds = 2_000
    item = None
    for seed in range(start_seed, start_seed + max_seeds):
        candidate = run_episode("PPO", ppo, ppo_config, SUCCESS_RANGE, seed, device)
        if not candidate["success"]:
            item = candidate
            break
        print(f"narrow PPO success at seed {seed}; continuing search", flush=True)

    if item is None:
        raise RuntimeError(f"No narrow-start PPO failure found in {max_seeds} seeds")

    output_dir = OUTPUT_DIR.resolve()
    cache_dir = output_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ppo_narrow_failure_seed{item['seed']}"
    np.savez_compressed(
        cache_dir / f"{stem}.npz",
        positions=item["positions"],
        block_poses=item["block_poses"],
        goal_pose=item["goal_pose"],
        block_vertices=np.asarray(item["block_vertices"], dtype=object),
        world_size=item["world_size"],
        pusher_radius=item["pusher_radius"],
        background=item["background"],
    )
    metadata = {
        key: value
        for key, value in clean_json(item).items()
        if key not in {"start_block", "start_agent", "goal_pose"}
    }
    metadata["range_label"] = "narrow starts (30–50 px, 15–30°)"
    metadata["checkpoint"] = str(PPO_CHECKPOINT)
    metadata["checkpoint_step"] = int(ppo_payload["step"])
    (cache_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "cache": str(cache_dir / f"{stem}.npz"),
        "seed": item["seed"],
        "success": item["success"],
        "start_range": item["range"],
        "policy_decisions": item["policy_decisions"],
        "coverage": item["coverage"],
        "final_goal_distance": item["final_goal_distance"],
        "checkpoint_step": int(ppo_payload["step"]),
    }, indent=2))


if __name__ == "__main__":
    main()
