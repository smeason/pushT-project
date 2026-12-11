"""Render one cached rollout as a full-resolution Matplotlib figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from render_poster_trajectories import save_individual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Cached rollout .npz file")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    args = parser.parse_args()

    item = json.loads(args.cache.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(args.cache, allow_pickle=True) as arrays:
        item["positions"] = arrays["positions"]
        item["block_poses"] = arrays["block_poses"]
        item["goal_pose"] = arrays["goal_pose"]
        item["block_vertices"] = [np.asarray(poly, dtype=np.float64) for poly in arrays["block_vertices"]]
        item["world_size"] = arrays["world_size"]
        item["pusher_radius"] = float(arrays["pusher_radius"])
        item["background"] = arrays["background"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_individual(item, args.output)
    print(f"Rendered: {args.output.resolve()}")


if __name__ == "__main__":
    main()
