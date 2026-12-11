"""Render deterministic success or failure rollouts from held-out evaluations."""

import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import argparse
import json

import numpy as np
import torch

from evaluate_lstm import load_policy, evaluate_model
from param import params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evaluation_files", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--outcome", choices=("success", "failure"), default="success")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")

    torch.set_num_threads(1)
    device = torch.device(args.device)
    hp = params()
    model = load_policy(args.checkpoint, hp, device)

    source_records = []
    for evaluation_file in args.evaluation_files:
        payload = json.loads(evaluation_file.read_text(encoding="utf-8"))
        source_records.extend(payload["records"])
    expected_success = args.outcome == "success"
    matching = sorted(
        {
            int(record["seed"]): record for record in source_records
            if bool(record["success"]) == expected_success
        }.values(),
        key=lambda record: int(record["seed"]),
    )
    if len(matching) < args.count:
        raise ValueError(f"Only {len(matching)} {args.outcome} seeds available; need {args.count}")

    selected_indices = np.linspace(0, len(matching) - 1, args.count, dtype=int)
    selected = [matching[index] for index in selected_indices]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_records = []
    for index, source_record in enumerate(selected, start=1):
        seed = int(source_record["seed"])
        gif_path = output_dir / f"{args.outcome}_{index:02d}_seed{seed}.gif"
        result = evaluate_model(
            model, hp, episodes=1, seed=seed, device=device, gif_path=gif_path
        )
        record = result["records"][0]
        if bool(record["success"]) != expected_success:
            raise RuntimeError(f"Seed {seed} did not reproduce as a {args.outcome}")
        item = {
            "index": index,
            "seed": seed,
            "gif": gif_path.name,
            "success": record["success"],
            "coverage": record["coverage"],
            "goal_distance": record["goal_distance"],
            "goal_angle_error": record["goal_angle_error"],
            "length": record["length"],
            "start_block": record["start_block"],
            "goal_pose": record["goal_pose"],
            "terminated": record["terminated"],
            "truncated": record["truncated"],
        }
        if not record["success"]:
            item["failure_cause"] = (
                "time limit" if record["truncated"]
                else "terminated without success" if record["terminated"]
                else "episode ended without success"
            )
        manifest_records.append(item)
        print(
            f"{index:02d}/{args.count} seed={seed} {args.outcome} "
            f"coverage={record['coverage']:.3f} distance={record['goal_distance']:.1f}px "
            f"-> {gif_path}"
        )

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "evaluation_files": [str(path.resolve()) for path in args.evaluation_files],
        "outcome": args.outcome,
        "count": len(manifest_records),
        "records": manifest_records,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    gallery = [
        f"# {args.outcome.title()} PushT rollouts",
        "",
        f"Generated from `{args.checkpoint.resolve()}`.",
        "",
    ]
    for record in manifest_records:
        gallery.append(
            f"- [Rollout {record['index']:02d} (seed {record['seed']})]({record['gif']}) "
            f"| coverage {record['coverage']:.3f}, "
            f"goal distance {record['goal_distance']:.1f} px, "
            f"angle error {np.degrees(record['goal_angle_error']):.1f} degrees"
            + (f", cause: {record['failure_cause']}" if not expected_success else "")
            + "."
        )
    (output_dir / "README.md").write_text("\n".join(gallery) + "\n", encoding="utf-8")
    print(f"Manifest: {output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
