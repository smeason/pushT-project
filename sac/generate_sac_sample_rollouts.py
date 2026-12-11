"""Render SAC policies on the exact 15 seeds used in the PPO sample gallery.

By default this evaluates the final seed-301 1-frame and 4-frame MLP SAC
checkpoints and the selected 100k SAC LSTM-encoder checkpoint. All policies
are evaluated deterministically on wide starts with a 300-physics-step limit.
It writes 15 GIFs per policy, per-policy manifests/galleries, and a summary of
success rates and episode lengths.

Run from any directory with:

    python pushT/sac/generate_sac_sample_rollouts.py
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from dataclasses import fields
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image, ImageDraw

from train_sac import Config, SAC, apply_gated_curriculum_stage, make_sac_env


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SAC_RUNS = WORKSPACE_ROOT / "archive" / "experiments" / "sac"
PPO_SAMPLE_DIR = (
    WORKSPACE_ROOT
    / "archive"
    / "experiments"
    / "ppo"
    / "ppo_10m_state_sincos_6env_cpu_h300_seed301"
    / "sample_rollouts_15"
)
DEFAULT_OUTPUT_DIR = SAC_RUNS / "sac_policy_sample_rollouts_15"
WIDE_STARTS = {
    "min_distance": 30.0,
    "max_distance": 80.0,
    "min_angle": 15.0,
    "max_angle": 60.0,
    "agent_start_clearance": 10.0,
}


def load_policy(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAC checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    saved = checkpoint["config"]
    config_fields = {field.name for field in fields(Config)}
    config = Config(**{key: value for key, value in saved.items() if key in config_fields})

    # Use the same wide-start test distribution and horizon for every policy.
    config.max_episode_steps = 300
    config.natural_starts = False
    config.curriculum = False
    config.success_gated_curriculum = True
    config.agent_start_mode = "block_perimeter"
    config.agent_start_clearance = WIDE_STARTS["agent_start_clearance"]
    config.min_distance = WIDE_STARTS["min_distance"]
    config.max_distance = WIDE_STARTS["max_distance"]
    config.min_angle = WIDE_STARTS["min_angle"]
    config.max_angle = WIDE_STARTS["max_angle"]
    config.wide_min_distance = WIDE_STARTS["min_distance"]
    config.wide_max_distance = WIDE_STARTS["max_distance"]
    config.wide_min_angle = WIDE_STARTS["min_angle"]
    config.wide_max_angle = WIDE_STARTS["max_angle"]
    config.wide_agent_start_clearance = WIDE_STARTS["agent_start_clearance"]

    pixel = config.observation == "pixels"
    saved_shape = tuple(saved["observation_shape"])
    network_shape = (config.frame_stack * 3, 64, 64) if pixel else saved_shape
    agent = SAC(network_shape, pixel, config, device)
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.actor.eval()
    return agent, config, checkpoint


def load_seeds(sample_dir: Path) -> list[int]:
    manifest_path = sample_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PPO sample manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seeds = [int(record["seed"]) for record in manifest["records"]]
    if len(seeds) != 15 or len(set(seeds)) != len(seeds):
        raise ValueError(f"Expected 15 unique PPO sample seeds; found {len(seeds)}")
    return seeds


def annotate_frames(
    frames: list[Image.Image], model_label: str, index: int, seed: int,
    success: bool, physics_steps: int,
) -> None:
    for frame_index, frame in enumerate(frames):
        frame.thumbnail((384, 384), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(frame)
        draw.rectangle((3, 3, 285, 25), fill=(0, 0, 0))
        draw.text((7, 7), f"{model_label} | Run {index:02d} | Seed {seed}", fill="white")
        if frame_index == len(frames) - 1:
            outcome = "SUCCESS" if success else "TIME LIMIT"
            draw.rectangle((3, 31, 190, 52), fill=(0, 0, 0))
            draw.text((7, 34), f"{outcome} | {physics_steps} physics steps", fill="white")


def evaluate_policy(
    *,
    label: str,
    checkpoint_path: Path,
    seeds: list[int],
    output_dir: Path,
    device: torch.device,
) -> dict:
    agent, config, checkpoint = load_policy(checkpoint_path, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for index, seed in enumerate(seeds, start=1):
        env = make_sac_env(config, seed)
        try:
            apply_gated_curriculum_stage(env, config, stage=1)
            observation, info = env.reset(seed=seed)
            frames = [Image.fromarray(np.asarray(env.render(), dtype=np.uint8)).convert("RGB")]
            total_reward = 0.0
            physics_steps = 0
            policy_decisions = 0
            terminated = truncated = False

            while not (terminated or truncated):
                action = agent.act(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                physics_steps += int(info.get("action_repeat_steps", 4))
                policy_decisions += 1
                frames.append(Image.fromarray(np.asarray(env.render(), dtype=np.uint8)).convert("RGB"))

            success = bool(info.get("episode_end_reward", 0.0) > 0)
            annotate_frames(frames, label, index, seed, success, physics_steps)
            gif_name = f"run_{index:02d}_seed_{seed}.gif"
            frames[0].save(
                output_dir / gif_name,
                save_all=True,
                append_images=frames[1:],
                duration=140,
                loop=0,
                optimize=False,
            )
            records.append(
                {
                    "index": index,
                    "seed": seed,
                    "success": success,
                    "return": total_reward,
                    "length_physics_steps": physics_steps,
                    "policy_decisions": policy_decisions,
                    "gif": gif_name,
                    "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
                    "final_angle_error_degrees": float(
                        np.degrees(info.get("object_goal_angle_error", np.nan))
                    ),
                }
            )
            print(
                f"{label}: {index}/{len(seeds)}, seed={seed}, "
                f"{'success' if success else 'failure'}, {physics_steps} physics steps",
                flush=True,
            )
        finally:
            env.close()

    successful = [record for record in records if record["success"]]
    summary = {
        "policy": label,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "episodes": len(records),
        "successes": len(successful),
        "success_rate": len(successful) / max(len(records), 1),
        "mean_success_physics_steps": (
            float(np.mean([record["length_physics_steps"] for record in successful]))
            if successful else None
        ),
        "mean_success_policy_decisions": (
            float(np.mean([record["policy_decisions"] for record in successful]))
            if successful else None
        ),
        "mean_all_physics_steps": float(
            np.mean([record["length_physics_steps"] for record in records])
        ),
        "start_distribution": {
            **WIDE_STARTS,
            "max_episode_steps_physics": config.max_episode_steps,
        },
        "records": records,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_gallery(output_dir, summary)
    return summary


def write_gallery(output_dir: Path, summary: dict) -> None:
    title = summary["policy"]
    readme = [
        f"# {title} sample rollouts",
        "",
        f"Successes: {summary['successes']}/{summary['episodes']}.",
        "The same wide-start reset seeds as the PPO sample gallery were used.",
        "Playback is accelerated; the last frame shows outcome and physics-step count.",
        "",
    ]
    cards = []
    for record in summary["records"]:
        outcome = "success" if record["success"] else "failure"
        caption = (
            f"Run {record['index']:02d}, seed {record['seed']} — {outcome}; "
            f"{record['length_physics_steps']} physics steps"
        )
        readme.append(f"- [{caption}]({record['gif']})")
        cards.append(
            "<figure><img src=\"{gif}\" alt=\"{alt}\"><figcaption>{caption}</figcaption></figure>".format(
                gif=html.escape(record["gif"], quote=True),
                alt=html.escape(caption, quote=True),
                caption=html.escape(caption),
            )
        )
    (output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    gallery = (
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>"
        + html.escape(title)
        + " sample rollouts</title><style>body{font-family:system-ui;margin:2rem;color:#222}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}"
        "figure{margin:0}img{width:100%;max-width:384px}figcaption{margin:.3rem 0 1rem}</style>"
        f"<h1>{html.escape(title)} sample rollouts</h1>"
        "<p>Wide starts; one image per policy decision.</p><main>"
        + "".join(cards)
        + "</main></html>"
    )
    (output_dir / "index.html").write_text(gallery, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-samples", type=Path, default=PPO_SAMPLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--sac-1frame-checkpoint",
        type=Path,
        default=SAC_RUNS / "sac_mlp_stack1_narrow_wide_h300_seed301_eval10k_h150_s100" / "final.pt",
    )
    parser.add_argument(
        "--sac-4frame-checkpoint",
        type=Path,
        default=SAC_RUNS / "sac_mlp_stack4_narrow_wide_h300_seed301_eval10k_h150_s100" / "final.pt",
    )
    parser.add_argument(
        "--sac-lstm-checkpoint",
        type=Path,
        default=SAC_RUNS / "sac_state_lstm_stack4_seed76" / "best_at_100k_eval25.pt",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cpu")
    seeds = load_seeds(args.ppo_samples)
    policies = [
        (
            "SAC 1-frame MLP",
            args.sac_1frame_checkpoint,
            args.output_dir / "sac_1frame_mlp",
        ),
        (
            "SAC 4-frame MLP",
            args.sac_4frame_checkpoint,
            args.output_dir / "sac_4frame_mlp",
        ),
        (
            "SAC LSTM encoder",
            args.sac_lstm_checkpoint,
            args.output_dir / "sac_lstm_encoder",
        ),
    ]

    summaries = [
        evaluate_policy(
            label=label,
            checkpoint_path=checkpoint,
            seeds=seeds,
            output_dir=output_dir,
            device=device,
        )
        for label, checkpoint, output_dir in policies
    ]
    summary_path = args.output_dir / "summary.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_path = args.output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "policy", "checkpoint_step", "successes", "episodes", "success_rate",
                "mean_success_physics_steps", "mean_success_policy_decisions",
                "mean_all_physics_steps", "checkpoint",
            ),
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary[key] for key in writer.fieldnames})

    lines = [
        "# SAC policy sample rollouts",
        "",
        "All three SAC policies were evaluated deterministically on the 15 reset seeds in the PPO sample-rollout manifest.",
        "The reset distribution is wide starts (30–80 px, 15–60 degrees, 10 px clearance), with a 300-physics-step limit.",
        "Mean completion steps are calculated over successful episodes only; failures and overall success rates are also reported in summary.csv.",
        "",
    ]
    for summary, (_, _, output_dir) in zip(summaries, policies):
        length = summary["mean_success_physics_steps"]
        length_text = "n/a" if length is None else f"{length:.1f} physics steps"
        lines.append(
            f"- [{summary['policy']}]({output_dir.name}/index.html): "
            f"{summary['successes']}/{summary['episodes']} successes; mean successful length {length_text}."
        )
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSummary (successful episodes only):")
    for summary in summaries:
        mean_steps = summary["mean_success_physics_steps"]
        print(
            f"{summary['policy']}: {summary['successes']}/{summary['episodes']} successes, "
            f"mean length={'n/a' if mean_steps is None else f'{mean_steps:.1f} physics steps'}"
        )
    print(f"Saved rollouts and summary to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
