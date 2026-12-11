"""Plot the current SAC 1-frame vs 4-frame comparison with Matplotlib.

Run from any directory with:

    python pushT/sac/plot_sac_frame_stack_eval10k_matplotlib.py

The script reads the six ``*_eval10k_h150_s100`` run folders under
``archive/experiments/sac`` and writes two PNG files there by default:

* periodic evaluation success, with narrow-to-wide curriculum on one plot
* training episode rewards averaged in 2,500-step bins

Shading shows the pointwise minimum-to-maximum range across independent
training seeds. For success, each seed contributes its 50-episode evaluation
rate. For rewards, each seed contributes its mean episode reward in a bin.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = WORKSPACE_ROOT / "archive" / "experiments" / "sac"
FRAME_STACKS = (1, 4)
SEEDS = (301, 302, 303)
COLORS = {1: "#0072B2", 4: "#D55E00"}

@dataclass(frozen=True)
class Evaluation:
    step: int
    success_rate: float


@dataclass
class RunData:
    frame_stack: int
    seed: int
    evaluations: list[Evaluation]
    reward_bins: dict[int, float]
    wide_start_step: int | None


def as_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_run(run_dir: Path, frame_stack: int, seed: int, reward_bin_steps: int) -> RunData:
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    evaluations: list[Evaluation] = []
    reward_samples: dict[int, list[float]] = defaultdict(list)
    wide_start_step: int | None = None

    with metrics_path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            step_value = as_float(row.get("step"))
            if step_value is None:
                continue
            step = int(step_value)

            # The evaluation that crosses the curriculum threshold records
            # curriculum_stage=0 and next_curriculum_stage=1. Its step is
            # when wide-start training begins.
            current_stage = as_float(row.get("curriculum_stage"))
            next_stage = as_float(row.get("next_curriculum_stage"))
            if (
                wide_start_step is None
                and current_stage is not None
                and next_stage is not None
                and current_stage < 1.0
                and next_stage >= 1.0
            ):
                wide_start_step = step

            # The CSV has one summary row per periodic evaluation.
            success = as_float(row.get("eval_success"))
            if success is not None:
                evaluations.append(Evaluation(step, success))

            # Ordinary training episodes have episode_reward populated;
            # evaluation summary rows leave it blank.
            episode_reward = as_float(row.get("episode_reward"))
            if episode_reward is not None:
                bucket = (step // reward_bin_steps) * reward_bin_steps
                reward_samples[bucket].append(episode_reward)

    reward_bins = {
        bucket: float(np.mean(rewards))
        for bucket, rewards in reward_samples.items()
    }
    return RunData(frame_stack, seed, evaluations, reward_bins, wide_start_step)


def mean_and_range(values: list[float]) -> tuple[float, float, float]:
    """Return the mean and observed min/max across seed-level values."""
    return float(np.mean(values)), min(values), max(values)


def grouped_evaluations(runs: list[RunData], frame_stack: int) -> dict[int, dict[int, float]]:
    """Map training step to {seed: success rate at that run's current stage}."""
    grouped: dict[int, dict[int, float]] = defaultdict(dict)
    for run in runs:
        if run.frame_stack != frame_stack:
            continue
        for evaluation in run.evaluations:
            grouped[evaluation.step][run.seed] = evaluation.success_rate
    return grouped


def median_wide_start_step(runs: list[RunData], frame_stack: int) -> int | None:
    steps = [
        run.wide_start_step
        for run in runs
        if run.frame_stack == frame_stack and run.wide_start_step is not None
    ]
    return int(np.median(steps)) if steps else None


def add_wide_start_lines(ax, runs: list[RunData]) -> None:
    """Draw one median curriculum-transition marker for each frame stack."""
    for frame_stack in FRAME_STACKS:
        step = median_wide_start_step(runs, frame_stack)
        if step is None:
            continue
        ax.axvline(
            step,
            color=COLORS[frame_stack],
            linestyle="--",
            linewidth=1.6,
            alpha=0.9,
            zorder=1,
            label=f"{frame_stack}-frame wide starts (median {step / 1000:g}k)",
        )


def plot_success(runs: list[RunData], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    add_wide_start_lines(ax, runs)

    for frame_stack in FRAME_STACKS:
        color = COLORS[frame_stack]
        grouped = grouped_evaluations(runs, frame_stack)
        steps = sorted(grouped)
        if not steps:
            continue

        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for step in steps:
            mean, low, high = mean_and_range(list(grouped[step].values()))
            means.append(mean)
            lows.append(low)
            highs.append(high)

        ax.plot(
            steps,
            means,
            color=color,
            marker="o",
            markersize=4,
            linewidth=2.4,
            label=f"{frame_stack}-frame stack mean",
            zorder=3,
        )
        ax.fill_between(
            steps,
            lows,
            highs,
            where=np.isfinite(lows) & np.isfinite(highs),
            color=color,
            alpha=0.18,
            interpolate=False,
            zorder=2,
        )

    ax.set_title("SAC evaluation success: 1-frame vs 4-frame observations")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Evaluation success rate")
    ax.set_ylim(0.0, 1.03)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.text(
        0.5,
        0.015,
        "Each mean follows evaluations at each run's active curriculum stage (narrow, then wide). "
        "Dashed lines mark the median wide-start promotion step for each stack. "
        "Shading shows the min-to-max range across available seed evaluations.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_rewards(
    runs: list[RunData], output_path: Path, reward_bin_steps: int
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    add_wide_start_lines(ax, runs)

    for frame_stack in FRAME_STACKS:
        color = COLORS[frame_stack]
        stack_runs = [run for run in runs if run.frame_stack == frame_stack]
        bins = sorted({bucket for run in stack_runs for bucket in run.reward_bins})
        if not bins:
            continue

        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for bucket in bins:
            seed_values = [
                run.reward_bins[bucket]
                for run in stack_runs
                if bucket in run.reward_bins
            ]
            mean, low, high = mean_and_range(seed_values)
            means.append(mean)
            lows.append(low)
            highs.append(high)

        centers = [bucket + reward_bin_steps / 2 for bucket in bins]
        ax.plot(
            centers,
            means,
            color=color,
            linewidth=2.4,
            label=f"{frame_stack}-frame stack mean",
            zorder=3,
        )
        ax.fill_between(
            centers,
            lows,
            highs,
            where=np.isfinite(lows) & np.isfinite(highs),
            color=color,
            alpha=0.17,
            interpolate=False,
            zorder=2,
        )

    ax.set_title("SAC training reward: 1-frame vs 4-frame observations")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Mean training episode reward")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.text(
        0.5,
        0.015,
        f"Episode rewards are averaged within {reward_bin_steps:,}-step bins, then across seeds. "
        "Dashed lines mark median wide-start promotion steps. Shading shows the "
        "min-to-max range across available seed-level bin means.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=EXPERIMENTS,
        help="Folder containing the six eval10k_h150_s100 run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to save PNGs (defaults to --experiment-dir).",
    )
    parser.add_argument(
        "--reward-bin-steps",
        type=int,
        default=2_500,
        help="Training-step width for episode-reward means (default: 2500).",
    )
    args = parser.parse_args()
    if args.reward_bin_steps < 1:
        parser.error("--reward-bin-steps must be at least 1")

    experiment_dir = args.experiment_dir.resolve()
    output_dir = (args.output_dir or experiment_dir).resolve()
    runs: list[RunData] = []
    missing: list[str] = []

    for frame_stack in FRAME_STACKS:
        for seed in SEEDS:
            run_name = (
                f"sac_mlp_stack{frame_stack}_narrow_wide_h300_seed{seed}_"
                "eval10k_h150_s100"
            )
            run_dir = experiment_dir / run_name
            if not run_dir.is_dir():
                missing.append(run_name)
                continue
            try:
                run = read_run(run_dir, frame_stack, seed, args.reward_bin_steps)
            except FileNotFoundError as error:
                print(f"Skipping {run_name}: {error}")
                continue
            runs.append(run)
            print(
                f"Loaded {run_name}: {len(run.evaluations)} evaluations, "
                f"{len(run.reward_bins)} reward bins"
            )

    if missing:
        print("Missing run folders: " + ", ".join(missing))
    if not runs:
        raise SystemExit(f"No matching run data found under {experiment_dir}")

    success_path = output_dir / "sac_frame_stack_eval10k_success_rate.png"
    reward_path = output_dir / "sac_frame_stack_eval10k_training_avg_reward.png"
    plot_success(runs, success_path)
    plot_training_rewards(runs, reward_path, args.reward_bin_steps)
    print(f"Saved success-rate plot: {success_path}")
    print(f"Saved training-reward plot: {reward_path}")


if __name__ == "__main__":
    main()
