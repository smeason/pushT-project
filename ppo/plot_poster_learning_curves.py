"""Generate poster-ready PushT evaluation learning curves from saved run logs.

Run from the repository root with:
    conda run -n pusht python pushT/ppo/plot_poster_learning_curves.py

The figures use each run's recorded evaluation success rate. Run configurations
and evaluation sizes differ between experiment families; titles and notes make
those boundaries visible rather than implying a matched benchmark.
"""

from __future__ import annotations

import csv
import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
PPO_RUNS = ROOT / "pushT" / "ppo" / "experiments"
SAC_RUNS = ROOT / "pushT" / "sac" / "experiments"
OUT = PPO_RUNS


def read_config(run_dir: Path) -> dict:
    path = run_dir / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read_eval_rows(run_dir: Path) -> tuple[list[tuple[float, float]], int]:
    """Return (decision step, eval success fraction) rows and eval episode count."""
    config = read_config(run_dir)
    episodes = int(config.get("eval_episodes", 50))
    path = run_dir / "metrics.csv"
    if not path.is_file():
        return [], episodes

    contents = path.read_text(encoding="utf-8").replace("\x00", "")
    rows = list(csv.DictReader(contents.splitlines()))
    if not rows:
        return [], episodes

    transitions_per_rollout = int(config.get("num_envs", 1)) * int(
        config.get("rollout_steps", 1)
    )
    result: list[tuple[float, float]] = []
    for row in rows:
        step_text = row.get("step")
        if step_text not in (None, ""):
            try:
                step = float(step_text)
            except ValueError:
                continue
        elif row.get("iteration") not in (None, ""):
            try:
                step = float(row["iteration"]) * transitions_per_rollout
            except ValueError:
                continue
        else:
            continue

        rate_text = row.get("eval_success_rate") or row.get("eval_success")
        if rate_text in (None, ""):
            continue
        try:
            rate = float(rate_text)
        except ValueError:
            continue
        if math.isfinite(step) and math.isfinite(rate):
            result.append((step, rate))

    result.sort(key=lambda item: item[0])
    return result, episodes


def series(run_dir: Path, label: str) -> dict:
    points, episodes = read_eval_rows(run_dir)
    return {"label": label, "points": points, "episodes": episodes}


def stitched_series(first_dir: Path, second_dir: Path, label: str) -> dict:
    """Join a saved continuation to its earlier run without duplicate steps."""
    first, first_n = read_eval_rows(first_dir)
    second, second_n = read_eval_rows(second_dir)
    if second:
        resume_at = min(step for step, _ in second)
        first = [(step, rate) for step, rate in first if step < resume_at]
    return {
        "label": label,
        "points": first + second,
        "episodes": second_n if second else first_n,
    }


def chained_series(branches: list[Path], label: str) -> dict:
    """Join sequential saved branches (for categorical entropy continuation)."""
    joined: list[tuple[float, float]] = []
    episodes = 50
    for branch in branches:
        points, episodes = read_eval_rows(branch)
        if points:
            branch_start = min(step for step, _ in points)
            joined = [(step, rate) for step, rate in joined if step < branch_start]
            joined.extend(points)
    joined.sort(key=lambda item: item[0])
    return {"label": label, "points": joined, "episodes": episodes}


def style_axes(ax, x_max: float | None = None) -> None:
    ax.set_ylim(bottom=0)
    if x_max is not None:
        ax.set_xlim(left=0, right=x_max)
    ax.set_xlabel("Training environment decisions (millions)")
    ax.set_ylabel("Evaluation success rate")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(True, alpha=0.25)


def plot_group(
    runs: list[dict],
    output: Path,
    title: str,
    note: str,
    figsize: tuple[float, float] = (12, 8),
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    for run in runs:
        points = run["points"]
        if not points:
            continue
        x = [step / 1_000_000 for step, _ in points]
        y = [rate for _, rate in points]
        ax.plot(x, y, marker="o", markersize=5, linewidth=2.8,
                label=f"{run['label']} (eval n={run['episodes']})")
    style_axes(ax)
    ax.set_ylim(0, 1.03 if title.startswith("SAC") else 0.35)
    ax.tick_params(labelsize=17)
    ax.xaxis.label.set_size(20)
    ax.yaxis.label.set_size(20)
    ax.set_title(title, fontsize=23, pad=12)
    ax.legend(loc="best", fontsize=14, frameon=True, ncol=1)
    fig.text(0.5, 0.015, textwrap.fill(note, width=105), ha="center", va="bottom", fontsize=13,
             color="#444444", wrap=True)
    fig.tight_layout(rect=(0.02, 0.15, 0.99, 0.98))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    sac_runs = [
        series(SAC_RUNS / "sac_state_stack4_seed76_v2", "SAC MLP, 4-frame state"),
        series(SAC_RUNS / "sac_state_stack1_seed76_v2", "SAC MLP, 1-frame state"),
        series(SAC_RUNS / "sac_state_lstm_stack4_seed76", "SAC LSTM, 4-frame state"),
    ]
    plot_group(
        sac_runs,
        OUT / "poster_sac_learning_curves.png",
        "SAC: effect of state history and encoder",
        "Scheduled narrow-start evaluations; periodic points use 25 episodes. "
        "The recurrent SAC run uses a four-frame input stack (not a single frame).",
    )

    ppo_perimeter_runs = [
        series(PPO_RUNS / "ppo_worldv2_perimeter_state_dependent_seed301",
               "PPO MLP, 1 observation, Gaussian"),
        stitched_series(
            PPO_RUNS / "ppo_perimeter_world_mlp4_h200_adaptive_s100",
            PPO_RUNS / "ppo_perimeter_world_mlp4_lr1e4_cont_s100",
            "PPO MLP, 4-frame Gaussian",
        ),
        series(PPO_RUNS / "ppo_perimeter_worldv2_persistent_lstm_gaussian_seed301",
               "PPO persistent LSTM, 1 observation, Gaussian"),
        stitched_series(
            PPO_RUNS / "ppo_perimeter_world_lstm4_h200_adaptive_s100",
            PPO_RUNS / "ppo_perimeter_world_lstm4_lr1e4_cont_s100",
            "PPO LSTM encoder, 4-frame Gaussian",
        ),
        chained_series(
            [
                PPO_RUNS / "ppo_paper_categorical_lstm11_world_perimeter_seq64_entropy002_s103",
                PPO_RUNS / "ppo_paper_categorical_lstm11_world_perimeter_seq64_entropy0005_s103",
            ],
            "PPO recurrent LSTM, 11 bins per axis",
        ),
        series(PPO_RUNS / "ppo_perimeter_world_gmm5_h200_adaptive_s100",
               "PPO MLP, 4-frame, 5-component Gaussian mixture"),
    ]
    plot_group(
        ppo_perimeter_runs,
        OUT / "poster_ppo_rectangle_learning_curves.png",
        "PPO on rectangle perimeter starts",
        "These runs differ in observation encoding, reward details, reset range, and training budget; "
        "the curriculum gate was not reached in most runs. The exact recurrent joint-25 baseline "
        "has only a final evaluation saved, not a step-by-step training curve.",
        figsize=(12, 9),
    )

    ppo_native_head_runs = [
        series(PPO_RUNS / "ppo_state_stack4_staged_native_h900_seed94",
               "Continuous Gaussian, MLP / 4-frame"),
        series(PPO_RUNS / "ppo_state_dependent_std_native_h900_seed100",
               "State-dependent Gaussian, MLP / 4-frame"),
        series(PPO_RUNS / "ppo_factorized_bins5_native_h900_seed98",
               "Factorized categorical, 5 bins per axis"),
        series(PPO_RUNS / "ppo_joint_grid25_native_h900_seed99",
               "Joint categorical, 25 actions"),
        series(PPO_RUNS / "ppo_mixture5_gaussian_native_h900_seed102",
               "Gaussian mixture, 5 components"),
        series(PPO_RUNS / "ppo_recurrent_gmm5_batch10240_native_h900_seed103",
               "Recurrent Gaussian mixture, 5 components, 4 frames"),
    ]
    plot_group(
        ppo_native_head_runs,
        OUT / "poster_ppo_native_action_output_curves.png",
        "PPO action outputs on native starts",
        "Each point is a scheduled evaluation; sample counts are shown in the legend. "
        "This native-start experiment family is separate from the rectangle perimeter-start curves above. "
        "The 11-bin recurrent categorical run is shown in the perimeter-start figure.",
        figsize=(12, 9),
    )

    for path in (
        OUT / "poster_sac_learning_curves.png",
        OUT / "poster_ppo_rectangle_learning_curves.png",
        OUT / "poster_ppo_native_action_output_curves.png",
    ):
        print(path)


if __name__ == "__main__":
    main()

