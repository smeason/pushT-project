"""Plot evaluation curves from native and recurrent PushT PPO run folders."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(run_dir):
    path = run_dir / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    # A few interrupted Windows runs left NUL padding at the end of their CSV
    # files. Strip it for plotting and ignore any incomplete trailing rows.
    contents = path.read_text(encoding="utf-8").replace("\x00", "")
    rows = list(csv.DictReader(contents.splitlines()))
    if rows and "step" in rows[0]:
        valid_rows = []
        for row in rows:
            try:
                float(row.get("step", ""))
            except (TypeError, ValueError):
                continue
            valid_rows.append(row)
        rows = valid_rows
    if not rows:
        raise ValueError(f"No metric rows in {path}")

    if "step" in rows[0]:
        step_values = [float(row["step"]) for row in rows]
        # A resumed run may append a second branch to the same CSV, starting
        # from an earlier checkpoint. Keep the original prefix and the new
        # branch, and drop the old branch's tail so the plotted x-axis stays
        # monotonic.
        restart_index = next(
            (index for index in range(1, len(step_values))
             if step_values[index] < step_values[index - 1]),
            None,
        )
        if restart_index is not None:
            restart_step = step_values[restart_index]
            rows = [
                row for index, row in enumerate(rows)
                if (index < restart_index and float(row["step"]) < restart_step)
                or index >= restart_index
            ]
        x = [float(row["step"]) for row in rows]
        success_key, coverage_key, distance_key = (
            "eval_success", "eval_coverage", "eval_distance"
        )
    else:
        # The recurrent runner collects complete episodes; convert physics
        # frames to approximate policy decisions using the four-frame repeat.
        x, cumulative = [], 0.0
        for row in rows:
            count = float(row.get("completed_episodes") or 0)
            length = float(row.get("episode_length") or 0)
            cumulative += count * length / 4.0
            x.append(cumulative)
        success_key, coverage_key, distance_key = (
            "eval_success_rate", "eval_coverage", "eval_median_goal_distance"
        )

    def values(key):
        return [
            float(row[key]) if row.get(key) not in (None, "") else float("nan")
            for row in rows
        ]

    return {
        "name": run_dir.name,
        "directory_name": run_dir.name,
        "steps": x,
        "success": values(success_key),
        "coverage": values(coverage_key),
        "distance": values(distance_key),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--labels", nargs="+", default=None,
                        help="Optional display names, one for each run directory")
    parser.add_argument("--validation-jsons", nargs="*", type=Path, default=None,
                        help="Overlay held-out evaluation JSONs as star markers")
    args = parser.parse_args()

    runs = [load_metrics(path.resolve()) for path in args.run_dirs]
    if args.labels is not None:
        if len(args.labels) != len(runs):
            parser.error("--labels must provide one name per run directory")
        for run, label in zip(runs, args.labels):
            run["name"] = label
    if args.output is not None:
        output = args.output.resolve()
    elif len(runs) == 1:
        output = args.run_dirs[0].resolve() / "learning_curve.png"
    else:
        output = args.run_dirs[0].resolve().parent / "ppo_comparison_learning_curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    specs = (
        ("success", "Evaluation success rate", "Success rate"),
        ("coverage", "Evaluation block coverage", "Coverage"),
        ("distance", "Median block-to-goal distance", "Distance (pixels)"),
    )
    run_colors = {}
    for ax, (key, title, ylabel) in zip(axes, specs):
        for run in runs:
            (line,) = ax.plot(
                run["steps"], run[key], marker="o", markersize=3,
                label=run["name"],
            )
            run_colors[run["directory_name"]] = line.get_color()
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        if key == "success":
            ax.set_ylim(-0.02, 1.02)
    validation_label_used = False
    for validation_path in args.validation_jsons or []:
        data = json.loads(validation_path.read_text(encoding="utf-8"))
        run_name = validation_path.resolve().parent.name
        values = (
            data.get("success_rate"),
            data.get("mean_coverage"),
            data.get("median_goal_distance"),
        )
        if data.get("checkpoint_step") is None or any(value is None for value in values):
            continue
        color = run_colors.get(run_name, "black")
        for ax, value in zip(axes, values):
            ax.scatter(
                [data["checkpoint_step"]], [value], marker="*", s=140,
                color=color, edgecolors="black", linewidths=0.6, zorder=5,
                label=("300-episode held-out audit" if not validation_label_used
                       else "_nolegend_"),
            )
        validation_label_used = True
    axes[-1].set_xlabel("Approximate environment policy decisions")
    axes[0].legend(loc="best", fontsize="small")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
