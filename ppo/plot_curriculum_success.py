"""Plot scheduled PPO success rates for a success-gated curriculum."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--initial-evaluation", type=Path,
                        help="Evaluation JSON from the checkpoint before resuming")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--title", default="State-Dependent PPO: Evaluation Success")
    parser.add_argument("--completed", action="store_true")
    parser.add_argument("--final-evaluation", type=Path,
                        help="Optionally overlay a separate final evaluation JSON")
    args = parser.parse_args()

    # Snapshot the live CSV once; discard any incomplete row at its end.
    content = (args.run_dir / "metrics.csv").read_text(encoding="utf-8").replace("\x00", "")
    rows = []
    for row in csv.DictReader(content.splitlines()):
        try:
            success = row.get("eval_success") or row.get("eval_success_rate")
            rows.append((int(row["step"]), float(success),
                         int(row["curriculum_stage"])))
        except (KeyError, TypeError, ValueError):
            continue
    if args.initial_evaluation:
        initial = json.loads(args.initial_evaluation.read_text(encoding="utf-8"))
        step = int(args.initial_evaluation.stem.removeprefix("eval_"))
        rows.append((step, float(initial["success_rate"]), int(initial["curriculum_stage"])))
    rows.sort()
    if not rows:
        raise ValueError("No completed evaluations found")

    fig, ax = plt.subplots(figsize=(10.5, 5.8), layout="constrained")
    styles = {0: ("Narrow starts", "#2166ac"), 1: ("Wide starts", "#d16622")}
    for stage, (label, color) in styles.items():
        points = [(step / 1e6, success) for step, success, current in rows if current == stage]
        if points:
            x, y = zip(*points)
            ax.plot(x, y, color=color, linewidth=1.8, marker="o", markersize=3,
                    label=label)

    transition_step = next((step for step, _, stage in rows if stage == 1), None)
    if transition_step is not None:
        ax.axvline(transition_step / 1e6, color="#888888", linestyle="--", linewidth=1)
        ax.annotate("Wide evaluation begins", xy=(transition_step / 1e6, 0.03),
                    xytext=(6, 0), textcoords="offset points", rotation=90,
                    va="bottom", fontsize=8, color="#666666")

    latest_step, latest_success, _ = rows[-1]
    if args.final_evaluation:
        final_result = json.loads(args.final_evaluation.read_text(encoding="utf-8"))
        rate = float(final_result["success_rate"])
        ax.scatter([latest_step / 1e6], [rate], marker="*", s=150, zorder=5,
                   color="#b2182b", edgecolors="white", linewidths=0.5,
                   label=f"Final unseen test ({final_result['successes']}/{final_result['episodes']})")
    ax.set_title(args.title, fontsize=15, weight="bold", loc="left")
    ax.set_xlabel("Training decisions (millions)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.text(0.12, -0.015,
             f"50 fixed evaluation seeds per stage; latest: {latest_step:,} decisions, "
             f"{latest_success:.0%} success. "
             + ("Training complete." if args.completed else "Running training; values may change."),
             fontsize=9, color="#555555")
    output = args.output or args.run_dir / "learning_curve_so_far.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    print(f"Saved {output} through step {latest_step:,} ({latest_success:.0%})")


if __name__ == "__main__":
    main()
