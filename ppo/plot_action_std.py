"""Plot the logged pre-tanh Gaussian standard deviation for a PPO run."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    rows = []
    with (args.run_dir / "metrics.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            try:
                step, std = int(row["step"]), float(row["action_std"])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(std):
                rows.append((step / 1e6, std))
    if not rows:
        raise ValueError("No logged action standard deviations found")

    fig, ax = plt.subplots(figsize=(10.5, 5.6), layout="constrained")
    x, y = zip(*rows)
    ax.plot(x, y, color="#2166ac", linewidth=1.8, label="Logged minibatch mean")
    ax.scatter([0], [float(config["initial_std"])], s=35, marker="o",
               color="#2166ac", facecolors="white", linewidths=1.4, label="Initialization")
    upper = math.exp(1)
    ax.axhline(upper, color="#b34726", linestyle="--", linewidth=1.3,
               label=f"Configured upper bound ({upper:.2f})")
    architecture = str(config.get("architecture", "")).lower()
    model_name = {
        "mlp": "State-dependent MLP PPO",
        "lstm": "Recurrent LSTM PPO",
    }.get(architecture, "PPO")
    ax.set_title(f"{model_name}: Gaussian Standard Deviation", loc="left",
                 fontsize=15, weight="bold")
    ax.set_xlabel("Training decisions (millions)")
    ax.set_ylabel("Pre-squash Gaussian standard deviation")
    ax.set_xlim(left=0)
    ax.set_ylim(0, max(upper * 1.1, max(y) * 1.05))
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.12, -0.015,
             "At each evaluation: mean across both action dimensions in the last PPO minibatch. "
             "Measured before tanh squashing.", fontsize=9, color="#555555")
    output = args.output or args.run_dir / "action_std_learning_curve.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    print(f"Saved {output}; last logged standard deviation: {y[-1]:.3f}")


if __name__ == "__main__":
    main()
