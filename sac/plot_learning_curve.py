"""Plot training returns and held-out evaluation performance from a SAC run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def number(value):
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def rolling_mean(values, window):
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    for index in range(len(values)):
        result[index] = np.mean(values[max(0, index - window + 1):index + 1])
    return result


def wilson_interval(rate, count, z=1.96):
    if count <= 0:
        return 0.0, 1.0
    denominator = 1.0 + z * z / count
    center = (rate + z * z / (2.0 * count)) / denominator
    margin = z * np.sqrt(
        rate * (1.0 - rate) / count + z * z / (4.0 * count * count)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="SAC run directory containing metrics.csv")
    parser.add_argument("--window", type=int, default=50,
                        help="Training episodes in the rolling-average window")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output image path (defaults to <run-dir>/learning_curve.png)")
    args = parser.parse_args()
    if args.window < 1:
        raise ValueError("window must be at least 1")

    run_dir = args.run_dir.resolve()
    metrics_path = run_dir / "metrics.csv"
    config_path = run_dir / "config.json"
    with metrics_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    eval_episodes = max(int(config.get("eval_episodes", 1)), 1)

    train_rows = [row for row in rows if number(row.get("episode_reward")) is not None]
    eval_rows = [row for row in rows if number(row.get("eval_return")) is not None]
    if not train_rows and not eval_rows:
        raise ValueError(f"No episode or evaluation data found in {metrics_path}")

    train_steps = np.asarray([number(row["step"]) for row in train_rows])
    train_returns = np.asarray([number(row["episode_reward"]) for row in train_rows])
    train_successes = np.asarray([number(row["episode_success"]) for row in train_rows])
    eval_steps = np.asarray([number(row["step"]) for row in eval_rows])
    eval_returns = np.asarray([number(row["eval_return"]) for row in eval_rows])
    eval_successes = np.asarray([number(row["eval_success"]) for row in eval_rows])

    fig, (return_ax, success_ax) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]}
    )
    if len(train_rows):
        return_ax.scatter(
            train_steps, train_returns, s=8, alpha=0.16,
            color="tab:blue", label="Training episode return",
        )
        return_ax.plot(
            train_steps, rolling_mean(train_returns, args.window),
            color="tab:blue", linewidth=2,
            label=f"Training return ({args.window}-episode mean)",
        )
        success_ax.plot(
            train_steps, 100.0 * rolling_mean(train_successes, args.window),
            color="tab:blue", linewidth=1.8,
            label=f"Training success ({args.window}-episode rate)",
        )
    if len(eval_rows):
        return_ax.plot(
            eval_steps, eval_returns, "o-", color="tab:orange", linewidth=1.8,
            label=f"Evaluation mean return ({eval_episodes} episodes)",
        )
        errors = np.asarray([
            wilson_interval(rate, eval_episodes) for rate in eval_successes
        ])
        lower = 100.0 * (eval_successes - errors[:, 0])
        upper = 100.0 * (errors[:, 1] - eval_successes)
        success_ax.errorbar(
            eval_steps, 100.0 * eval_successes, yerr=np.vstack((lower, upper)),
            fmt="o-", capsize=3, color="tab:orange", linewidth=1.8,
            label=f"Evaluation success ({eval_episodes} episodes, 95% Wilson CI)",
        )

    return_ax.set_title(run_dir.name.replace("_", " "))
    return_ax.set_ylabel("Episode return")
    success_ax.set_ylabel("Success rate (%)")
    success_ax.set_xlabel("Training decisions")
    success_ax.set_ylim(-2, 102)
    for axis in (return_ax, success_ax):
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")
    fig.tight_layout()

    output = args.output.resolve() if args.output else run_dir / "learning_curve.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
