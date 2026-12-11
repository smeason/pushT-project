"""Plot and summarize the world_v2 perimeter-start PPO/SAC comparisons."""

from __future__ import annotations

import csv
import ctypes
import faulthandler
import json
import os
import re
from pathlib import Path

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PPO_RUNS = ROOT / "ppo" / "experiments"
SAC_RUNS = ROOT / "sac" / "experiments"
OUT = PPO_RUNS

RUNS = {
    "PPO LSTM, lr=1e-4": PPO_RUNS / "ppo_perimeter_worldv2_persistent_lstm_gaussian_seed301",
    "PPO state-dependent MLP": PPO_RUNS / "ppo_worldv2_perimeter_state_dependent_seed301",
    "PPO state-dependent, cap 250/stall 12": PPO_RUNS / "ppo_worldv2_perimeter_state_dependent_cap250_stall12_seed301",
    "PPO LSTM, cap 250/stall 12": PPO_RUNS / "ppo_perimeter_worldv2_persistent_lstm_gaussian_cap250_stall12_seed301",
    "PPO MLP, 8-frame": PPO_RUNS / "ppo_perimeter_worldv2_mlp_history8_gaussian_seed301",
    "PPO LSTM, lr=3e-4": PPO_RUNS / "ppo_perimeter_worldv2_persistent_lstm_gaussian_lr3e4_seed301",
    "PPO LSTM, contact=1.0": PPO_RUNS / "ppo_perimeter_worldv2_persistent_lstm_gaussian_contact1_seed301",
    "SAC LSTM, updates=0.25": SAC_RUNS / "sac_perimeter_worldv2_persistent_lstm_seed401",
    "SAC LSTM, updates=1.0": SAC_RUNS / "sac_perimeter_worldv2_persistent_lstm_updates1_seed401",
    "SAC LSTM, alpha floor=0.05": SAC_RUNS / "sac_perimeter_worldv2_persistent_lstm_alpha005_seed401",
}


def load_run(label: str, run_dir: Path) -> list[dict]:
    by_step: dict[int, tuple[int, dict]] = {}
    resume_offset = 0
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            resume_offset = int(json.loads(config_path.read_text(encoding="utf-8")).get(
                "training_step_offset", 0
            ))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            resume_offset = 0
    for path in run_dir.glob("**/eval_*.json"):
        match = re.fullmatch(r"eval_(\d+)\.json", path.name)
        if match:
            step = int(match.group(1))
        elif path.name == "eval_final_300.json":
            step = 500_000
        else:
            continue
        # Historical attempts beyond the current resume point are valid
        # snapshots but aren't part of the current checkpoint lineage.
        if path.parent != run_dir and step > resume_offset:
            continue
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "success_rate" not in result:
            continue
        timestamp = path.stat().st_mtime_ns
        old = by_step.get(step)
        if old is None or timestamp > old[0]:
            row = {
                "run": label,
                "step": step,
                "successes": int(result["successes"]),
                "episodes": int(result["episodes"]),
                "success_rate": float(result["success_rate"]),
                "ci_low": float(result["wilson_95_ci"][0]),
                "ci_high": float(result["wilson_95_ci"][1]),
                "coverage": float(result.get("mean_coverage", float("nan"))),
                "median_goal_distance": float(result.get("median_goal_distance", float("nan"))),
                "curriculum_stage": int(result.get("curriculum_stage_evaluated", 0)),
                "evaluation_file": str(path.relative_to(ROOT)),
            }
            by_step[step] = (timestamp, row)
    return [pair[1] for step, pair in sorted(by_step.items())]


def make_font(size: int):
    for path in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_learning_curve(all_rows: dict[str, list[dict]], path: Path):
    width, height = 1800, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = make_font(25)
    panel_font = make_font(20)
    legend_font = make_font(15)
    axis_font = make_font(15)
    draw.text((width // 2, 12), "PushT world_v2 perimeter-start learning curves",
              fill="#111827", font=title_font, anchor="ma")
    draw.text((width // 2, 46), "Evaluation success with 95% Wilson intervals; x-axis is cumulative policy decisions",
              fill="#374151", font=axis_font, anchor="ma")

    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2", "#4b5563"]
    groups = (
        ("PPO", [name for name in RUNS if name.startswith("PPO")]),
        ("Recurrent SAC", [name for name in RUNS if name.startswith("SAC")]),
    )
    panel_lefts = (60, 930)
    panel_width = 810
    # Leave four legend rows for the current PPO variants before the plot area.
    chart_top, chart_bottom = 220, 660
    for (panel_title, names), panel_left in zip(groups, panel_lefts):
        draw.text((panel_left + panel_width // 2, 76), panel_title, fill="#111827",
                  font=panel_font, anchor="ma")
        # Compact legend above each chart.
        legend_y = 110
        for index, name in enumerate(names):
            color = palette[list(RUNS).index(name) % len(palette)]
            column = index % 2
            row = index // 2
            lx = panel_left + 16 + column * 395
            ly = legend_y + row * 24
            draw.line((lx, ly + 9, lx + 24, ly + 9), fill=color, width=3)
            draw.text((lx + 31, ly), name, fill="#111827", font=legend_font)

        plot_left = panel_left + 65
        plot_right = panel_left + panel_width - 18
        plot_width = plot_right - plot_left
        plot_height = chart_bottom - chart_top
        for percent in range(0, 101, 20):
            y = chart_bottom - round(plot_height * percent / 100)
            draw.line((plot_left, y, plot_right, y), fill="#e5e7eb", width=1)
            draw.text((plot_left - 12, y), f"{percent}%", fill="#374151",
                      font=axis_font, anchor="rm")
        for step_k in range(0, 501, 100):
            x = plot_left + round(plot_width * step_k / 500)
            draw.line((x, chart_top, x, chart_bottom), fill="#f3f4f6", width=1)
            draw.text((x, chart_bottom + 10), str(step_k), fill="#374151",
                      font=axis_font, anchor="ma")
        draw.line((plot_left, chart_top, plot_left, chart_bottom), fill="#374151", width=2)
        draw.line((plot_left, chart_bottom, plot_right, chart_bottom), fill="#374151", width=2)
        draw.text((panel_left + panel_width // 2, chart_bottom + 38),
                  "Policy decisions (thousands)", fill="#374151", font=axis_font, anchor="ma")

        for name in names:
            rows = all_rows[name]
            if not rows:
                continue
            color = palette[list(RUNS).index(name) % len(palette)]
            points = []
            for row in rows:
                x = plot_left + round(plot_width * min(row["step"], 500_000) / 500_000)
                y = chart_bottom - round(plot_height * row["success_rate"])
                y_low = chart_bottom - round(plot_height * row["ci_low"])
                y_high = chart_bottom - round(plot_height * row["ci_high"])
                draw.line((x, y_high, x, y_low), fill=color, width=2)
                draw.line((x - 4, y_high, x + 4, y_high), fill=color, width=1)
                draw.line((x - 4, y_low, x + 4, y_low), fill=color, width=1)
                points.append((x, y))
            if len(points) > 1:
                draw.line(points, fill=color, width=3, joint="curve")
            for x, y in points:
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline="white", width=1)
    image.save(path, format="PNG", optimize=True)


def main():
    all_rows = {name: load_run(name, path) for name, path in RUNS.items()}
    print("Loaded evaluation files", flush=True)
    csv_path = OUT / "worldv2_perimeter_eval_summary.csv"
    fields = [
        "run", "step", "successes", "episodes", "success_rate", "ci_low", "ci_high",
        "coverage", "median_goal_distance", "curriculum_stage", "evaluation_file",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rows in all_rows.values():
            writer.writerows(rows)

    png_path = OUT / "worldv2_perimeter_learning_curves.png"
    draw_learning_curve(all_rows, png_path)
    print(f"Saved {png_path}")
    print(f"Saved {csv_path}")
    for name, rows in all_rows.items():
        if rows:
            row = rows[-1]
            print(f"{name}: step={row['step']} success={row['successes']}/{row['episodes']} "
                  f"rate={row['success_rate']:.3f}")
        else:
            print(f"{name}: no complete evaluation yet")


if __name__ == "__main__":
    main()
