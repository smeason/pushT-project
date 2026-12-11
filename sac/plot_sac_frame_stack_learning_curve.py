"""Plot SAC frame-stack learning curves from the completed comparison runs."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent / "experiments"
OUTPUT = ROOT / "sac_mlp_stack_comparison_restart2_learning_curve.png"
RUNS = {1: [301, 302, 303], 4: [301, 302, 303]}
T_975 = {2: 12.706, 3: 4.303}
COLORS = {1: (0, 114, 178), 4: (213, 94, 0)}


def collect_evaluations() -> dict[tuple[int, int], list[dict[str, float]]]:
    grouped: dict[tuple[int, int], list[dict[str, float]]] = defaultdict(list)
    for frame_stack, seeds in RUNS.items():
        for seed in seeds:
            run_dir = ROOT / (
                f"sac_mlp_stack{frame_stack}_narrow_wide_h300_seed{seed}_restart2"
            )
            with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if not row["eval_success"]:
                        continue
                    step = int(row["step"])
                    eval_path = run_dir / f"eval_{step:09d}.json"
                    result = json.loads(eval_path.read_text(encoding="utf-8"))
                    grouped[(frame_stack, step)].append(
                        {
                            "seed": seed,
                            "rate": float(result["success_rate"]),
                            "successes": int(result["successes"]),
                            "episodes": int(result["episodes"]),
                            "clearance": float(row["evaluated_clearance"]),
                        }
                    )
    return grouped


def seed_ci(rates: list[float]) -> tuple[float, float]:
    """95% Student-t interval across independent training seeds."""
    n = len(rates)
    if n < 2 or n not in T_975:
        return math.nan, math.nan
    mean = sum(rates) / n
    variance = sum((rate - mean) ** 2 for rate in rates) / (n - 1)
    sem = math.sqrt(variance / n)
    margin = T_975[n] * sem
    return max(0.0, mean - margin), min(1.0, mean + margin)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def main() -> None:
    grouped = collect_evaluations()
    width, height = 1440, 900
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(32, bold=True)
    subtitle_font = load_font(18)
    label_font = load_font(17)
    small_font = load_font(14)
    note_font = load_font(13)

    left, right, top, bottom = 112, 1370, 150, 685
    x_min, x_max = 35_000, 165_000
    y_min, y_max = 0.0, 1.07

    def px(step: int | float) -> int:
        return round(left + (step - x_min) / (x_max - x_min) * (right - left))

    def py(rate: float) -> int:
        return round(bottom - (rate - y_min) / (y_max - y_min) * (bottom - top))

    draw.text((left, 42), "SAC MLP learning curves: 1-frame vs 4-frame observations", fill="#17202A", font=title_font)
    draw.text((left, 91), "Periodic evaluation success during the narrow-to-wide curriculum", fill="#566573", font=subtitle_font)

    # Axes and grid.
    for percent in range(0, 101, 20):
        y = py(percent / 100)
        draw.line((left, y, right, y), fill="#E4E7EB", width=1)
        label = f"{percent}%"
        box = draw.textbbox((0, 0), label, font=label_font)
        draw.text((left - 18 - (box[2] - box[0]), y - 12), label, fill="#34495E", font=label_font)
    draw.line((left, top, left, bottom), fill="#34495E", width=2)
    draw.line((left, bottom, right, bottom), fill="#34495E", width=2)
    for step, label in ((50_000, "50k"), (100_000, "100k"), (150_000, "150k")):
        x = px(step)
        draw.line((x, bottom, x, bottom + 7), fill="#34495E", width=2)
        box = draw.textbbox((0, 0), label, font=label_font)
        draw.text((x - (box[2] - box[0]) / 2, bottom + 13), label, fill="#34495E", font=label_font)
    draw.text((width // 2 - 70, bottom + 48), "Training steps", fill="#263238", font=label_font)
    y_label = Image.new("RGBA", (260, 32), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text((0, 0), "Evaluation success rate", fill="#263238", font=label_font)
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (23, (top + bottom - y_label.height) // 2), y_label)
    draw = ImageDraw.Draw(image)

    # The 50k evaluation promoted five runs to wide starts; seed302/4-frame
    # promoted at its 100k narrow evaluation instead.
    promotion_x = px(50_000)
    for y in range(top + 3, bottom, 12):
        draw.line((promotion_x, y, promotion_x, min(y + 6, bottom)), fill="#7F8C8D", width=1)
    draw.text((promotion_x + 9, top + 8), "curriculum widens", fill="#566573", font=small_font)

    summaries: dict[tuple[int, int], dict[str, float | int]] = {}
    for frame_stack in (1, 4):
        steps = sorted(step for stack, step in grouped if stack == frame_stack)
        color = COLORS[frame_stack]
        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for step in steps:
            samples = grouped[(frame_stack, step)]
            rates = [sample["rate"] for sample in samples]
            mean = sum(rates) / len(rates)
            low, high = seed_ci(rates)
            summaries[(frame_stack, step)] = {
                "mean": mean,
                "low": low,
                "high": high,
                "n": len(samples),
                "episodes": sum(int(sample["episodes"]) for sample in samples),
                "successes": sum(int(sample["successes"]) for sample in samples),
                "wide_runs": sum(float(sample["clearance"]) >= 10 for sample in samples),
            }
            means.append(mean)
            lows.append(low)
            highs.append(high)

        # Semi-transparent confidence band wherever at least two seed means exist.
        band_indexes = [i for i, (lo, hi) in enumerate(zip(lows, highs)) if math.isfinite(lo) and math.isfinite(hi)]
        if len(band_indexes) >= 2:
            upper = [(px(steps[i]), py(highs[i])) for i in band_indexes]
            lower = [(px(steps[i]), py(lows[i])) for i in reversed(band_indexes)]
            overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
            ImageDraw.Draw(overlay).polygon(upper + lower, fill=(*color, 42))
            image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(image)

        # Show the single-seed continuation with a dashed segment and open diamond.
        if len(steps) >= 2:
            for i in range(len(steps) - 1):
                x0, y0 = px(steps[i]), py(means[i])
                x1, y1 = px(steps[i + 1]), py(means[i + 1])
                n_pair = min(int(summaries[(frame_stack, steps[i])]["n"]), int(summaries[(frame_stack, steps[i + 1])]["n"]))
                dash = 0.5 if n_pair == 1 else 1.0
                segment_len = math.hypot(x1 - x0, y1 - y0)
                dashes = max(1, round(segment_len / 16))
                for j in range(dashes):
                    if dash == 0.5 and j % 2:
                        continue
                    a = j / dashes
                    b = min(1.0, a + (0.5 / dashes if dash == 0.5 else 1.0 / dashes))
                    draw.line(
                        (round(x0 + (x1 - x0) * a), round(y0 + (y1 - y0) * a),
                         round(x0 + (x1 - x0) * b), round(y0 + (y1 - y0) * b)),
                        fill=color,
                        width=4,
                    )

        for step, mean in zip(steps, means):
            summary = summaries[(frame_stack, step)]
            x, y = px(step), py(mean)
            if math.isfinite(float(summary["low"])):
                draw.line((x, py(float(summary["low"])), x, py(float(summary["high"]))), fill=color, width=3)
                draw.line((x - 7, py(float(summary["low"])), x + 7, py(float(summary["low"]))), fill=color, width=3)
                draw.line((x - 7, py(float(summary["high"])), x + 7, py(float(summary["high"]))), fill=color, width=3)
            if summary["n"] == 1:
                r = 9
                draw.polygon([(x, y-r), (x+r, y), (x, y+r), (x-r, y)], fill="white", outline=color)
                draw.polygon([(x, y-r), (x+r, y), (x, y+r), (x-r, y)], outline=color, width=3)
                draw.text((x + 12, y + 9), "n=1", fill=color, font=small_font)
            else:
                r = 8
                draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white", width=2)

    # Legend.
    legend_y = 770
    for index, frame_stack in enumerate((1, 4)):
        y = legend_y + index * 32
        color = COLORS[frame_stack]
        draw.line((left + 6, y + 9, left + 54, y + 9), fill=color, width=4)
        draw.ellipse((left + 24, y + 2, left + 40, y + 18), fill=color, outline="white", width=2)
        draw.text((left + 68, y - 2), f"{frame_stack}-frame stack", fill="#263238", font=label_font)
    band_x = 468
    draw.rectangle((band_x, legend_y + 3, band_x + 42, legend_y + 19), fill=(225, 231, 236), outline="#AAB7B8")
    draw.text((band_x + 52, legend_y - 2), "95% CI across training seeds", fill="#263238", font=label_font)
    draw.polygon([(840, legend_y + 10), (850, legend_y), (860, legend_y + 10), (850, legend_y + 20)], fill="white", outline="#566573")
    draw.polygon([(840, legend_y + 10), (850, legend_y), (860, legend_y + 10), (850, legend_y + 20)], outline="#566573", width=2)
    draw.text((870, legend_y - 2), "single-seed evaluation", fill="#263238", font=label_font)

    notes = [
        "Band: 95% Student-t confidence interval across independent training seeds (n=3); no band is possible for the lone 150k result.",
        "Points are periodic 50-episode evaluations at each run's current curriculum stage. At 100k, 4-frame includes one narrow-stage evaluation (seed302).",
        "Final 300-episode wide-start evaluations are separate and are not part of this learning curve.",
    ]
    y = 828
    for note in notes:
        draw.text((left, y), note, fill="#566573", font=note_font)
        y += 19

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT)
    print(f"Saved {OUTPUT}")
    for frame_stack in (1, 4):
        for step in sorted(s for stack, s in summaries if stack == frame_stack):
            summary = summaries[(frame_stack, step)]
            print(
                f"stack={frame_stack} step={step} n={summary['n']} "
                f"mean={summary['mean']:.4f} ci95=[{summary['low']:.4f}, {summary['high']:.4f}] "
                f"wide_evals={summary['wide_runs']}"
            )


if __name__ == "__main__":
    main()
