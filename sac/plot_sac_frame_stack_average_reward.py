"""Plot dense SAC training episode returns for the 1-frame/4-frame comparison."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent / "experiments"
OUTPUT = ROOT / "sac_mlp_stack_comparison_restart2_average_reward.png"
RUNS = {1: [301, 302, 303], 4: [301, 302, 303]}
BIN_SIZE = 2_500
T_975 = {2: 12.706, 3: 4.303}
COLORS = {1: (0, 114, 178), 4: (213, 94, 0)}


def read_seed_bins() -> dict[int, dict[int, dict[int, float]]]:
    """Return frame_stack -> seed -> step-bin -> mean episode reward."""
    result: dict[int, dict[int, dict[int, float]]] = {1: {}, 4: {}}
    for frame_stack, seeds in RUNS.items():
        for seed in seeds:
            run_dir = ROOT / (
                f"sac_mlp_stack{frame_stack}_narrow_wide_h300_seed{seed}_restart2"
            )
            rewards: dict[int, list[float]] = defaultdict(list)
            with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if not row["episode_reward"]:
                        continue  # Evaluation summary rows have no episode reward.
                    step = int(row["step"])
                    reward = float(row["episode_reward"])
                    rewards[(step // BIN_SIZE) * BIN_SIZE].append(reward)
            result[frame_stack][seed] = {
                bucket: sum(values) / len(values)
                for bucket, values in rewards.items()
            }
    return result


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2 or n not in T_975:
        return mean, math.nan, math.nan
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    margin = T_975[n] * math.sqrt(variance / n)
    return mean, mean - margin, mean + margin


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def main() -> None:
    per_seed = read_seed_bins()
    all_bins = sorted({bucket for stacks in per_seed.values() for bins in stacks.values() for bucket in bins})
    summaries: dict[int, dict[int, tuple[float, float, float, int]]] = {1: {}, 4: {}}
    all_bounds: list[float] = []
    for frame_stack in (1, 4):
        for bucket in all_bins:
            values = [bins[bucket] for bins in per_seed[frame_stack].values() if bucket in bins]
            if not values:
                continue
            mean, low, high = mean_ci(values)
            summaries[frame_stack][bucket] = (mean, low, high, len(values))
            all_bounds.append(mean)
            if math.isfinite(low):
                all_bounds.extend((low, high))

    width, height = 1440, 900
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, subtitle_font = load_font(32, True), load_font(18)
    label_font, note_font = load_font(17), load_font(13)
    left, right, top, bottom = 112, 1370, 150, 680
    max_step = max(all_bins) + BIN_SIZE
    x_min, x_max = 0, max(150_000, max_step)
    raw_min, raw_max = min(all_bounds), max(all_bounds)
    y_min = math.floor((raw_min - 1.0) / 2.0) * 2.0
    y_max = math.ceil((raw_max + 1.0) / 2.0) * 2.0
    if y_min == y_max:
        y_min, y_max = y_min - 1.0, y_max + 1.0

    def px(step: float) -> int:
        return round(left + (step - x_min) / (x_max - x_min) * (right - left))

    def py(value: float) -> int:
        return round(bottom - (value - y_min) / (y_max - y_min) * (bottom - top))

    draw.text((left, 42), "SAC training average reward: 1-frame vs 4-frame", fill="#17202A", font=title_font)
    draw.text((left, 91), "Episode returns averaged in 2.5k-step bins", fill="#566573", font=subtitle_font)

    y_ticks = 6
    for i in range(y_ticks + 1):
        value = y_min + (y_max - y_min) * i / y_ticks
        y = py(value)
        draw.line((left, y, right, y), fill="#E4E7EB", width=1)
        label = f"{value:.0f}"
        box = draw.textbbox((0, 0), label, font=label_font)
        draw.text((left - 18 - (box[2] - box[0]), y - 11), label, fill="#34495E", font=label_font)
    draw.line((left, top, left, bottom), fill="#34495E", width=2)
    draw.line((left, bottom, right, bottom), fill="#34495E", width=2)
    x_step = 25_000
    for step in range(0, x_max + 1, x_step):
        x = px(step)
        draw.line((x, bottom, x, bottom + 7), fill="#34495E", width=2)
        label = f"{step // 1000}k"
        box = draw.textbbox((0, 0), label, font=label_font)
        draw.text((x - (box[2] - box[0]) / 2, bottom + 13), label, fill="#34495E", font=label_font)
    draw.text((width // 2 - 70, bottom + 48), "Training steps", fill="#263238", font=label_font)
    y_label = Image.new("RGBA", (210, 32), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text((0, 0), "Mean episode reward", fill="#263238", font=label_font)
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (23, (top + bottom - y_label.height) // 2), y_label)
    draw = ImageDraw.Draw(image)

    # Evaluation cadence and shared early-training area.
    eval_x = px(50_000)
    for y in range(top + 3, bottom, 12):
        draw.line((eval_x, y, eval_x, min(y + 6, bottom)), fill="#85929E", width=1)
    draw.text((eval_x + 8, top + 5), "first fixed evaluation", fill="#566573", font=note_font)

    for frame_stack in (1, 4):
        color = COLORS[frame_stack]
        buckets = sorted(summaries[frame_stack])
        points = [(px(bucket + BIN_SIZE / 2), py(summaries[frame_stack][bucket][0])) for bucket in buckets]
        # Confidence band across independent training seeds. It naturally ends
        # when the early-stop rule leaves fewer than two runs in a bin.
        band = [bucket for bucket in buckets if math.isfinite(summaries[frame_stack][bucket][1])]
        if len(band) >= 2:
            upper = [(px(bucket + BIN_SIZE / 2), py(summaries[frame_stack][bucket][2])) for bucket in band]
            lower = [(px(bucket + BIN_SIZE / 2), py(summaries[frame_stack][bucket][1])) for bucket in reversed(band)]
            overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
            ImageDraw.Draw(overlay).polygon(upper + lower, fill=(*color, 38))
            image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(image)

        # Solid line while all three seeds contribute; dashed single-run tails.
        for i in range(len(buckets) - 1):
            b0, b1 = buckets[i], buckets[i + 1]
            x0, y0 = px(b0 + BIN_SIZE / 2), py(summaries[frame_stack][b0][0])
            x1, y1 = px(b1 + BIN_SIZE / 2), py(summaries[frame_stack][b1][0])
            full_seed_support = min(summaries[frame_stack][b0][3], summaries[frame_stack][b1][3]) >= 3
            length = math.hypot(x1 - x0, y1 - y0)
            segments = max(1, round(length / 12))
            for j in range(segments):
                if not full_seed_support and j % 2:
                    continue
                a = j / segments
                b = min(1.0, a + (1.0 / segments if full_seed_support else 0.5 / segments))
                draw.line(
                    (round(x0 + (x1 - x0) * a), round(y0 + (y1 - y0) * a),
                     round(x0 + (x1 - x0) * b), round(y0 + (y1 - y0) * b)),
                    fill=color,
                    width=3,
                )
        # Add small points at the binned means.
        for x, y in points:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)

    # Legend.
    legend_y = 750
    for index, frame_stack in enumerate((1, 4)):
        y = legend_y + index * 30
        color = COLORS[frame_stack]
        draw.line((left + 6, y + 9, left + 54, y + 9), fill=color, width=4)
        draw.text((left + 68, y - 2), f"{frame_stack}-frame stack", fill="#263238", font=label_font)
    draw.rectangle((468, legend_y + 3, 510, legend_y + 19), fill=(225, 231, 236), outline="#AAB7B8")
    draw.text((520, legend_y - 2), "95% CI across three seeds", fill="#263238", font=label_font)
    draw.line((850, legend_y + 10, 898, legend_y + 10), fill="#566573", width=3)
    draw.text((910, legend_y - 2), "single-run tail", fill="#263238", font=label_font)

    notes = [
        "These are stochastic training rollouts, not held-out evaluation scores. Each point is the mean return of episodes ending in that 2.5k-step bin.",
        "Shading is a 95% Student-t confidence interval across seed-level bin means (n=3). Dashed tails after 100k have one run and no band.",
        "The fixed success evaluation was every 50k steps; the denser reward curve comes from episode logs. Post-100k tails may extend past the saved final checkpoint.",
    ]
    y = 825
    for note in notes:
        draw.text((left, y), note, fill="#566573", font=note_font)
        y += 18

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT)
    print(f"Saved {OUTPUT}")
    for frame_stack in (1, 4):
        for bucket in sorted(summaries[frame_stack]):
            mean, low, high, n = summaries[frame_stack][bucket]
            print(
                f"stack={frame_stack} bin={bucket}-{bucket + BIN_SIZE} n={n} "
                f"mean={mean:.4f} ci95=[{low:.4f}, {high:.4f}]"
            )


if __name__ == "__main__":
    main()
