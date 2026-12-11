"""Render cached SAC/PPO trajectory data as Matplotlib poster images.

Kept in a separate process from PyTorch to avoid the workstation's duplicate
OpenMP runtime issue when Matplotlib patches are created alongside Torch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon


def transform_vertices(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, angle = pose
    cos_angle, sin_angle = math.cos(float(angle)), math.sin(float(angle))
    local_x, local_y = vertices[:, 0], vertices[:, 1]
    return np.column_stack((
        cos_angle * local_x - sin_angle * local_y + x,
        sin_angle * local_x + cos_angle * local_y + y,
    ))


def load_group(cache_dir: Path, model: str, outcome: str) -> list[dict]:
    prefix = f"{model.lower()}_{outcome}_"
    items = []
    for data_path in sorted(cache_dir.glob(prefix + "*.npz")):
        with np.load(data_path, allow_pickle=True) as arrays:
            item = json.loads(data_path.with_suffix(".json").read_text(encoding="utf-8"))
            item["positions"] = arrays["positions"]
            item["block_poses"] = arrays["block_poses"]
            item["goal_pose"] = arrays["goal_pose"]
            vertices = arrays["block_vertices"]
            item["block_vertices"] = [np.asarray(poly, dtype=np.float64) for poly in vertices]
            item["world_size"] = arrays["world_size"]
            item["pusher_radius"] = float(arrays["pusher_radius"])
            item["background"] = arrays["background"]
        items.append(item)
    return items


def draw_rollout(ax, item: dict, snapshots: int, compact: bool) -> None:
    width, height = item["world_size"]
    ax.imshow(item["background"], origin="upper", extent=(0, width, height, 0), zorder=0)
    poses = item["block_poses"]
    indices = np.linspace(0, len(poses) - 1, min(snapshots, len(poses)), dtype=int)
    for idx in indices:
        alpha = 0.12 if idx != indices[-1] else 0.22
        for vertices in item["block_vertices"]:
            polygon = transform_vertices(vertices, poses[idx])
            ax.add_patch(Polygon(
                polygon, closed=True, facecolor="#8796a5", edgecolor="#506070",
                linewidth=0.5 if compact else 0.85, alpha=alpha, zorder=2,
            ))

    for vertices in item["block_vertices"]:
        goal_vertices = transform_vertices(vertices, item["goal_pose"])
        ax.add_patch(Polygon(
            goal_vertices, closed=True, fill=False, edgecolor="#27834a",
            linewidth=1.0 if compact else 1.6, zorder=3,
        ))

    positions = item["positions"]
    block_xy = poses[:, :2]
    ax.plot(positions[:, 0], positions[:, 1], color="#2463eb",
            linewidth=1.0 if compact else 1.7, marker=".",
            markersize=2.4 if compact else 4, zorder=5)
    ax.plot(block_xy[:, 0], block_xy[:, 1], color="#e02f2f",
            linewidth=1.0 if compact else 1.6, zorder=6)
    ax.scatter(*block_xy[0], color="#e02f2f", edgecolor="white", linewidth=0.35,
               s=15 if compact else 34, zorder=7)
    ax.scatter(*block_xy[-1], color="#e02f2f", marker="D", edgecolor="white",
               linewidth=0.35, s=18 if compact else 40, zorder=8)
    ax.scatter(*positions[0], color="white", edgecolor="#111827", linewidth=0.8,
               s=20 if compact else 52, zorder=9)
    ax.add_patch(Circle(
        positions[-1], item["pusher_radius"], facecolor="#3568ed", edgecolor="#172e7a",
        linewidth=0.7 if compact else 1.1, alpha=0.38, zorder=10,
    ))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 128, 256, 384, 512])
    ax.set_yticks([0, 128, 256, 384, 512])
    ax.grid(True, color="#667085", alpha=0.12, linewidth=0.5)
    if compact:
        ax.tick_params(labelsize=6, length=2)
        status = "success" if item["success"] else "failure"
        ax.set_title(f"{status} · seed {item['seed']} · {item['policy_decisions']} steps",
                     fontsize=7, pad=2)
    else:
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        status = "SUCCESS" if item["success"] else "FAILURE"
        range_label = item.get("range_label", f"{item['range']} starts")
        ax.set_title(
            f"{item['model']} · {status} · seed {item['seed']}\n"
            f"{range_label} | {item['policy_decisions']} decisions | "
            f"coverage {item['coverage']:.2f}",
            fontsize=12, pad=9,
        )


def save_individual(item: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6.7))
    draw_rollout(ax, item, snapshots=12, compact=False)
    fig.tight_layout(pad=1.0)
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_contact_sheet(items: list[dict], path: Path, title: str, range_text: str) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(17.5, 8.5), dpi=220)
    for ax, item in zip(axes.flat, items):
        draw_rollout(ax, item, snapshots=8, compact=True)
    fig.suptitle(title, fontsize=17, y=0.985)
    fig.text(0.5, 0.015, range_text, ha="center", fontsize=9, color="#4b5563")
    fig.tight_layout(rect=(0.015, 0.045, 0.99, 0.96), w_pad=0.5, h_pad=0.8)
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing the _cache subdirectory")
    args = parser.parse_args()
    output_dir = args.input_dir.resolve()
    cache_dir = output_dir / "_cache"
    metadata = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    manifest = {**metadata, "groups": {}}
    readme = [
        "# One-frame MLP PushT trajectories",
        "",
        f"Generated {metadata['count_per_model_and_outcome']} successes and failures for each policy.",
        "Actions are deterministic. Successful examples use narrow starts; failures use wide starts.",
        "Both models use the same physical reset seed within each outcome group.",
        "",
        f"- SAC checkpoint: `{metadata['sac_checkpoint']}` (step {metadata['sac_checkpoint_step']:,})",
        f"- PPO checkpoint: `{metadata['ppo_checkpoint']}` (step {metadata['ppo_checkpoint_step']:,})",
        "",
    ]

    for model in ("SAC", "PPO"):
        for outcome in ("success", "failure"):
            items = load_group(cache_dir, model, outcome)
            if not items:
                raise FileNotFoundError(f"No cached trajectories for {model} {outcome}")
            plural = "successes" if outcome == "success" else "failures"
            folder = output_dir / f"{model.lower()}_{plural}"
            folder.mkdir(parents=True, exist_ok=True)
            records = []
            for index, item in enumerate(items, start=1):
                filename = f"{outcome}_{index:02d}_seed{item['seed']}.png"
                save_individual(item, folder / filename)
                records.append({
                    key: value for key, value in item.items()
                    if key not in {
                        "positions", "block_poses", "goal_pose", "block_vertices",
                        "world_size", "pusher_radius", "background",
                    }
                } | {"image": f"{folder.name}/{filename}"})

            range_data = metadata["success_start_range" if outcome == "success" else "failure_start_range"]
            sheet_name = f"{model.lower()}_{plural}_contact_sheet.png"
            caption = (
                f"{range_data['name'].title()} starts: block-goal distance "
                f"{range_data['min_distance']:.0f}–{range_data['max_distance']:.0f} px; "
                f"angle error {range_data['min_angle']:.0f}–{range_data['max_angle']:.0f}°. "
                "Blue = pusher path; red = block COM path; gray = block snapshots; green = goal."
            )
            save_contact_sheet(
                items, output_dir / sheet_name,
                f"{model} · {len(items)} {outcome} trajectories", caption,
            )
            manifest["groups"][f"{model}_{outcome}"] = {
                "contact_sheet": sheet_name,
                "trajectories": records,
            }
            readme.append(f"- [{model} {outcome} contact sheet]({sheet_name})")

    readme.extend([
        "",
        "Individual, full-resolution images are in the `sac_successes`, `sac_failures`, `ppo_successes`, and `ppo_failures` folders.",
        "The Matplotlib figure format uses gray block-pose overlays, pusher and block paths, a green goal outline, and labeled seed/result.",
        "",
    ])
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Rendered poster trajectory gallery: {output_dir}")


if __name__ == "__main__":
    main()
