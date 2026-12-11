"""Render poster trajectory galleries for the saved one-frame SAC/PPO MLPs.

Generates ten successes and ten failures for each model, along with individual
Matplotlib figures and four contact sheets. Success examples use narrow starts;
failures use the wider reset range so the high-performing SAC checkpoint has
representative failure examples too. Each model uses the same physical reset
seeds within each group.

Run from the repository root:
    conda run -n pusht python pushT/ppo/generate_poster_trajectories.py
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, Polygon


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pushT" / "ppo"))

from pushT.ppo.ppo_state_dependent_native import (  # noqa: E402
    PPOConfig,
    SquashedActorCritic,
)
from pushT.sac.train_sac import (  # noqa: E402
    Config as SACConfig,
    SAC,
    _block_shape_vertices,
    _render_trajectory_background,
    make_sac_env,
)


SAC_CHECKPOINT = ROOT / "pushT" / "sac" / "experiments" / "sac_state_stack1_seed76_v2" / "latest.pt"
PPO_CHECKPOINT = ROOT / "pushT" / "ppo" / "experiments" / "ppo_worldv2_perimeter_state_dependent_seed301" / "best.pt"
OUTPUT_DIR = ROOT / "pushT" / "ppo" / "experiments" / "poster_trajectories_1frame_mlp"
WORLD_SIZE = (512.0, 512.0)

SUCCESS_RANGE = {
    "name": "narrow",
    "min_distance": 30.0,
    "max_distance": 50.0,
    "min_angle": 15.0,
    "max_angle": 30.0,
}
FAILURE_RANGE = {
    "name": "wide",
    "min_distance": 30.0,
    "max_distance": 80.0,
    "min_angle": 15.0,
    "max_angle": 60.0,
}


def load_models(device: torch.device):
    sac_payload = torch.load(SAC_CHECKPOINT, map_location=device, weights_only=True)
    sac_saved = sac_payload["config"]
    sac_fields = set(SACConfig.__dataclass_fields__)
    sac_config = SACConfig(**{key: value for key, value in sac_saved.items() if key in sac_fields})
    sac_observation_shape = tuple(sac_saved["observation_shape"])
    sac = SAC(sac_observation_shape, False, sac_config, device)
    sac.actor.load_state_dict(sac_payload["actor"])
    sac.actor.eval()

    ppo_payload = torch.load(PPO_CHECKPOINT, map_location=device, weights_only=True)
    ppo_saved = ppo_payload["config"]
    ppo_fields = {field.name for field in fields(PPOConfig)}
    ppo_config = PPOConfig(**{key: value for key, value in ppo_saved.items() if key in ppo_fields})
    ppo_observation_shape = tuple(ppo_saved["observation_shape"])
    ppo_observation_dim = int(np.prod(ppo_observation_shape))
    ppo_action_dim = int(np.prod(ppo_saved["action_shape"]))
    ppo = SquashedActorCritic(
        ppo_observation_dim,
        ppo_action_dim,
        ppo_config.hidden_dim,
        ppo_config.initial_std,
        ppo_config.min_std,
        ppo_config.architecture,
        ppo_config.frame_stack,
    ).to(device)
    ppo.load_state_dict(ppo_payload["actor_critic"])
    ppo.eval()
    return sac_payload, sac_config, sac, ppo_payload, ppo_config, ppo


def configure_env(base_config, reset_range: dict, *, observation_mode: str):
    """Use matching rectangle, perimeter-pusher and reset conditions."""
    config = type(base_config)(**vars(base_config))
    config.min_distance = reset_range["min_distance"]
    config.max_distance = reset_range["max_distance"]
    config.min_angle = reset_range["min_angle"]
    config.max_angle = reset_range["max_angle"]
    config.max_episode_steps = 500
    config.agent_start_mode = "block_perimeter"
    config.agent_start_clearance = 5.0
    config.block_shape = "rectangle"
    config.curriculum = False
    config.natural_starts = False
    config.observation_mode = observation_mode
    return config


def ppo_environment_config(ppo_config: PPOConfig, reset_range: dict):
    ppo_config.min_distance = reset_range["min_distance"]
    ppo_config.max_distance = reset_range["max_distance"]
    ppo_config.min_angle = reset_range["min_angle"]
    ppo_config.max_angle = reset_range["max_angle"]
    ppo_config.max_episode_steps = 500
    ppo_config.agent_start_mode = "block_perimeter"
    ppo_config.agent_start_clearance = 5.0
    ppo_config.block_shape = "rectangle"
    ppo_config.curriculum = False
    ppo_config.success_gated_curriculum = False
    ppo_config.natural_starts = False
    return configure_env(
        SACConfig(
            frame_stack=ppo_config.frame_stack,
            observation_mode=ppo_config.observation_mode,
        ),
        reset_range,
        observation_mode=ppo_config.observation_mode,
    )


def ppo_action(policy, obs: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        action = policy.act_deterministic(tensor).squeeze(0).cpu().numpy()
    return np.asarray(action, dtype=np.float32)


def run_episode(model_name: str, policy, base_config, reset_range: dict,
                seed: int, device: torch.device) -> dict:
    if model_name == "SAC":
        env_config = configure_env(
            base_config, reset_range,
            observation_mode=base_config.observation_mode or "goal_relative",
        )
    else:
        env_config = ppo_environment_config(base_config, reset_range)

    env = make_sac_env(env_config, seed)
    try:
        obs, info = env.reset(seed=seed)
        background = _render_trajectory_background(env)
        block_vertices = _block_shape_vertices(env)
        world_size = np.asarray(env.unwrapped.action_space.high[:2], dtype=np.float64)
        pusher_radius = max(
            (float(shape.radius) for shape in env.unwrapped.agent.shapes if hasattr(shape, "radius")),
            default=15.0,
        )
        positions = [np.asarray(info["pos_agent"][:2], dtype=np.float64).copy()]
        block_poses = [np.asarray(info["block_pose"], dtype=np.float64).copy()]
        goal_pose = np.asarray(info["goal_pose"], dtype=np.float64).copy()
        start_block = block_poses[0].copy()
        start_agent = positions[0].copy()
        initial_distance = float(info.get("initial_goal_distance", np.nan))
        initial_angle = float(info.get("initial_angle_error", np.nan))
        terminated = truncated = False
        decisions = 0
        total_return = 0.0
        while not (terminated or truncated):
            if model_name == "SAC":
                action = policy.act(obs, deterministic=True)
            else:
                action = ppo_action(policy, obs, device)
            obs, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            positions.append(np.asarray(info["pos_agent"][:2], dtype=np.float64).copy())
            block_poses.append(np.asarray(info["block_pose"], dtype=np.float64).copy())
            decisions += 1

        success = bool(info.get("episode_end_reward", 0.0) > 0)
        coverage = float(info.get("coverage", env.unwrapped._get_coverage()))
        return {
            "model": model_name,
            "seed": int(seed),
            "success": success,
            "range": reset_range["name"],
            "min_distance": reset_range["min_distance"],
            "max_distance": reset_range["max_distance"],
            "min_angle_degrees": reset_range["min_angle"],
            "max_angle_degrees": reset_range["max_angle"],
            "initial_goal_distance": initial_distance,
            "initial_angle_error_radians": initial_angle,
            "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
            "coverage": coverage,
            "policy_decisions": decisions,
            "return": total_return,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "positions": np.asarray(positions),
            "block_poses": np.asarray(block_poses),
            "goal_pose": goal_pose,
            "block_vertices": block_vertices,
            "world_size": world_size,
            "pusher_radius": float(pusher_radius),
            "background": np.asarray(background),
            "start_block": start_block,
            "start_agent": start_agent,
        }
    finally:
        env.close()


def transform_vertices(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, angle = pose
    cos_angle, sin_angle = math.cos(float(angle)), math.sin(float(angle))
    local_x, local_y = vertices[:, 0], vertices[:, 1]
    return np.column_stack((
        cos_angle * local_x - sin_angle * local_y + x,
        sin_angle * local_x + cos_angle * local_y + y,
    ))


def draw_rollout(ax, item: dict, *, snapshots: int = 12, compact: bool = False) -> None:
    width, height = item["world_size"]
    background = item["background"]
    ax.imshow(background, origin="upper", extent=(0, width, height, 0), zorder=0)
    poses = item["block_poses"]
    indices = np.linspace(0, len(poses) - 1, min(snapshots, len(poses)), dtype=int)
    for idx in indices:
        for vertices in item["block_vertices"]:
            polygon = transform_vertices(np.asarray(vertices), poses[idx])
            ax.add_patch(Polygon(
                polygon, closed=True, facecolor="#8393a3", edgecolor="#506070",
                linewidth=0.55 if compact else 0.8,
                alpha=0.12 if idx != indices[-1] else 0.2,
                zorder=2,
            ))

    for vertices in item["block_vertices"]:
        goal_vertices = transform_vertices(np.asarray(vertices), item["goal_pose"])
        ax.add_patch(Polygon(
            goal_vertices, closed=True, fill=False, edgecolor="#27834a",
            linewidth=1.0 if compact else 1.6, zorder=3,
        ))

    positions = item["positions"]
    block_xy = poses[:, :2]
    ax.plot(positions[:, 0], positions[:, 1], color="#2463eb", linewidth=1.2 if compact else 1.8,
            marker=".", markersize=2.4 if compact else 4, zorder=5)
    ax.plot(block_xy[:, 0], block_xy[:, 1], color="#e02f2f", linewidth=1.1 if compact else 1.7,
            zorder=6)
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
        ax.set_title(
            f"{item['model']} · {status} · seed {item['seed']}\n"
            f"{item['range']} starts | {item['policy_decisions']} decisions | "
            f"coverage {item['coverage']:.2f}",
            fontsize=12, pad=9,
        )


def save_individual(item: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6.7))
    draw_rollout(ax, item, snapshots=12)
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


def collect_group(model_name: str, policy, config, reset_range: dict, outcome: str,
                  count: int, start_seed: int, max_seeds: int, device: torch.device) -> list[dict]:
    target = outcome == "success"
    matches: list[dict] = []
    for offset in range(max_seeds):
        seed = start_seed + offset
        item = run_episode(model_name, policy, config, reset_range, seed, device)
        if item["success"] == target:
            matches.append(item)
            print(
                f"{model_name} {outcome} {len(matches)}/{count}: seed {seed}, "
                f"coverage={item['coverage']:.3f}, distance={item['final_goal_distance']:.1f}px",
                flush=True,
            )
            if len(matches) >= count:
                return matches
    raise RuntimeError(
        f"Found only {len(matches)} {outcome} trajectories for {model_name} "
        f"in {max_seeds} seeds ({reset_range['name']} range)."
    )


def clean_json(item: dict) -> dict:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in item.items()
        if key not in {"background", "block_vertices", "positions", "block_poses", "world_size"}
    }


def save_cached_groups(output_dir: Path, groups: dict, metadata: dict) -> None:
    cache_dir = output_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for (model_name, outcome), items in groups.items():
        for index, item in enumerate(items, start=1):
            stem = f"{model_name.lower()}_{outcome}_{index:02d}_seed{item['seed']}"
            np.savez_compressed(
                cache_dir / f"{stem}.npz",
                positions=item["positions"],
                block_poses=item["block_poses"],
                goal_pose=item["goal_pose"],
                block_vertices=np.asarray(item["block_vertices"], dtype=object),
                world_size=item["world_size"],
                pusher_radius=item["pusher_radius"],
                background=item["background"],
            )
            item_meta = {
                key: value for key, value in clean_json(item).items()
                if key not in {"start_block", "start_agent", "goal_pose"}
            }
            (cache_dir / f"{stem}.json").write_text(
                json.dumps(item_meta, indent=2) + "\n", encoding="utf-8"
            )
    (cache_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10, help="Trajectories per model and outcome")
    parser.add_argument("--max-seeds", type=int, default=2500,
                        help="Maximum reset seeds searched for each outcome")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--collect-only", action="store_true",
                        help="Save rollout data for rendering in a separate Matplotlib process")
    args = parser.parse_args()
    if args.count < 1 or args.max_seeds < args.count:
        parser.error("--count must be positive and --max-seeds must be at least --count")

    torch.set_num_threads(1)
    device = torch.device("cpu")
    sac_payload, sac_config, sac, ppo_payload, ppo_config, ppo = load_models(device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        ("SAC", "success"): collect_group(
            "SAC", sac, sac_config, SUCCESS_RANGE, "success", args.count,
            800_000, args.max_seeds, device,
        ),
        ("SAC", "failure"): collect_group(
            "SAC", sac, sac_config, FAILURE_RANGE, "failure", args.count,
            900_000, args.max_seeds, device,
        ),
        ("PPO", "success"): collect_group(
            "PPO", ppo, ppo_config, SUCCESS_RANGE, "success", args.count,
            800_000, args.max_seeds, device,
        ),
        ("PPO", "failure"): collect_group(
            "PPO", ppo, ppo_config, FAILURE_RANGE, "failure", args.count,
            900_000, args.max_seeds, device,
        ),
    }

    metadata = {
        "sac_checkpoint": str(SAC_CHECKPOINT),
        "sac_checkpoint_step": int(sac_payload["step"]),
        "ppo_checkpoint": str(PPO_CHECKPOINT),
        "ppo_checkpoint_step": int(ppo_payload["step"]),
        "policy_mode": "deterministic",
        "count_per_model_and_outcome": args.count,
        "environment": "Rectangle PushT, pusher starts 5 px from block perimeter, 500 physics-step horizon",
        "success_start_range": SUCCESS_RANGE,
        "failure_start_range": FAILURE_RANGE,
    }
    save_cached_groups(output_dir, groups, metadata)
    if args.collect_only:
        print(f"Saved rollout data cache: {output_dir / '_cache'}")
        return
    render_script = Path(__file__).with_name("render_poster_trajectories.py")
    subprocess.run(
        [sys.executable, str(render_script), "--input-dir", str(output_dir)],
        check=True,
    )
    return

    manifest = {
        "sac_checkpoint": str(SAC_CHECKPOINT),
        "sac_checkpoint_step": int(sac_payload["step"]),
        "ppo_checkpoint": str(PPO_CHECKPOINT),
        "ppo_checkpoint_step": int(ppo_payload["step"]),
        "policy_mode": "deterministic",
        "count_per_model_and_outcome": args.count,
        "environment": "Rectangle PushT, pusher starts 5 px from block perimeter, 500 physics-step horizon",
        "success_start_range": SUCCESS_RANGE,
        "failure_start_range": FAILURE_RANGE,
        "groups": {},
    }

    for (model_name, outcome), items in groups.items():
        outcome_plural = "successes" if outcome == "success" else "failures"
        folder = output_dir / f"{model_name.lower()}_{outcome_plural}"
        folder.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(items, start=1):
            filename = f"{outcome}_{index:02d}_seed{item['seed']}.png"
            save_individual(item, folder / filename)
            item["image"] = filename
        sheet_path = output_dir / f"{model_name.lower()}_{outcome_plural}_contact_sheet.png"
        range_data = SUCCESS_RANGE if outcome == "success" else FAILURE_RANGE
        range_caption = (
            f"{range_data['name'].title()} starts: block-goal distance "
            f"{range_data['min_distance']:.0f}–{range_data['max_distance']:.0f} px; "
            f"angle error {range_data['min_angle']:.0f}–{range_data['max_angle']:.0f}°. "
            "Blue = pusher path; red = block COM path; gray = block snapshots; green = goal."
        )
        save_contact_sheet(
            items, sheet_path,
            f"{model_name} · {args.count} {outcome} trajectories",
            range_caption,
        )
        manifest["groups"][f"{model_name}_{outcome}"] = {
            "contact_sheet": str(sheet_path.relative_to(output_dir)),
            "trajectories": [clean_json(item) for item in items],
        }

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    readme = [
        "# One-frame MLP PushT trajectories",
        "",
        f"Generated {args.count} successes and {args.count} failures for each policy.",
        "The examples use deterministic actions from the selected checkpoints.",
        "Successful examples use narrow starts; failure examples use wide starts.",
        "Both policies use the same physical reset seed within each category.",
        "",
        f"- SAC checkpoint: `{SAC_CHECKPOINT}` (step {sac_payload['step']:,})",
        f"- PPO checkpoint: `{PPO_CHECKPOINT}` (step {ppo_payload['step']:,})",
        "",
    ]
    for key in manifest["groups"]:
        model_name, outcome = key.split("_", 1)
        outcome_plural = "successes" if outcome == "success" else "failures"
        readme.append(
            f"- [{key.replace('_', ' ').title()} contact sheet]"
            f"({model_name.lower()}_{outcome_plural}_contact_sheet.png)"
        )
    readme.extend([
        "",
        "Individual, full-resolution images are in the `sac_successes`, `sac_failures`, `ppo_successes`, and `ppo_failures` folders.",
        "See `manifest.json` for reset seeds and episode measurements.",
    ])
    (output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"Saved trajectory gallery: {output_dir}")


if __name__ == "__main__":
    main()
