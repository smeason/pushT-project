"""Cache a successful wide-start SAC rollout with a workspace pusher start."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pushT.sac.train_sac import (  # noqa: E402
    Config,
    SAC,
    _block_shape_vertices,
    _render_trajectory_background,
    make_sac_env,
)


CHECKPOINT = (
    ROOT / "pushT" / "sac" / "experiments" / "sac_state_stack4_wide_demo_rlpd_seed86"
    / "latest.pt"
)
OUTPUT_DIR = ROOT / "pushT" / "sac" / "experiments" / "poster_wide_workspace_success"
WIDE_RANGE = {
    "name": "wide",
    "min_distance": 30.0,
    "max_distance": 80.0,
    "min_angle": 15.0,
    "max_angle": 60.0,
}
SEED_START = 70_000
SEED_COUNT = 300  # The same held-out seed range as the checkpoint's 300/300 evaluation.
MIN_EDGE_CLEARANCE = 50.0  # Gap between the pusher's outer edge and block perimeter, in px.


def transform_vertices(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, angle = pose
    cos_angle, sin_angle = math.cos(float(angle)), math.sin(float(angle))
    local_x, local_y = vertices[:, 0], vertices[:, 1]
    return np.column_stack((
        cos_angle * local_x - sin_angle * local_y + x,
        sin_angle * local_x + cos_angle * local_y + y,
    ))


def pusher_edge_clearance(point: np.ndarray, polygons: list[np.ndarray], radius: float) -> float:
    """Minimum gap from the pusher circle to any block polygon edge."""
    center_to_edge = math.inf
    for vertices in polygons:
        for index, start in enumerate(vertices):
            end = vertices[(index + 1) % len(vertices)]
            segment = end - start
            denominator = float(np.dot(segment, segment))
            fraction = 0.0 if denominator == 0 else float(
                np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0)
            )
            nearest = start + fraction * segment
            center_to_edge = min(center_to_edge, float(np.linalg.norm(point - nearest)))
    return center_to_edge - radius


def load_policy(device: torch.device):
    payload = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    saved = payload["config"]
    allowed = {field.name for field in fields(Config)}
    config = Config(**{key: value for key, value in saved.items() if key in allowed})
    config.min_distance = WIDE_RANGE["min_distance"]
    config.max_distance = WIDE_RANGE["max_distance"]
    config.min_angle = WIDE_RANGE["min_angle"]
    config.max_angle = WIDE_RANGE["max_angle"]
    config.agent_start_mode = "workspace"
    config.curriculum = False
    config.natural_starts = False
    config.block_shape = "rectangle"

    pixel = config.observation == "pixels"
    raw_shape = tuple(saved["observation_shape"])
    network_shape = (config.frame_stack * 3, 64, 64) if pixel else raw_shape
    policy = SAC(network_shape, pixel, config, device)
    policy.actor.load_state_dict(payload["actor"])
    policy.actor.eval()
    return payload, config, policy


def run_episode(policy: SAC, config: Config, seed: int) -> dict:
    env = make_sac_env(config, seed)
    try:
        observation, info = env.reset(seed=seed)
        background = _render_trajectory_background(env)
        local_vertices = _block_shape_vertices(env)
        initial_pose = np.asarray(info["block_pose"], dtype=np.float64)
        world_polygons = [transform_vertices(np.asarray(vertices), initial_pose) for vertices in local_vertices]
        positions = [np.asarray(info["pos_agent"][:2], dtype=np.float64).copy()]
        block_poses = [initial_pose.copy()]
        goal_pose = np.asarray(info["goal_pose"], dtype=np.float64).copy()
        initial_goal_distance = float(info.get("initial_goal_distance", np.nan))
        initial_angle_error = float(info.get("initial_angle_error", np.nan))
        world_size = np.asarray(env.unwrapped.action_space.high[:2], dtype=np.float64)
        pusher_radius = max(
            (float(shape.radius) for shape in env.unwrapped.agent.shapes if hasattr(shape, "radius")),
            default=15.0,
        )
        initial_clearance = pusher_edge_clearance(positions[0], world_polygons, pusher_radius)
        terminated = truncated = False
        total_return = 0.0
        physics_steps = 0
        while not (terminated or truncated):
            action = policy.act(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            physics_steps += int(info.get("action_repeat_steps", 1))
            positions.append(np.asarray(info["pos_agent"][:2], dtype=np.float64).copy())
            block_poses.append(np.asarray(info["block_pose"], dtype=np.float64).copy())

        return {
            "model": "SAC 4-frame MLP",
            "seed": int(seed),
            "success": bool(info.get("episode_end_reward", 0.0) > 0),
            "range": WIDE_RANGE["name"],
            "range_label": "wide block start (30–80 px, 15–60°); workspace pusher",
            "min_distance": WIDE_RANGE["min_distance"],
            "max_distance": WIDE_RANGE["max_distance"],
            "min_angle_degrees": WIDE_RANGE["min_angle"],
            "max_angle_degrees": WIDE_RANGE["max_angle"],
            "initial_goal_distance": initial_goal_distance,
            "initial_angle_error_radians": initial_angle_error,
            "initial_pusher_edge_clearance": initial_clearance,
            "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
            "coverage": float(info.get("coverage", env.unwrapped._get_coverage())),
            "policy_decisions": len(positions) - 1,
            "physics_steps": physics_steps,
            "return": total_return,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "positions": np.asarray(positions),
            "block_poses": np.asarray(block_poses),
            "goal_pose": goal_pose,
            "block_vertices": local_vertices,
            "world_size": world_size,
            "pusher_radius": pusher_radius,
            "background": np.asarray(background),
        }
    finally:
        env.close()


def main() -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    payload, config, policy = load_policy(device)

    selected = None
    for seed in range(SEED_START, SEED_START + SEED_COUNT):
        item = run_episode(policy, config, seed)
        if item["success"] and item["initial_pusher_edge_clearance"] >= MIN_EDGE_CLEARANCE:
            item["range_label"] = (
                "wide block start (30–80 px, 15–60°); pusher starts "
                f"{item['initial_pusher_edge_clearance']:.0f} px clear of block edge"
            )
            selected = item
            break
        if seed < SEED_START + 10:
            print(
                f"seed {seed}: success={item['success']}, "
                f"pusher edge clearance={item['initial_pusher_edge_clearance']:.1f}px",
                flush=True,
            )

    if selected is None:
        raise RuntimeError(
            f"No successful rollout with at least {MIN_EDGE_CLEARANCE:.0f}px pusher-edge "
            f"clearance in seeds {SEED_START}–{SEED_START + SEED_COUNT - 1}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUTPUT_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sac_wide_workspace_success_seed{selected['seed']}"
    arrays_path = cache_dir / f"{stem}.npz"
    np.savez_compressed(
        arrays_path,
        positions=selected["positions"],
        block_poses=selected["block_poses"],
        goal_pose=selected["goal_pose"],
        block_vertices=np.asarray(selected["block_vertices"], dtype=object),
        world_size=selected["world_size"],
        pusher_radius=selected["pusher_radius"],
        background=selected["background"],
    )
    record = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in selected.items()
        if key not in {"positions", "block_poses", "goal_pose", "block_vertices", "world_size", "pusher_radius", "background"}
    }
    record["checkpoint"] = str(CHECKPOINT)
    record["checkpoint_step"] = int(payload["step"])
    record["frame_stack"] = int(config.frame_stack)
    (cache_dir / f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_step": int(payload["step"]),
        "policy": "SAC 4-frame MLP; deterministic action selection",
        "checkpoint_wide_eval": "300/300 held-out wide starts; seeds 70000–70299",
        "wide_start_range": WIDE_RANGE,
        "pusher_start_mode": "workspace",
        "minimum_pusher_edge_clearance_px": MIN_EDGE_CLEARANCE,
        "selected_rollout": record,
        "image": f"{stem}.png",
    }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    readme = (
        "# SAC wide-start success trajectory\n\n"
        "This deterministic rollout uses the 4-frame MLP SAC checkpoint that scored "
        "300/300 on the held-out wide-start evaluation. The pusher starts in workspace mode, "
        f"{selected['initial_pusher_edge_clearance']:.1f} px clear of the block edge.\n\n"
        f"- Checkpoint: `{CHECKPOINT}` (step {payload['step']:,})\n"
        "- Block-goal start range: 30–80 px and 15–60° angle error\n"
        f"- Selected seed: {selected['seed']}\n"
        f"- Outcome: success; coverage {selected['coverage']:.3f}; "
        f"{selected['physics_steps']} physics steps\n"
        f"- Image: [{stem}.png]({stem}.png)\n"
    )
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({
        "cache": str(arrays_path),
        "seed": selected["seed"],
        "success": selected["success"],
        "initial_pusher_edge_clearance_px": selected["initial_pusher_edge_clearance"],
        "block_goal_distance_px": selected["initial_goal_distance"],
        "block_goal_angle_error_degrees": math.degrees(selected["initial_angle_error_radians"]),
        "coverage": selected["coverage"],
        "physics_steps": selected["physics_steps"],
        "checkpoint_step": int(payload["step"]),
    }, indent=2))


if __name__ == "__main__":
    main()
