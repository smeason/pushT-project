"""Create per-policy trajectories and matched SAC-1-frame/PPO overlays.

The script uses the 15 seeds in the PPO sample-rollout manifest. It writes
one trajectory PNG per seed for SAC 1-frame MLP, SAC 4-frame MLP, and PPO,
plus 15 images overlaying SAC 1-frame MLP with PPO on the same reset. Each
image and the CSV summary report actual physics steps, including partial
action repeats and excluding the visual-only initial action.

Run from any directory with:

    python pushT/sac/generate_policy_trajectory_comparison.py
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PUSHT_ROOT = WORKSPACE_ROOT / "pushT"
PPO_CODE = PUSHT_ROOT / "ppo"
sys.path.insert(0, str(PUSHT_ROOT))
sys.path.insert(0, str(PPO_CODE))

from ppo_state_dependent_native_parallel import (  # noqa: E402
    DeterministicPolicyAdapter,
    PPOConfig,
    SquashedActorCritic,
    curriculum_clearance,
    curriculum_settings,
    make_env_config,
)
from sac.train_sac import (  # noqa: E402
    Config as SACConfig,
    SAC,
    _block_shape_vertices,
    _render_trajectory_background,
    make_sac_env,
    save_policy_trajectory_image,
)


SAC_RUNS = WORKSPACE_ROOT / "archive" / "experiments" / "sac"
PPO_RUN = WORKSPACE_ROOT / "archive" / "experiments" / "ppo" / "ppo_10m_state_sincos_6env_cpu_h300_seed301"
PPO_SAMPLE_DIR = PPO_RUN / "sample_rollouts_15"
PPO_CHECKPOINT = PPO_RUN / "latest.pt"
PPO_EVALUATION = PPO_RUN / "eval_final_wide_unseen_300.json"
DEFAULT_OUTPUT = SAC_RUNS / "sac_policy_trajectory_comparison_15"
SNAPSHOT_INTERVAL = 10
WIDE = {
    "min_distance": 30.0,
    "max_distance": 80.0,
    "min_angle": 15.0,
    "max_angle": 60.0,
    "agent_start_clearance": 10.0,
    "max_episode_steps": 300,
}
COLORS = {
    "sac": (0, 114, 178),
    "ppo": (213, 94, 0),
    "goal": (60, 128, 86),
}


class LoadedPolicy:
    def __init__(self, key, label, agent, config, checkpoint_step):
        self.key = key
        self.label = label
        self.agent = agent
        self.config = config
        self.checkpoint_step = int(checkpoint_step)


def load_seeds(sample_dir: Path) -> list[int]:
    manifest_path = sample_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PPO sample manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seeds = [int(record["seed"]) for record in manifest["records"]]
    if len(seeds) != 15 or len(set(seeds)) != 15:
        raise ValueError(f"Expected 15 unique PPO sample seeds; found {len(seeds)}")
    return seeds


def wide_sac_config(saved: dict) -> SACConfig:
    fields_by_name = {field.name for field in fields(SACConfig)}
    config = SACConfig(**{key: value for key, value in saved.items() if key in fields_by_name})
    config.min_distance = WIDE["min_distance"]
    config.max_distance = WIDE["max_distance"]
    config.min_angle = WIDE["min_angle"]
    config.max_angle = WIDE["max_angle"]
    config.agent_start_mode = "block_perimeter"
    config.agent_start_clearance = WIDE["agent_start_clearance"]
    config.max_episode_steps = WIDE["max_episode_steps"]
    config.block_stall_window = 0
    config.natural_starts = False
    config.curriculum = False
    config.success_gated_curriculum = False
    return config


def load_sac_policy(key: str, label: str, checkpoint_path: Path, device: torch.device) -> LoadedPolicy:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAC checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    saved = checkpoint["config"]
    config = wide_sac_config(saved)
    pixel = config.observation == "pixels"
    saved_shape = tuple(saved["observation_shape"])
    network_shape = (config.frame_stack * 3, 64, 64) if pixel else saved_shape
    agent = SAC(network_shape, pixel, config, device)
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.actor.eval()
    return LoadedPolicy(key, label, agent, config, checkpoint.get("step", 0))


def load_ppo_policy(checkpoint_path: Path, evaluation_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"PPO checkpoint not found: {checkpoint_path}")
    if not evaluation_path.is_file():
        raise FileNotFoundError(f"PPO evaluation not found: {evaluation_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if int(checkpoint["step"]) != int(evaluation["checkpoint_step"]):
        raise ValueError("PPO checkpoint and final evaluation use different steps")

    saved = checkpoint["config"]
    ppo_fields = {field.name for field in fields(PPOConfig)}
    ppo_config = PPOConfig(**{key: value for key, value in saved.items() if key in ppo_fields})
    if ppo_config.frame_stack != 1:
        raise ValueError("The selected PPO checkpoint is expected to use one frame")
    policy = SquashedActorCritic(
        int(np.prod(saved["observation_shape"])),
        int(np.prod(saved["action_shape"])),
        ppo_config.hidden_dim,
        ppo_config.initial_std,
        ppo_config.min_std,
        ppo_config.architecture,
        ppo_config.frame_stack,
    ).to(device)
    policy.load_state_dict(checkpoint["actor_critic"])
    policy.eval()
    adapter = DeterministicPolicyAdapter(policy, device)

    stage = int(evaluation["curriculum_stage"])
    max_distance, max_angle, natural_probability = curriculum_settings(0.0, ppo_config, stage)
    env_config = make_env_config(
        ppo_config,
        ppo_config.seed,
        natural_starts=natural_probability >= 1.0,
        agent_start_clearance=curriculum_clearance(ppo_config, stage),
    )
    env_config.min_distance = WIDE["min_distance"]
    env_config.max_distance = max_distance
    env_config.min_angle = WIDE["min_angle"]
    env_config.max_angle = max_angle
    env_config.agent_start_mode = "block_perimeter"
    env_config.agent_start_clearance = WIDE["agent_start_clearance"]
    env_config.max_episode_steps = WIDE["max_episode_steps"]
    env_config.block_stall_window = 0
    env_config.natural_starts = False
    env_config.curriculum = False
    return adapter, env_config, checkpoint, evaluation


def load_sac_configured_env(config: SACConfig) -> SACConfig:
    # Return a copy so each run is constructed with identical wide reset bounds.
    config.min_distance = WIDE["min_distance"]
    config.max_distance = WIDE["max_distance"]
    config.min_angle = WIDE["min_angle"]
    config.max_angle = WIDE["max_angle"]
    config.agent_start_mode = "block_perimeter"
    config.agent_start_clearance = WIDE["agent_start_clearance"]
    config.max_episode_steps = WIDE["max_episode_steps"]
    config.block_stall_window = 0
    config.natural_starts = False
    config.curriculum = False
    return config


@torch.no_grad()
def collect_trajectory(policy: LoadedPolicy, seed: int, image_path: Path) -> dict:
    """Collect and save one deterministic rollout, counting actual physics steps."""
    config = load_sac_configured_env(policy.config)
    env = make_sac_env(config, seed)
    try:
        observation, _ = env.reset(seed=seed)

        # Match the existing SAC trajectory helper: a visual-only zero action
        # establishes the start position and is excluded from rollout length.
        observation, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        background = _render_trajectory_background(env)
        positions = [np.asarray(info["pos_agent"][:2], dtype=np.float64).copy()]
        block_poses = [np.asarray(info["block_pose"], dtype=np.float64).copy()]
        goal_pose = np.asarray(info["goal_pose"], dtype=np.float64).copy()
        block_vertices = _block_shape_vertices(env)
        world_size = np.asarray(env.unwrapped.action_space.high[:2], dtype=np.float64)
        pusher_radius = max(
            (
                float(shape.radius)
                for shape in env.unwrapped.agent.shapes
                if hasattr(shape, "radius")
            ),
            default=15.0,
        )
        total_return = 0.0
        policy_decisions = 0
        physics_steps = 0
        while not (terminated or truncated):
            action = policy.agent.act(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            physics_steps += int(info.get("action_repeat_steps", 4))
            positions.append(np.asarray(info["pos_agent"][:2], dtype=np.float64).copy())
            block_poses.append(np.asarray(info["block_pose"], dtype=np.float64).copy())
            policy_decisions += 1

        success = bool(info.get("episode_end_reward", 0.0) > 0)
        save_policy_trajectory_image(
            image_path,
            background,
            positions,
            block_poses,
            block_vertices,
            goal_pose,
            world_size,
            pusher_radius,
            policy.checkpoint_step,
            seed,
            success,
            SNAPSHOT_INTERVAL,
            rollout_length=physics_steps,
            rollout_unit="physics steps",
        )
        return {
            "seed": seed,
            "success": success,
            "return": total_return,
            "physics_steps": physics_steps,
            "policy_decisions": policy_decisions,
            "image": image_path.name,
            "positions": np.asarray(positions, dtype=np.float64),
            "block_poses": np.asarray(block_poses, dtype=np.float64),
            "goal_pose": goal_pose,
            "block_vertices": block_vertices,
            "world_size": world_size,
            "pusher_radius": pusher_radius,
            "background": background,
        }
    finally:
        env.close()


def assert_same_reset(trajectories: list[dict], seed: int) -> None:
    reference = trajectories[0]
    for trajectory in trajectories[1:]:
        checks = (
            ("pusher start", reference["positions"][0], trajectory["positions"][0]),
            ("block start", reference["block_poses"][0], trajectory["block_poses"][0]),
            ("goal pose", reference["goal_pose"], trajectory["goal_pose"]),
        )
        for label, first, other in checks:
            if not np.allclose(first, other, atol=1e-3, rtol=0):
                raise RuntimeError(f"Seed {seed} has different {label} across policies")


def load_font(size: int, bold: bool = False):
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    for root in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path(".")):
        try:
            return ImageFont.truetype(str(root / font_name), size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def transform_vertices(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, angle = pose
    cosine, sine = np.cos(angle), np.sin(angle)
    local_x, local_y = vertices[:, 0], vertices[:, 1]
    return np.column_stack((
        cosine * local_x - sine * local_y + x,
        sine * local_x + cosine * local_y + y,
    ))


def draw_dashed_path(draw, points, fill, width, dash=12, gap=8):
    for start, end in zip(points, points[1:]):
        x0, y0 = start
        x1, y1 = end
        dx, dy = x1 - x0, y1 - y0
        length = float(np.hypot(dx, dy))
        if length <= 0:
            continue
        position = 0.0
        while position < length:
            stop = min(position + dash, length)
            first = (
                int(round(x0 + dx * position / length)),
                int(round(y0 + dy * position / length)),
            )
            last = (
                int(round(x0 + dx * stop / length)),
                int(round(y0 + dy * stop / length)),
            )
            draw.line((first, last), fill=fill, width=width)
            position += dash + gap


def save_matched_overlay(path: Path, sac: dict, ppo: dict, seed: int) -> None:
    board_width = 1024
    world_width, world_height = sac["world_size"]
    board_height = max(1, int(round(board_width * world_height / world_width)))
    header_height, footer_height = 88, 66
    board_top = header_height
    canvas = Image.new(
        "RGB", (board_width, header_height + board_height + footer_height),
        (250, 251, 253),
    )
    background = Image.fromarray(np.asarray(sac["background"], dtype=np.uint8)).convert("RGB")
    background = background.resize((board_width, board_height), Image.Resampling.LANCZOS)
    canvas.paste(background, (0, board_top))
    scale_x = board_width / float(world_width)
    scale_y = board_height / float(world_height)

    def to_pixel(point):
        x, y = point
        return int(round(float(x) * scale_x)), int(round(board_top + float(y) * scale_y))

    draw = ImageDraw.Draw(canvas, "RGBA")
    title_font = load_font(22, bold=True)
    subtitle_font = load_font(17)
    legend_font = load_font(16)
    sac_status = "success" if sac["success"] else "failure"
    ppo_status = "success" if ppo["success"] else "failure"
    draw.text(
        (22, 9),
        f"Seed {seed} | SAC 1-frame: {sac['physics_steps']} physics steps ({sac_status}) | "
        f"PPO: {ppo['physics_steps']} physics steps ({ppo_status})",
        fill=(28, 38, 52, 255),
        font=title_font,
    )
    draw.text(
        (22, 47),
        "Same wide-start reset; lengths include actual physics frames per action",
        fill=(78, 88, 101, 255),
        font=subtitle_font,
    )

    methods = ((sac, COLORS["sac"]), (ppo, COLORS["ppo"]))
    pose_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    pose_draw = ImageDraw.Draw(pose_layer, "RGBA")
    for trajectory, color in methods:
        block_poses = trajectory["block_poses"]
        snapshot_indices = list(range(0, len(block_poses), SNAPSHOT_INTERVAL))
        final_index = len(block_poses) - 1
        if final_index not in snapshot_indices:
            snapshot_indices.append(final_index)
        for index in snapshot_indices:
            pose = block_poses[index]
            for local_vertices in trajectory["block_vertices"]:
                vertices = transform_vertices(local_vertices, pose)
                pixels = [to_pixel(point) for point in vertices]
                if len(pixels) >= 3:
                    pose_draw.polygon(pixels, fill=(*color, 30))
                    pose_draw.line(pixels + [pixels[0]], fill=(*color, 105), width=3, joint="curve")
    canvas = Image.alpha_composite(canvas.convert("RGBA"), pose_layer)
    draw = ImageDraw.Draw(canvas, "RGBA")

    for local_vertices in sac["block_vertices"]:
        goal_vertices = transform_vertices(local_vertices, sac["goal_pose"])
        pixels = [to_pixel(point) for point in goal_vertices]
        if len(pixels) >= 3:
            draw.line(pixels + [pixels[0]], fill=(*COLORS["goal"], 255), width=4, joint="curve")

    for trajectory, color in methods:
        pusher_points = [to_pixel(point) for point in trajectory["positions"]]
        block_points = [to_pixel(point) for point in trajectory["block_poses"][:, :2]]
        if len(block_points) > 1:
            draw_dashed_path(draw, block_points, (*color, 200), width=6)
        if len(pusher_points) > 1:
            draw.line(pusher_points, fill=(*color, 255), width=3, joint="curve")
            for x, y in pusher_points[::5]:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(*color, 255))
        for point in trajectory["block_poses"][[0, -1], :2]:
            x, y = to_pixel(point)
            radius = 7
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(*color, 235), outline=(255, 255, 255, 255), width=2,
            )
        x, y = pusher_points[-1]
        radius_x = max(4, int(round(trajectory["pusher_radius"] * scale_x)))
        radius_y = max(4, int(round(trajectory["pusher_radius"] * scale_y)))
        draw.ellipse(
            (x - radius_x, y - radius_y, x + radius_x, y + radius_y),
            fill=(*color, 125), outline=(*color, 255), width=4,
        )

    # The initial pusher/block starts coincide by construction; mark them once.
    sx, sy = to_pixel(sac["positions"][0])
    draw.ellipse((sx - 9, sy - 9, sx + 9, sy + 9), fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=3)

    legend_y = board_top + board_height + 17
    draw.line((28, legend_y + 8, 66, legend_y + 8), fill=(*COLORS["sac"], 255), width=4)
    draw.text((76, legend_y - 2), "SAC 1-frame path", fill=(40, 48, 58, 255), font=legend_font)
    draw.line((310, legend_y + 8, 348, legend_y + 8), fill=(*COLORS["ppo"], 255), width=4)
    draw.text((358, legend_y - 2), "PPO path", fill=(40, 48, 58, 255), font=legend_font)
    draw.line((510, legend_y + 8, 548, legend_y + 8), fill=(*COLORS["goal"], 255), width=4)
    draw.text((558, legend_y - 2), "Goal outline", fill=(40, 48, 58, 255), font=legend_font)
    draw_dashed_path(
        draw,
        [(725, legend_y + 8), (763, legend_y + 8)],
        (*COLORS["sac"], 200),
        width=5,
        dash=8,
        gap=5,
    )
    draw.text((773, legend_y - 2), "Dashed: block-center path", fill=(40, 48, 58, 255), font=legend_font)

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(path)


def summarize(records: list[dict]) -> dict:
    successes = [record for record in records if record["success"]]
    return {
        "episodes": len(records),
        "successes": len(successes),
        "success_rate": len(successes) / max(1, len(records)),
        "mean_success_physics_steps": (
            float(np.mean([record["physics_steps"] for record in successes]))
            if successes else None
        ),
        "mean_all_physics_steps": float(np.mean([record["physics_steps"] for record in records])),
        "records": records,
    }


def write_gallery(output_dir: Path, seeds: list[int], model_info: dict, comparisons: list[dict]) -> None:
    rows = []
    for index, seed in enumerate(seeds, start=1):
        filename = f"matched_seed_{seed}.png"
        rows.append(
            f"<figure><img src=\"sac1_vs_ppo/{filename}\" alt=\"Matched trajectories for seed {seed}\">"
            f"<figcaption>Seed {seed}: SAC 1-frame {comparisons[index - 1]['sac_physics_steps']} physics steps; "
            f"PPO {comparisons[index - 1]['ppo_physics_steps']} physics steps</figcaption></figure>"
        )
    links = "".join(
        f"<li><a href=\"{key}/README.md\">{html.escape(info['label'])} individual trajectories</a></li>"
        for key, info in model_info.items()
    )
    html_doc = (
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Matched SAC/PPO trajectories</title>"
        "<style>body{font-family:system-ui;margin:2rem;color:#222}main{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1rem}figure{margin:0}"
        "img{width:100%;height:auto}figcaption{margin:.3rem 0 1rem}</style>"
        "<h1>Matched SAC/PPO trajectory comparisons</h1>"
        "<p>15 identical wide-start reset seeds. Rollout length is in physics steps.</p>"
        f"<ul>{links}</ul><main>{''.join(rows)}</main></html>"
    )
    (output_dir / "index.html").write_text(html_doc, encoding="utf-8")

    lines = [
        "# Matched SAC/PPO trajectories",
        "",
        "Per-policy paths and 15 paired SAC 1-frame/PPO overlays, all on the same wide-start reset seeds.",
        "Rollout length is reported in actual physics steps, including partial action repeats.",
        "",
        "## Mean successful rollout length",
        "",
    ]
    for key, info in model_info.items():
        summary = info["summary"]
        mean = summary["mean_success_physics_steps"]
        mean_text = "n/a" if mean is None else f"{mean:.1f} physics steps"
        lines.append(
            f"- [{info['label']} individual images]({key}/README.md): "
            f"{summary['successes']}/{summary['episodes']} successes; mean {mean_text}."
        )
    lines.extend(("", "## Paired SAC 1-frame and PPO images", ""))
    for comparison in comparisons:
        lines.append(
            f"- [Seed {comparison['seed']}]"
            f"(sac1_vs_ppo/matched_seed_{comparison['seed']}.png): "
            f"SAC {comparison['sac_physics_steps']} physics steps; "
            f"PPO {comparison['ppo_physics_steps']} physics steps."
        )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-samples", type=Path, default=PPO_SAMPLE_DIR)
    parser.add_argument("--ppo-checkpoint", type=Path, default=PPO_CHECKPOINT)
    parser.add_argument("--ppo-evaluation", type=Path, default=PPO_EVALUATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace outputs in the selected output directory.",
    )
    parser.add_argument(
        "--sac-1frame-checkpoint",
        type=Path,
        default=SAC_RUNS / "sac_mlp_stack1_narrow_wide_h300_seed301_eval10k_h150_s100" / "final.pt",
    )
    parser.add_argument(
        "--sac-4frame-checkpoint",
        type=Path,
        default=SAC_RUNS / "sac_mlp_stack4_narrow_wide_h300_seed301_eval10k_h150_s100" / "final.pt",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory already has files: {output_dir}")

    torch.set_num_threads(1)
    device = torch.device("cpu")
    seeds = load_seeds(args.ppo_samples)
    seed_manifest = json.loads((args.ppo_samples / "manifest.json").read_text(encoding="utf-8"))
    seed_order = [int(record["seed"]) for record in seed_manifest["records"]]

    policies = [
        load_sac_policy(
            "sac_1frame_mlp", "SAC 1-frame MLP", args.sac_1frame_checkpoint, device
        ),
        load_sac_policy(
            "sac_4frame_mlp", "SAC 4-frame MLP", args.sac_4frame_checkpoint, device
        ),
    ]
    ppo_agent, ppo_env_config, ppo_checkpoint, ppo_evaluation = load_ppo_policy(
        args.ppo_checkpoint, args.ppo_evaluation, device
    )
    eval_records = {int(record["seed"]): record for record in ppo_evaluation["records"]}
    if any(seed not in eval_records for seed in seeds):
        raise ValueError("One or more sample seeds are missing from the PPO final evaluation")
    policies.append(
        LoadedPolicy(
            "ppo", "PPO", ppo_agent, ppo_env_config, int(ppo_checkpoint.get("step", 0))
        )
    )

    checkpoint_paths = {
        "sac_1frame_mlp": args.sac_1frame_checkpoint,
        "sac_4frame_mlp": args.sac_4frame_checkpoint,
        "ppo": args.ppo_checkpoint,
    }

    output_dirs = {policy.key: output_dir / policy.key for policy in policies}
    compare_dir = output_dir / "sac1_vs_ppo"
    for directory in (*output_dirs.values(), compare_dir):
        directory.mkdir(parents=True, exist_ok=True)

    model_records: dict[str, list[dict]] = {policy.key: [] for policy in policies}
    model_info = {
        policy.key: {
            "label": policy.label,
            "checkpoint": str(checkpoint_paths[policy.key].resolve()),
            "checkpoint_step": policy.checkpoint_step,
        }
        for policy in policies
    }
    comparisons: list[dict] = []

    for index, seed in enumerate(seeds, start=1):
        trajectories = {}
        for policy in policies:
            image_path = output_dirs[policy.key] / f"run_{index:02d}_seed_{seed}.png"
            trajectory = collect_trajectory(policy, seed, image_path)
            trajectories[policy.key] = trajectory
            model_records[policy.key].append(
                {
                    "index": index,
                    "seed": seed,
                    "success": trajectory["success"],
                    "return": trajectory["return"],
                    "physics_steps": trajectory["physics_steps"],
                    "policy_decisions": trajectory["policy_decisions"],
                    "image": image_path.name,
                }
            )
            print(
                f"{policy.label}: seed {seed}, "
                f"{'success' if trajectory['success'] else 'failure'}, "
                f"{trajectory['physics_steps']} physics steps",
                flush=True,
            )

        assert_same_reset(list(trajectories.values()), seed)
        ppo_record = eval_records[seed]
        if (
            trajectories["ppo"]["success"] != bool(ppo_record["success"])
            or trajectories["ppo"]["physics_steps"] != int(ppo_record["length_physics_steps"])
        ):
            print(
                f"Warning: PPO replay for seed {seed} differs from the stored evaluation "
                "outcome or length.",
                flush=True,
            )

        comparison_path = compare_dir / f"matched_seed_{seed}.png"
        save_matched_overlay(
            comparison_path,
            trajectories["sac_1frame_mlp"],
            trajectories["ppo"],
            seed,
        )
        comparisons.append(
            {
                "seed": seed,
                "image": comparison_path.name,
                "sac_success": trajectories["sac_1frame_mlp"]["success"],
                "sac_physics_steps": trajectories["sac_1frame_mlp"]["physics_steps"],
                "ppo_success": trajectories["ppo"]["success"],
                "ppo_physics_steps": trajectories["ppo"]["physics_steps"],
            }
        )

    for policy in policies:
        summary = summarize(model_records[policy.key])
        model_info[policy.key]["summary"] = summary
        manifest = {
            "policy": policy.label,
            "checkpoint": model_info[policy.key]["checkpoint"],
            "checkpoint_step": policy.checkpoint_step,
            "sample_seed_manifest": str((args.ppo_samples / "manifest.json").resolve()),
            "start_distribution": WIDE,
            "rollout_length_unit": "physics steps summed from action_repeat_steps; excludes initial visual-only zero command",
            **summary,
        }
        (output_dirs[policy.key] / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        lines = [
            f"# {policy.label} trajectories",
            "",
            "One image per PPO sample-rollout seed, on the same wide-start resets.",
            "Lengths count actual physics steps, including partial action repeats.",
            f"Successes: {summary['successes']}/{summary['episodes']}.",
            "",
        ]
        for record in model_records[policy.key]:
            outcome = "success" if record["success"] else "failure"
            lines.append(
                f"- [Seed {record['seed']}: {record['physics_steps']} physics steps, {outcome}]"
                f"({record['image']})"
            )
        (output_dirs[policy.key] / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (compare_dir / "manifest.json").write_text(
        json.dumps(comparisons, indent=2) + "\n", encoding="utf-8"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "policy", "checkpoint_step", "successes", "episodes", "success_rate",
                "mean_success_physics_steps", "mean_all_physics_steps", "checkpoint",
            ),
        )
        writer.writeheader()
        for policy in policies:
            summary = model_info[policy.key]["summary"]
            writer.writerow(
                {
                    "policy": policy.label,
                    "checkpoint_step": policy.checkpoint_step,
                    "successes": summary["successes"],
                    "episodes": summary["episodes"],
                    "success_rate": summary["success_rate"],
                    "mean_success_physics_steps": summary["mean_success_physics_steps"],
                    "mean_all_physics_steps": summary["mean_all_physics_steps"],
                    "checkpoint": model_info[policy.key]["checkpoint"],
                }
            )
    (output_dir / "comparisons.json").write_text(
        json.dumps(comparisons, indent=2) + "\n", encoding="utf-8"
    )
    write_gallery(output_dir, seed_order, model_info, comparisons)

    print("\nMean successful rollout physics steps:")
    for policy in policies:
        summary = model_info[policy.key]["summary"]
        mean = summary["mean_success_physics_steps"]
        print(
            f"{policy.label}: {summary['successes']}/{summary['episodes']} successes; "
            f"mean={'n/a' if mean is None else f'{mean:.1f}'} physics steps"
        )
    print(f"Saved trajectories and comparisons to {output_dir}")


if __name__ == "__main__":
    main()
