"""Render deterministic PPO rollouts from a recorded curriculum evaluation."""

import argparse
import html
import json
import os
from dataclasses import fields
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image, ImageDraw

from ppo_state_dependent_native_parallel import (
    PPOConfig, SquashedActorCritic, curriculum_clearance,
    curriculum_settings, make_env_config,
)
from sac.train_sac import make_sac_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=15)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    if int(checkpoint["step"]) != int(evaluation["checkpoint_step"]):
        raise ValueError("The evaluation and checkpoint steps do not match")
    stage = int(evaluation["curriculum_stage"])
    saved = checkpoint["config"]
    config_fields = {field.name for field in fields(PPOConfig)}
    config = PPOConfig(**{key: value for key, value in saved.items() if key in config_fields})
    if config.frame_stack != 1:
        raise ValueError("This renderer expects the evaluated one-frame policy")
    policy = SquashedActorCritic(
        int(np.prod(saved["observation_shape"])), int(np.prod(saved["action_shape"])),
        config.hidden_dim, config.initial_std, config.min_std,
        config.architecture, config.frame_stack,
    )
    policy.load_state_dict(checkpoint["actor_critic"])
    policy.eval()

    source_records = evaluation["records"]
    if args.count > len(source_records):
        raise ValueError("Requested more samples than available evaluation records")
    # Select evenly across the evaluation, without filtering by outcome.
    indices = np.linspace(0, len(source_records) - 1, args.count, dtype=int)
    selected = [source_records[int(index)] for index in indices]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, expected in enumerate(selected, start=1):
        seed = int(expected["seed"])
        max_distance, max_angle, natural_probability = curriculum_settings(0.0, config, stage)
        env_config = make_env_config(
            config, seed, natural_starts=natural_probability >= 1.0,
            agent_start_clearance=curriculum_clearance(config, stage),
        )
        env_config.max_distance, env_config.max_angle = max_distance, max_angle
        env = make_sac_env(env_config, seed)
        try:
            observation, info = env.reset(seed=seed)
            frames = [Image.fromarray(np.asarray(env.render(), dtype=np.uint8)).convert("RGB")]
            elapsed = 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                with torch.inference_mode():
                    action = policy.act_deterministic(state).squeeze(0).cpu().numpy()
                observation, _, terminated, truncated, info = env.step(action)
                elapsed += int(info.get("action_repeat_steps", 4))
                frames.append(Image.fromarray(np.asarray(env.render(), dtype=np.uint8)).convert("RGB"))
            success = bool(info.get("episode_end_reward", 0.0) > 0)
            if success != bool(expected["success"]):
                raise RuntimeError(f"Seed {seed} did not reproduce its recorded evaluation outcome")
            if elapsed != int(expected["length_physics_steps"]):
                raise RuntimeError(f"Seed {seed} did not reproduce its recorded episode length")
            for frame_index, frame in enumerate(frames):
                frame.thumbnail((384, 384), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(frame)
                draw.rectangle((3, 3, 185, 25), fill=(0, 0, 0))
                draw.text((7, 7), f"Run {index:02d}  |  Seed {seed}", fill="white")
                if frame_index == len(frames) - 1:
                    outcome = "SUCCESS" if success else "TIME LIMIT"
                    draw.rectangle((3, 31, 100, 52), fill=(0, 0, 0))
                    draw.text((7, 34), outcome, fill="white")
            name = f"run_{index:02d}_seed_{seed}.gif"
            frames[0].save(
                args.output_dir / name, save_all=True, append_images=frames[1:],
                duration=140, loop=0, optimize=False,
            )
            records.append({
                "index": index, "seed": seed, "success": success,
                "length_physics_steps": elapsed, "gif": name,
                "final_goal_distance": float(info["object_goal_distance"]),
                "final_angle_error_degrees": float(np.degrees(info["object_goal_angle_error"])),
            })
            print(f"{index}/{args.count}: seed {seed}, {'success' if success else 'failure'}", flush=True)
        finally:
            env.close()

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_step": int(checkpoint["step"]),
        "evaluation": str(args.evaluation.resolve()), "curriculum_stage": stage,
        "selection": "15 evenly spaced records from the full evaluation; no outcome filtering",
        "playback": "One image per policy decision, played at 140 ms per image (accelerated).",
        "records": records,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme = ["# Sample PPO rollouts", "", "15 evenly spaced evaluation seeds; no outcome filtering.",
              "Playback is accelerated. The black overlay shows the seed and outcome.", ""]
    cards = []
    for record in records:
        label = f"Run {record['index']:02d}, seed {record['seed']} — {'success' if record['success'] else 'failure'}"
        readme.append(f"- [{label}]({record['gif']})")
        cards.append(f'<figure><img src="{html.escape(record["gif"], quote=True)}" alt="{html.escape(label, quote=True)}"><figcaption>{html.escape(label)}</figcaption></figure>')
    (args.output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    gallery = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Sample PPO rollouts</title>'
               '<style>body{font-family:system-ui;margin:2rem;color:#222}main{display:grid;'
               'grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}'
               'figure{margin:0}img{width:100%;max-width:384px}figcaption{margin:.3rem 0 1rem}</style>'
               '<h1>15 sample PPO rollouts</h1><p>Wide starts; playback is accelerated.</p><main>'
               + ''.join(cards) + '</main></html>')
    (args.output_dir / "index.html").write_text(gallery, encoding="utf-8")


if __name__ == "__main__":
    main()
