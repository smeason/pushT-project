"""Inspect deterministic commands on previously selected recurrent PPO runs."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from ppo_recurrent_sincos_parallel import Config, ContinuousActorCritic, make_env_config, set_curriculum_stage
from sac.train_sac import make_sac_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if int(checkpoint["step"]) != int(manifest["checkpoint_step"]):
        raise ValueError("Manifest and checkpoint steps differ")
    saved = checkpoint["config"]
    field_names = {field.name for field in fields(Config)}
    config = Config(**{k: v for k, v in saved.items() if k in field_names})
    policy = ContinuousActorCritic(int(np.prod(saved["observation_shape"])), config)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    records = []
    for source in manifest["records"]:
        seed = int(source["seed"])
        env = make_sac_env(make_env_config(config, seed), seed)
        set_curriculum_stage(env, int(manifest["curriculum_stage"]), config)
        try:
            obs, info = env.reset(seed=seed)
            actor_state = policy.initial_state(1, torch.device("cpu"))
            critic_state = policy.initial_state(1, torch.device("cpu"))
            commands, positions = [], [np.asarray(env.unwrapped.agent.position, dtype=float).copy()]
            ended = False
            while not ended:
                state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.inference_mode():
                    action, _, _, _, _, actor_state, critic_state = policy.step(
                        state, actor_state, critic_state, deterministic=True
                    )
                command = action.squeeze(0).cpu().numpy().copy()
                obs, _, terminated, truncated, info = env.step(command)
                commands.append(command)
                positions.append(np.asarray(env.unwrapped.agent.position, dtype=float).copy())
                ended = terminated or truncated
            actions = np.asarray(commands)
            xy = np.asarray(positions)
            success = bool(info.get("episode_end_reward", 0) > 0)
            if success != bool(source["success"]):
                raise RuntimeError(f"Seed {seed} did not reproduce its recorded outcome")
            wall = np.any((xy[-1] <= 30) | (xy[-1] >= 482))
            corner = np.all((xy[-1] <= 30) | (xy[-1] >= 482))
            records.append({
                "seed": seed, "success": success, "decisions": len(actions),
                "initial_pusher_xy": xy[0].tolist(), "final_pusher_xy": xy[-1].tolist(),
                "initial_action": actions[0].tolist(), "final_action": actions[-1].tolist(),
                "mean_action": actions.mean(axis=0).tolist(),
                "action_component_saturation_fraction": float(np.mean(np.abs(actions) >= 0.95)),
                "final_near_wall": bool(wall), "final_near_corner": bool(corner),
            })
        finally:
            env.close()
    failures = [r for r in records if not r["success"]]
    summary = {
        "checkpoint_step": int(checkpoint["step"]), "episodes": len(records),
        "failures": len(failures),
        "failures_near_wall": sum(r["final_near_wall"] for r in failures),
        "failures_near_corner": sum(r["final_near_corner"] for r in failures),
        "mean_initial_action": np.mean([r["initial_action"] for r in failures], axis=0).tolist(),
        "mean_final_action": np.mean([r["final_action"] for r in failures], axis=0).tolist(),
        "failure_action_component_saturation_fraction": float(np.mean([
            r["action_component_saturation_fraction"] for r in failures
        ])),
        "records": records,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
