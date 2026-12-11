"""Evaluate the saved final checkpoint after the scheduled training stop."""

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--watcher-pid", type=int, required=True)
    parser.add_argument("--watcher-created", type=float, required=True)
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--episodes", type=int, default=300)
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    run_dir = args.run_dir.resolve()
    stop_status_path = run_dir / "stop_at_checkpoint_status.json"
    eval_status_path = run_dir / "final_evaluation_status.json"
    output_path = run_dir / "eval_final_wide_unseen_300.json"

    def write_status(state, **extra):
        eval_status_path.write_text(json.dumps({
            "state": state, "seed_start": args.seed, "episodes": args.episodes,
            **extra,
        }, indent=2) + "\n", encoding="utf-8")

    try:
        write_status("waiting_for_training_stop")
        while True:
            try:
                stop_status = json.loads(stop_status_path.read_text(encoding="utf-8-sig"))
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(0.5)
                continue
            state = stop_status.get("state")
            if state == "stopped":
                break
            if state != "waiting":
                raise RuntimeError(f"Training stop did not complete: {stop_status}")
            try:
                watcher = psutil.Process(args.watcher_pid)
                if abs(watcher.create_time() - args.watcher_created) > 0.01:
                    raise RuntimeError("Stop watcher PID was reused")
                if not watcher.is_running():
                    raise RuntimeError("Stop watcher exited before reporting completion")
            except psutil.NoSuchProcess as exc:
                raise RuntimeError("Stop watcher exited before reporting completion") from exc
            time.sleep(2)

        # Load torch only after training and its workers have stopped.
        import numpy as np
        import torch
        from ppo_state_dependent_native_parallel import PPOConfig, SquashedActorCritic, evaluate

        torch.set_num_threads(1)
        device = torch.device("cpu")
        checkpoint_path = run_dir / "latest.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        step = int(checkpoint["step"])
        if step != int(stop_status["checkpoint_step"]) or step < int(stop_status["target_step"]):
            raise RuntimeError("The latest checkpoint does not match the scheduled stop")
        stage = int(checkpoint.get("curriculum_stage", 0))
        if stage != 1:
            raise RuntimeError(f"Expected wide curriculum stage 1, got {stage}")
        saved = checkpoint["config"]
        config_fields = {field.name for field in fields(PPOConfig)}
        config = PPOConfig(**{key: value for key, value in saved.items() if key in config_fields})
        policy = SquashedActorCritic(
            int(np.prod(saved["observation_shape"])), int(np.prod(saved["action_shape"])),
            config.hidden_dim, config.initial_std, config.min_std,
            config.architecture, config.frame_stack,
        ).to(device)
        policy.load_state_dict(checkpoint["actor_critic"])
        policy.eval()
        write_status("evaluating", checkpoint_step=step, curriculum_stage=stage)
        result = evaluate(policy, config, args.seed, args.episodes, device, curriculum_stage=stage)
        result["checkpoint"] = str(checkpoint_path)
        result["checkpoint_step"] = step
        temporary_path = output_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(output_path)
        write_status("complete", checkpoint_step=step, curriculum_stage=stage,
                     successes=result["successes"], success_rate=result["success_rate"],
                     output=str(output_path))
        print(f"Evaluated step {step:,}: {result['successes']}/{result['episodes']} "
              f"({result['success_rate']:.1%})", flush=True)
    except Exception as exc:
        write_status("error", error=str(exc))
        raise


if __name__ == "__main__":
    main()
