"""Checkpointed, reproducible recurrent PPO training runs for PushT."""

import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import argparse
import csv
import copy
import ctypes
import faulthandler
import json
import sys
import time
import os
from datetime import datetime

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch

from env_setup import DistanceCurriculumAndRewardWrapper, make_env
from evaluate_lstm import evaluate_model
from param import params
from ppo_lstm import PPO


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def parameter_dict(hp):
    defaults = {
        key: value for key, value in vars(type(hp)).items()
        if not key.startswith("_") and not callable(value)
    }
    # Most hyperparameters are class defaults, while CLI overrides become
    # instance attributes. Preserve both so a saved run describes what ran.
    return {**defaults, **vars(hp)}


def curriculum_settings(hp, stage):
    wide_distance = float(getattr(hp, "curriculum_wide_max_distance", hp.initial_max_dist))
    wide_angle = float(getattr(hp, "curriculum_wide_max_angle", hp.initial_max_angle))
    if stage <= 0:
        return min(wide_distance, 50.0), min(wide_angle, 30.0), 0.0, hp.agent_start_clearance
    if stage == 1:
        return wide_distance, wide_angle, 0.0, max(hp.agent_start_clearance, hp.wide_start_clearance)
    return wide_distance, wide_angle, 1.0, max(hp.agent_start_clearance, hp.native_start_clearance)


def apply_curriculum_stage(env, hp, stage):
    max_distance, max_angle, natural_probability, clearance = curriculum_settings(hp, stage)
    hp.initial_max_dist = max_distance
    hp.initial_max_angle = max_angle
    hp.natural_starts = natural_probability >= 1.0
    hp.agent_start_clearance = clearance
    reset_wrapper = env
    while reset_wrapper is not None and not isinstance(
        reset_wrapper, DistanceCurriculumAndRewardWrapper
    ):
        reset_wrapper = getattr(reset_wrapper, "env", None)
    if reset_wrapper is None:
        raise RuntimeError("LSTM training environment is missing its reset wrapper")
    reset_wrapper.max_distance = max_distance
    reset_wrapper.max_angle = np.deg2rad(max_angle)
    reset_wrapper.agent_start_clearance = clearance
    reset_wrapper.set_natural_start_probability(natural_probability)
    return max_distance, max_angle, natural_probability, clearance


def write_checkpoint(path, model, optimizer, iteration, best_success, hp, device):
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "iteration": iteration,
        "best_success_rate": best_success,
        "curriculum_stage": int(getattr(hp, "curriculum_stage", 0)),
        "policy_state": model.policy_old.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "joint_action_space": bool(hp.joint_action_space),
        "hyperparameters": parameter_dict(hp),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "device": str(device),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=76)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Complete episodes collected per PPO update")
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--frame-stack", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--reward-mode", choices=("legacy", "progress"), default="progress")
    parser.add_argument(
        "--observation-mode",
        choices=("world", "world_v1", "goal_relative", "goal_relative_v1"),
        default="goal_relative",
    )
    parser.add_argument("--approach-weight", type=float, default=0.5)
    parser.add_argument("--goal-progress-weight", type=float, default=None)
    parser.add_argument("--angle-progress-weight", type=float, default=None)
    parser.add_argument("--success-bonus", type=float, default=20.0)
    parser.add_argument("--time-penalty", type=float, default=-0.02)
    parser.add_argument("--fixed-contact-bonus", action="store_true",
                        help="Hold contact bonus at its initial value to match the native PPO/SAC reward")
    parser.add_argument("--contact-bonus", type=float, default=0.1,
                        help="Initial contact event bonus; held fixed when --fixed-contact-bonus is set")
    parser.add_argument("--agent-object-proximity-weight", type=float, default=0.0,
                        help="Dense weight for (1 - pusher-block distance / 512); 0 disables")
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--block-shape", choices=("t", "square", "rectangle", "polygon"), default=None)
    parser.add_argument("--agent-start-mode", choices=("workspace", "block_perimeter"), default="workspace")
    parser.add_argument("--agent-start-clearance", type=float, default=5.0)
    parser.add_argument("--success-gated-curriculum", action="store_true")
    parser.add_argument("--wide-start-clearance", type=float, default=10.0)
    parser.add_argument("--native-start-clearance", type=float, default=15.0)
    parser.add_argument("--stage-success-threshold", type=float, default=0.70)
    parser.add_argument("--action-bins", type=int, default=None)
    parser.add_argument("--joint-action-space", action="store_true",
                        help="Use one categorical distribution over paired 2D actions")
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--critic-lr", type=float, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--entropy-min", type=float, default=None)
    parser.add_argument("--reference-kl", type=float, default=0.0)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--evaluate-every", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.update_epochs is not None and args.update_epochs < 1:
        raise ValueError("update-epochs must be positive")
    if args.frame_stack is not None and args.frame_stack < 1:
        raise ValueError("frame-stack must be positive")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        raise ValueError("max-episode-steps must be positive")
    if args.hidden_dim is not None and args.hidden_dim < 1:
        raise ValueError("hidden-dim must be positive")
    if args.agent_start_clearance < 0 or not np.isfinite(args.agent_start_clearance):
        raise ValueError("agent-start-clearance must be non-negative and finite")
    if args.contact_bonus < 0 or not np.isfinite(args.contact_bonus):
        raise ValueError("contact-bonus must be non-negative and finite")
    if args.agent_object_proximity_weight < 0 or not np.isfinite(args.agent_object_proximity_weight):
        raise ValueError("agent-object-proximity-weight must be non-negative and finite")
    if not 0 <= args.stage_success_threshold <= 1:
        raise ValueError("stage-success-threshold must be between 0 and 1")

    hp = params()
    hp.seed = args.seed
    hp.max_ppo_steps = args.steps
    if args.batch_size is not None:
        hp.batch_size = args.batch_size
    if args.update_epochs is not None:
        hp.update_epochs = args.update_epochs
    if args.frame_stack is not None:
        hp.frame_stack_size = args.frame_stack
    if args.max_episode_steps is not None:
        hp.max_episode_len = args.max_episode_steps
    if args.hidden_dim is not None:
        hp.lstm_hidden_dim = args.hidden_dim
    hp.agent_start_mode = args.agent_start_mode
    hp.agent_start_clearance = args.agent_start_clearance
    hp.success_gated_curriculum = args.success_gated_curriculum
    hp.wide_start_clearance = args.wide_start_clearance
    hp.native_start_clearance = args.native_start_clearance
    hp.stage_success_threshold = args.stage_success_threshold
    hp.joint_action_space = args.joint_action_space
    hp.reward_mode = args.reward_mode
    hp.observation_mode = args.observation_mode
    hp.agent_approach_progress_weight = args.approach_weight
    if args.goal_progress_weight is not None:
        hp.object_goal_progress_weight = args.goal_progress_weight
    if args.angle_progress_weight is not None:
        hp.angle_progress_weight = args.angle_progress_weight
    hp.success_bonus = args.success_bonus
    hp.time_penalty = args.time_penalty
    hp.fixed_contact_bonus = args.fixed_contact_bonus
    hp.initial_contact_bonus = args.contact_bonus
    hp.agent_object_proximity_weight = args.agent_object_proximity_weight
    if args.fixed_contact_bonus:
        hp.final_contact_bonus = args.contact_bonus
    if args.min_distance is not None:
        hp.initial_min_dist = args.min_distance
    if args.max_distance is not None:
        hp.initial_max_dist = args.max_distance
    if args.min_angle is not None:
        hp.initial_min_angle = args.min_angle
    if args.max_angle is not None:
        hp.initial_max_angle = args.max_angle
    if args.block_shape is not None:
        hp.block_shape = args.block_shape
    hp.curriculum_wide_max_distance = hp.initial_max_dist
    hp.curriculum_wide_max_angle = hp.initial_max_angle
    hp.use_frame_stack = args.frame_stack is not None
    hp.agent_start_clearance = args.agent_start_clearance
    if args.action_bins is not None:
        if args.action_bins < 3:
            raise ValueError("action-bins must be at least 3")
        hp.action_bins = args.action_bins
    if args.actor_lr is not None:
        hp.lr_actor = args.actor_lr
    if args.critic_lr is not None:
        hp.lr_critic = args.critic_lr
    if args.entropy_coef is not None:
        hp.entropy_coefficient = args.entropy_coef
    if args.entropy_min is not None:
        hp.entropy_coefficient_min = args.entropy_min
    curriculum_stage = 0
    hp.curriculum_stage = curriculum_stage
    if hp.success_gated_curriculum:
        initial_distance, initial_angle, _, initial_clearance = curriculum_settings(
            hp, curriculum_stage
        )
        hp.initial_max_dist = initial_distance
        hp.initial_max_angle = initial_angle
        hp.agent_start_clearance = initial_clearance
        hp.natural_starts = False
    device = torch.device(args.device)

    run_dir = args.run_dir
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(__file__).resolve().parent / "experiments" / f"lstm_{stamp}"
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({**parameter_dict(hp), "seed": args.seed,
                    "steps": args.steps, "device": str(device),
                    "reference_kl": args.reference_kl}, indent=2) + "\n",
        encoding="utf-8",
    )
    log_file = (run_dir / "train.log").open("a", encoding="utf-8", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env = make_env(
        hp,
        seed=hp.seed,
        action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len,
        discount_gamma=hp.discount_gamma,
        action_smoothness_wrapper=True,
        framestack_obs_wrapper=hp.use_frame_stack,
        natural_starts=hp.natural_starts,
        agent_start_mode=hp.agent_start_mode,
        agent_start_clearance=hp.agent_start_clearance,
        block_shape=hp.block_shape,
    )()
    if hp.success_gated_curriculum:
        apply_curriculum_stage(env, hp, curriculum_stage)
    try:
        model = PPO(env, hp=hp, seed=hp.seed, discrete_actions=True, sequence_minibatch_size=8)
        model.policy.to(device)
        model.policy_old.to(device)
        model.optimizer = model.policy.optimizer
        model.policy_old.load_state_dict(model.policy.state_dict())

        first_iteration = 0
        best_success = -1.0
        if args.resume is not None:
            payload = torch.load(args.resume, map_location=device, weights_only=False)
            saved_policy = payload["policy_state"]
            converted_from_factorized = False
            expected_outputs = (
                hp.action_bins ** hp.action_dim
                if hp.joint_action_space else hp.action_dim * hp.action_bins
            )
            actor_output_count = int(saved_policy["fc_actor.weight"].shape[0])
            if hp.joint_action_space and actor_output_count == hp.action_dim * hp.action_bins:
                if hp.action_dim != 2:
                    raise ValueError("Factorized-to-joint conversion currently supports 2D actions")
                old_weight = saved_policy["fc_actor.weight"].reshape(
                    hp.action_dim, hp.action_bins, -1
                )
                old_bias = saved_policy["fc_actor.bias"].reshape(hp.action_dim, hp.action_bins)
                pairs = [(x, y) for x in range(hp.action_bins) for y in range(hp.action_bins)]
                saved_policy = dict(saved_policy)
                saved_policy["fc_actor.weight"] = torch.stack(
                    [old_weight[0, x] + old_weight[1, y] for x, y in pairs]
                )
                saved_policy["fc_actor.bias"] = torch.stack(
                    [old_bias[0, x] + old_bias[1, y] for x, y in pairs]
                )
                converted_from_factorized = True
            elif actor_output_count != expected_outputs:
                raise ValueError(
                    f"Checkpoint actor has {actor_output_count} outputs; expected "
                    f"{expected_outputs} for this action configuration"
                )
            model.policy.load_state_dict(saved_policy)
            model.policy_old.load_state_dict(saved_policy)
            if not converted_from_factorized:
                model.optimizer.load_state_dict(payload["optimizer_state"])
            else:
                print("Converted factorized action probabilities exactly to a joint categorical; optimizer reset")
            for group_index, group in enumerate(model.optimizer.param_groups):
                group["lr"] = hp.lr_actor if group_index == 0 else hp.lr_critic
            first_iteration = int(payload["iteration"])
            curriculum_stage = int(payload.get("curriculum_stage", 0))
            hp.curriculum_stage = curriculum_stage
            if hp.success_gated_curriculum:
                apply_curriculum_stage(env, hp, curriculum_stage)
            best_success = float(payload.get("best_success_rate", -1.0))
            if "torch_rng_state" in payload:
                torch.set_rng_state(payload["torch_rng_state"].cpu())
            if "numpy_rng_state" in payload:
                np.random.set_state(payload["numpy_rng_state"])
            cuda_rng_states = payload.get("cuda_rng_state")
            if torch.cuda.is_available() and cuda_rng_states is not None:
                if len(cuda_rng_states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_states])
            print(f"Resuming after iteration {first_iteration} from {args.resume}")
        if args.reference_kl > 0:
            model.reference_policy = copy.deepcopy(model.policy_old).eval()
            for parameter in model.reference_policy.parameters():
                parameter.requires_grad_(False)
            model.reference_kl_coefficient = args.reference_kl

        metrics_path = run_dir / "metrics.csv"
        need_header = not metrics_path.exists() or first_iteration == 0
        with metrics_path.open("a", newline="", encoding="utf-8") as metric_file:
            writer = csv.DictWriter(metric_file, fieldnames=[
                "iteration", "episode_return", "episode_length", "successes",
                "completed_episodes", "contacts_per_episode", "collect_seconds",
                "update_seconds", "eval_success_rate", "eval_coverage",
                "eval_median_goal_distance", "curriculum_stage",
                "next_curriculum_stage", "agent_start_clearance",
                "reset_max_distance", "reset_max_angle",
            ])
            if need_header:
                writer.writeheader()

            for iteration in range(first_iteration, args.steps):
                if hp.success_gated_curriculum:
                    apply_curriculum_stage(env, hp, curriculum_stage)
                progress = iteration / max(args.steps - 1, 1)
                contact_bonus = (
                    hp.initial_contact_bonus
                    if hp.fixed_contact_bonus
                    else hp.initial_contact_bonus + progress * (
                        hp.final_contact_bonus - hp.initial_contact_bonus
                    )
                )
                env.set_wrapper_attr("contact_bonus", contact_bonus, force=False)
                model.entropy_coefficient = hp.entropy_coefficient + progress * (
                    hp.entropy_coefficient_min - hp.entropy_coefficient
                )

                model.capture_rollout = False
                collect_start = time.perf_counter()
                _, mean_return, mean_length, _, _, _ = model.collect_dataset()
                collect_seconds = time.perf_counter() - collect_start
                completed = max(getattr(model, "last_completed_run_count", 0), 1)
                success_count = int(model.last_success_count)
                contacts = float(model.last_avg_contacts)

                update_start = time.perf_counter()
                model.update_policy_clip()
                update_seconds = time.perf_counter() - update_start

                eval_result = None
                evaluated_stage = curriculum_stage if hp.success_gated_curriculum else None
                if (iteration + 1) % args.evaluate_every == 0 or iteration + 1 == args.steps:
                    eval_result = evaluate_model(
                        model, hp, episodes=args.eval_episodes,
                        seed=50000 + args.seed,
                        device=device,
                    )
                    previous_stage = curriculum_stage
                    if (
                        hp.success_gated_curriculum
                        and curriculum_stage < 2
                        and eval_result["success_rate"] >= hp.stage_success_threshold
                    ):
                        curriculum_stage += 1
                        hp.curriculum_stage = curriculum_stage
                        apply_curriculum_stage(env, hp, curriculum_stage)
                    if hp.success_gated_curriculum:
                        active_distance, active_angle, _, active_clearance = curriculum_settings(
                            hp, curriculum_stage
                        )
                    else:
                        active_distance = hp.initial_max_dist
                        active_angle = hp.initial_max_angle
                        active_clearance = hp.agent_start_clearance
                    eval_result["curriculum_stage"] = evaluated_stage
                    eval_result["next_curriculum_stage"] = curriculum_stage
                    eval_result["next_agent_start_clearance"] = active_clearance
                    eval_result["reset_max_distance"] = active_distance
                    eval_result["reset_max_angle"] = active_angle
                    (run_dir / f"eval_{iteration + 1:04d}.json").write_text(
                        json.dumps(eval_result, indent=2) + "\n", encoding="utf-8"
                    )
                    eval_success = eval_result["success_rate"]
                    if eval_success > best_success:
                        best_success = eval_success
                        write_checkpoint(
                            run_dir / "best_eval.pt", model, model.optimizer,
                            iteration + 1, best_success, hp, device,
                        )
                    write_checkpoint(
                        run_dir / f"checkpoint_iter{iteration + 1:03d}.pt",
                        model, model.optimizer, iteration + 1, best_success, hp, device,
                    )
                else:
                    eval_success = ""

                writer.writerow({
                    "iteration": iteration + 1,
                    "episode_return": mean_return,
                    "episode_length": mean_length,
                    "successes": success_count,
                    "completed_episodes": completed,
                    "contacts_per_episode": contacts,
                    "collect_seconds": collect_seconds,
                    "update_seconds": update_seconds,
                    "eval_success_rate": eval_success,
                    "eval_coverage": "" if eval_result is None else eval_result["mean_coverage"],
                    "eval_median_goal_distance": "" if eval_result is None else eval_result["median_goal_distance"],
                    "curriculum_stage": evaluated_stage,
                    "next_curriculum_stage": curriculum_stage,
                    "agent_start_clearance": hp.agent_start_clearance,
                    "reset_max_distance": hp.initial_max_dist,
                    "reset_max_angle": hp.initial_max_angle,
                })
                metric_file.flush()

                print(
                    f"Iteration {iteration + 1}/{args.steps} | Return {mean_return:.3f} "
                    f"| Success {success_count}/{completed} | Contacts {contacts:.2f} "
                    f"| Length {mean_length:.1f} | Collect {collect_seconds:.1f}s "
                    f"| Update {update_seconds:.1f}s"
                )
                if eval_result is not None:
                    print(
                        f"  Held-out eval: success={eval_result['success_rate']:.1%} "
                        f"coverage={eval_result['mean_coverage']:.3f} "
                        f"median distance={eval_result['median_goal_distance']:.1f} "
                        f"stage={evaluated_stage}->{curriculum_stage} "
                        f"pusher_clearance={hp.agent_start_clearance:g}"
                    )

                if (iteration + 1) % args.checkpoint_every == 0 or iteration + 1 == args.steps:
                    write_checkpoint(
                        run_dir / "latest.pt", model, model.optimizer,
                        iteration + 1, best_success, hp, device,
                    )

        print(f"Training complete. Results: {run_dir}")
    finally:
        env.close()
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    main()
