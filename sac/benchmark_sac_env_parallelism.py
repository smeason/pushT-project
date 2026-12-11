"""Compare SAC wall-clock throughput with one vs. two environment workers.

Both cases collect the same number of transitions and perform one SAC update
per transition. This is a throughput pilot, not a quality or convergence test.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ppo.parallel_envs import make_parallel_envs  # noqa: E402
from sac.train_sac import Config, ReplayBuffer, SAC, apply_gated_curriculum_stage, make_sac_env  # noqa: E402


def build_config(seed: int, steps: int) -> Config:
    return Config(
        seed=seed,
        total_steps=steps,
        replay_capacity=max(steps, 20_000),
        batch_size=256,
        learning_starts=2_000,
        random_steps=5_000,
        updates_per_step=1,
        eval_interval=steps + 1,
        eval_episodes=1,
        trajectory_interval=0,
        frame_stack=1,
        observation="state",
        architecture="mlp",
        push_point=False,
        push_point_observation=False,
        observation_mode="world_block_sincos",
        reward_mode="progress",
        contact_bonus=0.1,
        agent_object_proximity_weight=0.0,
        agent_object_approach_progress_weight=0.0,
        agent_start_mode="block_perimeter",
        agent_start_clearance=5.0,
        min_speed=25.0,
        block_shape="rectangle",
        max_distance=50.0,
        min_distance=30.0,
        max_angle=30.0,
        min_angle=15.0,
        max_episode_steps=300,
        success_gated_curriculum=False,
        final_eval_episodes=0,
    )


def set_worker_reset_settings(env, config: Config) -> None:
    wrapper = env._reset_curriculum_wrapper
    wrapper.max_distance = config.max_distance
    wrapper.max_angle = np.deg2rad(config.max_angle)
    wrapper.agent_start_clearance = config.agent_start_clearance
    wrapper.set_natural_start_probability(0.0)


def run_case(num_envs: int, steps: int, seed: int, output_dir: Path) -> dict:
    config = build_config(seed, steps)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    startup_started = time.perf_counter()
    if num_envs == 1:
        envs = [make_sac_env(config, seed)]
    else:
        envs = make_parallel_envs(config, seed, num_envs)
        for env in envs:
            set_worker_reset_settings(env, config)

    observations = []
    for index, env in enumerate(envs):
        obs, _ = env.reset(seed=seed + index)
        observations.append(np.asarray(obs, dtype=np.float32))
    observation_shape = tuple(observations[0].shape)
    agent = SAC(observation_shape, False, config, device)
    replay = ReplayBuffer(config.replay_capacity, observation_shape, np.float32)
    startup_seconds = time.perf_counter() - startup_started

    episode_rewards = [0.0 for _ in envs]
    episode_success = [False for _ in envs]
    episode_counts = [0 for _ in envs]
    completed_episodes = 0
    completed_successes = 0
    updates = 0
    total_steps = 0
    rngs = [np.random.default_rng(seed + 10_000 + i) for i in range(num_envs)]
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = output_dir / "benchmark_metrics.csv"

    try:
        with metrics_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["steps", "elapsed_seconds", "completed_episodes", "successes", "updates"],
            )
            writer.writeheader()
            started = time.perf_counter()
            last_report = 0
            while total_steps < steps:
                current_n = min(num_envs, steps - total_steps)
                actions = [None] * current_n
                policy_indices = []
                policy_observations = []
                for index in range(current_n):
                    if total_steps + index < config.random_steps:
                        actions[index] = rngs[index].uniform(-1.0, 1.0, size=2).astype(np.float32)
                    else:
                        policy_indices.append(index)
                        policy_observations.append(observations[index])
                if policy_indices:
                    obs_tensor = torch.as_tensor(
                        np.stack(policy_observations), dtype=torch.float32, device=device
                    )
                    with torch.no_grad():
                        policy_actions, _ = agent.actor.sample(obs_tensor)
                    policy_actions = policy_actions.cpu().numpy().astype(np.float32)
                    for batch_index, env_index in enumerate(policy_indices):
                        actions[env_index] = policy_actions[batch_index]

                if num_envs == 1:
                    transition_results = [envs[0].step(actions[0])]
                else:
                    for index in range(current_n):
                        envs[index].step_async(actions[index])
                    transition_results = [envs[index].step_wait() for index in range(current_n)]

                for index, result in enumerate(transition_results):
                    next_obs, reward, terminated, truncated, info = result
                    duration = int(info.get("action_repeat_steps", 4))
                    replay.add(
                        observations[index], actions[index], float(reward),
                        np.asarray(next_obs, dtype=np.float32), bool(terminated),
                        config.gamma ** duration,
                    )
                    episode_rewards[index] += float(reward)
                    episode_success[index] = episode_success[index] or bool(
                        info.get("episode_end_reward", 0.0) > 0
                    )
                    observations[index] = np.asarray(next_obs, dtype=np.float32)
                    total_steps += 1

                    if total_steps >= config.learning_starts and replay.size >= config.batch_size:
                        batch = replay.sample(config.batch_size, device, False)
                        agent.update(batch, config.gamma)
                        updates += 1

                    if terminated or truncated:
                        completed_episodes += 1
                        completed_successes += int(episode_success[index])
                        episode_counts[index] += 1
                        reset_seed = seed + 100_000 * (index + 1) + episode_counts[index]
                        if num_envs == 1:
                            observations[index], _ = envs[index].reset(seed=reset_seed)
                        else:
                            observations[index], _ = envs[index].reset(seed=reset_seed)
                        observations[index] = np.asarray(observations[index], dtype=np.float32)
                        episode_rewards[index] = 0.0
                        episode_success[index] = False

                    if total_steps - last_report >= 5_000 or total_steps == steps:
                        elapsed = time.perf_counter() - started
                        writer.writerow({
                            "steps": total_steps,
                            "elapsed_seconds": elapsed,
                            "completed_episodes": completed_episodes,
                            "successes": completed_successes,
                            "updates": updates,
                        })
                        stream.flush()
                        print(
                            f"envs={num_envs} steps={total_steps:,}/{steps:,} "
                            f"fps={total_steps / max(elapsed, 1e-9):.1f} "
                            f"episodes={completed_episodes} success={completed_successes}",
                            flush=True,
                        )
                        last_report = total_steps
            elapsed = time.perf_counter() - started
    finally:
        for env in envs:
            env.close()

    result = {
        "num_envs": num_envs,
        "steps": total_steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": total_steps / max(elapsed, 1e-9),
        "startup_seconds": startup_seconds,
        "updates": updates,
        "completed_episodes": completed_episodes,
        "successes": completed_successes,
        "device": str(device),
        "seed": seed,
        "batch_size": config.batch_size,
        "updates_per_transition": config.updates_per_step,
        "frame_stack": config.frame_stack,
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "experiments" / "sac_two_env_speed_benchmark",
    )
    args = parser.parse_args()
    if args.steps < 10_000 or args.steps % 2:
        raise ValueError("steps must be an even number of at least 10,000")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    one_env = run_case(1, args.steps, args.seed, args.output_dir / "one_env")
    two_envs = run_case(2, args.steps, args.seed, args.output_dir / "two_envs")
    comparison = {
        "steps_per_second_speedup": two_envs["steps_per_second"] / one_env["steps_per_second"],
        "one_env": one_env,
        "two_envs": two_envs,
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    print("COMPARISON", json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
