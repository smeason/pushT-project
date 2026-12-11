"""Recurrent PPO with independent categorical x/y actions for PushT.

This paper-inspired variant uses a persistent actor/critic LSTM and a
factorized categorical velocity policy, separate from the Gaussian-mixture
trainer. The original mixture trainer is retained unchanged.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import faulthandler
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

faulthandler.enable(all_threads=True)
if os.name == "nt":
    # Keep unattended failures in the captured stderr log, without GUI dialogs.
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PPO_DIR))


def save_checkpoint_atomic(checkpoint, path: Path):
    """Write a complete checkpoint before replacing the visible file."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)

from ppo_mixture_native import compute_gae  # noqa: E402
from sac.train_sac import Config as SACEnvConfig, make_sac_env  # noqa: E402


@dataclass
class Config:
    seed: int = 103
    total_steps: int = 1_000_000
    num_envs: int = 16
    rollout_steps: int = 480  # 16 * 480 = 7,680 transitions per PPO update
    sequence_minibatch_size: int = 64
    update_epochs: int = 10
    hidden_dim: int = 256
    action_bins: int = 11
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    target_kl: float = 0.01
    max_grad_norm: float = 0.5
    eval_interval: int = 51_200
    eval_episodes: int = 50
    max_episode_steps: int = 500  # physics frames; action repeat is four
    frame_stack: int = 1
    observation_mode: str = "world"
    reward_mode: str = "progress"
    contact_bonus: float = 0.1
    agent_start_mode: str = "block_perimeter"
    agent_start_clearance: float = 5.0
    block_shape: str = "rectangle"
    min_distance: float = 30.0
    max_distance: float = 80.0
    min_angle: float = 15.0
    max_angle: float = 60.0
    success_gated_curriculum: bool = True
    wide_start_clearance: float = 10.0
    native_start_clearance: float = 15.0
    stage_success_threshold: float = 0.70


class RecurrentCategoricalActorCritic(nn.Module):
    """Episode-recurrent actor and critic with factorized categorical actions."""

    def __init__(self, observation_dim: int, hidden_dim: int = 256,
                 action_bins: int = 11):
        super().__init__()
        if action_bins < 2:
            raise ValueError("action_bins must be at least 2")
        self.observation_dim = observation_dim
        self.action_dim = 2
        self.hidden_dim = hidden_dim
        self.action_bins = action_bins
        self.actor_lstm = nn.LSTM(observation_dim, hidden_dim, batch_first=True)
        self.critic_lstm = nn.LSTM(observation_dim, hidden_dim, batch_first=True)
        self.action_logits = nn.Linear(hidden_dim, action_bins * self.action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def _distribution(self, features):
        logits = self.action_logits(features).reshape(
            *features.shape[:-1], self.action_dim, self.action_bins
        )
        return Categorical(logits=logits)

    def _to_normalized_action(self, indices):
        return 2.0 * indices.to(torch.float32) / (self.action_bins - 1.0) - 1.0

    def initial_hidden(self, batch_size: int, device):
        shape = (1, batch_size, self.hidden_dim)
        parameter = next(self.parameters())
        h_actor = parameter.new_zeros(shape, device=device)
        c_actor = parameter.new_zeros(shape, device=device)
        h_critic = parameter.new_zeros(shape, device=device)
        c_critic = parameter.new_zeros(shape, device=device)
        return (h_actor, c_actor), (h_critic, c_critic)

    def step(self, observations, actor_hidden, critic_hidden):
        actor_features, next_actor_hidden = self.actor_lstm(
            observations.unsqueeze(1), actor_hidden
        )
        critic_features, next_critic_hidden = self.critic_lstm(
            observations.unsqueeze(1), critic_hidden
        )
        actor_features = actor_features[:, 0]
        critic_features = critic_features[:, 0]
        distribution = self._distribution(actor_features)
        action_indices = distribution.sample()
        actions = self._to_normalized_action(action_indices)
        log_prob = distribution.log_prob(action_indices).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.value_head(critic_features).squeeze(-1)
        return (
            actions, action_indices, log_prob, value, entropy,
            next_actor_hidden, next_critic_hidden,
        )

    def value_step(self, observations, critic_hidden):
        features, next_hidden = self.critic_lstm(
            observations.unsqueeze(1), critic_hidden
        )
        value = self.value_head(features[:, 0]).squeeze(-1)
        return value, next_hidden

    def evaluate_sequences(self, observations, action_indices, actor_hidden, critic_hidden):
        actor_features, _ = self.actor_lstm(observations, actor_hidden)
        critic_features, _ = self.critic_lstm(observations, critic_hidden)
        distribution = self._distribution(actor_features)
        log_probs = distribution.log_prob(action_indices).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        values = self.value_head(critic_features).squeeze(-1)
        return log_probs, values, entropy

    @torch.no_grad()
    def deterministic_step(self, observation, actor_hidden):
        features, next_hidden = self.actor_lstm(observation[:, None, :], actor_hidden)
        distribution = self._distribution(features[:, 0])
        indices = distribution.logits.argmax(dim=-1)
        return self._to_normalized_action(indices), next_hidden


def make_env_config(config: Config, seed: int, *, natural_starts: bool):
    return SACEnvConfig(
        seed=seed,
        total_steps=config.total_steps,
        gamma=config.gamma,
        frame_stack=config.frame_stack,
        max_distance=config.max_distance,
        min_distance=config.min_distance,
        max_angle=config.max_angle,
        min_angle=config.min_angle,
        max_episode_steps=config.max_episode_steps,
        natural_starts=natural_starts,
        curriculum=False,
        observation_mode=config.observation_mode,
        reward_mode=config.reward_mode,
        contact_bonus=config.contact_bonus,
        push_point=False,
        push_point_observation=False,
        agent_object_proximity_weight=0.0,
        agent_object_approach_progress_weight=0.0,
        agent_start_mode=config.agent_start_mode,
        agent_start_clearance=config.agent_start_clearance,
        block_shape=config.block_shape,
    )


def stage_settings(config: Config, stage: int):
    if stage <= 0:
        return min(config.max_distance, 50.0), min(config.max_angle, 30.0), False, config.agent_start_clearance
    if stage == 1:
        return config.max_distance, config.max_angle, False, max(
            config.agent_start_clearance, config.wide_start_clearance
        )
    return config.max_distance, config.max_angle, True, max(
        config.agent_start_clearance, config.native_start_clearance
    )


def apply_curriculum(envs, config: Config, stage: int):
    max_distance, max_angle, natural_starts, clearance = stage_settings(config, stage)
    for env in envs:
        wrapper = env._reset_curriculum_wrapper
        wrapper.max_distance = max_distance
        wrapper.max_angle = math.radians(max_angle)
        wrapper.agent_start_clearance = clearance
        wrapper.set_natural_start_probability(float(natural_starts))
    return max_distance, max_angle, natural_starts, clearance


@torch.no_grad()
def evaluate(policy, config: Config, seed: int, episodes: int, device, stage: int = 0):
    _, _, natural_starts, _ = stage_settings(config, stage)
    env_config = make_env_config(config, seed, natural_starts=natural_starts)
    env = make_sac_env(env_config, seed)
    apply_curriculum([env], config, stage)
    records = []
    example_trajectory = []
    actor_hidden, critic_hidden = policy.initial_hidden(1, device)
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            obs, info = env.reset(seed=episode_seed)
            initial_goal_distance = float(info.get("initial_goal_distance", np.nan))
            initial_angle_error = float(info.get("initial_angle_error", np.nan))
            actor_hidden, critic_hidden = policy.initial_hidden(1, device)
            total_reward = 0.0
            length = 0
            contact_events = 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action, actor_hidden = policy.deterministic_step(state, actor_hidden)
                obs, reward, terminated, truncated, info = env.step(
                    action.squeeze(0).cpu().numpy().astype(np.float32)
                )
                total_reward += float(reward)
                length += int(info.get("action_repeat_steps", 4))
                contact_events += int(info.get("contact_events", 0))
                if episode == 0:
                    example_trajectory.append({
                        "policy_decision": len(example_trajectory) + 1,
                        "pusher_xy": np.asarray(info.get("pos_agent", [np.nan, np.nan]), dtype=float)[:2].tolist(),
                        "block_pose": np.asarray(info.get("block_pose", [np.nan] * 3), dtype=float)[:3].tolist(),
                    })
            episode_record = {
                "seed": episode_seed,
                "success": bool(info.get("episode_end_reward", 0.0) > 0.0),
                "return": total_reward,
                "length_physics_steps": length,
                "initial_goal_distance": initial_goal_distance,
                "initial_angle_error": initial_angle_error,
                "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
                "final_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "coverage": float(info.get("coverage", env.unwrapped._get_coverage())),
                "contact_events": contact_events,
            }
            records.append(episode_record)
    finally:
        env.close()

    successes = sum(row["success"] for row in records)
    rate = successes / max(episodes, 1)
    z = 1.96
    denom = 1.0 + z * z / max(episodes, 1)
    center = (rate + z * z / (2 * max(episodes, 1))) / denom
    margin = z * math.sqrt(
        rate * (1.0 - rate) / max(episodes, 1)
        + z * z / (4 * max(episodes, 1) ** 2)
    ) / denom
    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": rate,
        "wilson_95_ci": [max(0.0, center - margin), min(1.0, center + margin)],
        "mean_return": float(np.mean([row["return"] for row in records])),
        "mean_coverage": float(np.mean([row["coverage"] for row in records])),
        "median_goal_distance": float(np.median([row["final_goal_distance"] for row in records])),
        "seed_start": seed,
        "reset_distribution": ["narrow block-perimeter", "wide block-perimeter", "native starts"][min(stage, 2)],
        "records": records,
        "example_trajectory": example_trajectory,
    }


def update_policy(policy, optimizer, data, config: Config):
    observations = data["observations"]
    action_indices = data["action_indices"]
    old_log_probs = data["old_log_probs"]
    old_values = data["old_values"]
    advantages = data["advantages"]
    returns = data["returns"]
    time_steps, num_envs, observation_dim = observations.shape
    action_dim = action_indices.shape[-1]
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    # Each segment is ordered and stays within one episode. A segment begins at
    # the rollout boundary or immediately after an environment reset.
    segments = []
    for env_index in range(num_envs):
        start = 0
        for t in range(time_steps):
            if bool(data["episode_ends"][t, env_index]):
                segments.append((env_index, start, t + 1))
                start = t + 1
        if start < time_steps:
            segments.append((env_index, start, time_steps))

    actor_hidden_before = data["actor_hidden_before"]
    critic_hidden_before = data["critic_hidden_before"]
    last_stats = {}
    segment_order = np.arange(len(segments))
    stop_early = False
    for _ in range(config.update_epochs):
        np.random.shuffle(segment_order)
        for batch_start in range(0, len(segment_order), config.sequence_minibatch_size):
            selected = [segments[i] for i in segment_order[
                batch_start:batch_start + config.sequence_minibatch_size
            ]]
            batch_size = len(selected)
            max_length = max(end - start for _, start, end in selected)
            device = observations.device
            batch_observations = torch.zeros(
                batch_size, max_length, observation_dim,
                dtype=observations.dtype, device=device,
            )
            batch_action_indices = torch.zeros(
                batch_size, max_length, action_dim,
                dtype=action_indices.dtype, device=device,
            )
            batch_old_log_probs = torch.zeros(
                batch_size, max_length, dtype=old_log_probs.dtype, device=device,
            )
            batch_old_values = torch.zeros(
                batch_size, max_length, dtype=old_values.dtype, device=device,
            )
            batch_advantages = torch.zeros(
                batch_size, max_length, dtype=advantages.dtype, device=device,
            )
            batch_returns = torch.zeros(
                batch_size, max_length, dtype=returns.dtype, device=device,
            )
            mask = torch.zeros(batch_size, max_length, dtype=torch.bool, device=device)
            actor_h0, actor_c0, critic_h0, critic_c0 = [], [], [], []
            for row, (env_index, start, end) in enumerate(selected):
                length = end - start
                batch_observations[row, :length] = observations[start:end, env_index]
                batch_action_indices[row, :length] = action_indices[start:end, env_index]
                batch_old_log_probs[row, :length] = old_log_probs[start:end, env_index]
                batch_old_values[row, :length] = old_values[start:end, env_index]
                batch_advantages[row, :length] = advantages[start:end, env_index]
                batch_returns[row, :length] = returns[start:end, env_index]
                mask[row, :length] = True
                actor_h0.append(actor_hidden_before[start, env_index])
                actor_c0.append(data["actor_cell_before"][start, env_index])
                critic_h0.append(critic_hidden_before[start, env_index])
                critic_c0.append(data["critic_cell_before"][start, env_index])
            actor_hidden = (
                torch.stack(actor_h0).unsqueeze(0),
                torch.stack(actor_c0).unsqueeze(0),
            )
            critic_hidden = (
                torch.stack(critic_h0).unsqueeze(0),
                torch.stack(critic_c0).unsqueeze(0),
            )
            log_probs, values, entropy = policy.evaluate_sequences(
                batch_observations, batch_action_indices, actor_hidden, critic_hidden
            )
            log_ratio = log_probs[mask] - batch_old_log_probs[mask]
            ratio = torch.exp(log_ratio)
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            valid_advantages = batch_advantages[mask]
            surrogate = ratio * valid_advantages
            clipped = torch.clamp(
                ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef
            ) * valid_advantages
            policy_loss = -torch.minimum(surrogate, clipped).mean()
            clipped_values = batch_old_values[mask] + torch.clamp(
                values[mask] - batch_old_values[mask],
                -config.clip_coef, config.clip_coef,
            )
            value_loss = 0.5 * torch.maximum(
                (values[mask] - batch_returns[mask]).square(),
                (clipped_values - batch_returns[mask]).square(),
            ).mean()
            entropy_mean = entropy[mask].mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_mean
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            last_stats = {
                "policy_loss": float(policy_loss.detach().cpu()),
                "value_loss": float(value_loss.detach().cpu()),
                "entropy": float(entropy_mean.detach().cpu()),
                "approx_kl": float(approx_kl.detach().cpu()),
                "clip_fraction": float(((ratio - 1.0).abs() > config.clip_coef).float().mean().detach().cpu()),
                "action_entropy": float(entropy_mean.detach().cpu()),
                "sequence_count": len(segments),
            }
            if approx_kl > config.target_kl:
                stop_early = True
                break
        if stop_early:
            break
    return last_stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=480)
    parser.add_argument("--sequence-minibatch-size", type=int, default=64)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--action-bins", type=int, default=11)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--target-kl", type=float, default=0.01)
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--observation-mode", choices=("world", "goal_relative"), default="world")
    parser.add_argument("--reward-mode", choices=("progress", "legacy"), default="progress")
    parser.add_argument("--contact-bonus", type=float, default=0.1)
    parser.add_argument("--agent-start-clearance", type=float, default=5.0)
    parser.add_argument("--min-distance", type=float, default=30.0)
    parser.add_argument("--max-distance", type=float, default=80.0)
    parser.add_argument("--min-angle", type=float, default=15.0)
    parser.add_argument("--max-angle", type=float, default=60.0)
    parser.add_argument("--wide-start-clearance", type=float, default=10.0)
    parser.add_argument("--native-start-clearance", type=float, default=15.0)
    parser.add_argument("--stage-success-threshold", type=float, default=0.70)
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config(
        seed=args.seed,
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        sequence_minibatch_size=args.sequence_minibatch_size,
        update_epochs=args.update_epochs,
        hidden_dim=args.hidden_dim,
        action_bins=args.action_bins,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        target_kl=args.target_kl,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        max_episode_steps=args.max_episode_steps,
        observation_mode=args.observation_mode,
        reward_mode=args.reward_mode,
        contact_bonus=args.contact_bonus,
        agent_start_clearance=args.agent_start_clearance,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
        wide_start_clearance=args.wide_start_clearance,
        native_start_clearance=args.native_start_clearance,
        stage_success_threshold=args.stage_success_threshold,
    )
    if config.action_bins < 2 or config.sequence_minibatch_size < 1 or config.total_steps < 1:
        raise ValueError("action bins, sequence minibatch size, and total steps must be positive")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    resume_data = None
    resume_step = 0
    curriculum_stage = 0
    if args.resume_checkpoint is not None:
        resume_data = torch.load(args.resume_checkpoint, map_location=device, weights_only=True)
        resume_step = int(resume_data["step"])
        curriculum_stage = int(resume_data.get("curriculum_stage", 0))
        if resume_step >= config.total_steps:
            raise ValueError("resume checkpoint is already at or beyond total_steps")

    _, _, natural_starts, _ = stage_settings(config, curriculum_stage)
    env_config = make_env_config(config, config.seed, natural_starts=natural_starts)
    envs = [make_sac_env(env_config, config.seed + i) for i in range(config.num_envs)]
    observations = []
    episode_numbers = [0] * config.num_envs
    episode_rewards = [0.0] * config.num_envs
    episode_lengths = [0] * config.num_envs
    episode_successes = [False] * config.num_envs
    if resume_step and (run_dir / "episodes.csv").exists():
        with (run_dir / "episodes.csv").open(newline="", encoding="utf-8") as episode_file:
            for row in csv.DictReader(episode_file):
                env_index = int(row["env"])
                episode_numbers[env_index] = max(
                    episode_numbers[env_index], int(row["episode"]) + 1
                )

    observation_dim = int(np.prod(envs[0].observation_space.shape))
    policy = RecurrentCategoricalActorCritic(
        observation_dim, config.hidden_dim, config.action_bins,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    if resume_data is not None:
        policy.load_state_dict(resume_data["actor_critic"])
        optimizer.load_state_dict(resume_data["optimizer"])
        # PyTorch restores optimizer parameter-group settings from the checkpoint.
        # Apply the requested CLI rate so resumed experiments can change it.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = config.learning_rate

    actor_hidden, critic_hidden = policy.initial_hidden(config.num_envs, device)
    apply_curriculum(envs, config, curriculum_stage)
    for env_index, env in enumerate(envs):
        obs, _ = env.reset(
            seed=config.seed + env_index + episode_numbers[env_index] * config.num_envs
        )
        observations.append(np.asarray(obs, dtype=np.float32))

    config_payload = asdict(config)
    config_payload.update({
        "device": str(device),
        "observation_shape": list(envs[0].observation_space.shape),
        "action_shape": list(envs[0].action_space.shape),
        "environment": (
            f"SAC make_sac_env: {config.observation_mode} observation, "
            f"{config.agent_start_mode} start at {config.agent_start_clearance}px, "
            f"{config.reward_mode} reward, contact bonus {config.contact_bonus}, "
            "no push-point feature/reward, action repeat 4"
        ),
        "max_episode_steps_unit": "physics frames",
        "transitions_per_rollout": config.num_envs * config.rollout_steps,
        "demonstrations": None,
        "policy_initialization": (
            "random" if args.resume_checkpoint is None else "own PPO checkpoint"
        ),
        "recurrent_memory": "actor and critic LSTM carried across episode timesteps",
        "action_policy": f"independent categorical x/y, {config.action_bins} bins per axis",
        "curriculum": "advance only at >= threshold success on fixed 50-episode evaluation",
        "resumed_from": str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
    })
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(__file__, run_dir / Path(__file__).name)

    append_existing = bool(
        resume_step and (run_dir / "metrics.csv").exists()
        and (run_dir / "episodes.csv").exists()
    )
    try:
        with (run_dir / "metrics.csv").open(
            "a" if append_existing else "w", newline="", encoding="utf-8"
        ) as metric_file, (run_dir / "episodes.csv").open(
            "a" if append_existing else "w", newline="", encoding="utf-8"
        ) as episode_file:
            metric_writer = csv.DictWriter(metric_file, fieldnames=[
                "step", "eval_success", "eval_return", "eval_coverage", "eval_distance",
                "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                "action_entropy", "sequence_count", "curriculum_stage",
            ])
            episode_writer = csv.DictWriter(episode_file, fieldnames=[
                "step", "env", "episode", "episode_reward", "episode_length",
                "episode_success", "natural_start_probability",
                "curriculum_max_distance", "curriculum_max_angle",
            ])
            if not append_existing:
                metric_writer.writeheader()
                episode_writer.writeheader()

            best_eval = -1.0
            if resume_step and (run_dir / "best.pt").exists():
                old_best = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
                best_eval = float(old_best["evaluation"]["success_rate"])
            global_step = resume_step
            next_eval = (global_step // config.eval_interval + 1) * config.eval_interval
            started = time.time()
            last_stats = {}

            while global_step < config.total_steps:
                time_steps = min(
                    config.rollout_steps,
                    max(1, math.ceil((config.total_steps - global_step) / config.num_envs)),
                )
                obs_rows, action_rows, log_prob_rows, value_rows = [], [], [], []
                reward_rows, next_value_rows, duration_rows = [], [], []
                terminated_rows, truncated_rows = [], []
                actor_hidden_rows, actor_cell_rows = [], []
                critic_hidden_rows, critic_cell_rows = [], []

                for _ in range(time_steps):
                    state = torch.as_tensor(
                        np.asarray(observations), dtype=torch.float32, device=device
                    )
                    actor_hidden_rows.append(actor_hidden[0][0].detach().cpu().numpy().copy())
                    actor_cell_rows.append(actor_hidden[1][0].detach().cpu().numpy().copy())
                    critic_hidden_rows.append(critic_hidden[0][0].detach().cpu().numpy().copy())
                    critic_cell_rows.append(critic_hidden[1][0].detach().cpu().numpy().copy())
                    with torch.no_grad():
                        (actions, action_indices, log_probs, values, _,
                         next_actor_hidden, next_critic_hidden) = policy.step(
                            state, actor_hidden, critic_hidden
                        )
                    action_batch = actions.cpu().numpy().astype(np.float32)
                    terminal_next_observations = []
                    next_policy_observations = []
                    rewards, durations, terms, truncs = [], [], [], []
                    for env_index, env in enumerate(envs):
                        next_obs, reward, terminated, truncated, info = env.step(
                            action_batch[env_index]
                        )
                        next_obs = np.asarray(next_obs, dtype=np.float32)
                        terminal_next_observations.append(next_obs.copy())
                        duration = int(info.get("action_repeat_steps", 4))
                        episode_rewards[env_index] += float(info.get("undiscounted_reward", reward))
                        episode_lengths[env_index] += duration
                        episode_successes[env_index] = episode_successes[env_index] or (
                            float(info.get("episode_end_reward", 0.0)) > 0.0
                        )
                        rewards.append(float(reward))
                        durations.append(duration)
                        terms.append(bool(terminated))
                        truncs.append(bool(truncated))
                        if terminated or truncated:
                            max_distance, max_angle, natural_starts, _ = stage_settings(
                                config, curriculum_stage
                            )
                            episode_writer.writerow({
                                "step": global_step + len(obs_rows) * config.num_envs + env_index + 1,
                                "env": env_index,
                                "episode": episode_numbers[env_index],
                                "episode_reward": episode_rewards[env_index],
                                "episode_length": episode_lengths[env_index],
                                "episode_success": int(episode_successes[env_index]),
                                "natural_start_probability": float(natural_starts),
                                "curriculum_max_distance": max_distance,
                                "curriculum_max_angle": max_angle,
                            })
                            episode_file.flush()
                            episode_numbers[env_index] += 1
                            episode_rewards[env_index] = 0.0
                            episode_lengths[env_index] = 0
                            episode_successes[env_index] = False
                            apply_curriculum([env], config, curriculum_stage)
                            next_obs, _ = env.reset(
                                seed=config.seed + env_index + episode_numbers[env_index] * config.num_envs
                            )
                            next_policy_observations.append(np.asarray(next_obs, dtype=np.float32))
                        else:
                            next_policy_observations.append(next_obs)

                    terminal_next_state = torch.as_tensor(
                        np.asarray(terminal_next_observations), dtype=torch.float32, device=device
                    )
                    with torch.no_grad():
                        next_values, _ = policy.value_step(terminal_next_state, next_critic_hidden)
                    obs_rows.append(np.asarray(observations, dtype=np.float32))
                    action_rows.append(action_indices.cpu().numpy().astype(np.int64))
                    log_prob_rows.append(log_probs.cpu().numpy().astype(np.float32))
                    value_rows.append(values.cpu().numpy().astype(np.float32))
                    reward_rows.append(rewards)
                    next_value_rows.append(next_values.cpu().numpy().astype(np.float32))
                    duration_rows.append(durations)
                    terminated_rows.append(terms)
                    truncated_rows.append(truncs)
                    done_mask = torch.as_tensor(
                        np.logical_or(terms, truncs), dtype=torch.float32, device=device
                    ).reshape(1, config.num_envs, 1)
                    actor_hidden = tuple(
                        hidden * (1.0 - done_mask) for hidden in next_actor_hidden
                    )
                    critic_hidden = tuple(
                        hidden * (1.0 - done_mask) for hidden in next_critic_hidden
                    )
                    observations = next_policy_observations

                time_steps_done = len(obs_rows)
                global_step += time_steps_done * config.num_envs
                rewards_t = torch.as_tensor(np.asarray(reward_rows), dtype=torch.float32, device=device)
                values_t = torch.as_tensor(np.asarray(value_rows), dtype=torch.float32, device=device)
                next_values_t = torch.as_tensor(np.asarray(next_value_rows), dtype=torch.float32, device=device)
                durations_t = torch.as_tensor(np.asarray(duration_rows), dtype=torch.float32, device=device)
                terminated_t = torch.as_tensor(np.asarray(terminated_rows), dtype=torch.bool, device=device)
                truncated_t = torch.as_tensor(np.asarray(truncated_rows), dtype=torch.bool, device=device)
                advantages, returns = compute_gae(
                    rewards_t, values_t, next_values_t, durations_t,
                    terminated_t, truncated_t, config.gamma, config.gae_lambda,
                )
                training_data = {
                    "observations": torch.as_tensor(np.asarray(obs_rows), dtype=torch.float32, device=device),
                    "action_indices": torch.as_tensor(np.asarray(action_rows), dtype=torch.long, device=device),
                    "old_log_probs": torch.as_tensor(np.asarray(log_prob_rows), dtype=torch.float32, device=device),
                    "old_values": values_t,
                    "advantages": advantages,
                    "returns": returns,
                    "episode_ends": terminated_t | truncated_t,
                    "actor_hidden_before": torch.as_tensor(np.asarray(actor_hidden_rows), dtype=torch.float32, device=device),
                    "actor_cell_before": torch.as_tensor(np.asarray(actor_cell_rows), dtype=torch.float32, device=device),
                    "critic_hidden_before": torch.as_tensor(np.asarray(critic_hidden_rows), dtype=torch.float32, device=device),
                    "critic_cell_before": torch.as_tensor(np.asarray(critic_cell_rows), dtype=torch.float32, device=device),
                }
                last_stats = update_policy(policy, optimizer, training_data, config)

                if global_step >= next_eval or global_step >= config.total_steps:
                    result = evaluate(
                        policy, config, 700_000, config.eval_episodes, device, curriculum_stage
                    )
                    previous_stage = curriculum_stage
                    if (config.success_gated_curriculum and curriculum_stage < 2
                            and result["success_rate"] >= config.stage_success_threshold):
                        curriculum_stage += 1
                        apply_curriculum(envs, config, curriculum_stage)
                    metric_writer.writerow({"step": global_step, **{
                        "eval_success": result["success_rate"],
                        "eval_return": result["mean_return"],
                        "eval_coverage": result["mean_coverage"],
                        "eval_distance": result["median_goal_distance"],
                        **last_stats,
                        "curriculum_stage": previous_stage,
                    }})
                    metric_file.flush()
                    checkpoint = {
                        "actor_critic": policy.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config_payload,
                        "step": global_step,
                        "curriculum_stage": curriculum_stage,
                        "evaluation": result,
                    }
                    save_checkpoint_atomic(checkpoint, run_dir / "latest.pt")
                    (run_dir / f"eval_{global_step:09d}.json").write_text(
                        json.dumps(result, indent=2) + "\n", encoding="utf-8"
                    )
                    if result["success_rate"] > best_eval:
                        best_eval = result["success_rate"]
                        save_checkpoint_atomic(checkpoint, run_dir / "best.pt")
                    elapsed = time.time() - started
                    print(
                        f"step={global_step:,}/{config.total_steps:,} "
                        f"narrow_success={result['successes']}/{result['episodes']} "
                        f"stage={previous_stage}->{curriculum_stage} "
                        f"coverage={result['mean_coverage']:.3f} "
                        f"distance={result['median_goal_distance']:.1f} "
                        f"entropy={last_stats.get('entropy', float('nan')):.3f} "
                        f"action_entropy={last_stats.get('action_entropy', float('nan')):.3f} "
                        f"fps={(global_step - resume_step) / max(elapsed, 1):.1f} "
                        f"elapsed={elapsed / 3600:.2f}h",
                        flush=True,
                    )
                    next_eval += config.eval_interval
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    main()
