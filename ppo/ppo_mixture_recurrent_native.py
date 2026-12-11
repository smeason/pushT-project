"""Recurrent PPO with a tanh-squashed Gaussian-mixture actor for PushT.

This is a separate experiment from ppo_mixture_native.py. Unlike that
trainer's frame-stack LSTM option, this policy carries actor and critic hidden
states through each episode and trains on ordered recurrent sequences.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PPO_DIR))

from ppo_mixture_native import compute_gae, curriculum_settings  # noqa: E402
from sac.train_sac import Config as SACEnvConfig, make_sac_env  # noqa: E402


@dataclass
class Config:
    seed: int = 103
    total_steps: int = 500_000
    num_envs: int = 16
    rollout_steps: int = 640  # 16 * 640 = 10,240 transitions per PPO update
    sequence_minibatch_size: int = 4
    update_epochs: int = 10
    hidden_dim: int = 128
    mixture_components: int = 5
    learning_rate: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.03
    max_grad_norm: float = 0.5
    initial_std: float = 0.7
    min_std: float = 0.15
    eval_interval: int = 51_200
    eval_episodes: int = 50
    max_episode_steps: int = 900  # physics frames; action repeat is four
    frame_stack: int = 4
    min_distance: float = 30.0
    max_distance: float = 80.0
    min_angle: float = 15.0
    max_angle: float = 60.0
    curriculum: bool = True
    staged_curriculum: bool = True


class RecurrentMixtureActorCritic(nn.Module):
    """Episode-recurrent actor and critic with a multimodal Gaussian actor."""

    def __init__(self, observation_dim: int, hidden_dim: int = 128,
                 mixture_components: int = 5, initial_std: float = 0.7,
                 min_std: float = 0.15):
        super().__init__()
        if mixture_components < 2:
            raise ValueError("mixture_components must be at least 2")
        self.observation_dim = observation_dim
        self.action_dim = 2
        self.hidden_dim = hidden_dim
        self.mixture_components = mixture_components
        self.actor_lstm = nn.LSTM(observation_dim, hidden_dim, batch_first=True)
        self.critic_lstm = nn.LSTM(observation_dim, hidden_dim, batch_first=True)
        self.component_logits = nn.Linear(hidden_dim, mixture_components)
        self.component_means = nn.Linear(hidden_dim, mixture_components * self.action_dim)
        self.component_log_stds = nn.Linear(hidden_dim, mixture_components * self.action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.min_log_std = math.log(min_std)
        nn.init.zeros_(self.component_means.bias)
        nn.init.zeros_(self.component_logits.weight)
        nn.init.zeros_(self.component_logits.bias)
        nn.init.zeros_(self.component_log_stds.weight)
        nn.init.constant_(self.component_log_stds.bias, math.log(initial_std))

    def initial_hidden(self, batch_size: int, device):
        shape = (1, batch_size, self.hidden_dim)
        parameter = next(self.parameters())
        h_actor = parameter.new_zeros(shape, device=device)
        c_actor = parameter.new_zeros(shape, device=device)
        h_critic = parameter.new_zeros(shape, device=device)
        c_critic = parameter.new_zeros(shape, device=device)
        return (h_actor, c_actor), (h_critic, c_critic)

    def _actor_distribution(self, features):
        logits = self.component_logits(features)
        means = self.component_means(features).reshape(
            *features.shape[:-1], self.mixture_components, self.action_dim
        )
        log_stds = self.component_log_stds(features).reshape_as(means)
        stds = log_stds.clamp(self.min_log_std, 1.0).exp()
        return Categorical(logits=logits), means, stds

    @staticmethod
    def _mixture_log_prob(categorical, means, stds, latent):
        component_log_probs = Normal(means, stds).log_prob(
            latent.unsqueeze(-2)
        ).sum(dim=-1)
        log_prob = torch.logsumexp(categorical.logits + component_log_probs, dim=-1)
        action = torch.tanh(latent)
        correction = torch.log(1.0 - action.square() + 1e-6).sum(dim=-1)
        return log_prob - correction

    @staticmethod
    def _entropy_estimate(categorical, means, stds):
        gaussian_entropy = Normal(means, stds).entropy().sum(dim=-1)
        weighted_gaussian_entropy = (categorical.probs * gaussian_entropy).sum(dim=-1)
        # This is a tractable upper-bound estimate; overlapping components can
        # make it larger than the exact entropy of the mixture.
        return categorical.entropy() + weighted_gaussian_entropy

    @staticmethod
    def _mean_std(categorical, stds):
        return (categorical.probs.unsqueeze(-1) * stds).sum(dim=-2).mean(dim=-1)

    def step(self, observations, actor_hidden, critic_hidden):
        actor_features, next_actor_hidden = self.actor_lstm(
            observations.unsqueeze(1), actor_hidden
        )
        critic_features, next_critic_hidden = self.critic_lstm(
            observations.unsqueeze(1), critic_hidden
        )
        actor_features = actor_features[:, 0]
        critic_features = critic_features[:, 0]
        categorical, means, stds = self._actor_distribution(actor_features)
        component = categorical.sample()
        gather_index = component[:, None, None].expand(-1, 1, self.action_dim)
        mean = means.gather(-2, gather_index).squeeze(-2)
        std = stds.gather(-2, gather_index).squeeze(-2)
        latent = Normal(mean, std).sample()
        actions = torch.tanh(latent)
        log_prob = self._mixture_log_prob(categorical, means, stds, latent)
        entropy = self._entropy_estimate(categorical, means, stds)
        value = self.value_head(critic_features).squeeze(-1)
        return (
            actions, latent, log_prob, value, entropy,
            next_actor_hidden, next_critic_hidden,
        )

    def value_step(self, observations, critic_hidden):
        features, next_hidden = self.critic_lstm(
            observations.unsqueeze(1), critic_hidden
        )
        value = self.value_head(features[:, 0]).squeeze(-1)
        return value, next_hidden

    def evaluate_sequences(self, observations, latents, actor_hidden, critic_hidden):
        actor_features, _ = self.actor_lstm(observations, actor_hidden)
        critic_features, _ = self.critic_lstm(observations, critic_hidden)
        categorical, means, stds = self._actor_distribution(actor_features)
        log_probs = self._mixture_log_prob(categorical, means, stds, latents)
        entropy = self._entropy_estimate(categorical, means, stds)
        mean_std = self._mean_std(categorical, stds)
        values = self.value_head(critic_features).squeeze(-1)
        return log_probs, values, entropy, mean_std

    @torch.no_grad()
    def deterministic_step(self, observation, actor_hidden):
        features, next_hidden = self.actor_lstm(observation[:, None, :], actor_hidden)
        categorical, means, _ = self._actor_distribution(features[:, 0])
        component = categorical.probs.argmax(dim=-1)
        gather_index = component[:, None, None].expand(-1, 1, self.action_dim)
        mean = means.gather(-2, gather_index).squeeze(-2)
        return torch.tanh(mean), next_hidden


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
    )


@torch.no_grad()
def evaluate(policy, config: Config, seed: int, episodes: int, device):
    env_config = make_env_config(config, seed, natural_starts=True)
    env = make_sac_env(env_config, seed)
    records = []
    actor_hidden, critic_hidden = policy.initial_hidden(1, device)
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            obs, info = env.reset(seed=episode_seed)
            actor_hidden, critic_hidden = policy.initial_hidden(1, device)
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action, actor_hidden = policy.deterministic_step(state, actor_hidden)
                obs, reward, terminated, truncated, info = env.step(
                    action.squeeze(0).cpu().numpy().astype(np.float32)
                )
                total_reward += float(reward)
                length += int(info.get("action_repeat_steps", 4))
            records.append({
                "seed": episode_seed,
                "success": bool(info.get("episode_end_reward", 0.0) > 0.0),
                "return": total_reward,
                "length_physics_steps": length,
                "initial_goal_distance": float(info.get("initial_goal_distance", np.nan)),
                "initial_angle_error": float(info.get("initial_angle_error", np.nan)),
                "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
                "final_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                "coverage": float(info.get("coverage", env.unwrapped._get_coverage())),
            })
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
        "reset_distribution": "native PushT reset",
        "records": records,
    }


def update_policy(policy, optimizer, data, config: Config):
    observations = data["observations"]
    latents = data["latents"]
    old_log_probs = data["old_log_probs"]
    old_values = data["old_values"]
    advantages = data["advantages"]
    returns = data["returns"]
    time_steps, num_envs, observation_dim = observations.shape
    action_dim = latents.shape[-1]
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
            batch_latents = torch.zeros(
                batch_size, max_length, action_dim,
                dtype=latents.dtype, device=device,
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
                batch_latents[row, :length] = latents[start:end, env_index]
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
            log_probs, values, entropy, mean_std = policy.evaluate_sequences(
                batch_observations, batch_latents, actor_hidden, critic_hidden
            )
            ratio = torch.exp(log_probs[mask] - batch_old_log_probs[mask])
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
                "approx_kl": float((batch_old_log_probs[mask] - log_probs[mask]).mean().detach().cpu()),
                "clip_fraction": float(((ratio - 1.0).abs() > config.clip_coef).float().mean().detach().cpu()),
                "action_std": float(mean_std[mask].mean().detach().cpu()),
                "sequence_count": len(segments),
            }
    return last_stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=640)
    parser.add_argument("--sequence-minibatch-size", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--mixture-components", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.03)
    parser.add_argument("--initial-std", type=float, default=0.7)
    parser.add_argument("--min-std", type=float, default=0.15)
    parser.add_argument("--eval-interval", type=int, default=51_200)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--max-episode-steps", type=int, default=900)
    parser.add_argument("--no-staged-curriculum", action="store_true")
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
        mixture_components=args.mixture_components,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        initial_std=args.initial_std,
        min_std=args.min_std,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        max_episode_steps=args.max_episode_steps,
        staged_curriculum=not args.no_staged_curriculum,
    )
    if config.min_std <= 0 or config.initial_std < config.min_std:
        raise ValueError("standard deviations must satisfy initial_std >= min_std > 0")
    if config.num_envs * config.rollout_steps < 10_000:
        raise ValueError("this experiment requires at least 10,000 transitions per rollout")
    if config.sequence_minibatch_size < 1 or config.total_steps < 1:
        raise ValueError("sequence minibatch size and total steps must be positive")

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
    if args.resume_checkpoint is not None:
        resume_data = torch.load(args.resume_checkpoint, map_location=device, weights_only=True)
        resume_step = int(resume_data["step"])
        if resume_step >= config.total_steps:
            raise ValueError("resume checkpoint is already at or beyond total_steps")

    env_config = make_env_config(config, config.seed, natural_starts=False)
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
    policy = RecurrentMixtureActorCritic(
        observation_dim, config.hidden_dim, config.mixture_components,
        config.initial_std, config.min_std,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    if resume_data is not None:
        policy.load_state_dict(resume_data["actor_critic"])
        optimizer.load_state_dict(resume_data["optimizer"])

    actor_hidden, critic_hidden = policy.initial_hidden(config.num_envs, device)
    for env_index, env in enumerate(envs):
        max_distance, max_angle, probability = curriculum_settings(
            resume_step / config.total_steps, config
        )
        env._reset_curriculum_wrapper.max_distance = max_distance
        env._reset_curriculum_wrapper.max_angle = math.radians(max_angle)
        env._reset_curriculum_wrapper.set_natural_start_probability(probability)
        obs, _ = env.reset(
            seed=config.seed + env_index + episode_numbers[env_index] * config.num_envs
        )
        observations.append(np.asarray(obs, dtype=np.float32))

    config_payload = asdict(config)
    config_payload.update({
        "device": str(device),
        "observation_shape": list(envs[0].observation_space.shape),
        "action_shape": list(envs[0].action_space.shape),
        "environment": "SAC make_sac_env: goal-relative progress reward, action repeat 4",
        "max_episode_steps_unit": "physics frames",
        "transitions_per_rollout": config.num_envs * config.rollout_steps,
        "demonstrations": None,
        "policy_initialization": (
            "random" if args.resume_checkpoint is None else "own PPO checkpoint"
        ),
        "recurrent_memory": "actor and critic LSTM carried across episode timesteps",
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
                "action_std", "sequence_count",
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
                obs_rows, latent_rows, log_prob_rows, value_rows = [], [], [], []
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
                        (actions, latents, log_probs, values, _,
                         next_actor_hidden, next_critic_hidden) = policy.step(
                            state, actor_hidden, critic_hidden
                        )
                    action_batch = actions.cpu().numpy().astype(np.float32)
                    terminal_next_observations = []
                    next_policy_observations = []
                    rewards, durations, terms, truncs = [], [], [], []
                    for env_index, env in enumerate(envs):
                        next_obs, reward, terminated, truncated, info = env.step(action_batch[env_index])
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
                            progress = min((global_step + len(obs_rows) * config.num_envs) / config.total_steps, 1.0)
                            max_distance, max_angle, probability = curriculum_settings(progress, config)
                            episode_writer.writerow({
                                "step": global_step + len(obs_rows) * config.num_envs + env_index + 1,
                                "env": env_index,
                                "episode": episode_numbers[env_index],
                                "episode_reward": episode_rewards[env_index],
                                "episode_length": episode_lengths[env_index],
                                "episode_success": int(episode_successes[env_index]),
                                "natural_start_probability": probability,
                                "curriculum_max_distance": max_distance,
                                "curriculum_max_angle": max_angle,
                            })
                            episode_file.flush()
                            episode_numbers[env_index] += 1
                            episode_rewards[env_index] = 0.0
                            episode_lengths[env_index] = 0
                            episode_successes[env_index] = False
                            env._reset_curriculum_wrapper.max_distance = max_distance
                            env._reset_curriculum_wrapper.max_angle = math.radians(max_angle)
                            env._reset_curriculum_wrapper.set_natural_start_probability(probability)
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
                    latent_rows.append(latents.cpu().numpy().astype(np.float32))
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
                    "latents": torch.as_tensor(np.asarray(latent_rows), dtype=torch.float32, device=device),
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
                        policy, config, 100_000 + global_step, config.eval_episodes, device
                    )
                    metric_writer.writerow({"step": global_step, **{
                        "eval_success": result["success_rate"],
                        "eval_return": result["mean_return"],
                        "eval_coverage": result["mean_coverage"],
                        "eval_distance": result["median_goal_distance"],
                        **last_stats,
                    }})
                    metric_file.flush()
                    checkpoint = {
                        "actor_critic": policy.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config_payload,
                        "step": global_step,
                        "evaluation": result,
                    }
                    torch.save(checkpoint, run_dir / "latest.pt")
                    (run_dir / f"eval_{global_step:09d}.json").write_text(
                        json.dumps(result, indent=2) + "\n", encoding="utf-8"
                    )
                    if result["success_rate"] > best_eval:
                        best_eval = result["success_rate"]
                        torch.save(checkpoint, run_dir / "best.pt")
                    elapsed = time.time() - started
                    print(
                        f"step={global_step:,}/{config.total_steps:,} "
                        f"native_success={result['successes']}/{result['episodes']} "
                        f"coverage={result['mean_coverage']:.3f} "
                        f"distance={result['median_goal_distance']:.1f} "
                        f"entropy={last_stats.get('entropy', float('nan')):.3f} "
                        f"std={last_stats.get('action_std', float('nan')):.3f} "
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
