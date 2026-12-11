"""From-scratch PPO with a multimodal Gaussian action output.

PPO actions use a tanh-squashed Gaussian and the stored log probability includes
the tanh Jacobian. Environment construction is delegated to SAC's factory so
reward, observations, action repeat, and reset modes stay aligned.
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
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PPO_DIR))

from sac.train_sac import (  # noqa: E402
    Config as SACEnvConfig,
    make_sac_env,
    save_policy_trajectory,
)


@dataclass
class PPOConfig:
    seed: int = 92
    total_steps: int = 500_000
    num_envs: int = 4
    rollout_steps: int = 512
    minibatch_size: int = 256
    update_epochs: int = 10
    hidden_dim: int = 256
    architecture: str = "mlp"
    mixture_components: int = 5
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.005
    max_grad_norm: float = 0.5
    initial_std: float = 0.3
    min_std: float = 0.05
    eval_interval: int = 25_000
    eval_episodes: int = 50
    trajectory_interval: int = 10_000
    trajectory_snapshot_interval: int = 10
    max_episode_steps: int = 900  # physics frames, not policy decisions
    frame_stack: int = 4
    observation_mode: str = "goal_relative"
    agent_start_mode: str = "workspace"
    agent_start_clearance: float = 5.0
    block_shape: str = "rectangle"
    reward_mode: str = "progress"
    push_point_reward: bool = False
    contact_bonus: float = 0.1
    agent_object_proximity_weight: float = 0.0
    min_distance: float = 30.0
    max_distance: float = 80.0
    min_angle: float = 15.0
    max_angle: float = 60.0
    curriculum: bool = True
    staged_curriculum: bool = False
    natural_starts: bool = False
    success_gated_curriculum: bool = False
    wide_start_clearance: float = 10.0
    native_start_clearance: float = 15.0
    stage_success_threshold: float = 0.70


class MixtureGaussianActorCritic(nn.Module):
    """PPO actor with state-dependent weights, means, and scales for K Gaussians."""

    def __init__(self, observation_dim, action_dim=2, hidden_dim=256,
                 initial_std=0.5, min_std=0.05, architecture="mlp",
                 frame_stack=4, mixture_components=5):
        super().__init__()
        if action_dim != 2:
            raise ValueError("PushT mixture actions require two dimensions")
        if mixture_components < 2:
            raise ValueError("mixture_components must be at least 2")
        if architecture not in ("mlp", "lstm"):
            raise ValueError("architecture must be 'mlp' or 'lstm'")
        if observation_dim % frame_stack:
            raise ValueError("observation dimension must be divisible by frame_stack")
        self.architecture = architecture
        self.frame_stack = frame_stack
        self.base_observation_dim = observation_dim // frame_stack
        self.action_dim = action_dim
        self.mixture_components = mixture_components
        if architecture == "lstm":
            self.actor_body = nn.LSTM(self.base_observation_dim, hidden_dim, batch_first=True)
            self.critic_body = nn.LSTM(self.base_observation_dim, hidden_dim, batch_first=True)
            self.critic_head = nn.Linear(hidden_dim, 1)
        else:
            self.actor_body = nn.Sequential(
                nn.Linear(observation_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            )
            self.critic = nn.Sequential(
                nn.Linear(observation_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        self.component_logits = nn.Linear(hidden_dim, mixture_components)
        self.component_means = nn.Linear(hidden_dim, mixture_components * action_dim)
        self.component_log_stds = nn.Linear(hidden_dim, mixture_components * action_dim)
        self.min_log_std = math.log(min_std)
        nn.init.zeros_(self.component_means.bias)
        nn.init.zeros_(self.component_logits.weight)
        nn.init.zeros_(self.component_logits.bias)
        nn.init.zeros_(self.component_log_stds.weight)
        nn.init.constant_(self.component_log_stds.bias, math.log(initial_std))

    def actor_features(self, observations, *, critic=False):
        body = self.critic_body if critic and self.architecture == "lstm" else self.actor_body
        if self.architecture == "lstm":
            sequence = observations.reshape(
                *observations.shape[:-1], self.frame_stack, self.base_observation_dim
            )
            features, _ = body(sequence)
            return features[..., -1, :]
        return body(observations)

    def value(self, observations):
        if self.architecture == "lstm":
            features = self.actor_features(observations, critic=True)
            return self.critic_head(features).squeeze(-1)
        return self.critic(observations).squeeze(-1)

    def distribution(self, observations):
        features = self.actor_features(observations)
        logits = self.component_logits(features)
        means = self.component_means(features).reshape(
            *features.shape[:-1], self.mixture_components, self.action_dim
        )
        log_stds = self.component_log_stds(features).reshape_as(means)
        stds = log_stds.clamp(self.min_log_std, 1.0).exp()
        return Categorical(logits=logits), means, stds

    def _mixture_log_prob(self, categorical, means, stds, latent):
        component_distribution = Normal(means, stds)
        component_log_probs = component_distribution.log_prob(
            latent.unsqueeze(-2)
        ).sum(dim=-1)
        log_prob = torch.logsumexp(
            categorical.logits + component_log_probs, dim=-1
        )
        action = torch.tanh(latent)
        correction = torch.log(1.0 - action.square() + 1e-6).sum(dim=-1)
        return log_prob - correction

    def _entropy_estimate(self, categorical, means, stds):
        component_entropies = Normal(means, stds).entropy().sum(dim=-1)
        weighted = (categorical.probs * component_entropies).sum(dim=-1)
        # Exact mixture entropy has no closed form; this upper-bound estimate
        # encourages both component selection and within-component exploration.
        return categorical.entropy() + weighted

    def sample(self, observations):
        categorical, means, stds = self.distribution(observations)
        component = categorical.sample()
        gather_index = component.unsqueeze(-1).unsqueeze(-1).expand(
            *component.shape, 1, self.action_dim
        )
        mean = means.gather(-2, gather_index).squeeze(-2)
        std = stds.gather(-2, gather_index).squeeze(-2)
        latent = Normal(mean, std).sample()
        actions = torch.tanh(latent)
        log_prob = self._mixture_log_prob(categorical, means, stds, latent)
        entropy = self._entropy_estimate(categorical, means, stds)
        return actions, latent, log_prob, self.value(observations), entropy

    @torch.no_grad()
    def act_deterministic(self, observations):
        categorical, means, _ = self.distribution(observations)
        component = categorical.probs.argmax(dim=-1)
        gather_index = component.unsqueeze(-1).unsqueeze(-1).expand(
            *component.shape, 1, self.action_dim
        )
        mean = means.gather(-2, gather_index).squeeze(-2)
        return torch.tanh(mean)

    def evaluate(self, observations, latent):
        categorical, means, stds = self.distribution(observations)
        log_prob = self._mixture_log_prob(categorical, means, stds, latent)
        entropy = self._entropy_estimate(categorical, means, stds)
        return log_prob, self.value(observations), entropy

    def mean_action_std(self, observations):
        categorical, _, stds = self.distribution(observations)
        return (categorical.probs.unsqueeze(-1) * stds).sum(dim=-2).mean()


class MixtureTrajectoryAdapter:
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device

    @torch.no_grad()
    def act(self, observation, deterministic=True):
        state = torch.as_tensor(
            np.asarray(observation), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return self.policy.act_deterministic(state).squeeze(0).cpu().numpy()


def native_probability(progress):
    """Match SAC's linear reset-mixture schedule (0 by 5%, 1 by 80%)."""
    return float(np.clip((progress - 0.05) / 0.75, 0.0, 1.0))


def curriculum_settings(progress, config: PPOConfig):
    """Return reset range and native-start mixture for the current training stage."""
    if not config.staged_curriculum:
        probability = native_probability(progress) if config.curriculum else 0.0
        return config.max_distance, config.max_angle, probability

    progress = float(np.clip(progress, 0.0, 1.0))
    narrow_distance = min(config.max_distance, 50.0)
    narrow_angle = min(config.max_angle, 30.0)
    if progress < 0.20:
        max_distance, max_angle = narrow_distance, narrow_angle
    else:
        expansion = min((progress - 0.20) / 0.20, 1.0)
        max_distance = narrow_distance + expansion * (config.max_distance - narrow_distance)
        max_angle = narrow_angle + expansion * (config.max_angle - narrow_angle)
    probability = float(np.clip((progress - 0.40) / 0.40, 0.0, 1.0))
    return max_distance, max_angle, probability


def success_gated_settings(config: PPOConfig, stage: int):
    if stage <= 0:
        return min(config.max_distance, 50.0), min(config.max_angle, 30.0), False, config.agent_start_clearance
    if stage == 1:
        return config.max_distance, config.max_angle, False, max(
            config.agent_start_clearance, config.wide_start_clearance
        )
    return config.max_distance, config.max_angle, True, max(
        config.agent_start_clearance, config.native_start_clearance
    )


def make_env_config(config: PPOConfig, seed, *, natural_starts=False, curriculum_stage=None):
    if config.success_gated_curriculum and curriculum_stage is not None:
        max_distance, max_angle, stage_natural, clearance = success_gated_settings(
            config, curriculum_stage
        )
        natural_starts = stage_natural
    else:
        max_distance, max_angle = config.max_distance, config.max_angle
        clearance = config.agent_start_clearance
    return SACEnvConfig(
        seed=seed,
        total_steps=config.total_steps,
        gamma=config.gamma,
        frame_stack=config.frame_stack,
        max_distance=max_distance,
        min_distance=config.min_distance,
        max_angle=max_angle,
        min_angle=config.min_angle,
        max_episode_steps=config.max_episode_steps,
        observation_mode=config.observation_mode,
        agent_start_mode=config.agent_start_mode,
        agent_start_clearance=clearance,
        block_shape=config.block_shape,
        reward_mode=config.reward_mode,
        push_point=config.push_point_reward,
        contact_bonus=config.contact_bonus,
        agent_object_proximity_weight=config.agent_object_proximity_weight,
        natural_starts=natural_starts,
        curriculum=config.curriculum and not natural_starts,
    )


def active_training_settings(progress, config: PPOConfig, curriculum_stage: int):
    if config.success_gated_curriculum:
        distance, angle, natural, clearance = success_gated_settings(
            config, curriculum_stage
        )
        return distance, angle, 1.0 if natural else 0.0, clearance
    distance, angle, probability = curriculum_settings(progress, config)
    if config.natural_starts:
        probability = 1.0
    elif not config.curriculum:
        probability = 0.0
    return distance, angle, probability, config.agent_start_clearance


@torch.no_grad()
def evaluate(policy, config: PPOConfig, seed, episodes, device, *, curriculum_stage=None):
    gated_eval = config.success_gated_curriculum and curriculum_stage is not None
    env_config = make_env_config(
        config, seed,
        natural_starts=not gated_eval,
        curriculum_stage=curriculum_stage if gated_eval else None,
    )
    successes, returns, coverages, distances, records = [], [], [], [], []
    env = make_sac_env(env_config, seed)
    try:
        for episode in range(episodes):
            episode_seed = int(seed + episode)
            obs, info = env.reset(seed=episode_seed)
            initial_distance = float(info.get("initial_goal_distance", np.nan))
            initial_angle = float(info.get("initial_angle_error", np.nan))
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action = policy.act_deterministic(state).squeeze(0).cpu().numpy()
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                length += int(info.get("action_repeat_steps", 4))
            success = bool(info.get("episode_end_reward", 0.0) > 0)
            coverage = float(info.get("coverage", env.unwrapped._get_coverage()))
            distance = float(info.get("object_goal_distance", np.nan))
            angle_error = float(info.get("object_goal_angle_error", np.nan))
            successes.append(success)
            returns.append(total_reward)
            coverages.append(coverage)
            distances.append(distance)
            records.append({
                "seed": episode_seed,
                "success": success,
                "return": total_reward,
                "length_physics_steps": length,
                "initial_goal_distance": initial_distance,
                "initial_angle_error": initial_angle,
                "final_goal_distance": distance,
                "final_angle_error": angle_error,
                "coverage": coverage,
            })
    finally:
        env.close()

    rate = float(np.mean(successes))
    total = len(successes)
    z = 1.96
    denominator = 1.0 + z * z / max(total, 1)
    center = (rate + z * z / (2 * max(total, 1))) / denominator
    margin = z * math.sqrt(
        rate * (1.0 - rate) / max(total, 1)
        + z * z / (4 * max(total, 1) ** 2)
    ) / denominator
    return {
        "episodes": total,
        "successes": int(sum(successes)),
        "success_rate": rate,
        "wilson_95_ci": [float(max(0.0, center - margin)), float(min(1.0, center + margin))],
        "mean_return": float(np.mean(returns)),
        "mean_coverage": float(np.mean(coverages)),
        "median_goal_distance": float(np.median(distances)),
        "seed_start": int(seed),
        "reset_distribution": (
            f"success-gated stage {curriculum_stage}"
            if gated_eval else "native PushT reset"
        ),
        "curriculum_stage": curriculum_stage,
        "agent_start_clearance": env_config.agent_start_clearance,
        "records": records,
    }


def compute_gae(rewards, values, next_values, durations, terminated, truncated, gamma, gae_lambda):
    """Duration-aware GAE; bootstrap truncations but stop traces at either boundary."""
    time_steps, num_envs = rewards.shape
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(num_envs, dtype=rewards.dtype, device=rewards.device)
    discounts = gamma ** durations
    # gamma is per physics step, as in SAC's action-repeat discount. Lambda is
    # per policy decision; exponentiating it by the four repeated frames makes
    # PPO's advantage traces much shorter than the configured lambda suggests.
    trace_discounts = discounts * gae_lambda
    for t in reversed(range(time_steps)):
        bootstrap = (~terminated[t]).to(rewards.dtype)
        continuation = (~(terminated[t] | truncated[t])).to(rewards.dtype)
        delta = rewards[t] + discounts[t] * next_values[t] * bootstrap - values[t]
        gae = delta + trace_discounts[t] * continuation * gae
        advantages[t] = gae
    return advantages, advantages + values


def update_policy(policy, optimizer, batch, config: PPOConfig):
    states, latents, old_log_probs, old_values, advantages, returns = batch
    count = states.shape[0]
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    last_stats = {}
    for _ in range(config.update_epochs):
        permutation = torch.randperm(count, device=states.device)
        for start in range(0, count, config.minibatch_size):
            indices = permutation[start:start + config.minibatch_size]
            log_probs, values, entropy = policy.evaluate(states[indices], latents[indices])
            ratio = torch.exp(log_probs - old_log_probs[indices])
            advantage = advantages[indices]
            unclipped = ratio * advantage
            clipped = torch.clamp(
                ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef
            ) * advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()

            clipped_values = old_values[indices] + torch.clamp(
                values - old_values[indices], -config.clip_coef, config.clip_coef
            )
            value_loss = 0.5 * torch.maximum(
                (values - returns[indices]).square(),
                (clipped_values - returns[indices]).square(),
            ).mean()
            entropy_mean = entropy.mean()
            loss = (
                policy_loss
                + config.value_coef * value_loss
                - config.entropy_coef * entropy_mean
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            last_stats = {
                "policy_loss": float(policy_loss.detach().cpu()),
                "value_loss": float(value_loss.detach().cpu()),
                "entropy": float(entropy_mean.detach().cpu()),
                "approx_kl": float((old_log_probs[indices] - log_probs).mean().detach().cpu()),
                "clip_fraction": float(((ratio - 1.0).abs() > config.clip_coef).float().mean().detach().cpu()),
                "action_std": float(policy.mean_action_std(states[indices]).detach().cpu()),
            }
    return last_stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Continue this run from a saved latest.pt checkpoint")
    parser.add_argument("--seed", type=int, default=92)
    parser.add_argument("--total-steps", type=int, default=500_000,
                        help="Total PPO policy decisions across all environments")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=512,
                        help="Policy decisions collected per environment before each update")
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--architecture", choices=("mlp", "lstm"), default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--mixture-components", type=int, default=5,
                        help="Number of Gaussian components in the action policy")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--initial-std", type=float, default=0.3)
    parser.add_argument("--min-std", type=float, default=0.05,
                        help="Floor for the Gaussian action standard deviation")
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--trajectory-interval", type=int, default=10_000)
    parser.add_argument("--trajectory-snapshot-interval", type=int, default=10)
    parser.add_argument("--max-episode-steps", type=int, default=900,
                        help="TimeLimit in physics frames; four frames per policy decision")
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--observation-mode",
                        choices=("world", "world_v1", "goal_relative", "goal_relative_v1"),
                        default="goal_relative")
    parser.add_argument("--agent-start-mode", choices=("workspace", "block_perimeter"),
                        default="workspace")
    parser.add_argument("--agent-start-clearance", type=float, default=5.0)
    parser.add_argument("--block-shape", choices=("t", "square", "rectangle", "polygon"),
                        default="rectangle")
    parser.add_argument("--reward-mode", choices=("progress", "legacy"), default="progress")
    parser.add_argument("--push-point-reward", action="store_true")
    parser.add_argument("--contact-bonus", type=float, default=0.1)
    parser.add_argument("--agent-object-proximity-weight", type=float, default=0.0)
    parser.add_argument("--min-distance", type=float, default=30.0)
    parser.add_argument("--max-distance", type=float, default=80.0)
    parser.add_argument("--min-angle", type=float, default=15.0)
    parser.add_argument("--max-angle", type=float, default=60.0)
    parser.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--staged-curriculum", action="store_true",
                        help="Start with narrow resets, widen, then mix to native starts")
    parser.add_argument("--natural-starts", action="store_true",
                        help="Train on native PushT resets from the first episode")
    parser.add_argument("--success-gated-curriculum", action="store_true")
    parser.add_argument("--wide-start-clearance", type=float, default=10.0)
    parser.add_argument("--native-start-clearance", type=float, default=15.0)
    parser.add_argument("--stage-success-threshold", type=float, default=0.70)
    return parser.parse_args()


def main():
    args = parse_args()
    config = PPOConfig(
        seed=args.seed,
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        minibatch_size=args.minibatch_size,
        update_epochs=args.update_epochs,
        architecture=args.architecture,
        hidden_dim=args.hidden_dim,
        mixture_components=args.mixture_components,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        initial_std=args.initial_std,
        min_std=args.min_std,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        trajectory_interval=args.trajectory_interval,
        trajectory_snapshot_interval=args.trajectory_snapshot_interval,
        max_episode_steps=args.max_episode_steps,
        frame_stack=args.frame_stack,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
        observation_mode=args.observation_mode,
        agent_start_mode=args.agent_start_mode,
        agent_start_clearance=args.agent_start_clearance,
        block_shape=args.block_shape,
        reward_mode=args.reward_mode,
        push_point_reward=args.push_point_reward,
        contact_bonus=args.contact_bonus,
        agent_object_proximity_weight=args.agent_object_proximity_weight,
        curriculum=args.curriculum,
        staged_curriculum=args.staged_curriculum,
        natural_starts=args.natural_starts,
        success_gated_curriculum=args.success_gated_curriculum,
        wide_start_clearance=args.wide_start_clearance,
        native_start_clearance=args.native_start_clearance,
        stage_success_threshold=args.stage_success_threshold,
    )
    if config.min_std <= 0 or config.initial_std < config.min_std:
        raise ValueError("action standard deviations must satisfy initial_std >= min_std > 0")
    if config.mixture_components < 2:
        raise ValueError("mixture-components must be at least 2")
    if min(config.total_steps, config.num_envs, config.rollout_steps,
           config.minibatch_size, config.update_epochs, config.frame_stack) < 1:
        raise ValueError("step counts, environment count, stack, and update settings must be positive")
    if config.max_episode_steps < 1 or config.eval_interval < 1 or config.eval_episodes < 1:
        raise ValueError("episode horizon and evaluation settings must be positive")
    if config.trajectory_interval < 0 or config.trajectory_snapshot_interval < 1:
        raise ValueError("trajectory interval must be non-negative and snapshot interval positive")
    if config.agent_start_clearance < 0 or not math.isfinite(config.agent_start_clearance):
        raise ValueError("agent-start-clearance must be non-negative and finite")
    if config.contact_bonus < 0 or not math.isfinite(config.contact_bonus):
        raise ValueError("contact-bonus must be non-negative and finite")
    if (
        config.agent_object_proximity_weight < 0
        or not math.isfinite(config.agent_object_proximity_weight)
    ):
        raise ValueError("agent-object-proximity-weight must be non-negative and finite")
    if not 0 <= config.stage_success_threshold <= 1:
        raise ValueError("stage-success-threshold must be between 0 and 1")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resume_data = None
    resume_step = 0
    if args.resume_checkpoint is not None:
        resume_data = torch.load(
            args.resume_checkpoint, map_location=device, weights_only=True
        )
        resume_step = int(resume_data["step"])
        saved_config = resume_data.get("config", {})
        for name in (
            "num_envs", "rollout_steps", "minibatch_size", "update_epochs",
            "hidden_dim", "architecture", "mixture_components", "learning_rate", "gamma",
            "gae_lambda", "clip_coef", "value_coef", "entropy_coef",
            "initial_std", "frame_stack", "max_episode_steps", "min_distance",
            "max_distance", "min_angle", "max_angle", "curriculum",
            "staged_curriculum", "observation_mode", "agent_start_mode",
            "agent_start_clearance", "block_shape", "reward_mode",
            "push_point_reward", "contact_bonus", "agent_object_proximity_weight",
            "success_gated_curriculum", "wide_start_clearance",
            "native_start_clearance", "stage_success_threshold",
        ):
            expected = getattr(config, name)
            recorded = saved_config.get(name, PPOConfig.__dataclass_fields__[name].default)
            if recorded != expected:
                raise ValueError(
                    f"resume checkpoint mismatch for {name}: {recorded!r} != {expected!r}"
                )
        if resume_step >= config.total_steps:
            raise ValueError("resume checkpoint is already at or beyond total_steps")

    curriculum_stage = (
        int(resume_data.get("curriculum_stage", 0))
        if config.success_gated_curriculum and resume_data is not None else 0
    )
    random_seed = config.seed + resume_step
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed) if torch.cuda.is_available() else None

    env_config = make_env_config(
        config, config.seed,
        natural_starts=config.natural_starts,
        curriculum_stage=curriculum_stage if config.success_gated_curriculum else None,
    )
    envs = [make_sac_env(env_config, config.seed + i) for i in range(config.num_envs)]
    observations = []
    episode_numbers = [0] * config.num_envs
    if resume_step and (run_dir / "episodes.csv").exists():
        with (run_dir / "episodes.csv").open(newline="", encoding="utf-8") as episode_file:
            for row in csv.DictReader(episode_file):
                env_index = int(row["env"])
                episode_numbers[env_index] = max(
                    episode_numbers[env_index], int(row["episode"]) + 1
                )
    episode_rewards = [0.0] * config.num_envs
    episode_lengths = [0] * config.num_envs
    episode_successes = [False] * config.num_envs
    episode_rows = []
    try:
        for env_index, env in enumerate(envs):
            max_distance, max_angle, probability, clearance = active_training_settings(
                resume_step / config.total_steps, config, curriculum_stage
            )
            env._reset_curriculum_wrapper.max_distance = max_distance
            # Reset wrapper stores angle limits in radians; CLI/config uses degrees.
            env._reset_curriculum_wrapper.max_angle = math.radians(max_angle)
            env._reset_curriculum_wrapper.set_natural_start_probability(probability)
            env._reset_curriculum_wrapper.agent_start_clearance = clearance
            obs, _ = env.reset(
                seed=config.seed + env_index + episode_numbers[env_index] * config.num_envs
            )
            observations.append(np.asarray(obs, dtype=np.float32))

        observation_dim = int(np.prod(envs[0].observation_space.shape))
        action_dim = int(envs[0].action_space.shape[0])
        policy = MixtureGaussianActorCritic(
            observation_dim, action_dim, config.hidden_dim,
            config.initial_std, config.min_std, config.architecture,
            config.frame_stack, config.mixture_components,
        ).to(device)
        trajectory_agent = MixtureTrajectoryAdapter(policy, device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
        if resume_data is not None:
            policy.load_state_dict(resume_data["actor_critic"])
            optimizer.load_state_dict(resume_data["optimizer"])
        config_payload = asdict(config)
        config_payload.update({
            "device": str(device),
            "observation_shape": list(envs[0].observation_space.shape),
            "action_shape": list(envs[0].action_space.shape),
            "environment": (
                f"SAC make_sac_env: {config.observation_mode} observations, "
                f"{config.block_shape} block, {config.reward_mode} reward, "
                f"agent start {config.agent_start_mode} at clearance "
                f"{config.agent_start_clearance:g}, push-point reward "
                f"{config.push_point_reward}, action repeat 4"
            ),
            "max_episode_steps_unit": "physics frames",
            "resumed_from": (
                str(args.resume_checkpoint.resolve())
                if args.resume_checkpoint is not None else None
            ),
            "demonstrations": None,
            "policy_initialization": "random",
        })
        (run_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
        )

        append_existing = bool(
            resume_step and (run_dir / "metrics.csv").exists()
            and (run_dir / "episodes.csv").exists()
        )
        with (run_dir / "metrics.csv").open(
                 "a" if append_existing else "w", newline="", encoding="utf-8"
             ) as metric_file, \
             (run_dir / "episodes.csv").open(
                 "a" if append_existing else "w", newline="", encoding="utf-8"
             ) as episode_file:
            metric_writer = csv.DictWriter(metric_file, fieldnames=[
                "step", "eval_success", "eval_return", "eval_coverage",
                "eval_distance", "policy_loss", "value_loss", "entropy",
                "approx_kl", "clip_fraction", "action_std", "curriculum_stage",
                "next_curriculum_stage", "evaluated_clearance",
                "next_agent_start_clearance",
            ])
            if not append_existing:
                metric_writer.writeheader()
            episode_writer = csv.DictWriter(episode_file, fieldnames=[
                "step", "env", "episode", "episode_reward", "episode_length",
                "episode_success", "natural_start_probability",
                "curriculum_max_distance", "curriculum_max_angle",
                "curriculum_stage", "agent_start_clearance",
            ])
            if not append_existing:
                episode_writer.writeheader()

            global_step = resume_step
            next_eval = (global_step // config.eval_interval + 1) * config.eval_interval
            next_trajectory = (
                (global_step // config.trajectory_interval + 1) * config.trajectory_interval
                if config.trajectory_interval else math.inf
            )
            best_eval = -1.0
            if resume_step and (run_dir / "best.pt").exists():
                best_checkpoint = torch.load(
                    run_dir / "best.pt", map_location=device, weights_only=True
                )
                best_eval = float(best_checkpoint["evaluation"]["success_rate"])
            started = time.time()
            last_stats = {}
            while global_step < config.total_steps:
                time_steps = min(
                    config.rollout_steps,
                    max(1, math.ceil((config.total_steps - global_step) / config.num_envs)),
                )
                obs_batch, latent_batch, logp_batch = [], [], []
                value_batch, reward_batch, next_obs_batch = [], [], []
                duration_batch, terminated_batch, truncated_batch = [], [], []

                for t in range(time_steps):
                    states = torch.as_tensor(
                        np.asarray(observations), dtype=torch.float32, device=device
                    )
                    with torch.no_grad():
                        actions, latents, log_probs, values, _ = policy.sample(states)
                    actions_np = actions.cpu().numpy().astype(np.float32)
                    latents_cpu = latents.cpu().numpy().astype(np.float32)
                    log_probs_cpu = log_probs.cpu().numpy().astype(np.float32)
                    values_cpu = values.cpu().numpy().astype(np.float32)

                    transition_next_observations = []
                    next_policy_observations = []
                    rewards, durations, terms, truncs = [], [], [], []
                    for env_index, env in enumerate(envs):
                        next_obs, reward, terminated, truncated, info = env.step(actions_np[env_index])
                        next_obs = np.asarray(next_obs, dtype=np.float32)
                        transition_next_observations.append(next_obs.copy())
                        duration = int(info.get("action_repeat_steps", 4))
                        episode_rewards[env_index] += float(info.get("undiscounted_reward", reward))
                        episode_lengths[env_index] += duration
                        episode_successes[env_index] = (
                            episode_successes[env_index]
                            or float(info.get("episode_end_reward", 0.0)) > 0.0
                        )
                        rewards.append(float(reward))
                        durations.append(duration)
                        terms.append(bool(terminated))
                        truncs.append(bool(truncated))

                        if terminated or truncated:
                            progress = min(global_step / config.total_steps, 1.0)
                            max_distance, max_angle, probability, clearance = active_training_settings(
                                progress, config, curriculum_stage
                            )
                            episode_rows.append({
                                "step": global_step + env_index + 1,
                                "env": env_index,
                                "episode": episode_numbers[env_index],
                                "episode_reward": episode_rewards[env_index],
                                "episode_length": episode_lengths[env_index],
                                "episode_success": int(episode_successes[env_index]),
                                "natural_start_probability": probability,
                                "curriculum_max_distance": max_distance,
                                "curriculum_max_angle": max_angle,
                                "curriculum_stage": curriculum_stage,
                                "agent_start_clearance": clearance,
                            })
                            episode_writer.writerow(episode_rows[-1])
                            episode_file.flush()
                            episode_numbers[env_index] += 1
                            episode_rewards[env_index] = 0.0
                            episode_lengths[env_index] = 0
                            episode_successes[env_index] = False
                            env._reset_curriculum_wrapper.max_distance = max_distance
                            env._reset_curriculum_wrapper.max_angle = math.radians(max_angle)
                            env._reset_curriculum_wrapper.set_natural_start_probability(probability)
                            env._reset_curriculum_wrapper.agent_start_clearance = clearance
                            next_obs, _ = env.reset(
                                seed=config.seed + env_index + episode_numbers[env_index] * config.num_envs
                            )
                            next_policy_observations.append(np.asarray(next_obs, dtype=np.float32))
                        else:
                            next_policy_observations.append(next_obs)

                    obs_batch.append(np.asarray(observations, dtype=np.float32))
                    latent_batch.append(latents_cpu)
                    logp_batch.append(log_probs_cpu)
                    value_batch.append(values_cpu)
                    reward_batch.append(rewards)
                    next_obs_batch.append(np.asarray(transition_next_observations, dtype=np.float32))
                    duration_batch.append(durations)
                    terminated_batch.append(terms)
                    truncated_batch.append(truncs)
                    observations = next_policy_observations

                global_step += time_steps * config.num_envs
                states_t = torch.as_tensor(np.asarray(obs_batch), dtype=torch.float32, device=device)
                latents_t = torch.as_tensor(np.asarray(latent_batch), dtype=torch.float32, device=device)
                old_log_probs_t = torch.as_tensor(np.asarray(logp_batch), dtype=torch.float32, device=device)
                values_t = torch.as_tensor(np.asarray(value_batch), dtype=torch.float32, device=device)
                rewards_t = torch.as_tensor(np.asarray(reward_batch), dtype=torch.float32, device=device)
                next_states_t = torch.as_tensor(np.asarray(next_obs_batch), dtype=torch.float32, device=device)
                durations_t = torch.as_tensor(np.asarray(duration_batch), dtype=torch.float32, device=device)
                terminated_t = torch.as_tensor(np.asarray(terminated_batch), dtype=torch.bool, device=device)
                truncated_t = torch.as_tensor(np.asarray(truncated_batch), dtype=torch.bool, device=device)
                with torch.no_grad():
                    next_values_t = policy.value(
                        next_states_t.reshape(-1, observation_dim)
                    ).reshape(time_steps, config.num_envs)
                advantages_t, returns_t = compute_gae(
                    rewards_t, values_t, next_values_t, durations_t,
                    terminated_t, truncated_t, config.gamma, config.gae_lambda,
                )
                flat_batch = (
                    states_t.reshape(-1, observation_dim),
                    latents_t.reshape(-1, action_dim),
                    old_log_probs_t.reshape(-1),
                    values_t.reshape(-1),
                    advantages_t.reshape(-1),
                    returns_t.reshape(-1),
                )
                last_stats = update_policy(policy, optimizer, flat_batch, config)

                if config.trajectory_interval and global_step >= next_trajectory:
                    trajectory_config = make_env_config(
                        config,
                        config.seed + 300_000 + global_step,
                        natural_starts=config.natural_starts,
                        curriculum_stage=(
                            curriculum_stage if config.success_gated_curriculum else None
                        ),
                    )
                    trajectory_config.curriculum = False
                    trajectory_path = (
                        run_dir / "trajectories" / f"trajectory_step{global_step:09d}.jpg"
                    )
                    save_policy_trajectory(
                        trajectory_agent,
                        trajectory_config,
                        config.seed + 300_000 + global_step,
                        trajectory_path,
                        snapshot_interval=config.trajectory_snapshot_interval,
                        checkpoint_step=global_step,
                    )
                    next_trajectory += config.trajectory_interval

                if global_step >= next_eval or global_step >= config.total_steps:
                    evaluated_stage = curriculum_stage if config.success_gated_curriculum else None
                    result = evaluate(
                        policy, config, 100_000 + global_step, config.eval_episodes, device,
                        curriculum_stage=evaluated_stage,
                    )
                    if (
                        config.success_gated_curriculum
                        and curriculum_stage < 2
                        and result["success_rate"] >= config.stage_success_threshold
                    ):
                        curriculum_stage += 1
                    _, _, _, next_clearance = active_training_settings(
                        global_step / config.total_steps, config, curriculum_stage
                    )
                    result["curriculum_stage"] = evaluated_stage
                    result["next_curriculum_stage"] = curriculum_stage
                    result["next_agent_start_clearance"] = next_clearance
                    metric_writer.writerow({
                        "step": global_step,
                        "eval_success": result["success_rate"],
                        "eval_return": result["mean_return"],
                        "eval_coverage": result["mean_coverage"],
                        "eval_distance": result["median_goal_distance"],
                        "curriculum_stage": evaluated_stage,
                        "next_curriculum_stage": curriculum_stage,
                        "evaluated_clearance": result["agent_start_clearance"],
                        "next_agent_start_clearance": next_clearance,
                        **last_stats,
                    })
                    metric_file.flush()
                    checkpoint = {
                        "actor_critic": policy.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config_payload,
                        "step": global_step,
                        "curriculum_stage": curriculum_stage,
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
