"""State-dependent Gaussian PPO with subprocess environments for PushT.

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
from dataclasses import asdict, dataclass
from pathlib import Path

faulthandler.enable(all_threads=True)
if os.name == "nt":
    # Suppress Windows crash-dialog popups for unattended training processes;
    # Python/faulthandler traces are still captured in the redirected stderr log.
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def save_checkpoint_atomic(checkpoint, path: Path):
    """Finish writing a checkpoint before exposing it as latest/best."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)

ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PPO_DIR))

from sac.train_sac import (  # noqa: E402
    Config as SACEnvConfig,
    make_sac_env,
    save_policy_trajectory,
)
from parallel_envs import make_parallel_envs  # noqa: E402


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
    observation_mode: str = "goal_relative"
    agent_start_mode: str = "workspace"
    agent_start_clearance: float = 5.0
    min_speed: float = 25.0
    block_shape: str = "rectangle"
    push_point_reward: bool = False
    reward_mode: str = "progress"
    contact_bonus: float = 0.1
    agent_object_proximity_weight: float = 0.0
    agent_object_approach_progress_weight: float = 0.0
    success_gated_curriculum: bool = False
    max_curriculum_stage: int = 2
    wide_start_clearance: float = 10.0
    native_start_clearance: float = 15.0
    stage_success_threshold: float = 0.70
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
    final_eval_episodes: int = 300
    trajectory_interval: int = 10_000
    trajectory_snapshot_interval: int = 10
    max_episode_steps: int = 900  # physics frames, not policy decisions
    block_stall_window: int = 0  # policy decisions; zero disables the cutoff
    block_stall_threshold_px: float = 1.0
    frame_stack: int = 4
    min_distance: float = 30.0
    max_distance: float = 80.0
    min_angle: float = 15.0
    max_angle: float = 60.0
    curriculum: bool = True
    staged_curriculum: bool = False
    natural_starts: bool = False


class SquashedActorCritic(nn.Module):
    """Independent MLP or frame-stack LSTM actor/value nets."""

    def __init__(self, observation_dim, action_dim=2, hidden_dim=256,
                 initial_std=0.3, min_std=0.05, architecture="mlp",
                 frame_stack=4):
        super().__init__()
        if architecture not in ("mlp", "lstm"):
            raise ValueError("architecture must be 'mlp' or 'lstm'")
        if observation_dim % frame_stack:
            raise ValueError("observation dimension must be divisible by frame_stack")
        self.architecture = architecture
        self.frame_stack = frame_stack
        self.base_observation_dim = observation_dim // frame_stack
        if architecture == "lstm":
            self.actor_body = nn.LSTM(
                self.base_observation_dim, hidden_dim, batch_first=True
            )
            self.actor_mean = nn.Linear(hidden_dim, action_dim)
            self.actor_log_std = nn.Linear(hidden_dim, action_dim)
            self.critic_body = nn.LSTM(
                self.base_observation_dim, hidden_dim, batch_first=True
            )
            self.critic_head = nn.Linear(hidden_dim, 1)
        else:
            self.actor_body = nn.Sequential(
                nn.Linear(observation_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            )
            self.actor_mean = nn.Linear(hidden_dim, action_dim)
            self.actor_log_std = nn.Linear(hidden_dim, action_dim)
            self.critic = nn.Sequential(
                nn.Linear(observation_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        self.min_log_std = math.log(min_std)
        nn.init.zeros_(self.actor_log_std.weight)
        nn.init.constant_(self.actor_log_std.bias, math.log(initial_std))

    def actor_features(self, observations):
        if self.architecture == "lstm":
            sequence = observations.reshape(
                *observations.shape[:-1], self.frame_stack, self.base_observation_dim
            )
            features, _ = self.actor_body(sequence)
            return features[..., -1, :]
        return self.actor_body(observations)

    def value(self, observations):
        if self.architecture == "lstm":
            sequence = observations.reshape(
                *observations.shape[:-1], self.frame_stack, self.base_observation_dim
            )
            features, _ = self.critic_body(sequence)
            return self.critic_head(features[..., -1, :]).squeeze(-1)
        return self.critic(observations).squeeze(-1)

    def distribution(self, observations):
        features = self.actor_features(observations)
        mean = self.actor_mean(features)
        std = self.actor_log_std(features).clamp(self.min_log_std, 1.0).exp()
        return Normal(mean, std)

    @staticmethod
    def squashed_log_prob(distribution, latent):
        action = torch.tanh(latent)
        correction = torch.log(1.0 - action.square() + 1e-6)
        return (distribution.log_prob(latent) - correction).sum(dim=-1)

    def sample(self, observations):
        distribution = self.distribution(observations)
        latent = distribution.sample()
        actions = torch.tanh(latent)
        log_prob = self.squashed_log_prob(distribution, latent)
        value = self.value(observations)
        entropy = distribution.entropy().sum(dim=-1)
        return actions, latent, log_prob, value, entropy

    @torch.no_grad()
    def act_deterministic(self, observations):
        distribution = self.distribution(observations)
        return torch.tanh(distribution.mean)

    def evaluate(self, observations, latent):
        distribution = self.distribution(observations)
        log_prob = self.squashed_log_prob(distribution, latent)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.value(observations)
        return log_prob, value, entropy


class DeterministicPolicyAdapter:
    """Expose this PPO policy through SAC's shared trajectory-rendering API."""

    def __init__(self, policy, device):
        self.policy = policy
        self.device = device

    @torch.no_grad()
    def act(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError("trajectory rendering requires deterministic actions")
        state = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return self.policy.act_deterministic(state).squeeze(0).cpu().numpy()


def native_probability(progress):
    """Match SAC's linear reset-mixture schedule (0 by 5%, 1 by 80%)."""
    return float(np.clip((progress - 0.05) / 0.75, 0.0, 1.0))


def curriculum_settings(progress, config: PPOConfig, stage=0):
    """Return reset range and native-start mixture for the current training stage."""
    if config.success_gated_curriculum:
        if stage <= 0:
            return min(config.max_distance, 50.0), min(config.max_angle, 30.0), 0.0
        if stage == 1:
            return config.max_distance, config.max_angle, 0.0
        return config.max_distance, config.max_angle, 1.0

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


def curriculum_clearance(config: PPOConfig, stage=0):
    if not config.success_gated_curriculum:
        return config.agent_start_clearance
    if stage <= 0:
        return config.agent_start_clearance
    if stage == 1:
        return max(config.agent_start_clearance, config.wide_start_clearance)
    return max(config.agent_start_clearance, config.native_start_clearance)


def make_env_config(
    config: PPOConfig, seed, *, natural_starts=False, agent_start_clearance=None
):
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
        block_stall_window=config.block_stall_window,
        block_stall_threshold_px=config.block_stall_threshold_px,
        observation_mode=config.observation_mode,
        agent_start_mode=config.agent_start_mode,
        agent_start_clearance=(
            config.agent_start_clearance
            if agent_start_clearance is None else agent_start_clearance
        ),
        min_speed=config.min_speed,
        block_shape=config.block_shape,
        push_point=config.push_point_reward,
        reward_mode=config.reward_mode,
        contact_bonus=config.contact_bonus,
        agent_object_proximity_weight=config.agent_object_proximity_weight,
        agent_object_approach_progress_weight=config.agent_object_approach_progress_weight,
        natural_starts=natural_starts,
        curriculum=config.curriculum and not natural_starts,
    )


@torch.no_grad()
def evaluate(policy, config: PPOConfig, seed, episodes, device, *, curriculum_stage=None):
    gated_eval = config.success_gated_curriculum and curriculum_stage is not None
    natural_starts = not gated_eval or curriculum_stage >= 2
    clearance = (
        curriculum_clearance(config, curriculum_stage)
        if gated_eval else config.agent_start_clearance
    )
    env_config = make_env_config(
        config, seed, natural_starts=natural_starts,
        agent_start_clearance=clearance,
    )
    successes, returns, coverages, distances, records = [], [], [], [], []
    env = make_sac_env(env_config, seed)
    if gated_eval and curriculum_stage < 2:
        max_distance, max_angle, probability = curriculum_settings(
            0.0, config, curriculum_stage
        )
        reset_wrapper = env._reset_curriculum_wrapper
        reset_wrapper.max_distance = max_distance
        reset_wrapper.max_angle = math.radians(max_angle)
        reset_wrapper.set_natural_start_probability(probability)
        reset_wrapper.agent_start_clearance = clearance
    try:
        for episode in range(episodes):
            episode_seed = int(seed + episode)
            obs, info = env.reset(seed=episode_seed)
            initial_distance = float(info.get("initial_goal_distance", np.nan))
            initial_angle = float(info.get("initial_angle_error", np.nan))
            initial_agent_clearance = float(info.get("agent_object_distance", np.nan))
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
                "initial_agent_object_distance": initial_agent_clearance,
                "final_goal_distance": distance,
                "final_angle_error": angle_error,
                "coverage": coverage,
                "block_stall_truncated": bool(
                    info.get("block_stall_truncated", False)
                ),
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
    if not gated_eval:
        reset_distribution = "native PushT reset"
    elif curriculum_stage == 0:
        reset_distribution = (
            f"narrow curriculum (max distance 50, max angle 30 deg, "
            f"pusher clearance {clearance:g})"
        )
    elif curriculum_stage == 1:
        reset_distribution = (
            f"wide curriculum (max distance {config.max_distance:g}, "
            f"max angle {config.max_angle:g} deg, pusher clearance {clearance:g})"
        )
    else:
        reset_distribution = f"native PushT reset (pusher clearance {clearance:g})"
    return {
        "episodes": total,
        "successes": int(sum(successes)),
        "success_rate": rate,
        "wilson_95_ci": [float(max(0.0, center - margin)), float(min(1.0, center + margin))],
        "mean_return": float(np.mean(returns)),
        "mean_coverage": float(np.mean(coverages)),
        "median_goal_distance": float(np.median(distances)),
        "seed_start": int(seed),
        "reset_distribution": reset_distribution,
        "curriculum_stage": curriculum_stage if gated_eval else None,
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
                "action_std": float(policy.distribution(states[indices]).scale.mean().detach().cpu()),
            }
    return last_stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Continue this run from a saved latest.pt checkpoint")
    parser.add_argument("--allow-learning-rate-override", action="store_true",
                        help="Allow a different learning rate when resuming and apply it to Adam")
    parser.add_argument("--allow-resume-environment-override", action="store_true",
                        help="Allow only min_speed and block_stall_window to change when resuming")
    parser.add_argument("--allow-num-envs-override", action="store_true",
                        help="Allow a different number of rollout workers when resuming")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Compute device for policy inference and PPO updates")
    parser.add_argument("--seed", type=int, default=92)
    parser.add_argument("--total-steps", type=int, default=500_000,
                        help="Total PPO policy decisions across all environments")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=512,
                        help="Policy decisions collected per environment before each update")
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--architecture", choices=("mlp", "lstm"), default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=256,
                        help="Actor and critic hidden width")
    parser.add_argument(
        "--observation-mode",
        choices=("world", "world_v1", "world_v2", "world_block_sincos", "goal_relative", "goal_relative_v1"),
        default="goal_relative",
        help="Vector observations; world_block_sincos omits goal pose and encodes block angle as cosine/sine",
    )
    parser.add_argument(
        "--agent-start-mode", choices=("workspace", "block_perimeter"),
        default="workspace",
        help="Sample the pusher in the workspace or just outside the block perimeter",
    )
    parser.add_argument(
        "--agent-start-clearance", type=float, default=5.0,
        help="Gap in pixels between the pusher surface and block when using block_perimeter",
    )
    parser.add_argument("--min-speed", type=float, default=25.0,
                        help="Minimum nonzero pusher speed in pixels per second")
    parser.add_argument(
        "--block-shape", choices=("t", "square", "rectangle", "polygon"),
        default="rectangle",
    )
    parser.add_argument(
        "--push-point-reward", action="store_true",
        help="Add push-point progress reward without changing the world observation",
    )
    parser.add_argument(
        "--reward-mode", choices=("progress", "legacy"), default="progress",
        help="Use progress shaping or legacy dense pusher-to-block proximity reward",
    )
    parser.add_argument("--contact-bonus", type=float, default=0.1,
                        help="Reward for the first contact event in an episode")
    parser.add_argument("--agent-object-proximity-weight", type=float, default=0.0,
                        help="Dense weight for (1 - pusher-block distance / 512); 0 disables")
    parser.add_argument("--agent-object-approach-progress-weight", type=float, default=0.0,
                        help="Potential-based reward for reducing pusher-block distance; 0 disables")
    parser.add_argument(
        "--success-gated-curriculum", action="store_true",
        help="Advance from narrow to wide and native starts only after evaluation success",
    )
    parser.add_argument(
        "--max-curriculum-stage", type=int, choices=(0, 1, 2), default=2,
        help="Highest success-gated stage: 0 narrow, 1 wide, 2 native (default)",
    )
    parser.add_argument("--wide-start-clearance", type=float, default=10.0)
    parser.add_argument("--native-start-clearance", type=float, default=15.0)
    parser.add_argument("--stage-success-threshold", type=float, default=0.70)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--initial-std", type=float, default=0.3)
    parser.add_argument("--min-std", type=float, default=0.05,
                        help="Floor for the Gaussian action standard deviation")
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--final-eval-episodes", type=int, default=300,
                        help="Episodes in the final deterministic policy evaluation")
    parser.add_argument(
        "--trajectory-interval", type=int, default=10_000,
        help="Save a deterministic trajectory image every N decisions; 0 disables",
    )
    parser.add_argument(
        "--trajectory-snapshot-interval", type=int, default=10,
        help="Overlay the block every N policy decisions in each trajectory",
    )
    parser.add_argument("--max-episode-steps", type=int, default=900,
                        help="TimeLimit in physics frames; four frames per policy decision")
    parser.add_argument("--block-stall-window", type=int, default=0,
                        help="Truncate after this many decisions with < threshold COM movement; 0 disables")
    parser.add_argument("--block-stall-threshold-px", type=float, default=1.0,
                        help="Cumulative block-COM path threshold over the stall window")
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--min-distance", type=float, default=30.0)
    parser.add_argument("--max-distance", type=float, default=80.0)
    parser.add_argument("--min-angle", type=float, default=15.0)
    parser.add_argument("--max-angle", type=float, default=60.0)
    parser.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--staged-curriculum", action="store_true",
                        help="Start with narrow resets, widen, then mix to native starts")
    parser.add_argument("--natural-starts", action="store_true",
                        help="Train on native PushT resets from the first episode")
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
        observation_mode=args.observation_mode,
        agent_start_mode=args.agent_start_mode,
        agent_start_clearance=args.agent_start_clearance,
        min_speed=args.min_speed,
        block_shape=args.block_shape,
        push_point_reward=args.push_point_reward,
        reward_mode=args.reward_mode,
        contact_bonus=args.contact_bonus,
        agent_object_proximity_weight=args.agent_object_proximity_weight,
        agent_object_approach_progress_weight=args.agent_object_approach_progress_weight,
        success_gated_curriculum=args.success_gated_curriculum,
        max_curriculum_stage=args.max_curriculum_stage,
        wide_start_clearance=args.wide_start_clearance,
        native_start_clearance=args.native_start_clearance,
        stage_success_threshold=args.stage_success_threshold,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        initial_std=args.initial_std,
        min_std=args.min_std,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        final_eval_episodes=args.final_eval_episodes,
        trajectory_interval=args.trajectory_interval,
        trajectory_snapshot_interval=args.trajectory_snapshot_interval,
        max_episode_steps=args.max_episode_steps,
        block_stall_window=args.block_stall_window,
        block_stall_threshold_px=args.block_stall_threshold_px,
        frame_stack=args.frame_stack,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
        curriculum=args.curriculum,
        staged_curriculum=args.staged_curriculum,
        natural_starts=args.natural_starts,
    )
    if config.min_std <= 0 or config.initial_std < config.min_std:
        raise ValueError("action standard deviations must satisfy initial_std >= min_std > 0")
    if min(config.total_steps, config.num_envs, config.rollout_steps,
           config.minibatch_size, config.update_epochs, config.frame_stack,
           config.hidden_dim) < 1:
        raise ValueError("step counts, environment count, stack, and update settings must be positive")
    if (config.max_episode_steps < 1 or config.eval_interval < 1
            or config.eval_episodes < 1 or config.final_eval_episodes < 1):
        raise ValueError("episode horizon and evaluation settings must be positive")
    if not math.isfinite(config.agent_start_clearance) or config.agent_start_clearance < 0:
        raise ValueError("agent-start-clearance must be a non-negative finite number")
    if not math.isfinite(config.min_speed) or not 0 < config.min_speed <= 130.0:
        raise ValueError("min-speed must be positive and no greater than 130 px/s")
    if not math.isfinite(config.contact_bonus) or config.contact_bonus < 0:
        raise ValueError("contact-bonus must be a non-negative finite number")
    if (
        not math.isfinite(config.agent_object_proximity_weight)
        or config.agent_object_proximity_weight < 0
    ):
        raise ValueError("agent-object-proximity-weight must be non-negative")
    if (not math.isfinite(config.agent_object_approach_progress_weight)
            or config.agent_object_approach_progress_weight < 0):
        raise ValueError("agent-object-approach-progress-weight must be non-negative")
    if any(
        not math.isfinite(value) or value < 0
        for value in (config.wide_start_clearance, config.native_start_clearance)
    ):
        raise ValueError("curriculum clearances must be non-negative finite numbers")
    if not math.isfinite(config.stage_success_threshold) or not 0 <= config.stage_success_threshold <= 1:
        raise ValueError("stage-success-threshold must be between 0 and 1")
    if not 0 <= config.min_distance <= config.max_distance:
        raise ValueError("distance limits must satisfy 0 <= min-distance <= max-distance")
    if not 0 <= config.min_angle <= config.max_angle <= 180:
        raise ValueError("angle limits must satisfy 0 <= min-angle <= max-angle <= 180")
    if config.trajectory_interval < 0 or config.trajectory_snapshot_interval < 1:
        raise ValueError("trajectory interval must be non-negative and snapshot interval positive")
    if config.block_stall_window < 0:
        raise ValueError("block-stall-window must be non-negative")
    if (not math.isfinite(config.block_stall_threshold_px)
            or config.block_stall_threshold_px < 0):
        raise ValueError("block-stall-threshold-px must be non-negative and finite")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    resume_data = None
    resume_step = 0
    resume_config_overrides = {}
    if args.resume_checkpoint is not None:
        resume_data = torch.load(
            args.resume_checkpoint, map_location=device, weights_only=True
        )
        resume_step = int(resume_data["step"])
        saved_config = resume_data.get("config", {})
        for name in (
            "num_envs", "rollout_steps", "minibatch_size", "update_epochs",
            "hidden_dim", "architecture", "gamma",
            "gae_lambda", "clip_coef", "value_coef", "entropy_coef",
            "initial_std", "frame_stack", "max_episode_steps", "block_shape", "min_distance",
            "block_stall_window", "block_stall_threshold_px",
            "max_distance", "min_angle", "max_angle", "curriculum",
            "staged_curriculum", "observation_mode", "agent_start_mode",
            "agent_start_clearance", "success_gated_curriculum", "max_curriculum_stage",
            "min_speed",
            "wide_start_clearance", "native_start_clearance",
            "stage_success_threshold", "push_point_reward",
            "reward_mode", "contact_bonus", "agent_object_proximity_weight",
            "agent_object_approach_progress_weight",
        ):
            expected = getattr(config, name)
            recorded = saved_config.get(name, PPOConfig.__dataclass_fields__[name].default)
            if recorded != expected:
                if name == "num_envs" and args.allow_num_envs_override:
                    resume_config_overrides[name] = {
                        "checkpoint": recorded,
                        "continued_run": expected,
                    }
                    continue
                if (args.allow_resume_environment_override
                        and name in {"min_speed", "block_stall_window"}):
                    resume_config_overrides[name] = {
                        "checkpoint": recorded,
                        "continued_run": expected,
                    }
                    continue
                raise ValueError(
                    f"resume checkpoint mismatch for {name}: {recorded!r} != {expected!r}"
                )
        saved_learning_rate = saved_config.get(
            "learning_rate", PPOConfig.learning_rate
        )
        if (saved_learning_rate != config.learning_rate
                and not args.allow_learning_rate_override):
            raise ValueError(
                "resume checkpoint mismatch for learning_rate; pass "
                "--allow-learning-rate-override to change it"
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

    initial_distance, initial_angle, initial_probability = curriculum_settings(
        resume_step / config.total_steps, config, curriculum_stage
    )
    initial_clearance = curriculum_clearance(config, curriculum_stage)
    initial_natural_starts = config.natural_starts or initial_probability >= 1.0
    env_config = make_env_config(
        config, config.seed, natural_starts=initial_natural_starts,
        agent_start_clearance=initial_clearance,
    )
    env_config.max_distance = initial_distance
    env_config.max_angle = initial_angle
    envs = make_parallel_envs(env_config, config.seed, config.num_envs)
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
    episode_stall_truncations = [False] * config.num_envs
    episode_rows = []
    try:
        for env_index, env in enumerate(envs):
            max_distance, max_angle, probability = curriculum_settings(
                resume_step / config.total_steps, config, curriculum_stage
            )
            if config.natural_starts:
                probability = 1.0
            elif not config.curriculum:
                probability = 0.0
            env._reset_curriculum_wrapper.max_distance = max_distance
            # Reset wrapper stores angle limits in radians; CLI/config uses degrees.
            env._reset_curriculum_wrapper.max_angle = math.radians(max_angle)
            env._reset_curriculum_wrapper.agent_start_clearance = initial_clearance
            env._reset_curriculum_wrapper.set_natural_start_probability(probability)
            obs, _ = env.reset(
                seed=config.seed + env_index + episode_numbers[env_index] * config.num_envs
            )
            observations.append(np.asarray(obs, dtype=np.float32))

        observation_dim = int(np.prod(envs[0].observation_space.shape))
        action_dim = int(envs[0].action_space.shape[0])
        policy = SquashedActorCritic(
            observation_dim, action_dim, config.hidden_dim,
            config.initial_std, config.min_std, config.architecture,
            config.frame_stack
        ).to(device)
        trajectory_policy = DeterministicPolicyAdapter(policy, device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
        if resume_data is not None:
            policy.load_state_dict(resume_data["actor_critic"])
            optimizer.load_state_dict(resume_data["optimizer"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = config.learning_rate
        config_payload = asdict(config)
        config_payload.update({
            "environment_execution": "one subprocess per environment",
            "device": str(device),
            "observation_shape": list(envs[0].observation_space.shape),
            "action_shape": list(envs[0].action_space.shape),
            "environment": (
                f"SAC make_sac_env: {config.observation_mode} observations, "
                f"agent start {config.agent_start_mode} at clearance {initial_clearance:g}, "
                f"minimum nonzero pusher speed {config.min_speed:g}px/s, "
                f"{config.block_shape} block, {config.reward_mode} reward, "
                f"contact bonus {config.contact_bonus:g}, "
                f"pusher-proximity weight {config.agent_object_proximity_weight:g}, "
                f"pusher-approach-progress weight "
                f"{config.agent_object_approach_progress_weight:g}, "
                f"push-point reward {config.push_point_reward}, action repeat 4, "
                f"block-stall window {config.block_stall_window} policy decisions "
                f"at {config.block_stall_threshold_px:g}px"
            ),
            "max_episode_steps_unit": "physics frames",
            "resumed_from": (
                str(args.resume_checkpoint.resolve())
                if args.resume_checkpoint is not None else None
            ),
            "resume_config_overrides": resume_config_overrides,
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
                "block_stall_truncated",
            ])
            if not append_existing:
                episode_writer.writeheader()

            global_step = resume_step
            next_eval = (global_step // config.eval_interval + 1) * config.eval_interval
            best_eval = -1.0
            best_stage = None
            best_by_stage = {}
            if config.success_gated_curriculum:
                for stage in range(config.max_curriculum_stage + 1):
                    stage_file = run_dir / f"best_stage{stage}.pt"
                    if stage_file.exists():
                        stage_checkpoint = torch.load(
                            stage_file, map_location=device, weights_only=True
                        )
                        best_by_stage[stage] = float(stage_checkpoint["evaluation"]["success_rate"])
            if resume_step and (run_dir / "best.pt").exists():
                best_checkpoint = torch.load(
                    run_dir / "best.pt", map_location=device, weights_only=True
                )
                best_eval = float(best_checkpoint["evaluation"]["success_rate"])
                if config.success_gated_curriculum:
                    best_stage = best_checkpoint["evaluation"].get("curriculum_stage")
                    if best_stage is not None:
                        best_by_stage[best_stage] = max(
                            best_by_stage.get(best_stage, -1.0), best_eval
                        )
            started = time.time()
            last_stats = {}
            trajectory_dir = run_dir / "trajectories"
            next_trajectory_step = (
                (global_step // config.trajectory_interval + 1)
                * config.trajectory_interval
                if config.trajectory_interval > 0 else None
            )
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
                        env.step_async(actions_np[env_index])
                    for env_index, env in enumerate(envs):
                        next_obs, reward, terminated, truncated, info = env.step_wait()
                        next_obs = np.asarray(next_obs, dtype=np.float32)
                        transition_next_observations.append(next_obs.copy())
                        duration = int(info.get("action_repeat_steps", 4))
                        episode_rewards[env_index] += float(info.get("undiscounted_reward", reward))
                        episode_lengths[env_index] += duration
                        episode_successes[env_index] = (
                            episode_successes[env_index]
                            or float(info.get("episode_end_reward", 0.0)) > 0.0
                        )
                        episode_stall_truncations[env_index] = (
                            episode_stall_truncations[env_index]
                            or bool(info.get("block_stall_truncated", False))
                        )
                        rewards.append(float(reward))
                        durations.append(duration)
                        terms.append(bool(terminated))
                        truncs.append(bool(truncated))

                        if terminated or truncated:
                            progress = min(global_step / config.total_steps, 1.0)
                            max_distance, max_angle, probability = curriculum_settings(
                                progress, config, curriculum_stage
                            )
                            if config.natural_starts:
                                probability = 1.0
                            elif not config.curriculum:
                                probability = 0.0
                            episode_rows.append({
                                "step": global_step + env_index + 1,
                                "env": env_index,
                                "episode": episode_numbers[env_index],
                                "episode_reward": episode_rewards[env_index],
                                "episode_length": episode_lengths[env_index],
                                "episode_success": int(episode_successes[env_index]),
                                "block_stall_truncated": int(
                                    episode_stall_truncations[env_index]
                                ),
                                "natural_start_probability": probability,
                                "curriculum_max_distance": max_distance,
                                "curriculum_max_angle": max_angle,
                                "curriculum_stage": curriculum_stage,
                                "agent_start_clearance": curriculum_clearance(
                                    config, curriculum_stage
                                ),
                            })
                            episode_writer.writerow(episode_rows[-1])
                            episode_file.flush()
                            episode_numbers[env_index] += 1
                            episode_rewards[env_index] = 0.0
                            episode_lengths[env_index] = 0
                            episode_successes[env_index] = False
                            episode_stall_truncations[env_index] = False
                            env._reset_curriculum_wrapper.max_distance = max_distance
                            env._reset_curriculum_wrapper.max_angle = math.radians(max_angle)
                            env._reset_curriculum_wrapper.agent_start_clearance = (
                                curriculum_clearance(config, curriculum_stage)
                            )
                            env._reset_curriculum_wrapper.set_natural_start_probability(probability)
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

                if (
                    next_trajectory_step is not None
                    and global_step >= next_trajectory_step
                ):
                    trajectory = save_policy_trajectory(
                        trajectory_policy,
                        env_config,
                        200_000 + global_step,
                        trajectory_dir / f"trajectory_step{global_step:09d}.jpg",
                        config.trajectory_snapshot_interval,
                        checkpoint_step=global_step,
                    )
                    print(
                        f"saved policy trajectory: {trajectory['image']}", flush=True
                    )
                    next_trajectory_step = (
                        (global_step // config.trajectory_interval) + 1
                    ) * config.trajectory_interval

                if global_step >= next_eval or global_step >= config.total_steps:
                    evaluated_stage = curriculum_stage if config.success_gated_curriculum else None
                    result = evaluate(
                        policy, config, 800_000, config.eval_episodes,
                        device, curriculum_stage=evaluated_stage,
                    )
                    previous_stage = curriculum_stage
                    if (
                        config.success_gated_curriculum
                        and curriculum_stage < config.max_curriculum_stage
                        and result["success_rate"] >= config.stage_success_threshold
                    ):
                        curriculum_stage += 1
                    next_distance, next_angle, next_probability = curriculum_settings(
                        global_step / config.total_steps, config, curriculum_stage
                    )
                    if config.natural_starts:
                        next_probability = 1.0
                    elif not config.curriculum:
                        next_probability = 0.0
                    next_clearance = curriculum_clearance(config, curriculum_stage)
                    env_config.max_distance = next_distance
                    env_config.max_angle = next_angle
                    env_config.agent_start_clearance = next_clearance
                    env_config.natural_starts = (
                        config.natural_starts or next_probability >= 1.0
                    )
                    env_config.curriculum = config.curriculum and not env_config.natural_starts
                    for env in envs:
                        env._reset_curriculum_wrapper.max_distance = next_distance
                        env._reset_curriculum_wrapper.max_angle = math.radians(next_angle)
                        env._reset_curriculum_wrapper.agent_start_clearance = next_clearance
                        env._reset_curriculum_wrapper.set_natural_start_probability(
                            next_probability
                        )
                    metric_writer.writerow({
                        "step": global_step,
                        "eval_success": result["success_rate"],
                        "eval_return": result["mean_return"],
                        "eval_coverage": result["mean_coverage"],
                        "eval_distance": result["median_goal_distance"],
                        "curriculum_stage": evaluated_stage,
                        "next_curriculum_stage": curriculum_stage,
                        "evaluated_clearance": result["records"][0][
                            "initial_agent_object_distance"
                        ] if result["records"] else next_clearance,
                        "next_agent_start_clearance": next_clearance,
                        **last_stats,
                    })
                    metric_file.flush()
                    checkpoint = {
                        "actor_critic": policy.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config_payload,
                        "step": global_step,
                        "evaluation": result,
                        "curriculum_stage": curriculum_stage,
                    }
                    save_checkpoint_atomic(checkpoint, run_dir / "latest.pt")
                    (run_dir / f"eval_{global_step:09d}.json").write_text(
                        json.dumps(result, indent=2) + "\n", encoding="utf-8"
                    )
                    if config.success_gated_curriculum:
                        if result["success_rate"] > best_by_stage.get(evaluated_stage, -1.0):
                            best_by_stage[evaluated_stage] = result["success_rate"]
                            save_checkpoint_atomic(
                                checkpoint, run_dir / f"best_stage{evaluated_stage}.pt"
                            )
                            if best_stage is None or evaluated_stage >= best_stage:
                                best_stage = evaluated_stage
                                best_eval = result["success_rate"]
                                save_checkpoint_atomic(checkpoint, run_dir / "best.pt")
                    elif result["success_rate"] > best_eval:
                        best_eval = result["success_rate"]
                        save_checkpoint_atomic(checkpoint, run_dir / "best.pt")
                    elapsed = time.time() - started
                    print(
                        f"step={global_step:,}/{config.total_steps:,} "
                        f"eval_success={result['successes']}/{result['episodes']} "
                        f"stage={previous_stage}->{curriculum_stage} "
                        f"coverage={result['mean_coverage']:.3f} "
                        f"distance={result['median_goal_distance']:.1f} "
                        f"start_clearance={next_clearance:g} "
                        f"std={last_stats.get('action_std', float('nan')):.3f} "
                        f"fps={(global_step - resume_step) / max(elapsed, 1):.1f} "
                        f"elapsed={elapsed / 3600:.2f}h",
                        flush=True,
                    )
                    next_eval += config.eval_interval
    finally:
        for env in envs:
            env.close()

    if global_step >= config.total_steps:
        final_result = evaluate(
            policy, config, 800_000, config.final_eval_episodes, device,
            curriculum_stage=(
                curriculum_stage if config.success_gated_curriculum else None
            ),
        )
        final_result["curriculum_stage_evaluated"] = (
            curriculum_stage if config.success_gated_curriculum else None
        )
        final_path = run_dir / f"eval_final_{config.final_eval_episodes}.json"
        final_path.write_text(json.dumps(final_result, indent=2) + "\n", encoding="utf-8")
        save_checkpoint_atomic({
            "actor_critic": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config_payload,
            "step": global_step,
            "evaluation": final_result,
            "curriculum_stage": curriculum_stage,
            "best_success_rate": best_eval,
        }, run_dir / "final.pt")
        print(
            f"FINAL step={global_step:,} stage={curriculum_stage} "
            f"success={final_result['successes']}/{final_result['episodes']} "
            f"CI={final_result['wilson_95_ci']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
