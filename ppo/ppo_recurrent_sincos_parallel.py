"""Parallel PPO with persistent LSTM memory and state-dependent Gaussian actions."""

from __future__ import annotations

import argparse
import ctypes
import csv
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
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

from ppo_mixture_native import compute_gae
from parallel_envs import make_parallel_envs
from sac.train_sac import Config as SACConfig, make_sac_env


def atomic_save(payload, path: Path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@dataclass
class Config:
    seed: int = 301
    architecture: str = "lstm"  # persistent `lstm` or feedforward `mlp`
    total_steps: int = 15_000_000
    conditional_stop_step: int = 10_000_000
    conditional_stop_success: float = 0.90
    num_envs: int = 6
    rollout_steps: int = 512
    sequence_minibatch_size: int = 4
    update_epochs: int = 10
    hidden_dim: int = 256
    frame_stack: int = 1
    learning_rate: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.005
    target_kl: float = 0.0  # zero disables KL early stopping
    max_grad_norm: float = 0.5
    initial_std: float = 0.3
    min_std: float = 0.05
    eval_interval: int = 50_000
    eval_episodes: int = 50
    final_eval_episodes: int = 300
    max_episode_steps: int = 300  # physics frames; action repeat is four
    block_stall_window: int = 0  # policy decisions; zero disables the cutoff
    block_stall_threshold_px: float = 1.0
    observation_mode: str = "world_block_sincos"
    reward_mode: str = "progress"
    contact_bonus: float = 0.1
    block_shape: str = "rectangle"
    agent_start_mode: str = "block_perimeter"
    agent_start_clearance: float = 5.0
    min_speed: float = 25.0
    wide_agent_start_clearance: float = 10.0
    min_distance: float = 30.0
    max_distance: float = 80.0
    min_angle: float = 15.0
    max_angle: float = 60.0
    curriculum_success_threshold: float = 0.70
    curriculum_consecutive_evals: int = 1


class ContinuousActorCritic(nn.Module):
    """Diagonal tanh-Gaussian actor with recurrent or MLP state encoder."""

    def __init__(self, obs_dim: int, config: Config):
        super().__init__()
        self.recurrent = config.architecture == "lstm"
        self.hidden_dim = config.hidden_dim
        if self.recurrent:
            self.actor_core = nn.LSTM(obs_dim, config.hidden_dim, batch_first=True)
            self.critic_core = nn.LSTM(obs_dim, config.hidden_dim, batch_first=True)
        elif config.architecture == "mlp":
            self.actor_core = nn.Sequential(
                nn.Linear(obs_dim, config.hidden_dim), nn.Tanh(),
                nn.Linear(config.hidden_dim, config.hidden_dim), nn.Tanh(),
            )
            self.critic_core = nn.Sequential(
                nn.Linear(obs_dim, config.hidden_dim), nn.Tanh(),
                nn.Linear(config.hidden_dim, config.hidden_dim), nn.Tanh(),
            )
        else:
            raise ValueError("architecture must be lstm or mlp")
        self.mean = nn.Linear(config.hidden_dim, 2)
        self.value = nn.Linear(config.hidden_dim, 1)
        self.log_std = nn.Linear(config.hidden_dim, 2)
        self.min_log_std = math.log(config.min_std)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, math.log(config.initial_std))

    def initial_state(self, batch: int, device):
        if not self.recurrent:
            return None
        p = next(self.parameters())
        z = p.new_zeros((1, batch, self.hidden_dim), device=device)
        return z, z.clone()

    @staticmethod
    def _zero_done(state, dones):
        if state is None:
            return None
        keep = (1.0 - dones.to(dtype=state[0].dtype)).view(1, -1, 1)
        return state[0] * keep, state[1] * keep

    def _step_features(self, obs, core, state):
        if self.recurrent:
            features, next_state = core(obs[:, None, :], state)
            return features[:, 0], next_state
        return core(obs), None

    def step(self, obs, actor_state, critic_state, deterministic=False):
        actor_features, actor_next = self._step_features(obs, self.actor_core, actor_state)
        critic_features, critic_next = self._step_features(obs, self.critic_core, critic_state)
        mean = self.mean(actor_features)
        std = self.log_std(actor_features).clamp(self.min_log_std, 1.0).exp()
        dist = Normal(mean, std)
        latent = mean if deterministic else dist.rsample()
        action = torch.tanh(latent)
        logp = dist.log_prob(latent).sum(-1)
        logp -= torch.log(1.0 - action.square() + 1e-6).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.value(critic_features).squeeze(-1)
        return action, latent, logp, value, entropy, actor_next, critic_next

    def value_step(self, obs, critic_state):
        features, next_state = self._step_features(obs, self.critic_core, critic_state)
        return self.value(features).squeeze(-1), next_state

    def evaluate_sequences(self, obs, latents, actor_state=None, critic_state=None):
        if self.recurrent:
            actor_features, _ = self.actor_core(obs, actor_state)
            critic_features, _ = self.critic_core(obs, critic_state)
        else:
            batch, steps, dim = obs.shape
            actor_features = self.actor_core(obs.reshape(batch * steps, dim)).reshape(
                batch, steps, self.hidden_dim
            )
            critic_features = self.critic_core(obs.reshape(batch * steps, dim)).reshape(
                batch, steps, self.hidden_dim
            )
        mean = self.mean(actor_features)
        std = self.log_std(actor_features).clamp(self.min_log_std, 1.0).exp()
        dist = Normal(mean, std)
        logp = dist.log_prob(latents).sum(-1)
        action = torch.tanh(latents)
        logp -= torch.log(1.0 - action.square() + 1e-6).sum(-1)
        entropy = dist.entropy().sum(-1)
        values = self.value(critic_features).squeeze(-1)
        return logp, values, entropy, std


def milestone_should_stop(stage, success_rate, threshold):
    """The milestone is met only by a strictly greater wide-start rate."""
    return stage == 1 and success_rate > threshold


def update_policy(policy, optimizer, data, config: Config):
    obs = data["obs"]
    latents = data["latents"]
    old_logp = data["logp"]
    old_values = data["values"]
    advantages = data["advantages"]
    returns = data["returns"]
    time_steps, num_envs, obs_dim = obs.shape
    segments = []
    for env_i in range(num_envs):
        begin = 0
        for t in range(time_steps):
            if data["episode_ends"][t, env_i]:
                segments.append((env_i, begin, t + 1))
                begin = t + 1
        if begin < time_steps:
            segments.append((env_i, begin, time_steps))
    valid_adv = torch.cat([advantages[a:b, e] for e, a, b in segments])
    advantages = (advantages - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-8)

    segment_order = np.arange(len(segments))
    last_stats = {}
    for _ in range(config.update_epochs):
        np.random.shuffle(segment_order)
        stop_early = False
        for off in range(0, len(segment_order), config.sequence_minibatch_size):
            chosen = [segments[i] for i in segment_order[off:off + config.sequence_minibatch_size]]
            batch_size = len(chosen)
            max_len = max(end - start for _, start, end in chosen)
            bo = obs.new_zeros((batch_size, max_len, obs_dim))
            bl = latents.new_zeros((batch_size, max_len, 2))
            blog = old_logp.new_zeros((batch_size, max_len))
            bv = old_values.new_zeros((batch_size, max_len))
            ba = advantages.new_zeros((batch_size, max_len))
            br = returns.new_zeros((batch_size, max_len))
            mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=obs.device)
            ah, ac, ch, cc = [], [], [], []
            for row, (env_i, start, end) in enumerate(chosen):
                n = end - start
                bo[row, :n] = obs[start:end, env_i]
                bl[row, :n] = latents[start:end, env_i]
                blog[row, :n] = old_logp[start:end, env_i]
                bv[row, :n] = old_values[start:end, env_i]
                ba[row, :n] = advantages[start:end, env_i]
                br[row, :n] = returns[start:end, env_i]
                mask[row, :n] = True
                if policy.recurrent:
                    ah.append(data["ah"][start, env_i]); ac.append(data["ac"][start, env_i])
                    ch.append(data["ch"][start, env_i]); cc.append(data["cc"][start, env_i])
            if policy.recurrent:
                a0 = (torch.stack(ah).unsqueeze(0), torch.stack(ac).unsqueeze(0))
                c0 = (torch.stack(ch).unsqueeze(0), torch.stack(cc).unsqueeze(0))
            else:
                a0 = c0 = None
            logp, values, entropy, std = policy.evaluate_sequences(bo, bl, a0, c0)
            log_ratio = logp[mask] - blog[mask]
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            adv = ba[mask]
            policy_loss = -torch.minimum(
                ratio * adv,
                torch.clamp(ratio, 1 - config.clip_coef, 1 + config.clip_coef) * adv,
            ).mean()
            clipped_values = bv[mask] + torch.clamp(
                values[mask] - bv[mask], -config.clip_coef, config.clip_coef
            )
            value_loss = 0.5 * torch.maximum(
                (values[mask] - br[mask]).square(),
                (clipped_values - br[mask]).square(),
            ).mean()
            entropy_mean = entropy[mask].mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_mean
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            last_stats = {
                "policy_loss": float(policy_loss.detach()),
                "value_loss": float(value_loss.detach()),
                "entropy": float(entropy_mean.detach()),
                "approx_kl": float(approx_kl.detach()),
                "clip_fraction": float(((ratio - 1).abs() > config.clip_coef).float().mean().detach()),
                "sequence_count": len(segments),
                "action_std": float(std[mask].mean().detach()),
            }
            if config.target_kl > 0 and approx_kl > config.target_kl:
                stop_early = True
                break
        if stop_early:
            break
    return last_stats


def make_env_config(config: Config, seed: int):
    return SACConfig(
        seed=seed, total_steps=config.total_steps, gamma=config.gamma,
        frame_stack=config.frame_stack, max_distance=config.max_distance,
        min_distance=config.min_distance, max_angle=config.max_angle,
        min_angle=config.min_angle, max_episode_steps=config.max_episode_steps,
        block_stall_window=config.block_stall_window,
        block_stall_threshold_px=config.block_stall_threshold_px,
        observation_mode=config.observation_mode, reward_mode=config.reward_mode,
        contact_bonus=config.contact_bonus, push_point=False,
        push_point_observation=False, agent_object_proximity_weight=0.0,
        agent_object_approach_progress_weight=0.0,
        agent_start_mode=config.agent_start_mode,
        agent_start_clearance=config.agent_start_clearance,
        min_speed=config.min_speed,
        block_shape=config.block_shape, natural_starts=False, curriculum=False,
    )


def set_curriculum_stage(env, stage: int, config: Config):
    wrapper = getattr(env, "_reset_curriculum_wrapper", None)
    if wrapper is None:
        raise RuntimeError("environment is missing its reset curriculum wrapper")
    wrapper.set_natural_start_probability(0.0)
    if stage >= 1:
        wrapper.max_distance = config.max_distance
        wrapper.max_angle = math.radians(config.max_angle)
        wrapper.agent_start_clearance = config.wide_agent_start_clearance
    else:
        wrapper.max_distance = min(config.max_distance, 50.0)
        wrapper.max_angle = math.radians(min(config.max_angle, 30.0))
        wrapper.agent_start_clearance = config.agent_start_clearance


@torch.no_grad()
def evaluate(policy, config, device, seed, episodes, curriculum_stage=0):
    env = make_sac_env(make_env_config(config, seed), seed)
    set_curriculum_stage(env, curriculum_stage, config)
    records = []
    try:
        for ep in range(episodes):
            obs, info = env.reset(seed=seed + ep)
            initial_info = dict(info)
            ah = policy.initial_state(1, device)
            ch = policy.initial_state(1, device)
            total, length, contacts = 0.0, 0, 0
            term = trunc = False
            while not (term or trunc):
                state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action, _, _, _, _, ah, ch = policy.step(state, ah, ch, deterministic=True)
                obs, reward, term, trunc, info = env.step(action[0].cpu().numpy().astype(np.float32))
                total += float(info.get("undiscounted_reward", reward))
                length += int(info.get("action_repeat_steps", 4))
                contacts += int(info.get("contact_events", 0))
            records.append({
                "seed": seed + ep,
                "success": bool(float(info.get("episode_end_reward", 0.0)) > 0),
                "return": total,
                "length_physics_steps": length,
                "initial_goal_distance": float(initial_info.get("initial_goal_distance", np.nan)),
                "initial_angle_error": float(initial_info.get("initial_angle_error", np.nan)),
                "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
                "coverage": float(info.get("coverage", env.unwrapped._get_coverage())),
                "contact_events": contacts,
                "block_stall_truncated": bool(
                    info.get("block_stall_truncated", False)
                ),
            })
    finally:
        env.close()
    successes = sum(r["success"] for r in records)
    n = max(1, len(records))
    rate = successes / n
    z = 1.96
    d = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / d
    margin = z * math.sqrt(rate * (1-rate) / n + z*z / (4*n*n)) / d
    return {
        "episodes": len(records), "successes": successes, "success_rate": rate,
        "wilson_95_ci": [max(0, center-margin), min(1, center+margin)],
        "mean_return": float(np.mean([r["return"] for r in records])),
        "mean_coverage": float(np.mean([r["coverage"] for r in records])),
        "median_goal_distance": float(np.median([r["final_goal_distance"] for r in records])),
        "mean_contact_events": float(np.mean([r["contact_events"] for r in records])),
        "seed_start": seed, "records": records,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--architecture", choices=("lstm", "mlp"), required=True)
    p.add_argument("--seed", type=int, default=301)
    p.add_argument("--total-steps", type=int, default=15_000_000)
    p.add_argument("--conditional-stop-step", type=int, default=10_000_000,
                   help="Evaluate the conditional stop at this step; 0 disables it")
    p.add_argument("--conditional-stop-success", type=float, default=0.90,
                   help="Stop at the milestone only if wide-start success is strictly above this rate")
    p.add_argument("--num-envs", type=int, default=6)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--sequence-minibatch-size", type=int, default=4)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--frame-stack", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--entropy-coef", type=float, default=0.005)
    p.add_argument("--curriculum-success-threshold", type=float, default=0.70)
    p.add_argument("--target-kl", type=float, default=0.0,
                   help="Optional KL early stopping threshold; 0 disables it")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--eval-interval", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--final-eval-episodes", type=int, default=300)
    p.add_argument("--max-episode-steps", type=int, default=300,
                   help="Episode time limit in physics frames")
    p.add_argument("--block-stall-window", type=int, default=0,
                   help="Truncate after this many decisions with < threshold COM movement; 0 disables")
    p.add_argument("--block-stall-threshold-px", type=float, default=1.0,
                   help="Cumulative block-COM path threshold over the stall window")
    p.add_argument("--min-speed", type=float, default=25.0,
                   help="Minimum nonzero pusher speed in pixels per second")
    p.add_argument("--contact-bonus", type=float, default=0.1)
    p.add_argument("--resume-checkpoint", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.architecture == "lstm" and args.frame_stack != 1:
        raise ValueError("persistent LSTM run must use one observation per decision")
    if args.architecture == "mlp" and args.frame_stack != 8:
        raise ValueError("the requested MLP history run must use exactly 8 observations")
    config = Config(**{**asdict(Config()), **{
        "seed": args.seed, "architecture": args.architecture,
        "total_steps": args.total_steps, "num_envs": args.num_envs,
        "conditional_stop_step": args.conditional_stop_step,
        "conditional_stop_success": args.conditional_stop_success,
        "rollout_steps": args.rollout_steps,
        "sequence_minibatch_size": args.sequence_minibatch_size,
        "update_epochs": args.update_epochs, "hidden_dim": args.hidden_dim,
        "frame_stack": args.frame_stack, "learning_rate": args.learning_rate,
        "target_kl": args.target_kl,
        "entropy_coef": args.entropy_coef, "eval_interval": args.eval_interval,
        "curriculum_success_threshold": args.curriculum_success_threshold,
        "eval_episodes": args.eval_episodes,
        "final_eval_episodes": args.final_eval_episodes,
        "max_episode_steps": args.max_episode_steps,
        "block_stall_window": args.block_stall_window,
        "block_stall_threshold_px": args.block_stall_threshold_px,
        "min_speed": args.min_speed,
        "contact_bonus": args.contact_bonus,
    }})
    if min(config.total_steps, config.num_envs, config.rollout_steps,
           config.sequence_minibatch_size, config.update_epochs, config.hidden_dim,
           config.eval_interval, config.eval_episodes, config.final_eval_episodes) < 1:
        raise ValueError("training and evaluation sizes must be positive")
    if config.target_kl < 0 or not math.isfinite(config.target_kl):
        raise ValueError("target-kl must be non-negative and finite")
    if config.conditional_stop_step < 0 or config.conditional_stop_step > config.total_steps:
        raise ValueError("conditional-stop-step must be between 0 and total-steps")
    if not math.isfinite(config.conditional_stop_success) or not 0 <= config.conditional_stop_success <= 1:
        raise ValueError("conditional-stop-success must be between zero and one")
    if not math.isfinite(config.curriculum_success_threshold) or not 0 <= config.curriculum_success_threshold <= 1:
        raise ValueError("curriculum-success-threshold must be between zero and one")
    if config.max_episode_steps < 1 or config.block_stall_window < 0:
        raise ValueError("episode limit must be positive and block-stall-window non-negative")
    if not math.isfinite(config.min_speed) or not 0 < config.min_speed <= 130.0:
        raise ValueError("min-speed must be positive and no greater than 130 px/s")
    if (not math.isfinite(config.block_stall_threshold_px)
            or config.block_stall_threshold_px < 0):
        raise ValueError("block-stall-threshold-px must be non-negative and finite")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    envs = make_parallel_envs(make_env_config(config, config.seed), config.seed, config.num_envs)
    obs_dim = int(np.prod(envs[0].observation_space.shape))
    if config.observation_mode == "world_block_sincos":
        expected = 6 * config.frame_stack
        if obs_dim != expected:
            raise ValueError(f"world_block_sincos expected {expected} stacked values, got {obs_dim}")
    policy = ContinuousActorCritic(obs_dim, config).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    resume_payload = None
    global_step = 0
    curriculum_stage = 0
    success_streak = 0
    best_rate = -1.0
    milestone_checked = False
    resume_config_overrides = {}
    if args.resume_checkpoint is not None:
        resume_payload = torch.load(args.resume_checkpoint, map_location=device, weights_only=True)
        saved_config = resume_payload.get("config", {})
        for name, current_value in asdict(config).items():
            if name in {"total_steps", "eval_interval", "eval_episodes", "final_eval_episodes"}:
                continue
            if saved_config.get(name, current_value) != current_value:
                raise ValueError(f"resume checkpoint mismatch for {name}: "
                                 f"{saved_config[name]!r} != {current_value!r}")
        policy.load_state_dict(resume_payload["policy"])
        optimizer.load_state_dict(resume_payload["optimizer"])
        # Honor the CLI learning rate on a resumed run so controlled LR
        # ablations do not silently inherit the checkpoint's old value.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = config.learning_rate
        global_step = int(resume_payload["step"])
        milestone_checked = bool(resume_payload.get("milestone_checked", False))
        if resume_payload.get("milestone_stop", False):
            raise ValueError("checkpoint has already satisfied the conditional stopping rule")
        curriculum_stage = int(resume_payload.get("curriculum_stage", 0))
        success_streak = int(resume_payload.get("curriculum_success_streak", 0))
        best_rate = float(resume_payload.get(
            "best_success_rate", resume_payload.get("evaluation", {}).get("success_rate", -1.0)
        ))
        if global_step >= config.total_steps:
            raise ValueError("resume checkpoint is already at or beyond total_steps")
    payload = asdict(config)
    payload.update({
        "device": str(device), "observation_shape": list(envs[0].observation_space.shape),
        "action_shape": list(envs[0].action_space.shape),
        "action_distribution": "tanh-squashed diagonal Gaussian; state-dependent mean and standard deviation",
        "recurrent_memory": "persistent actor and critic LSTM state across decisions" if config.architecture == "lstm" else "8-observation flattened input; no recurrent state",
        "environment": f"Rectangle PushT; six-value pusher/block world pose with cos/sin block angle, no goal pose; block-perimeter pusher start at {config.agent_start_clearance:g}px; min nonzero pusher speed {config.min_speed:g}px/s; narrow 30-50px / 15-30deg block starts; progress reward + {config.contact_bonus:g} contact bonus; no push-point; action repeat 4; max episode {config.max_episode_steps} physics frames; block-stall window {config.block_stall_window} decisions at {config.block_stall_threshold_px:g}px",
        "curriculum": {"promotion_success_rate": config.curriculum_success_threshold,
                       "consecutive_evaluations": config.curriculum_consecutive_evals,
                       "wide_block_starts": "30-80px / 15-60deg curriculum distribution",
                       "wide_pusher_clearance_px": config.wide_agent_start_clearance},
        "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "resume_config_overrides": resume_config_overrides,
        "training_step_offset": global_step,
        "stopping_rule": (
            f"At {config.conditional_stop_step:,} steps, stop only if wide-start success is "
            f"strictly above {config.conditional_stop_success:.0%}; otherwise continue to {config.total_steps:,}"
            if config.conditional_stop_step else f"Train to {config.total_steps:,} steps"
        ),
        "max_episode_steps_unit": "physics frames",
    })
    (run_dir / "config.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(__file__, run_dir / Path(__file__).name)

    observations, actor_state, critic_state = [], policy.initial_state(config.num_envs, device), policy.initial_state(config.num_envs, device)
    for i, env in enumerate(envs):
        set_curriculum_stage(env, curriculum_stage, config)
        ob, _ = env.reset(seed=config.seed+i)
        observations.append(np.asarray(ob, dtype=np.float32))
    episode_reward = np.zeros(config.num_envs, dtype=np.float64)
    episode_length = np.zeros(config.num_envs, dtype=np.int64)
    episode_success = np.zeros(config.num_envs, dtype=bool)
    episode_stall_truncated = np.zeros(config.num_envs, dtype=bool)
    episode_numbers = np.zeros(config.num_envs, dtype=np.int64)
    next_eval = (global_step // config.eval_interval + 1) * config.eval_interval
    metric_path = run_dir / "metrics.csv"
    episode_path = run_dir / "episodes.csv"
    append_existing = bool(
        global_step and metric_path.exists() and episode_path.exists()
    )
    if append_existing:
        with episode_path.open(newline="", encoding="utf-8") as existing_episodes:
            for row in csv.DictReader(existing_episodes):
                env_index = int(row["env"])
                episode_numbers[env_index] = max(
                    episode_numbers[env_index], int(row["episode"]) + 1
                )
    best_by_stage = {}
    selected_best_stage = None
    for stage in (0, 1):
        stage_file = run_dir / f"best_stage{stage}.pt"
        if stage_file.exists():
            saved_best = torch.load(stage_file, map_location=device, weights_only=True)
            best_by_stage[stage] = float(saved_best["evaluation"]["success_rate"])
            selected_best_stage = stage
    metric_mode = "a" if append_existing else "w"
    episode_mode = "a" if append_existing else "w"
    with metric_path.open(metric_mode, newline="", encoding="utf-8") as mf, episode_path.open(episode_mode, newline="", encoding="utf-8") as ef:
        mw = csv.DictWriter(mf, fieldnames=["step", "curriculum_stage", "eval_success_rate", "eval_ci_low", "eval_ci_high", "eval_coverage", "eval_goal_distance", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "sequence_count", "action_std"])
        ew = csv.DictWriter(ef, fieldnames=["step", "curriculum_stage", "env", "episode", "return", "length_physics_steps", "success", "block_stall_truncated"])
        if not append_existing:
            mw.writeheader(); ew.writeheader()
        started = time.time()
        stop_reason = "maximum_steps"
        while global_step < config.total_steps:
            remaining = config.total_steps - global_step
            if config.conditional_stop_step and not milestone_checked and global_step < config.conditional_stop_step:
                remaining = min(remaining, config.conditional_stop_step - global_step)
            t_steps = min(config.rollout_steps, math.ceil(remaining / config.num_envs))
            obs_rows=[]; latent_rows=[]; logp_rows=[]; value_rows=[]; reward_rows=[]; nextval_rows=[]; duration_rows=[]; term_rows=[]; trunc_rows=[]
            ah_rows=[]; ac_rows=[]; ch_rows=[]; cc_rows=[]
            for _ in range(t_steps):
                state = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=device)
                if policy.recurrent:
                    ah_rows.append(actor_state[0][0].detach().cpu().numpy().copy())
                    ac_rows.append(actor_state[1][0].detach().cpu().numpy().copy())
                    ch_rows.append(critic_state[0][0].detach().cpu().numpy().copy())
                    cc_rows.append(critic_state[1][0].detach().cpu().numpy().copy())
                with torch.no_grad():
                    action, latent, logp, value, _, actor_next, critic_next = policy.step(state, actor_state, critic_state)
                action_np = action.cpu().numpy().astype(np.float32)
                next_actual=[]; next_policy=[]; rewards=[]; durations=[]; terms=[]; truncs=[]
                for i, env in enumerate(envs):
                    env.step_async(action_np[i])
                for i, env in enumerate(envs):
                    nxt, rew, term, trunc, info = env.step_wait()
                    nxt = np.asarray(nxt, dtype=np.float32)
                    next_actual.append(nxt.copy())
                    dur = int(info.get("action_repeat_steps", 4))
                    rewards.append(float(rew)); durations.append(dur); terms.append(bool(term)); truncs.append(bool(trunc))
                    episode_reward[i] += float(info.get("undiscounted_reward", rew))
                    episode_length[i] += dur
                    episode_success[i] |= float(info.get("episode_end_reward", 0.0)) > 0
                    episode_stall_truncated[i] |= bool(
                        info.get("block_stall_truncated", False)
                    )
                    if term or trunc:
                        ew.writerow({"step": global_step + len(obs_rows)*config.num_envs + i + 1,
                                     "curriculum_stage": curriculum_stage, "env": i,
                                     "episode": int(episode_numbers[i]), "return": episode_reward[i],
                                     "length_physics_steps": int(episode_length[i]), "success": int(episode_success[i]),
                                     "block_stall_truncated": int(episode_stall_truncated[i])})
                        ef.flush(); episode_numbers[i] += 1; episode_reward[i]=0; episode_length[i]=0; episode_success[i]=False; episode_stall_truncated[i]=False
                        nxt, _ = env.reset(seed=config.seed + i + int(episode_numbers[i])*config.num_envs)
                    next_policy.append(np.asarray(nxt, dtype=np.float32))
                next_tensor = torch.as_tensor(np.asarray(next_actual), dtype=torch.float32, device=device)
                with torch.no_grad():
                    next_value, _ = policy.value_step(next_tensor, critic_next)
                obs_rows.append(np.asarray(observations, dtype=np.float32))
                latent_rows.append(latent.cpu().numpy().astype(np.float32))
                logp_rows.append(logp.cpu().numpy().astype(np.float32))
                value_rows.append(value.cpu().numpy().astype(np.float32))
                reward_rows.append(rewards); nextval_rows.append(next_value.cpu().numpy().astype(np.float32))
                duration_rows.append(durations); term_rows.append(terms); trunc_rows.append(truncs)
                dones = torch.as_tensor(np.logical_or(terms, truncs), dtype=torch.float32, device=device)
                actor_state = policy._zero_done(actor_next, dones)
                critic_state = policy._zero_done(critic_next, dones)
                observations = next_policy
            collected = len(obs_rows)
            global_step += collected * config.num_envs
            rewards_t = torch.as_tensor(np.asarray(reward_rows), dtype=torch.float32, device=device)
            values_t = torch.as_tensor(np.asarray(value_rows), dtype=torch.float32, device=device)
            next_values_t = torch.as_tensor(np.asarray(nextval_rows), dtype=torch.float32, device=device)
            durations_t = torch.as_tensor(np.asarray(duration_rows), dtype=torch.float32, device=device)
            terminated_t = torch.as_tensor(np.asarray(term_rows), dtype=torch.bool, device=device)
            truncated_t = torch.as_tensor(np.asarray(trunc_rows), dtype=torch.bool, device=device)
            advantages, returns = compute_gae(rewards_t, values_t, next_values_t, durations_t,
                                                terminated_t, truncated_t, config.gamma, config.gae_lambda)
            train_data = {
                "obs": torch.as_tensor(np.asarray(obs_rows), dtype=torch.float32, device=device),
                "latents": torch.as_tensor(np.asarray(latent_rows), dtype=torch.float32, device=device),
                "logp": torch.as_tensor(np.asarray(logp_rows), dtype=torch.float32, device=device),
                "values": values_t, "advantages": advantages, "returns": returns,
                "episode_ends": (terminated_t | truncated_t).cpu().numpy(),
            }
            if policy.recurrent:
                train_data.update({
                    "ah": torch.as_tensor(np.asarray(ah_rows), dtype=torch.float32, device=device),
                    "ac": torch.as_tensor(np.asarray(ac_rows), dtype=torch.float32, device=device),
                    "ch": torch.as_tensor(np.asarray(ch_rows), dtype=torch.float32, device=device),
                    "cc": torch.as_tensor(np.asarray(cc_rows), dtype=torch.float32, device=device),
                })
            stats = update_policy(policy, optimizer, train_data, config)
            milestone_due = bool(config.conditional_stop_step and not milestone_checked
                                 and global_step >= config.conditional_stop_step)
            if global_step >= next_eval or global_step >= config.total_steps or milestone_due:
                evaluated_stage = curriculum_stage
                result = evaluate(policy, config, device, 800_000, config.eval_episodes,
                                  curriculum_stage=evaluated_stage)
                result["curriculum_stage_evaluated"] = evaluated_stage
                if curriculum_stage == 0 and result["success_rate"] >= config.curriculum_success_threshold:
                    success_streak += 1
                else:
                    success_streak = 0
                promoted = (curriculum_stage == 0 and
                            success_streak >= config.curriculum_consecutive_evals)
                if promoted:
                    curriculum_stage = 1
                    for env in envs:
                        set_curriculum_stage(env, curriculum_stage, config)
                result["curriculum_stage_next"] = curriculum_stage
                stop_at_milestone = False
                if milestone_due:
                    milestone_checked = True
                    stop_at_milestone = milestone_should_stop(
                        evaluated_stage, result["success_rate"], config.conditional_stop_success
                    )
                    milestone = {
                        "step": global_step, "curriculum_stage_evaluated": evaluated_stage,
                        "successes": result["successes"], "episodes": result["episodes"],
                        "success_rate": result["success_rate"],
                        "required_strictly_above": config.conditional_stop_success,
                        "stop_at_milestone": stop_at_milestone,
                    }
                    (run_dir / "milestone_evaluation.json").write_text(
                        json.dumps(milestone, indent=2) + "\n", encoding="utf-8"
                    )
                (run_dir / f"eval_{global_step:09d}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
                mw.writerow({"step": global_step, "curriculum_stage": evaluated_stage,
                             "eval_success_rate": result["success_rate"],
                             "eval_ci_low": result["wilson_95_ci"][0], "eval_ci_high": result["wilson_95_ci"][1],
                             "eval_coverage": result["mean_coverage"], "eval_goal_distance": result["median_goal_distance"],
                             **stats})
                mf.flush()
                checkpoint = {"step": global_step, "policy": policy.state_dict(),
                              "optimizer": optimizer.state_dict(), "config": payload,
                              "evaluation": result, "curriculum_stage": curriculum_stage,
                              "curriculum_success_streak": success_streak,
                              "milestone_checked": milestone_checked,
                              "milestone_stop": stop_at_milestone,
                              "best_success_rate": max(best_rate, result["success_rate"])}
                atomic_save(checkpoint, run_dir / "latest.pt")
                if result["success_rate"] > best_by_stage.get(evaluated_stage, -1.0):
                    best_by_stage[evaluated_stage] = result["success_rate"]
                    atomic_save(checkpoint, run_dir / f"best_stage{evaluated_stage}.pt")
                    if selected_best_stage is None or evaluated_stage >= selected_best_stage:
                        selected_best_stage = evaluated_stage
                        best_rate = result["success_rate"]
                        atomic_save(checkpoint, run_dir / "best.pt")
                if promoted:
                    print(f"curriculum promoted: stage 1 starts now use wide block resets and "
                          f"{config.wide_agent_start_clearance:.1f}px pusher clearance", flush=True)
                print(f"step={global_step} stage={evaluated_stage} eval={result['successes']}/{result['episodes']} "
                      f"coverage={result['mean_coverage']:.3f} dist={result['median_goal_distance']:.1f} "
                      f"fps={(global_step - payload['training_step_offset']) / max(time.time()-started, 1):.1f} "
                      f"elapsed={time.time()-started:.0f}s", flush=True)
                next_eval = (global_step // config.eval_interval + 1) * config.eval_interval
                if milestone_due:
                    print(f"Conditional milestone at {global_step:,}: stage={evaluated_stage}, "
                          f"success={result['successes']}/{result['episodes']}; "
                          f"{'stopping' if stop_at_milestone else 'continuing to maximum steps'}",
                          flush=True)
                if stop_at_milestone:
                    stop_reason = "wide_success_above_threshold_at_milestone"
                    break
        final_result = evaluate(policy, config, device, 900_000, config.final_eval_episodes,
                                curriculum_stage=curriculum_stage)
        final_result["curriculum_stage_evaluated"] = curriculum_stage
        final_result["training_stop_reason"] = stop_reason
        (run_dir / "eval_final_300.json").write_text(json.dumps(final_result, indent=2)+"\n", encoding="utf-8")
        atomic_save({"step": global_step, "policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                     "config": payload, "evaluation": final_result,
                     "curriculum_stage": curriculum_stage,
                     "curriculum_success_streak": success_streak,
                     "milestone_checked": milestone_checked,
                     "milestone_stop": stop_reason == "wide_success_above_threshold_at_milestone",
                     "best_success_rate": max(best_rate, final_result["success_rate"])}, run_dir / "final.pt")
        print(f"FINAL step={global_step} stage={curriculum_stage} success={final_result['successes']}/{final_result['episodes']} "
              f"CI={final_result['wilson_95_ci']}", flush=True)
    for env in envs:
        env.close()


if __name__ == "__main__":
    main()
