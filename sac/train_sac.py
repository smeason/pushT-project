"""Continuous-action SAC for the local PushT environment.

This is deliberately separate from the PPO implementation.  It supports
goal-relative state or rendered pixels, frame stacking, and an optional
geometry-teacher replay dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env_setup import (  # noqa: E402
    DistanceCurriculumAndRewardWrapper,
    make_env,
    task_directed_push_point,
)
from expert_policy import heuristic_action  # noqa: E402
from param import params  # noqa: E402


@dataclass
class Config:
    seed: int = 76
    total_steps: int = 500_000
    replay_capacity: int = 500_000
    batch_size: int = 256
    learning_starts: int = 2_000
    random_steps: int = 5_000
    updates_per_step: int = 1
    eval_interval: int = 25_000
    eval_episodes: int = 25
    trajectory_interval: int = 25_000
    trajectory_snapshot_interval: int = 10
    frame_stack: int = 4
    observation: str = "state"
    architecture: str = "mlp"
    critic_layernorm: bool = False
    pixel_augmentation: bool = True
    push_point: bool = False  # Include push-point approach progress in the reward.
    push_point_observation: bool = True  # Keep old state checkpoints compatible.
    observation_mode: str | None = None  # Optional explicit vector representation.
    reward_mode: str = "progress"  # "legacy" adds dense pusher-to-block proximity reward.
    contact_bonus: float = 0.1
    contact_reward_decay: float = 0.5
    agent_object_proximity_weight: float = 0.0
    agent_object_approach_progress_weight: float = 0.0
    agent_start_mode: str = "workspace"
    agent_start_clearance: float = 5.0
    min_speed: float = 25.0
    block_shape: str = "rectangle"

    ### DEMOs
    demo_episodes: int = 0
    demo_ratio: float = 0.5
    demo_bc_coef: float = 0.0
    
    ### ACTIONs
    action_noise: float = 0.0
    target_entropy_scale: float = 1.0
    
    ### NETWORK
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha_init: float = 0.2
    fixed_alpha: float = 0.0
    hidden_dim: int = 256

    ### SPAWNING & ENVIRONMENT
    max_distance: float = 50.0
    min_distance: float = 30.0
    max_angle: float = 30.0
    min_angle: float = 15.0
    max_episode_steps: int = 300  # physics steps; action repeat is applied outside TimeLimit
    block_stall_window: int = 0  # policy decisions; zero disables no-progress truncation
    block_stall_threshold_px: float = 1.0
    natural_starts: bool = False
    curriculum: bool = False
    success_gated_curriculum: bool = False
    wide_min_distance: float = 30.0
    wide_max_distance: float = 80.0
    wide_min_angle: float = 15.0
    wide_max_angle: float = 60.0
    wide_agent_start_clearance: float = 10.0
    stage_success_threshold: float = 0.70
    fixed_eval_seed: int | None = None
    final_eval_episodes: int = 0
    her_k: int = 0


class PixelObservation(gym.ObservationWrapper):
    """Use the environment's RGB rendering as an observation."""

    def __init__(self, env, size=64):
        super().__init__(env)
        self.size = int(size)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.size, self.size, 3), dtype=np.uint8
        )

    def observation(self, observation):
        frame = self.env.render()
        return cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)


class FrameStack(gym.Wrapper):
    def __init__(self, env, count, flatten_vectors=True):
        super().__init__(env)
        self.count = int(count)
        self.flatten_vectors = bool(flatten_vectors)
        self.frames = deque(maxlen=self.count)
        shape = env.observation_space.shape
        low = np.repeat(env.observation_space.low[None, ...], self.count, axis=0)
        high = np.repeat(env.observation_space.high[None, ...], self.count, axis=0)
        stacked_shape = (self.count,) + shape
        if len(shape) == 1 and self.flatten_vectors:
            low, high = low.reshape(-1), high.reshape(-1)
            stacked_shape = (self.count * shape[0],)
        self.observation_space = gym.spaces.Box(
            low=low, high=high, shape=stacked_shape,
            dtype=env.observation_space.dtype,
        )

    def _get_obs(self):
        data = np.stack(tuple(self.frames), axis=0)
        if data.ndim == 2 and self.flatten_vectors:
            data = data.reshape(-1)
        return data

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.count):
            self.frames.append(np.asarray(obs).copy())
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(np.asarray(obs).copy())
        return self._get_obs(), reward, terminated, truncated, info


def make_sac_env(config: Config, seed: int):
    hp = params()
    hp.seed = seed
    hp.reward_mode = "progress"
    observation_mode = config.observation_mode or (
        "goal_relative" if config.push_point_observation else "goal_relative_v1"
    )
    hp.observation_mode = observation_mode
    print('observation mode', observation_mode)
    hp.frame_stack_size = config.frame_stack
    env = make_env(
        hp,
        seed=seed,
        max_dist=config.max_distance,
        min_dist=config.min_distance,
        max_angle=config.max_angle,
        min_angle=config.min_angle,
        action_repeat=hp.action_every_n_steps,
        max_episode_steps=config.max_episode_steps,
        discount_gamma=config.gamma,
        action_smoothness_wrapper=True,
        framestack_obs_wrapper=False,
        observation_mode=observation_mode,
        reward_mode=config.reward_mode,
        push_point=config.push_point,
        contact_bonus=config.contact_bonus,
        contact_reward_decay=config.contact_reward_decay,
        agent_object_proximity_weight=config.agent_object_proximity_weight,
        agent_object_approach_progress_weight=config.agent_object_approach_progress_weight,
        natural_starts=config.natural_starts,
        agent_start_mode=config.agent_start_mode,
        agent_start_clearance=config.agent_start_clearance,
        block_shape=config.block_shape,
        block_stall_window=config.block_stall_window,
        block_stall_threshold_px=config.block_stall_threshold_px,
        min_speed=config.min_speed,
    )()
    wrapper = env
    reset_wrapper = None
    while wrapper is not None:
        if isinstance(wrapper, DistanceCurriculumAndRewardWrapper):
            reset_wrapper = wrapper
            break
        wrapper = getattr(wrapper, "env", None)
    if reset_wrapper is None:
        raise RuntimeError("SAC environment is missing its reset wrapper")
    if config.observation == "pixels":
        env = PixelObservation(env, size=64)
    env = FrameStack(env, config.frame_stack, flatten_vectors=True)
    env._reset_curriculum_wrapper = reset_wrapper
    return env


def apply_gated_curriculum_stage(env, config: Config, stage: int):
    wrapper = env._reset_curriculum_wrapper
    if stage == 0:
        wrapper.min_distance = config.min_distance
        wrapper.max_distance = config.max_distance
        wrapper.min_angle = np.deg2rad(config.min_angle)
        wrapper.max_angle = np.deg2rad(config.max_angle)
        wrapper.agent_start_clearance = config.agent_start_clearance
    elif stage == 1:
        wrapper.min_distance = config.wide_min_distance
        wrapper.max_distance = config.wide_max_distance
        wrapper.min_angle = np.deg2rad(config.wide_min_angle)
        wrapper.max_angle = np.deg2rad(config.wide_max_angle)
        wrapper.agent_start_clearance = config.wide_agent_start_clearance
    else:
        raise ValueError(f"unknown gated curriculum stage: {stage}")


def make_checkpoint(agent, config_payload, step, stage, evaluation,
                    online=None, episode=0, include_training_state=False):
    checkpoint = {
        "actor": agent.actor.state_dict(),
        "critic1": agent.critic1.state_dict(),
        "critic2": agent.critic2.state_dict(),
        "target1": agent.target1.state_dict(),
        "target2": agent.target2.state_dict(),
        "log_alpha": agent.log_alpha.detach().cpu(),
        "config": config_payload,
        "step": int(step),
        "curriculum_stage": int(stage),
        "evaluation": evaluation,
    }
    if include_training_state:
        checkpoint["training_state"] = {
            "actor_optimizer": agent.actor_optimizer.state_dict(),
            "critic_optimizer": agent.critic_optimizer.state_dict(),
            "alpha_optimizer": (
                agent.alpha_optimizer.state_dict()
                if agent.alpha_optimizer is not None else None
            ),
            "online_replay": online.state_dict(),
            "episode": int(episode),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
    return checkpoint


def atomic_torch_save(value, path):
    """Write checkpoints durably, then replace the prior file atomically."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, path)


def obs_to_tensor(obs, pixel, device):
    x = torch.as_tensor(np.asarray(obs), device=device)
    if pixel:
        if x.ndim == 5:  # [batch, stack, height, width, RGB]
            x = x.permute(0, 1, 4, 2, 3).reshape(x.shape[0], -1, x.shape[2], x.shape[3])
        elif x.ndim == 4:  # [stack, height, width, RGB] or [batch, height, width, RGB]
            x = x.permute(0, 3, 1, 2).reshape(-1, x.shape[1], x.shape[2])
        elif x.ndim == 3:  # [height, width, RGB]
            x = x.permute(2, 0, 1)
        return x.float().div_(255.0)
    return x.float()


def random_shift(images, pad=4):
    """DrQ-style per-image random translation shared across stacked channels."""
    if pad <= 0:
        return images
    batch, channels, height, width = images.shape
    padded = F.pad(images, (pad, pad, pad, pad), mode="replicate").permute(0, 2, 3, 1)
    dy = torch.randint(0, 2 * pad + 1, (batch, 1, 1), device=images.device)
    dx = torch.randint(0, 2 * pad + 1, (batch, 1, 1), device=images.device)
    yy = dy + torch.arange(height, device=images.device)[None, :, None]
    xx = dx + torch.arange(width, device=images.device)[None, None, :]
    batch_index = torch.arange(batch, device=images.device)[:, None, None]
    return padded[batch_index, yy, xx].permute(0, 3, 1, 2).contiguous()


class Encoder(nn.Module):
    def __init__(self, observation_shape, pixel, hidden_dim,
                 architecture="mlp", frame_stack=1, base_obs_dim=8):
        super().__init__()
        self.pixel = pixel
        self.architecture = architecture
        self.frame_stack = int(frame_stack)
        self.base_obs_dim = int(base_obs_dim)
        if pixel:
            channels, height, width = observation_shape
            self.net = nn.Sequential(
                nn.Conv2d(channels, 32, 5, stride=2), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=2), nn.ReLU(),
                nn.Flatten(),
            )
            with torch.no_grad():
                flat_size = self.net(torch.zeros(1, channels, height, width)).shape[-1]
            self.output = nn.Sequential(nn.Linear(flat_size, hidden_dim), nn.ReLU())
        elif architecture == "lstm":
            if int(np.prod(observation_shape)) != self.frame_stack * self.base_obs_dim:
                raise ValueError("LSTM encoder expects flattened stacked goal-relative observations")
            self.net = nn.Sequential(
                nn.Linear(self.base_obs_dim, hidden_dim), nn.ReLU(),
            )
            self.history = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
            self.output = nn.Identity()
        else:
            self.net = nn.Sequential(
                nn.Linear(int(np.prod(observation_shape)), hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            )
            self.output = nn.Identity()

    def forward(self, obs):
        if not self.pixel and self.architecture == "lstm":
            sequence = obs.reshape(obs.shape[0], self.frame_stack, self.base_obs_dim)
            features = self.net(sequence)
            _, (hidden, _) = self.history(features)
            return self.output(hidden[-1])
        return self.output(self.net(obs))


class Actor(nn.Module):
    def __init__(self, observation_shape, pixel, hidden_dim, action_dim=2,
                 architecture="mlp", frame_stack=1, base_obs_dim=8):
        super().__init__()
        self.encoder = Encoder(observation_shape, pixel, hidden_dim,
                               architecture, frame_stack, base_obs_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def sample(self, obs, deterministic=False):
        features = self.encoder(obs)
        mean = self.mean(features)
        log_std = self.log_std(features).clamp(-5.0, 2.0)
        std = log_std.exp()
        if deterministic:
            return torch.tanh(mean), None
        dist = Normal(mean, std)
        latent = dist.rsample()
        action = torch.tanh(latent)
        log_prob = dist.log_prob(latent).sum(-1, keepdim=True)
        log_prob -= torch.log(1.0 - action.square() + 1e-6).sum(-1, keepdim=True) # correct for squashing distribution using tanh
        return action, log_prob


class Critic(nn.Module):
    def __init__(self, observation_shape, pixel, hidden_dim, action_dim=2,
                 architecture="mlp", frame_stack=1, base_obs_dim=8,
                 layer_norm=False):
        super().__init__()
        self.encoder = Encoder(observation_shape, pixel, hidden_dim,
                               architecture, frame_stack, base_obs_dim)
        layers = [nn.Linear(hidden_dim + action_dim, hidden_dim)]
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.extend((nn.ReLU(), nn.Linear(hidden_dim, 1)))
        self.q = nn.Sequential(*layers)

    def forward(self, obs, action):
        return self.q(torch.cat((self.encoder(obs), action), dim=-1))


class ReplayBuffer:
    def __init__(self, capacity, observation_shape, observation_dtype):
        self.capacity = int(capacity)
        self.observations = np.empty((capacity,) + observation_shape, dtype=observation_dtype)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty((capacity, 2), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.discounts = np.empty((capacity, 1), dtype=np.float32)
        self.size = 0
        self.position = 0

    def add(self, obs, action, reward, next_obs, terminated, discount):
        i = self.position
        self.observations[i] = obs
        self.actions[i] = action
        self.rewards[i, 0] = reward
        self.next_observations[i] = next_obs
        self.terminated[i, 0] = float(terminated)
        self.discounts[i, 0] = discount
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, device, pixel):
        idx = np.random.randint(0, self.size, size=count)
        obs = obs_to_tensor(self.observations[idx], pixel, device)
        next_obs = obs_to_tensor(self.next_observations[idx], pixel, device)
        return (
            obs,
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            next_obs,
            torch.as_tensor(self.terminated[idx], device=device),
            torch.as_tensor(self.discounts[idx], device=device),
        )

    def state_dict(self):
        count = self.size
        return {
            "capacity": self.capacity,
            "size": self.size,
            "position": self.position,
            "observations": self.observations[:count].copy(),
            "next_observations": self.next_observations[:count].copy(),
            "actions": self.actions[:count].copy(),
            "rewards": self.rewards[:count].copy(),
            "terminated": self.terminated[:count].copy(),
            "discounts": self.discounts[:count].copy(),
        }

    def load_state_dict(self, state):
        if int(state["capacity"]) != self.capacity:
            raise ValueError("resume checkpoint replay capacity does not match")
        count = int(state["size"])
        if not 0 <= count <= self.capacity:
            raise ValueError("resume checkpoint replay size is invalid")
        for name in ("observations", "next_observations", "actions", "rewards",
                     "terminated", "discounts"):
            getattr(self, name)[:count] = state[name]
        self.size = count
        self.position = int(state["position"])
        if not 0 <= self.position < self.capacity:
            raise ValueError("resume checkpoint replay position is invalid")


def capture_pose(info):
    """Keep the physical state needed to rebuild goal-relative observations."""
    return {
        "pos_agent": np.asarray(info["pos_agent"], dtype=np.float32).copy(),
        "block_pose": np.asarray(info["block_pose"], dtype=np.float32).copy(),
        "goal_pose": np.asarray(info["goal_pose"], dtype=np.float32).copy(),
    }


def hindsight_features(
    state, goal_pose, base, reward_wrapper, include_push_point=True,
):
    """Rebuild this state's observation, shaping potential, and success for a goal."""
    agent_xy = state["pos_agent"][:2]
    block_pose = state["block_pose"]
    block_xy = block_pose[:2]
    symmetry_order = int(getattr(base, "rotation_symmetry_order", 1))
    angle_delta = float(block_pose[2] - goal_pose[2])
    symmetric_angle = symmetry_order * angle_delta
    angle_difference = float(
        np.arctan2(np.sin(symmetric_angle), np.cos(symmetric_angle)) / symmetry_order
    )
    angle_error = abs(angle_difference)
    need_push_point = include_push_point or bool(reward_wrapper.push_point)
    push_point = None
    if need_push_point:
        push_point = task_directed_push_point(
            base, block_xy, goal_pose, angle_difference, block_angle=float(block_pose[2])
        )
    observation_parts = [
        (agent_xy - block_xy) / 256.0,
        (goal_pose[:2] - block_xy) / 256.0,
        [np.cos(symmetric_angle), np.sin(symmetric_angle)],
    ]
    if include_push_point:
        observation_parts.append((push_point - agent_xy) / 256.0)
    obs = np.concatenate(observation_parts).astype(np.float32)
    object_goal_distance = float(np.linalg.norm(block_xy - goal_pose[:2]))
    angle_scale = np.pi / symmetry_order
    potential_terms = (
        reward_wrapper.object_goal_progress_weight
        * object_goal_distance / reward_wrapper.distance_scale
        + reward_wrapper.angle_progress_weight * angle_error / angle_scale
    )
    if reward_wrapper.push_point:
        push_distance = float(np.linalg.norm(push_point - agent_xy))
        potential_terms += (
            reward_wrapper.agent_approach_progress_weight
            * push_distance / reward_wrapper.distance_scale
        )
    potential = -potential_terms
    success = (
        object_goal_distance < 15.0
        and angle_error < np.pi / 18.0
    )
    return obs, float(potential), bool(success)


def hindsight_observation(
    states, index, goal_pose, base, reward_wrapper, frame_stack,
    include_push_point=True,
):
    first = max(0, index - frame_stack + 1)
    frame_indices = list(range(first, index + 1))
    if len(frame_indices) < frame_stack:
        frame_indices = [frame_indices[0]] * (frame_stack - len(frame_indices)) + frame_indices
    frames = [
        hindsight_features(
            states[i], goal_pose, base, reward_wrapper,
            include_push_point=include_push_point,
        )[0]
        for i in frame_indices
    ]
    return np.concatenate(frames).astype(np.float32)


def add_hindsight_episode(buffer, states, transitions, config, base, reward_wrapper):
    """Add future-achieved-goal transitions with consistently relabeled rewards."""
    if not transitions:
        return 0
    added = 0
    original_goal = states[0]["goal_pose"]
    for t, transition in enumerate(transitions):
        for _ in range(config.her_k):
            goal_index = int(np.random.randint(t + 1, len(states)))
            goal_pose = states[goal_index]["block_pose"].copy()
            _, old_phi, old_current_success = hindsight_features(
                states[t], original_goal, base, reward_wrapper,
                include_push_point=config.push_point_observation,
            )
            if old_current_success:
                continue
            _, old_next_phi, _ = hindsight_features(
                states[t + 1], original_goal, base, reward_wrapper,
                include_push_point=config.push_point_observation,
            )
            old_progress = (
                transition["discount"]
                * (0.0 if transition["terminated"] else old_next_phi)
                - old_phi
            )
            old_bonus = (
                reward_wrapper.success_bonus if transition["success_bonus_paid"] else 0.0
            )
            residual_reward = transition["reward"] - old_progress - old_bonus

            obs = hindsight_observation(
                states, t, goal_pose, base, reward_wrapper, config.frame_stack,
                include_push_point=config.push_point_observation,
            )
            next_obs = hindsight_observation(
                states, t + 1, goal_pose, base, reward_wrapper, config.frame_stack,
                include_push_point=config.push_point_observation,
            )
            _, new_phi, _ = hindsight_features(
                states[t], goal_pose, base, reward_wrapper,
                include_push_point=config.push_point_observation,
            )
            _, new_next_phi, new_success = hindsight_features(
                states[t + 1], goal_pose, base, reward_wrapper,
                include_push_point=config.push_point_observation,
            )
            new_progress = (
                transition["discount"] * (0.0 if new_success else new_next_phi)
                - new_phi
            )
            reward = (
                residual_reward
                + new_progress
                + (reward_wrapper.success_bonus if new_success else 0.0)
            )
            buffer.add(
                obs, transition["action"], reward, next_obs,
                new_success, transition["discount"],
            )
            added += 1
    return added


def sample_online_and_her(online, hindsight, batch_size, device, pixel):
    if hindsight is None or hindsight.size == 0:
        return online.sample(batch_size, device, pixel)
    n_her = min(batch_size // 2, hindsight.size)
    pieces = [online.sample(batch_size - n_her, device, pixel)]
    if n_her:
        pieces.append(hindsight.sample(n_her, device, pixel))
    return tuple(torch.cat([piece[i] for piece in pieces], dim=0) for i in range(6))


def sample_mixed(online, demos, batch_size, demo_ratio, device, pixel):
    n_demo = min(batch_size, int(round(batch_size * demo_ratio))) if demos else 0
    n_online = batch_size - n_demo
    if n_online > 0 and online.size < n_online:
        if demo_ratio > 0 and demos is not None:
            n_demo, n_online = batch_size, 0
        else:
            n_online = batch_size
    pieces = []
    if n_demo:
        pieces.append(demos.sample(n_demo, device, pixel))
    if n_online:
        pieces.append(online.sample(n_online, device, pixel))
    return tuple(torch.cat([piece[i] for piece in pieces], dim=0) for i in range(6))


def _block_shape_vertices(env):
    """Return the block's local polygon vertices for rendering pose overlays."""
    base = env.unwrapped
    vertices = []
    for shape in base.block.shapes:
        if hasattr(shape, "get_vertices"):
            shape_vertices = np.asarray(
                [np.asarray(vertex, dtype=np.float64) for vertex in shape.get_vertices()],
                dtype=np.float64,
            )
            if shape_vertices.ndim == 2 and shape_vertices.shape[1] == 2:
                vertices.append(shape_vertices)
    return vertices


def _render_trajectory_background(env):
    """Render the board, target, pusher, and crosshair without a solid block."""
    base = env.unwrapped
    block_shapes = list(base.block.shapes)
    base.space.remove(*block_shapes)
    base.space.remove(base.block)
    try:
        return np.asarray(env.render(), dtype=np.uint8)
    finally:
        base.space.add(base.block)
        base.space.add(*block_shapes)


def save_policy_trajectory_image(
    path, start_frame, positions, block_poses, block_vertices, goal_pose, world_size,
    pusher_radius, checkpoint_step, seed, success, snapshot_interval,
    rollout_length=None, rollout_unit="policy timesteps",
):
    """Save a policy rollout with translucent block poses and both motion paths."""
    positions = np.asarray(positions, dtype=np.float64)
    block_poses = np.asarray(block_poses, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2 or positions.shape[0] == 0:
        raise ValueError("trajectory must contain at least one 2D position")
    if block_poses.ndim != 2 or block_poses.shape[1] != 3:
        raise ValueError("block poses must have shape [time, 3]")
    if len(block_poses) != len(positions):
        raise ValueError("each pusher position must have a corresponding block pose")
    goal_pose = np.asarray(goal_pose, dtype=np.float64)
    if goal_pose.shape != (3,):
        raise ValueError("goal pose must have shape [3]")
    if snapshot_interval < 1:
        raise ValueError("snapshot interval must be positive")

    world_width, world_height = np.asarray(world_size, dtype=np.float64)
    if world_width <= 0 or world_height <= 0:
        raise ValueError("world dimensions must be positive")

    # Render at a fixed, antialiased resolution. The environment's RGB frame
    # may be larger than the physics board; stretching it over the world
    # coordinates matches the previous axis extent exactly.
    board_width = 1024
    board_height = max(1, int(round(board_width * world_height / world_width)))
    header_height = 78
    footer_height = 92
    board_top = header_height
    canvas = Image.new(
        "RGB", (board_width, header_height + board_height + footer_height),
        (250, 251, 253),
    )
    background = Image.fromarray(np.asarray(start_frame, dtype=np.uint8)).convert("RGB")
    background = background.resize(
        (board_width, board_height), Image.Resampling.LANCZOS
    )
    canvas.paste(background, (0, board_top))
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale_x = board_width / float(world_width)
    scale_y = board_height / float(world_height)

    def to_pixel(point):
        x, y = point
        return (
            int(round(float(x) * scale_x)),
            int(round(board_top + float(y) * scale_y)),
        )

    def polygon_pixels(vertices):
        return [to_pixel(point) for point in vertices]

    def load_font(size):
        for font_path in (
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf",
            "DejaVuSans.ttf",
        ):
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
        return ImageFont.load_default()

    title_font = load_font(25)
    subtitle_font = load_font(17)
    legend_font = load_font(16)
    if rollout_length is None:
        rollout_length = max(0, len(positions) - 1)
    draw.text(
        (24, 11),
        f"Policy trajectory | checkpoint {checkpoint_step:,} training steps",
        fill=(28, 38, 52, 255), font=title_font,
    )
    draw.text(
        (24, 44),
        f"Seed {seed} | {rollout_length} {rollout_unit} | "
        f"{'success' if success else 'failure'} | block poses every {snapshot_interval} decisions",
        fill=(78, 88, 101, 255), font=subtitle_font,
    )

    snapshot_indices = list(range(0, len(block_poses), snapshot_interval))
    final_index = len(block_poses) - 1
    if final_index not in snapshot_indices:
        snapshot_indices.append(final_index)

    def transform_vertices(local_vertices, x, y, angle):
        cos_angle, sin_angle = np.cos(angle), np.sin(angle)
        local_x = local_vertices[:, 0]
        local_y = local_vertices[:, 1]
        return np.column_stack((
            cos_angle * local_x - sin_angle * local_y + x,
            sin_angle * local_x + cos_angle * local_y + y,
        ))

    # A separate alpha layer keeps each block pose at the same opacity even
    # where snapshots overlap.
    pose_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    pose_draw = ImageDraw.Draw(pose_layer, "RGBA")
    for index in snapshot_indices:
        x, y, angle = block_poses[index]
        for local_vertices in block_vertices:
            world_vertices = transform_vertices(local_vertices, x, y, angle)
            points = polygon_pixels(world_vertices)
            if len(points) >= 3:
                pose_draw.polygon(points, fill=(119, 136, 153, 128))
                pose_draw.line(
                    points + [points[0]], fill=(92, 108, 124, 235),
                    width=5, joint="curve",
                )
    canvas = Image.alpha_composite(canvas.convert("RGBA"), pose_layer)
    draw = ImageDraw.Draw(canvas, "RGBA")

    goal_x, goal_y, goal_angle = goal_pose
    for local_vertices in block_vertices:
        goal_vertices = transform_vertices(
            local_vertices, goal_x, goal_y, goal_angle
        )
        points = polygon_pixels(goal_vertices)
        if len(points) >= 3:
            draw.line(
                points + [points[0]], fill=(60, 128, 86, 255),
                width=4, joint="curve",
            )

    # A blue path with one black dot at each policy decision makes the number
    # of action segments visible without a color gradient or colorbar.
    pusher_points = [to_pixel(point) for point in positions]
    if len(pusher_points) > 1:
        draw.line(
            pusher_points, fill=(65, 105, 225, 255), width=4, joint="curve"
        )
    action_dot_radius = 3
    for x, y in pusher_points:
        draw.ellipse(
            (x - action_dot_radius, y - action_dot_radius,
             x + action_dot_radius, y + action_dot_radius),
            fill=(0, 0, 0, 255),
        )

    block_path = block_poses[:, :2]
    if len(block_path) > 1:
        block_points = [to_pixel(point) for point in block_path]
        draw.line(
            block_points, fill=(255, 0, 0, 255), width=6, joint="curve"
        )
    block_start = to_pixel(block_path[0])
    block_end = to_pixel(block_path[-1])
    marker_radius = 7
    draw.ellipse(
        (block_start[0] - marker_radius, block_start[1] - marker_radius,
         block_start[0] + marker_radius, block_start[1] + marker_radius),
        fill=(255, 0, 0, 255), outline=(139, 0, 0, 255), width=2,
    )
    end_radius = 8
    draw.polygon(
        [(block_end[0], block_end[1] - end_radius),
         (block_end[0] + end_radius, block_end[1]),
         (block_end[0], block_end[1] + end_radius),
         (block_end[0] - end_radius, block_end[1])],
        fill=(255, 0, 0, 255), outline=(139, 0, 0, 255),
    )

    pusher_start = pusher_points[0]
    start_radius = 10
    draw.ellipse(
        (pusher_start[0] - start_radius, pusher_start[1] - start_radius,
         pusher_start[0] + start_radius, pusher_start[1] + start_radius),
        fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=3,
    )
    pusher_end = pusher_points[-1]
    final_radius_x = max(3, int(round(pusher_radius * scale_x)))
    final_radius_y = max(3, int(round(pusher_radius * scale_y)))
    final_pusher_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    final_pusher_draw = ImageDraw.Draw(final_pusher_layer, "RGBA")
    final_pusher_draw.ellipse(
        (pusher_end[0] - final_radius_x, pusher_end[1] - final_radius_y,
         pusher_end[0] + final_radius_x, pusher_end[1] + final_radius_y),
        fill=(65, 105, 225, 148), outline=(25, 25, 112, 255), width=4,
    )
    canvas = Image.alpha_composite(canvas, final_pusher_layer)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # A compact two-row legend sits outside the board and never covers a path.
    legend_y1 = board_top + board_height + 12
    legend_y2 = legend_y1 + 34
    draw.line((24, legend_y1 + 8, 60, legend_y1 + 8),
              fill=(65, 105, 225, 255), width=4)
    draw.ellipse((38, legend_y1 + 4, 46, legend_y1 + 12), fill=(0, 0, 0, 255))
    draw.text((70, legend_y1 - 2), "Pusher path and action steps",
              fill=(40, 48, 58, 255), font=legend_font)
    draw.line((390, legend_y1 + 8, 426, legend_y1 + 8),
              fill=(255, 0, 0, 255), width=5)
    draw.text((436, legend_y1 - 2), "Block center of mass",
              fill=(40, 48, 58, 255), font=legend_font)
    draw.line((730, legend_y1 + 8, 766, legend_y1 + 8),
              fill=(60, 128, 86, 255), width=4)
    draw.text((776, legend_y1 - 2), "Goal outline",
              fill=(40, 48, 58, 255), font=legend_font)

    draw.polygon(
        [(28, legend_y2), (40, legend_y2 - 8), (52, legend_y2),
         (40, legend_y2 + 8)],
        fill=(119, 136, 153, 128), outline=(92, 108, 124, 235),
    )
    draw.text((62, legend_y2 - 10), "Block snapshots",
              fill=(40, 48, 58, 255), font=legend_font)
    draw.ellipse((300, legend_y2 - 14, 328, legend_y2 + 14),
                 fill=(65, 105, 225, 148), outline=(25, 25, 112, 255), width=3)
    draw.text((340, legend_y2 - 10), "Final pusher position",
              fill=(40, 48, 58, 255), font=legend_font)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output_image = canvas.convert("RGB")
    if path.suffix.lower() in (".jpg", ".jpeg"):
        output_image.save(path, quality=94, subsampling=0)
    else:
        output_image.save(path)
    return path


@torch.no_grad()
def save_policy_trajectory(
    agent, config, seed, path, snapshot_interval=10, checkpoint_step=0,
):
    """Render a deterministic policy rollout; the initial zero command is visual-only."""
    if snapshot_interval < 1:
        raise ValueError("trajectory snapshot interval must be positive")
    if config.curriculum:
        # Keep the current configured reset range and perimeter-start mode for
        # this visualization. Disabling the randomizer prevents a trajectory
        # snapshot from silently switching to native, far-from-block starts.
        config = replace(config, curriculum=False)
    env = make_sac_env(config, seed)
    try:
        obs, info = env.reset(seed=seed)
        # The first rollout command is zero velocity, so the learned policy
        # target is placed at the reset pusher position. This extra action is
        # confined to visualization and never enters replay or evaluation data.
        obs, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        start_frame = _render_trajectory_background(env)
        positions = [np.asarray(info["pos_agent"][:2], dtype=np.float32).copy()]
        block_poses = [np.asarray(info["block_pose"], dtype=np.float32).copy()]
        goal_pose = np.asarray(info["goal_pose"], dtype=np.float32).copy()
        block_vertices = _block_shape_vertices(env)
        world_size = np.asarray(env.unwrapped.action_space.high[:2], dtype=np.float64)
        pusher_radius = max(
            (
                float(shape.radius)
                for shape in env.unwrapped.agent.shapes
                if hasattr(shape, "radius")
            ),
            default=15.0,
        )
        total_return = 0.0
        policy_decisions = 0
        while not (terminated or truncated):
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            positions.append(np.asarray(info["pos_agent"][:2], dtype=np.float32).copy())
            block_poses.append(np.asarray(info["block_pose"], dtype=np.float32).copy())
            policy_decisions += 1

        success = bool(info.get("episode_end_reward", 0.0) > 0)
        save_policy_trajectory_image(
            path, start_frame, positions, block_poses, block_vertices, goal_pose,
            world_size, pusher_radius,
            checkpoint_step, seed, success, snapshot_interval,
        )
        return {
            "seed": seed,
            "success": success,
            "return": total_return,
            "policy_decisions": policy_decisions,
            "image": str(path),
        }
    finally:
        env.close()


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


class SAC:
    def __init__(self, observation_shape, pixel, config, device):
        self.device = device
        self.pixel = pixel
        self.pixel_augmentation = bool(config.pixel_augmentation)
        architecture = "mlp" if pixel else config.architecture
        self.actor = Actor(observation_shape, pixel, config.hidden_dim,
                           architecture=architecture, frame_stack=config.frame_stack).to(device)
        self.critic1 = Critic(observation_shape, pixel, config.hidden_dim,
                              architecture=architecture, frame_stack=config.frame_stack,
                              layer_norm=config.critic_layernorm).to(device)
        self.critic2 = Critic(observation_shape, pixel, config.hidden_dim,
                              architecture=architecture, frame_stack=config.frame_stack,
                              layer_norm=config.critic_layernorm).to(device)
        self.target1 = Critic(observation_shape, pixel, config.hidden_dim,
                              architecture=architecture, frame_stack=config.frame_stack,
                              layer_norm=config.critic_layernorm).to(device)
        self.target2 = Critic(observation_shape, pixel, config.hidden_dim,
                              architecture=architecture, frame_stack=config.frame_stack,
                              layer_norm=config.critic_layernorm).to(device)
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        for parameter in (*self.target1.parameters(), *self.target2.parameters()):
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.critic_lr,
        )
        initial_alpha = config.fixed_alpha if config.fixed_alpha > 0 else config.alpha_init
        self.fixed_alpha = float(config.fixed_alpha)
        self.log_alpha = torch.tensor(
            np.log(initial_alpha), dtype=torch.float32, device=device,
            requires_grad=self.fixed_alpha <= 0,
        )
        self.alpha_optimizer = (
            torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
            if self.fixed_alpha <= 0 else None
        )
        self.target_entropy = -2.0 * config.target_entropy_scale
        self.tau = config.tau

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False, action_noise=0.0):
        tensor = obs_to_tensor(obs, self.pixel, self.device).unsqueeze(0)
        action, _ = self.actor.sample(tensor, deterministic=deterministic)
        action = action[0].cpu().numpy()
        if action_noise > 0:
            action = action + np.random.normal(0.0, action_noise, size=action.shape)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def update(self, batch, gamma, bc_batch=None, bc_coef=0.0):
        obs, actions, rewards, next_obs, terminated, discounts = batch
        if self.pixel and self.pixel_augmentation:
            obs = random_shift(obs)
            next_obs = random_shift(next_obs)
        alpha = self.alpha.detach()
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_obs)
            next_q = torch.minimum(
                self.target1(next_obs, next_action), self.target2(next_obs, next_action)
            ) - alpha * next_log_prob
            target_q = rewards + discounts * (1.0 - terminated) * next_q

        q1 = self.critic1(obs, actions)
        q2 = self.critic2(obs, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        for parameter in (*self.critic1.parameters(), *self.critic2.parameters()):
            parameter.requires_grad_(False)
        action, log_prob = self.actor.sample(obs)
        q_pi = torch.minimum(self.critic1(obs, action), self.critic2(obs, action))
        actor_loss = (self.alpha.detach() * log_prob - q_pi).mean()
        bc_loss = torch.zeros((), device=self.device)
        if bc_batch is not None and bc_coef > 0:
            demo_obs, demo_actions = bc_batch
            if self.pixel and self.pixel_augmentation:
                demo_obs = random_shift(demo_obs)
            demo_action, _ = self.actor.sample(demo_obs, deterministic=True)
            bc_loss = F.mse_loss(demo_action, demo_actions)
            actor_loss = actor_loss + bc_coef * bc_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        for parameter in (*self.critic1.parameters(), *self.critic2.parameters()):
            parameter.requires_grad_(True)

        alpha_loss = torch.zeros((), device=self.device)
        if self.alpha_optimizer is not None:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()

        with torch.no_grad():
            for target, source in ((self.target1, self.critic1), (self.target2, self.critic2)):
                for target_param, source_param in zip(target.parameters(), source.parameters()):
                    target_param.lerp_(source_param, self.tau)

        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": float(self.alpha.detach()),
            "q_mean": float(torch.minimum(q1, q2).mean().detach()),
            "entropy": float((-log_prob).mean().detach()),
            "bc_loss": float(bc_loss.detach()),
        }


def collect_demos(config, env, demo_path, seed):
    if demo_path.exists():
        data = np.load(demo_path)
        return data
    observations, next_observations, actions, rewards, terminateds, discounts = [], [], [], [], [], []
    records = []
    hp = params()
    hp.action_every_n_steps = 4
    hp.max_episode_len = 300
    for episode in range(config.demo_episodes):
        obs, info = env.reset(seed=seed + episode)
        episode_success = False
        for _ in range(hp.max_episode_len):
            action = heuristic_action(env, info, speed_fraction=1.0,
                                      clearance_margin=20.0, waypoint_extra=40.0,
                                      contact_threshold=25.0)
            next_obs, reward, term, trunc, info = env.step(action)
            duration = int(info.get("action_repeat_steps", 4))
            observations.append(np.asarray(obs).copy())
            next_observations.append(np.asarray(next_obs).copy())
            actions.append(np.asarray(action, dtype=np.float32))
            rewards.append(float(reward))
            terminateds.append(float(term))
            discounts.append(float(config.gamma ** duration))
            obs = next_obs
            if term or trunc:
                # The local task wrapper signals success with both termination
                # and episode_end_reward. The base PushT info's is_success can
                # remain false because it uses a different success criterion.
                episode_success = bool(info.get("episode_end_reward", 0.0) > 0)
                break
        records.append({"episode": episode, "success": episode_success})
        if (episode + 1) % 20 == 0 or episode + 1 == config.demo_episodes:
            rate = np.mean([r["success"] for r in records])
            print(f"expert demos {episode + 1}/{config.demo_episodes}; success={rate:.1%}", flush=True)
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        demo_path,
        observations=np.asarray(observations),
        next_observations=np.asarray(next_observations),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminateds=np.asarray(terminateds, dtype=np.float32),
        discounts=np.asarray(discounts, dtype=np.float32),
        records=np.asarray(json.dumps(records)),
    )
    return np.load(demo_path)


def make_buffer_from_demos(data, capacity, observation_dtype):
    # NpzFile lazily decompresses a member each time it is indexed. Materialize
    # each array once and bulk-copy it; indexing data["observations"] inside a
    # transition loop would decompress the whole archive thousands of times.
    observations = data["observations"]
    next_observations = data["next_observations"]
    actions = data["actions"]
    rewards = data["rewards"]
    terminateds = data["terminateds"]
    discounts = data["discounts"]
    count = len(actions)
    buffer = ReplayBuffer(max(capacity, count), observations.shape[1:], observation_dtype)
    buffer.observations[:count] = observations
    buffer.next_observations[:count] = next_observations
    buffer.actions[:count] = actions
    buffer.rewards[:count, 0] = rewards
    buffer.terminated[:count, 0] = terminateds
    buffer.discounts[:count, 0] = discounts
    buffer.size = count
    buffer.position = count % buffer.capacity
    return buffer


@torch.no_grad()
def evaluate(agent, config, seed, episodes):
    if config.curriculum:
        config = replace(config, curriculum=False, natural_starts=True)
    env = make_sac_env(config, seed)
    successes, returns, coverages, distances, records = [], [], [], [], []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            obs, info = env.reset(seed=episode_seed)
            initial_goal_distance = float(info.get("initial_goal_distance", np.nan))
            initial_angle_error = float(info.get("initial_angle_error", np.nan))
            total_reward = 0.0
            episode_length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.act(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                terminated, truncated = term, trunc
                total_reward += float(reward)
                episode_length += int(info.get("action_repeat_steps", 4))
            success = bool(info.get("episode_end_reward", 0.0) > 0)
            successes.append(success)
            returns.append(total_reward)
            coverages.append(float(info.get("coverage", np.nan)))
            distances.append(float(info.get("object_goal_distance", np.nan)))
            records.append({
                "seed": episode_seed,
                "success": success,
                "return": total_reward,
                "length_physics_steps": episode_length,
                "initial_goal_distance": initial_goal_distance,
                "initial_angle_error": initial_angle_error,
                "final_goal_distance": float(info.get("object_goal_distance", np.nan)),
                "coverage": float(info.get("coverage", np.nan)),
            })
    finally:
        env.close()
    success_rate = float(np.mean(successes))
    total = len(successes)
    z = 1.96
    denominator = 1.0 + z * z / max(total, 1)
    center = (success_rate + z * z / (2 * max(total, 1))) / denominator
    margin = z * np.sqrt(
        success_rate * (1 - success_rate) / max(total, 1)
        + z * z / (4 * max(total, 1) ** 2)
    ) / denominator
    return {
        "episodes": episodes,
        "successes": int(np.sum(successes)),
        "success_rate": success_rate,
        "wilson_95_ci": [
            float(max(0.0, center - margin)),
            float(min(1.0, center + margin)),
        ],
        "mean_return": float(np.mean(returns)),
        "mean_coverage": float(np.nanmean(coverages)),
        "median_goal_distance": float(np.nanmedian(distances)),
        "seed": seed,
        "records": records,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=76)
    parser.add_argument("--total-steps", type=int, default=500_000,
                        help="SAC decisions; each decision advances up to 4 physics frames")
    parser.add_argument("--replay-capacity", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-starts", type=int, default=2_000)
    parser.add_argument("--random-steps", type=int, default=5_000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument(
        "--trajectory-interval", type=int, default=25_000,
        help="Save a deterministic policy trajectory image at this interval; use 0 to disable",
    )
    parser.add_argument(
        "--trajectory-snapshot-interval", type=int, default=10,
        help="Overlay the block every N policy decisions in trajectory images",
    )
    parser.add_argument("--observation", choices=("state", "pixels"), default="state")
    parser.add_argument("--no-pixel-augmentation", action="store_false",
                        dest="pixel_augmentation",
                        help="Disable random translation augmentation for CNN observations")
    parser.set_defaults(pixel_augmentation=True)
    parser.add_argument("--architecture", choices=("mlp", "lstm"), default="mlp",
                        help="State encoder; pixels automatically use a CNN")
    parser.add_argument("--critic-layernorm", action="store_true",
                        help="Layer-normalize critic hidden layers (used by RLPD)")
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--observation-mode", choices=(
        "goal_relative", "goal_relative_v1", "world", "world_v1",
        "world_v2", "world_block_sincos"), default=None)
    parser.add_argument("--agent-start-mode", choices=("workspace", "block_perimeter"),
                        default="workspace")
    parser.add_argument("--agent-start-clearance", type=float, default=5.0)
    parser.add_argument("--min-speed", type=float, default=25.0)
    parser.add_argument("--block-shape", default="rectangle")
    parser.add_argument("--demo-episodes", type=int, default=0)
    parser.add_argument("--demo-file", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="Initialize actor and critics from a compatible SAC checkpoint")
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="Resume SAC training, replay, and optimizer state from a full checkpoint")
    parser.add_argument("--force-narrow", action="store_true",
                        help="Keep a success-gated run on narrow starts after resuming")
    parser.add_argument("--demo-ratio", type=float, default=0.5)
    parser.add_argument("--demo-bc-coef", type=float, default=0.0,
                        help="Optional direct action-cloning loss on expert replay states")
    parser.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--target-entropy-scale", type=float, default=1.0)
    parser.add_argument("--fixed-alpha", type=float, default=0.0,
                        help="Use fixed entropy weight; zero enables automatic tuning")
    parser.add_argument("--max-distance", type=float, default=50.0)
    parser.add_argument("--min-distance", type=float, default=30.0)
    parser.add_argument("--max-angle", type=float, default=30.0)
    parser.add_argument("--min-angle", type=float, default=15.0)
    parser.add_argument("--success-gated-curriculum", action="store_true",
                        help="Promote narrow to wide starts after fixed evaluation reaches its threshold")
    parser.add_argument("--wide-min-distance", type=float, default=30.0)
    parser.add_argument("--wide-max-distance", type=float, default=80.0)
    parser.add_argument("--wide-min-angle", type=float, default=15.0)
    parser.add_argument("--wide-max-angle", type=float, default=60.0)
    parser.add_argument("--wide-agent-start-clearance", type=float, default=10.0)
    parser.add_argument("--stage-success-threshold", type=float, default=0.70)
    parser.add_argument("--stop-after-wide-success-rate", type=float, default=None,
                        help="Stop training after a wide-start evaluation reaches this rate, then run final evaluation")
    parser.add_argument("--fixed-eval-seed", type=int, default=None,
                        help="Reuse this first seed for every periodic evaluation")
    parser.add_argument("--final-eval-episodes", type=int, default=0,
                        help="Run a separate final evaluation with this many episodes; 0 disables it")
    parser.add_argument("--max-episode-steps", type=int, default=300,
                        help="Episode limit in physics steps (four physics steps per policy decision by default)")
    parser.add_argument("--natural-starts", action="store_true",
                        help="Use the base PushT environment's native randomized starts")
    parser.add_argument("--curriculum", action="store_true",
                        help="Ramp from configured curriculum starts to native starts during training")
    parser.add_argument("--reward-mode", choices=("progress", "legacy"), default="progress",
                        help="Legacy includes dense pusher-to-block proximity reward")
    parser.add_argument("--contact-bonus", type=float, default=0.1,
                        help="Reward on the first new pusher-block contact in an episode")
    parser.add_argument("--agent-object-proximity-weight", type=float, default=0.0,
                        help="Dense weight for (1 - pusher-block distance / 512); 0 disables")
    parser.add_argument("--agent-object-approach-progress-weight", type=float, default=0.0,
                        help="Potential-based reward for reducing pusher-block distance; 0 disables")
    parser.add_argument(
        "--push-point-reward", "--push_point", dest="push_point",
        nargs="?", const=True, default=False, type=parse_bool,
        help="Include the push-point approach term in progress reward; pass false to disable",
    )
    parser.add_argument(
        "--push-point-observation", type=parse_bool, default=True,
        help="Include the push-point vector in state observations (true/false; default true)",
    )
    parser.add_argument("--her-k", type=int, default=0,
                        help="Future-goal HER relabels per transition (state observations only; 0 disables HER)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frame_stack < 1 or args.total_steps < 1 or not 0 <= args.demo_ratio <= 1:
        raise ValueError("invalid frame stack, training steps, or demonstration ratio")
    if args.init_checkpoint is not None and args.resume_checkpoint is not None:
        raise ValueError("use either --init-checkpoint or --resume-checkpoint, not both")
    if args.success_gated_curriculum and args.curriculum:
        raise ValueError("success-gated and linear curricula cannot be combined")
    if args.resume_checkpoint is not None and not args.success_gated_curriculum:
        raise ValueError("--resume-checkpoint requires --success-gated-curriculum")
    if args.force_narrow and args.resume_checkpoint is None:
        raise ValueError("--force-narrow is only valid with --resume-checkpoint")
    if not 0.0 < args.stage_success_threshold <= 1.0:
        raise ValueError("stage-success-threshold must be in (0, 1]")
    if (args.stop_after_wide_success_rate is not None
            and not 0.0 < args.stop_after_wide_success_rate <= 1.0):
        raise ValueError("stop-after-wide-success-rate must be in (0, 1]")
    if args.final_eval_episodes < 0:
        raise ValueError("final-eval-episodes must be non-negative")
    if args.demo_episodes > 0 and args.demo_ratio <= 0:
        raise ValueError("demo-ratio must be positive when collecting demonstrations")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    config = Config(
        seed=args.seed, total_steps=args.total_steps, batch_size=args.batch_size,
        learning_starts=args.learning_starts, random_steps=args.random_steps,
        updates_per_step=args.updates_per_step, eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes, trajectory_interval=args.trajectory_interval,
        trajectory_snapshot_interval=args.trajectory_snapshot_interval,
        frame_stack=args.frame_stack,
        observation=args.observation, architecture=args.architecture,
        observation_mode=args.observation_mode,
        agent_start_mode=args.agent_start_mode,
        agent_start_clearance=args.agent_start_clearance,
        min_speed=args.min_speed,
        block_shape=args.block_shape,
        critic_layernorm=args.critic_layernorm,
        pixel_augmentation=args.pixel_augmentation,
        demo_episodes=args.demo_episodes,
        demo_ratio=args.demo_ratio, demo_bc_coef=args.demo_bc_coef,
        action_noise=args.action_noise,
        target_entropy_scale=args.target_entropy_scale,
        fixed_alpha=args.fixed_alpha,
        max_distance=args.max_distance, min_distance=args.min_distance,
        max_angle=args.max_angle, min_angle=args.min_angle,
        max_episode_steps=args.max_episode_steps,
        natural_starts=args.natural_starts,
        curriculum=args.curriculum,
        success_gated_curriculum=args.success_gated_curriculum,
        wide_min_distance=args.wide_min_distance,
        wide_max_distance=args.wide_max_distance,
        wide_min_angle=args.wide_min_angle,
        wide_max_angle=args.wide_max_angle,
        wide_agent_start_clearance=args.wide_agent_start_clearance,
        stage_success_threshold=args.stage_success_threshold,
        fixed_eval_seed=args.fixed_eval_seed,
        final_eval_episodes=args.final_eval_episodes,
        reward_mode=args.reward_mode,
        contact_bonus=args.contact_bonus,
        agent_object_proximity_weight=args.agent_object_proximity_weight,
        agent_object_approach_progress_weight=args.agent_object_approach_progress_weight,
        push_point=args.push_point,
        push_point_observation=args.push_point_observation,
        her_k=args.her_k,
    )
    if config.trajectory_interval < 0 or config.trajectory_snapshot_interval < 1:
        raise ValueError("trajectory interval must be non-negative and snapshot interval positive")
    if not np.isfinite(config.contact_bonus) or config.contact_bonus < 0:
        raise ValueError("contact-bonus must be a non-negative finite number")
    if not np.isfinite(config.agent_object_proximity_weight) or config.agent_object_proximity_weight < 0:
        raise ValueError("agent-object-proximity-weight must be non-negative")
    if (not np.isfinite(config.agent_object_approach_progress_weight)
            or config.agent_object_approach_progress_weight < 0):
        raise ValueError("agent-object-approach-progress-weight must be non-negative")
    if config.her_k < 0 or (config.her_k and config.observation != "state"):
        raise ValueError("HER requires a non-negative her-k and state observations")
    if config.her_k and (config.demo_episodes or args.demo_file):
        raise ValueError("this HER experiment path currently expects no expert replay")
    pixel = config.observation == "pixels"
    # RGB frame stacks are large: cap their default replay independently from
    # the compact state-vector buffer to avoid host-memory exhaustion.
    default_capacity = 4_000 if pixel else config.replay_capacity
    capacity = args.replay_capacity or default_capacity
    torch.set_num_threads(1)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_sac_env(config, config.seed)
    obs, info = env.reset(seed=config.seed)
    observation_shape = tuple(obs.shape)
    if pixel:
        channels = config.frame_stack * 3
        observation_shape = (channels, 64, 64)
        observation_dtype = np.uint8
    else:
        observation_dtype = np.float32
    online = ReplayBuffer(capacity, tuple(obs.shape), observation_dtype)
    hindsight = (
        ReplayBuffer(capacity, tuple(obs.shape), observation_dtype)
        if config.her_k else None
    )
    episode_states = [capture_pose(info)] if hindsight is not None else None
    episode_transitions = [] if hindsight is not None else None
    demos = None
    demo_source = None
    if config.demo_episodes:
        demo_path = args.demo_file or (run_dir / "expert_demos.npz")
        data = collect_demos(config, env, demo_path, config.seed + 20_000)
        demos = make_buffer_from_demos(data, len(data["actions"]), observation_dtype)
        demo_source = str(demo_path)
        # Demo collection leaves the environment at the end of its last
        # episode. Start online training from a fresh, reproducible reset.
        obs, info = env.reset(seed=config.seed)
    elif args.demo_file:
        data = np.load(args.demo_file)
        demos = make_buffer_from_demos(data, len(data["actions"]), observation_dtype)
        demo_source = str(args.demo_file)
    if config.demo_ratio > 0 and demos is None:
        config.demo_ratio = 0.0
    agent = SAC(observation_shape, pixel, config, device)
    resume_step = 0
    curriculum_stage = 0
    episode = 0
    initial_path = args.resume_checkpoint or args.init_checkpoint
    if initial_path is not None:
        initial = torch.load(initial_path, map_location=device, weights_only=False)
        initial_config = initial.get("config", {})
        compatible_fields = (
            "observation", "architecture", "frame_stack", "hidden_dim",
            "critic_layernorm",
        )
        mismatched = [
            name for name in compatible_fields
            if initial_config.get(name, Config.__dataclass_fields__[name].default)
            != getattr(config, name)
        ]
        if mismatched:
            raise ValueError(
                "initial checkpoint is incompatible for: " + ", ".join(mismatched)
            )
        if tuple(initial_config.get("observation_shape", ())) != tuple(observation_shape):
            raise ValueError("initial checkpoint observation shape does not match this run")
        agent.actor.load_state_dict(initial["actor"])
        agent.critic1.load_state_dict(initial["critic1"])
        agent.critic2.load_state_dict(initial["critic2"])
        agent.target1.load_state_dict(initial["target1"])
        agent.target2.load_state_dict(initial["target2"])
        agent.log_alpha.data.copy_(initial["log_alpha"].to(device))
        if args.resume_checkpoint is not None:
            training_state = initial.get("training_state")
            if training_state is None:
                raise ValueError("resume checkpoint has no optimizer and replay state")
            if hindsight is not None:
                raise ValueError("full resume currently supports runs without HER")
            agent.actor_optimizer.load_state_dict(training_state["actor_optimizer"])
            agent.critic_optimizer.load_state_dict(training_state["critic_optimizer"])
            if agent.alpha_optimizer is not None and training_state["alpha_optimizer"] is not None:
                agent.alpha_optimizer.load_state_dict(training_state["alpha_optimizer"])
            online.load_state_dict(training_state["online_replay"])
            resume_step = int(initial["step"])
            episode = int(training_state.get("episode", 0))
            curriculum_stage = int(initial.get("curriculum_stage", 0))
            if args.force_narrow:
                curriculum_stage = 0
            elif (config.success_gated_curriculum and curriculum_stage == 0
                  and float(initial.get("evaluation", {}).get("success_rate", 0.0))
                  >= config.stage_success_threshold):
                # The full narrow snapshot is deliberately saved immediately
                # before promotion; resuming the experiment should continue
                # on wide starts once the narrow threshold has already passed.
                curriculum_stage = 1
            apply_gated_curriculum_stage(env, config, curriculum_stage)
            obs, info = env.reset(seed=config.seed + episode)
            random.setstate(training_state["python_rng"])
            np.random.set_state(training_state["numpy_rng"])
            torch.set_rng_state(training_state["torch_rng"].cpu())
            if torch.cuda.is_available() and training_state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(
                    [state.cpu() for state in training_state["cuda_rng"]]
                )
            print(
                f"resumed SAC at step {resume_step:,}, curriculum stage {curriculum_stage}",
                flush=True,
            )
        else:
            print(f"initialized SAC networks from {args.init_checkpoint}", flush=True)
    config_payload = asdict(config)
    config_payload.update({"device": str(device), "observation_shape": list(obs.shape),
                           "replay_capacity": capacity, "demo_transitions": 0 if demos is None else demos.size,
                           "demo_file": demo_source,
                           "init_checkpoint": (str(args.init_checkpoint.resolve())
                                               if args.init_checkpoint is not None else None),
                           "resume_checkpoint": (str(args.resume_checkpoint.resolve())
                                                 if args.resume_checkpoint is not None else None),
                           "force_narrow": bool(args.force_narrow),
                           "resume_step": resume_step})
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "step", "episode", "episode_reward", "episode_length", "episode_success",
            "critic_loss", "actor_loss", "alpha_loss", "alpha", "entropy", "q_mean", "bc_loss",
            "eval_success", "eval_return", "eval_coverage", "eval_distance", "her_transitions",
            "curriculum_stage", "next_curriculum_stage", "evaluated_clearance",
        ])
        writer.writeheader()
        episode_stage = curriculum_stage
        episode_reward = 0.0
        episode_length = 0
        episode_success = False
        best_success = -1.0
        latest_losses = {}
        last_evaluation = None
        stage_best_success = {0: -1.0, 1: -1.0}
        started = __import__("time").time()
        trajectory_dir = run_dir / "trajectories"
        next_trajectory_step = config.trajectory_interval
        if config.curriculum:
            env._reset_curriculum_wrapper.set_natural_start_probability(0.0)
        if config.success_gated_curriculum:
            apply_gated_curriculum_stage(env, config, curriculum_stage)
        try:
            for step in range(resume_step + 1, config.total_steps + 1):
                if step <= config.random_steps:
                    action = env.action_space.sample()
                else:
                    action = agent.act(obs, action_noise=config.action_noise)
                next_obs, reward, terminated, truncated, info = env.step(action)
                duration = int(info.get("action_repeat_steps", 4))
                transition_discount = config.gamma ** duration
                online.add(obs, action, reward, next_obs, terminated, transition_discount)
                if hindsight is not None:
                    episode_transitions.append({
                        "action": np.asarray(action, dtype=np.float32).copy(),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "success_bonus_paid": bool(info.get("episode_end_reward", 0.0) > 0),
                        "discount": float(transition_discount),
                    })
                    episode_states.append(capture_pose(info))
                obs = next_obs
                episode_reward += float(reward)
                episode_length += duration
                episode_success = episode_success or bool(info.get("episode_end_reward", 0.0) > 0)

                if step >= config.learning_starts and online.size >= 1 and demos is not None:
                    for _ in range(config.updates_per_step):
                        batch = sample_mixed(online, demos, config.batch_size,
                                             config.demo_ratio, device, pixel)
                        bc_batch = None
                        if config.demo_bc_coef > 0:
                            expert_batch = demos.sample(config.batch_size, device, pixel)
                            bc_batch = (expert_batch[0], expert_batch[1])
                        latest_losses = agent.update(
                            batch, config.gamma, bc_batch, config.demo_bc_coef
                        )
                elif step >= config.learning_starts and online.size >= config.batch_size:
                    for _ in range(config.updates_per_step):
                        batch = sample_online_and_her(
                            online, hindsight, config.batch_size, device, pixel
                        )
                        latest_losses = agent.update(batch, config.gamma)

                if terminated or truncated:
                    her_added = 0
                    if hindsight is not None:
                        her_added = add_hindsight_episode(
                            hindsight, episode_states, episode_transitions, config,
                            env.unwrapped, env._reset_curriculum_wrapper,
                        )
                    writer.writerow({
                        "step": step, "episode": episode, "episode_reward": episode_reward,
                        "episode_length": episode_length, "episode_success": int(episode_success),
                        "her_transitions": her_added,
                        "curriculum_stage": episode_stage,
                        "next_curriculum_stage": curriculum_stage,
                        **latest_losses,
                    })
                    file.flush()
                    episode += 1
                    if config.curriculum:
                        progress = step / config.total_steps
                        natural_probability = np.clip((progress - 0.05) / 0.75, 0.0, 1.0)
                        env._reset_curriculum_wrapper.set_natural_start_probability(
                            natural_probability
                        )
                    obs, info = env.reset(seed=config.seed + episode)
                    episode_stage = curriculum_stage
                    if hindsight is not None:
                        episode_states = [capture_pose(info)]
                        episode_transitions = []
                    episode_reward, episode_length, episode_success = 0.0, 0, False

                if step % config.eval_interval == 0 or step == config.total_steps:
                    evaluated_stage = curriculum_stage
                    eval_config = config
                    if config.success_gated_curriculum:
                        if evaluated_stage == 0:
                            eval_config = replace(
                                config,
                                min_distance=config.min_distance,
                                max_distance=config.max_distance,
                                min_angle=config.min_angle,
                                max_angle=config.max_angle,
                                agent_start_clearance=config.agent_start_clearance,
                            )
                        else:
                            eval_config = replace(
                                config,
                                min_distance=config.wide_min_distance,
                                max_distance=config.wide_max_distance,
                                min_angle=config.wide_min_angle,
                                max_angle=config.wide_max_angle,
                                agent_start_clearance=config.wide_agent_start_clearance,
                            )
                    eval_seed = (
                        config.fixed_eval_seed
                        if config.fixed_eval_seed is not None
                        else 100_000 + step
                    )
                    result = evaluate(agent, eval_config, eval_seed, config.eval_episodes)
                    last_evaluation = result
                    next_stage = evaluated_stage
                    narrow_checkpoint = make_checkpoint(
                        agent, config_payload, step, evaluated_stage, result,
                    )
                    if config.success_gated_curriculum:
                        stage_best_path = run_dir / f"best_stage{evaluated_stage}.pt"
                        previous_best = stage_best_success[evaluated_stage]
                        if result["success_rate"] > previous_best:
                            stage_best_success[evaluated_stage] = result["success_rate"]
                            atomic_torch_save(narrow_checkpoint, stage_best_path)
                    should_promote = (
                        config.success_gated_curriculum
                        and evaluated_stage == 0
                        and not args.force_narrow
                        and result["success_rate"] >= config.stage_success_threshold
                    )
                    if should_promote:
                        full_narrow_checkpoint = make_checkpoint(
                            agent, config_payload, step, 0, result,
                            online=online, episode=episode,
                            include_training_state=True,
                        )
                        atomic_torch_save(
                            full_narrow_checkpoint, run_dir / "pre_wide_narrow.pt"
                        )
                        curriculum_stage = 1
                        apply_gated_curriculum_stage(env, config, curriculum_stage)
                        next_stage = curriculum_stage
                        print(
                            f"promoting to wide starts at step={step:,}: "
                            f"narrow eval={result['successes']}/{result['episodes']}; "
                            "saved pre_wide_narrow.pt",
                            flush=True,
                        )
                    row = {
                        "step": step, "episode": episode,
                        "eval_success": result["success_rate"],
                        "eval_return": result["mean_return"],
                        "eval_coverage": result["mean_coverage"],
                        "eval_distance": result["median_goal_distance"],
                        "curriculum_stage": evaluated_stage,
                        "next_curriculum_stage": next_stage,
                        "evaluated_clearance": eval_config.agent_start_clearance,
                        **latest_losses,
                    }
                    writer.writerow(row)
                    file.flush()
                    checkpoint = make_checkpoint(
                        agent, config_payload, step, evaluated_stage, result,
                    )
                    atomic_torch_save(checkpoint, run_dir / "latest.pt")
                    resume_checkpoint = make_checkpoint(
                        agent, config_payload, step, evaluated_stage, result,
                        online=online, episode=episode,
                        include_training_state=True,
                    )
                    atomic_torch_save(resume_checkpoint, run_dir / "latest_resume.pt")
                    (run_dir / f"eval_{step:09d}.json").write_text(
                        json.dumps(result, indent=2) + "\n", encoding="utf-8"
                    )
                    if result["success_rate"] > best_success:
                        best_success = result["success_rate"]
                        atomic_torch_save(checkpoint, run_dir / "best.pt")
                    if config.trajectory_interval > 0 and step >= next_trajectory_step:
                        trajectory = save_policy_trajectory(
                            agent,
                            config,
                            200_000 + step,
                            trajectory_dir / f"trajectory_step{step:09d}.jpg",
                            config.trajectory_snapshot_interval,
                            checkpoint_step=step,
                        )
                        print(f"saved policy trajectory: {trajectory['image']}", flush=True)
                        next_trajectory_step = (
                            (step // config.trajectory_interval) + 1
                        ) * config.trajectory_interval
                    elapsed = __import__("time").time() - started
                    print(
                        f"step={step:,}/{config.total_steps:,} success={result['success_rate']:.1%} "
                        f"stage={evaluated_stage}->{next_stage} "
                        f"coverage={result['mean_coverage']:.3f} goal_dist={result['median_goal_distance']:.1f} "
                        f"alpha={latest_losses.get('alpha', float('nan')):.3g} "
                        f"fps={step/max(elapsed,1):.1f} elapsed={elapsed/3600:.2f}h",
                        flush=True,
                    )
                    if (
                        config.success_gated_curriculum
                        and evaluated_stage == 1
                        and args.stop_after_wide_success_rate is not None
                        and result["success_rate"] >= args.stop_after_wide_success_rate
                    ):
                        print(
                            "wide-start target met; stopping training and running final evaluation",
                            flush=True,
                        )
                        break
        finally:
            env.close()

        if config.final_eval_episodes > 0:
            final_stage = curriculum_stage
            final_config = config
            if config.success_gated_curriculum:
                if final_stage == 0:
                    final_config = replace(
                        config,
                        min_distance=config.min_distance,
                        max_distance=config.max_distance,
                        min_angle=config.min_angle,
                        max_angle=config.max_angle,
                        agent_start_clearance=config.agent_start_clearance,
                    )
                else:
                    final_config = replace(
                        config,
                        min_distance=config.wide_min_distance,
                        max_distance=config.wide_max_distance,
                        min_angle=config.wide_min_angle,
                        max_angle=config.wide_max_angle,
                        agent_start_clearance=config.wide_agent_start_clearance,
                    )
            final_result = evaluate(
                agent, final_config, 900_000, config.final_eval_episodes
            )
            final_result["curriculum_stage"] = final_stage
            (run_dir / f"eval_final_{config.final_eval_episodes}.json").write_text(
                json.dumps(final_result, indent=2) + "\n", encoding="utf-8"
            )
            final_checkpoint = make_checkpoint(
                agent, config_payload, step, final_stage, final_result,
            )
            atomic_torch_save(final_checkpoint, run_dir / "final.pt")
            last_evaluation = final_result
            print(
                f"final eval stage={final_stage}: {final_result['successes']}/"
                f"{final_result['episodes']} ({final_result['success_rate']:.1%})",
                flush=True,
            )

        if config.success_gated_curriculum and curriculum_stage == 0:
            narrow_checkpoint = make_checkpoint(
                agent, config_payload, config.total_steps, 0, last_evaluation,
                online=online, episode=episode, include_training_state=True,
            )
            atomic_torch_save(
                narrow_checkpoint, run_dir / "final_narrow_resume.pt"
            )
            print("saved final_narrow_resume.pt (full replay and optimizer state)", flush=True)


if __name__ == "__main__":
    main()
