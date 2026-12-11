import copy
from collections import deque
import numpy as np
import cv2
from pathlib import Path
import torch
import torch.nn as nn
from torch.distributions import Normal
import time
import gymnasium as gym
import gym_pusht
from typing import cast
from gym_pusht.envs.pusht import PushTEnv
from arbitrary_shape_env import ArbitraryShapePushEnv
from world_pose_sincos import WorldPoseSinCosObservation

from gymnasium.wrappers import FrameStackObservation
from gymnasium.wrappers import FlattenObservation
from gymnasium.wrappers import GrayscaleObservation
from gymnasium import ActionWrapper, spaces
from param import params

SUCCESS_DISTANCE = 15.0 # T 15.0
SUCCESS_ANGLE = np.pi/18 # T np.pi / 18


def task_directed_push_point(base, block_xy, goal_pose, angle_difference, block_angle=None):
    """Point behind the block, biased toward the side that corrects rotation."""
    block_xy = np.asarray(block_xy, dtype=np.float64)
    goal_pose = np.asarray(goal_pose, dtype=np.float64)
    block_to_goal = goal_pose[:2] - block_xy
    goal_direction_norm = float(np.linalg.norm(block_to_goal))
    if goal_direction_norm < 1e-6:
        goal_direction = np.array([np.cos(goal_pose[2]), np.sin(goal_pose[2])])
    else:
        goal_direction = block_to_goal / goal_direction_norm
    push_direction = -goal_direction
    tangent_direction = np.array([-goal_direction[1], goal_direction[0]])

    vertices = []
    for shape in base.block.shapes:
        if hasattr(shape, "get_vertices"):
            vertices.extend(np.asarray(vertex, dtype=np.float64) for vertex in shape.get_vertices())
    if vertices:
        angle = float(base.block.angle if block_angle is None else block_angle)
        cos_angle, sin_angle = np.cos(angle), np.sin(angle)
        local_push_direction = np.array([
            cos_angle * push_direction[0] + sin_angle * push_direction[1],
            -sin_angle * push_direction[0] + cos_angle * push_direction[1],
        ])
        support_distance = max(float(np.dot(vertex, local_push_direction)) for vertex in vertices)
    else:
        support_distance = 15.0
    agent_radius = max(
        (float(getattr(shape, "radius", 0.0)) for shape in base.agent.shapes),
        default=15.0,
    )
    torque_offset = np.sign(angle_difference) * min(18.0, max(10.0, support_distance * 0.25))
    return (
        block_xy
        + push_direction * (support_distance + agent_radius + 5.0)
        + tangent_direction * torque_offset
    ).astype(np.float32)


def sample_agent_perimeter_position(base, clearance=5.0, max_attempts=256):
    """Sample uniformly along exposed polygon edges, offset by pusher radius and clearance."""
    block_xy = np.asarray(base.block.position, dtype=np.float64)
    angle = float(base.block.angle)
    cos_angle, sin_angle = np.cos(angle), np.sin(angle)
    agent_radius = max(
        (float(shape.radius) for shape in base.agent.shapes if hasattr(shape, "radius")),
        default=15.0,
    )
    action_low = np.asarray(base.action_space.low[:2], dtype=np.float64)
    action_high = np.asarray(base.action_space.high[:2], dtype=np.float64)
    low = action_low + agent_radius
    high = action_high - agent_radius

    polygons = []
    fallback_supports = []
    for shape in base.block.shapes:
        if hasattr(shape, "get_vertices"):
            local_vertices = np.asarray(
                [np.asarray(vertex, dtype=np.float64) for vertex in shape.get_vertices()],
                dtype=np.float64,
            )
            world_vertices = np.column_stack((
                cos_angle * local_vertices[:, 0] - sin_angle * local_vertices[:, 1] + block_xy[0],
                sin_angle * local_vertices[:, 0] + cos_angle * local_vertices[:, 1] + block_xy[1],
            ))
            polygons.append(world_vertices)
        elif hasattr(shape, "a") and hasattr(shape, "b"):
            endpoints = np.asarray([
                np.asarray(shape.a, dtype=np.float64),
                np.asarray(shape.b, dtype=np.float64),
            ])
            fallback_supports.append(
                (endpoints, float(getattr(shape, "radius", 0.0)))
            )
        elif hasattr(shape, "radius"):
            offset = np.asarray(getattr(shape, "offset", (0.0, 0.0)), dtype=np.float64)
            fallback_supports.append((offset[None, :], float(shape.radius)))

    def contains(point, polygon):
        x, y = point
        inside = False
        previous = polygon[-1]
        for current in polygon:
            x1, y1 = previous
            x2, y2 = current
            crosses = (y1 > y) != (y2 > y)
            if crosses and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
            previous = current
        return inside

    exposed_edges = []
    for polygon in polygons:
        signed_area = 0.5 * float(np.sum(
            polygon[:, 0] * np.roll(polygon[:, 1], -1)
            - polygon[:, 1] * np.roll(polygon[:, 0], -1)
        ))
        for index, start in enumerate(polygon):
            end = polygon[(index + 1) % len(polygon)]
            edge = end - start
            length = float(np.linalg.norm(edge))
            if length <= 1e-8:
                continue
            outward = np.array([edge[1], -edge[0]]) / length
            if signed_area < 0:
                outward *= -1.0
            midpoint = (start + end) * 0.5
            epsilon = 0.25
            plus_inside = any(contains(midpoint + epsilon * outward, p) for p in polygons)
            minus_inside = any(contains(midpoint - epsilon * outward, p) for p in polygons)
            if plus_inside and not minus_inside:
                outward *= -1.0
                plus_inside, minus_inside = minus_inside, plus_inside
            if minus_inside and not plus_inside:
                exposed_edges.append((start, end, outward, length))

    total_perimeter = sum(edge[3] for edge in exposed_edges)
    if total_perimeter > 0:
        for _ in range(max_attempts):
            distance_along = float(base.np_random.uniform(0.0, total_perimeter))
            for start, end, outward, length in exposed_edges:
                if distance_along <= length:
                    boundary_point = start + (distance_along / length) * (end - start)
                    position = boundary_point + outward * (agent_radius + clearance)
                    if np.all(position >= low) and np.all(position <= high):
                        return position.astype(np.float32)
                    break
                distance_along -= length

    # Keep non-polygon collision shapes usable as well, such as a circular block.
    if not polygons and fallback_supports:
        for _ in range(max_attempts):
            direction_angle = float(base.np_random.uniform(0.0, 2.0 * np.pi))
            direction = np.array([np.cos(direction_angle), np.sin(direction_angle)])
            local_direction = np.array([
                cos_angle * direction[0] + sin_angle * direction[1],
                -sin_angle * direction[0] + cos_angle * direction[1],
            ])
            support_distance = max(
                float(np.max(
                    points[:, 0] * local_direction[0]
                    + points[:, 1] * local_direction[1]
                ) + radius)
                for points, radius in fallback_supports
            )
            position = block_xy + direction * (support_distance + agent_radius + clearance)
            if np.all(position >= low) and np.all(position <= high):
                return position.astype(np.float32)

    if not polygons and not fallback_supports:
        raise RuntimeError("cannot sample a perimeter start for a block without collision geometry")
    raise RuntimeError(
        "could not sample a valid pusher position around the block perimeter "
        "inside the workspace"
    )

def make_env(
    hp: params,
    env_id="gym_pusht/PushT-v0",
    max_dist=None,
    max_angle=None,
    seed=0,
    min_dist=None,
    min_angle=None,
    action_repeat=1,
    max_episode_steps=None,
    discount_gamma=0.99,
    block_shape=None,
    block_width=None,
    block_height=None,
    block_vertices=None,
    rotation_symmetry_order=None,
    agent_friction=None,
    block_friction=None,
    wall_friction=None,
    environment_damping=None,
    action_smoothness_wrapper=True,
    framestack_obs_wrapper=True,
    reward_mode=None,
    observation_mode=None,
    natural_starts=False,
    push_point=False,
    agent_start_mode="workspace",
    agent_start_clearance=5.0,
    contact_bonus=None,
    contact_reward_decay=None,
    agent_object_proximity_weight=None,
    agent_object_approach_progress_weight=None,
    block_stall_window=0,
    block_stall_threshold_px=1.0,
    min_speed=None,
):
    """Factory function to create a single environment instance with all wrappers."""
    def thunk():
        shape_name = str(hp.block_shape if block_shape is None else block_shape).lower()
        if shape_name == "t":
            env: gym.Env = gym.make(
                env_id, render_mode="rgb_array", obs_type="state",
                max_episode_steps=max_episode_steps,
                damping=(
                    hp.environment_damping
                    if environment_damping is None
                    else environment_damping
                ),
            )
        else:
            env = ArbitraryShapePushEnv(
                shape=shape_name,
                width=hp.block_width if block_width is None else block_width,
                height=hp.block_height if block_height is None else block_height,
                vertices=hp.block_vertices if block_vertices is None else block_vertices,
                rotation_symmetry_order=(
                    hp.rotation_symmetry_order
                    if rotation_symmetry_order is None
                    else rotation_symmetry_order
                ),
                render_mode="rgb_array",
                obs_type="state",
                damping=(
                    hp.environment_damping
                    if environment_damping is None
                    else environment_damping
                ),
            )
            if max_episode_steps is not None:
                env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)

        env = ShapeFrictionWrapper(
            env,
            agent_friction=hp.agent_friction if agent_friction is None else agent_friction,
            block_friction=hp.block_friction if block_friction is None else block_friction,
            wall_friction=hp.wall_friction if wall_friction is None else wall_friction,
        )
        env = DistanceCurriculumAndRewardWrapper(
            env,
            max_distance=hp.initial_max_dist if max_dist is None else max_dist,
            max_angle=np.deg2rad(hp.initial_max_angle if max_angle is None else max_angle),
            agent_object_weight=hp.initial_agent_object_weight,
            agent_object_proximity_weight=(
                hp.agent_object_proximity_weight
                if agent_object_proximity_weight is None
                else agent_object_proximity_weight
            ),
            agent_object_approach_progress_weight=(
                hp.agent_object_approach_progress_weight
                if agent_object_approach_progress_weight is None
                else agent_object_approach_progress_weight
            ),
            agent_object_progress_weight=hp.agent_object_progress_weight,
            object_goal_progress_weight=hp.object_goal_progress_weight,
            angle_progress_weight=hp.angle_progress_weight,
            agent_approach_progress_weight=hp.agent_approach_progress_weight,
            reward_mode=hp.reward_mode if reward_mode is None else reward_mode,
            push_point=push_point,
            success_bonus=hp.success_bonus,
            time_penalty=hp.time_penalty,
            contact_bonus=(
                hp.initial_contact_bonus if contact_bonus is None else contact_bonus
            ),
            contact_reward_decay=(
                hp.contact_reward_decay
                if contact_reward_decay is None else contact_reward_decay
            ),
            discount_gamma=hp.discount_gamma,
            min_distance=hp.initial_min_dist if min_dist is None else min_dist,
            min_angle=np.deg2rad(hp.initial_min_angle if min_angle is None else min_angle),
            natural_start_probability=1.0 if natural_starts else 0.0,
            agent_start_mode=agent_start_mode,
            agent_start_clearance=agent_start_clearance,
        )
        env = PushTVelocityWrapper(
            env,
            max_speed=hp.max_speed,
            min_speed=hp.min_speed if min_speed is None else min_speed,
            standing_still_penalty=hp.standing_still_penalty,
        )
        if action_smoothness_wrapper:
            env = ActionSmoothnessPenaltyWrapper(env, penalty_weight=hp.smoothness_penalty_weight)
        observation_mode_value = (
            hp.observation_mode if observation_mode is None else observation_mode
        )
        if observation_mode_value in ("world", "world_v1"):
            env = NormalizeObservation(
                env, include_goal_pose=observation_mode_value == "world"
            )
        elif observation_mode_value == "world_block_sincos":
            env = WorldPoseSinCosObservation(env)
        elif observation_mode_value == "world_v2":
            env = WorldCosSinObservation(env)
        elif observation_mode_value in ("goal_relative", "goal_relative_v1"):
            env = GoalRelativeObservation(
                env, include_push_point=observation_mode_value == "goal_relative"
            )
        else:
            raise ValueError(
                "observation_mode must be 'world', 'world_v1', 'world_v2', 'world_block_sincos', "
                "'goal_relative', or 'goal_relative_v1'"
            )
        if framestack_obs_wrapper:
            env = FrameStackObservation(env, stack_size=hp.frame_stack_size)
            env = FlattenObservation(env)
        env = ActionRepeatWrapper(env, action_repeat, discount_gamma)
        if block_stall_window:
            env = BlockStagnationTerminationWrapper(
                env,
                window_decisions=block_stall_window,
                movement_threshold_px=block_stall_threshold_px,
            )
        env.action_space.seed(seed)
        return env
    return thunk



class ActionRepeatWrapper(gym.Wrapper):
    """Hold an action for several steps and report the actual duration."""
    def __init__(self, env, repeat, discount_gamma):
        super().__init__(env)
        if repeat < 1:
            raise ValueError("action repeat must be at least 1")
        self.repeat = repeat
        self.discount_gamma = discount_gamma
        self._was_in_contact = False

    def reset(self, **kwargs):
        self._was_in_contact = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        discounted_reward = float(reward)
        total_reward = float(reward)
        contact_events = int(bool(info.get("contact", False)) and not self._was_in_contact)
        self._was_in_contact = bool(info.get("contact", False))
        duration = 1
        while duration < self.repeat and not (terminated or truncated):
            obs, reward, terminated, truncated, info = self.env.step(action)
            discounted_reward += self.discount_gamma ** duration * float(reward)
            total_reward += float(reward)
            in_contact = bool(info.get("contact", False))
            contact_events += int(in_contact and not self._was_in_contact)
            self._was_in_contact = in_contact
            duration += 1
        info = dict(info)
        info["contact_events"] = contact_events
        info["action_repeat_steps"] = duration
        info["undiscounted_reward"] = total_reward
        return obs, discounted_reward, terminated, truncated, info


class BlockStagnationTerminationWrapper(gym.Wrapper):
    """Truncate an episode after a window with almost no block COM movement.

    The wrapper is placed outside ActionRepeatWrapper, so `window_decisions`
    counts policy decisions, not individual physics frames. It uses cumulative
    COM path length over the window to ignore tiny contact jitter while still
    recognizing purposeful translation.
    """

    def __init__(self, env, window_decisions, movement_threshold_px=1.0):
        super().__init__(env)
        if (isinstance(window_decisions, bool)
                or not isinstance(window_decisions, (int, np.integer))
                or window_decisions < 1):
            raise ValueError("block stall window must be a positive policy-decision count")
        if (not np.isfinite(movement_threshold_px)
                or movement_threshold_px < 0):
            raise ValueError("block movement threshold must be non-negative and finite")
        self.window_decisions = int(window_decisions)
        self.movement_threshold_px = float(movement_threshold_px)
        self._recent_movement = deque(maxlen=self.window_decisions)
        self._previous_com = None

    @staticmethod
    def _block_com(info, env):
        pose = info.get("block_pose")
        if pose is not None:
            return np.asarray(pose[:2], dtype=np.float64)
        base = env.unwrapped
        return np.asarray(base.block.position[:2], dtype=np.float64)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._recent_movement.clear()
        self._previous_com = self._block_com(info, self.env).copy()
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        current_com = self._block_com(info, self.env)
        if self._previous_com is not None:
            movement = float(np.linalg.norm(current_com - self._previous_com))
            self._recent_movement.append(movement)
        self._previous_com = current_com.copy()

        if (not terminated and not truncated
                and len(self._recent_movement) == self.window_decisions):
            window_path = float(sum(self._recent_movement))
            if window_path < self.movement_threshold_px:
                info = dict(info)
                info["block_stall_truncated"] = True
                info["block_stall_window_decisions"] = self.window_decisions
                info["block_stall_com_path_px"] = window_path
                truncated = True
        return observation, reward, terminated, truncated, info


class ShapeFrictionWrapper(gym.Wrapper):
    """Set friction coefficients on the Pymunk collision shapes after reset."""

    def __init__(self, env, agent_friction=None, block_friction=None, wall_friction=None):
        super().__init__(env)
        self.agent_friction = self._validate_friction("agent_friction", agent_friction)
        self.block_friction = self._validate_friction("block_friction", block_friction)
        self.wall_friction = self._validate_friction("wall_friction", wall_friction)

    @staticmethod
    def _validate_friction(name, value):
        if value is None:
            return None
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative finite number")
        return float(value)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        base = cast(PushTEnv, self.unwrapped)
        for shape in base.space.shapes:
            if shape.body is base.agent:
                friction = self.agent_friction
            elif shape.body is base.block:
                friction = self.block_friction
            else:
                friction = self.wall_friction
            if friction is not None:
                shape.friction = friction
        return observation, info


### Wrap pushT environment to use a velocity-based action space (instead of position)
class PushTVelocityWrapper(ActionWrapper):
    def __init__(self, env, max_speed=40.0, min_speed=5.0, standing_still_penalty=0.05):
        super().__init__(env)

        self.max_speed = max_speed
        self.min_speed = min_speed
        if not np.isfinite(standing_still_penalty) or standing_still_penalty < 0:
            raise ValueError("standing_still_penalty must be a non-negative finite number")
        self.standing_still_penalty = float(standing_still_penalty)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=env.action_space.shape,
            dtype=np.float32,
        )

    def step(self, action):
        # Check the policy's normalized velocity command before converting it
        # to the target position expected by the underlying PushT environment.
        velocity_command = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        is_standing_still = np.linalg.norm(velocity_command) <= 1e-6

        observation, reward, terminated, truncated, info = self.env.step(self.action(velocity_command))
        still_penalty = -self.standing_still_penalty if is_standing_still else 0.0
        info = {**info, "still_penalty": float(still_penalty)}
        return observation, float(reward) + still_penalty, terminated, truncated, info

    def action(self, action):
        base = cast(PushTEnv, self.unwrapped)
        current_position = np.asarray(base.agent.position, dtype=np.float32)
        # print(f'current position {current_position}')

        velocity = np.clip(action, -1.0, 1.0) * self.max_speed
        speed = np.linalg.norm(velocity)
        # print(f'velocity {velocity}')

        # Floor nonzero commands; leave a zero command as a stop.
        if 1e-6 < speed < self.min_speed:
            velocity *= self.min_speed / speed
        # print(f'{self.unwrapped.control_hz}')
        target_position = current_position + velocity / base.control_hz

        action_space = cast(spaces.Box, self.env.action_space)
        low = action_space.low
        high = action_space.high
        # print(f'{np.clip(target_position, low, high)}')
        return np.clip(target_position, low, high).astype(np.float32)

class NormalizeObservation(gym.ObservationWrapper):
    """Normalize the world state; optionally append normalized goal x/y/angle."""

    def __init__(self, env, include_goal_pose=True):
        super().__init__(env)
        self.include_goal_pose = bool(include_goal_pose)
        observation_dim = 8 if self.include_goal_pose else 5
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(observation_dim,),
            dtype=np.float32
        )

    def observation(self, observation):
        obs = np.asarray(observation, dtype=np.float32).copy()

        # Assuming the observation is:
        # [pusher_x, pusher_y, block_x, block_y, block_angle]

        obs[:4] = (obs[:4] / 256.0) - 1.0
        obs[4] = obs[4] / np.pi

        if not self.include_goal_pose:
            return obs

        goal_pose = np.asarray(self.unwrapped.goal_pose, dtype=np.float32).copy()
        goal_pose[:2] = (goal_pose[:2] / 256.0) - 1.0
        goal_pose[2] /= np.pi
        return np.concatenate((obs, goal_pose)).astype(np.float32, copy=False)


class WorldCosSinObservation(gym.ObservationWrapper):
    """World coordinates with block and goal angles encoded as cos/sin.

    The 10-vector is [pusher_xy, block_xy, cos(block_angle), sin(block_angle),
    goal_xy, cos(goal_angle), sin(goal_angle)]. Existing `world` and
    `world_v1` layouts remain unchanged for checkpoint compatibility.
    """

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32,
        )

    def observation(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        goal_pose = np.asarray(self.unwrapped.goal_pose, dtype=np.float32)
        pusher_xy = obs[:2] / 256.0 - 1.0
        block_xy = obs[2:4] / 256.0 - 1.0
        goal_xy = goal_pose[:2] / 256.0 - 1.0
        block_angle = float(obs[4])
        goal_angle = float(goal_pose[2])
        return np.asarray([
            pusher_xy[0], pusher_xy[1],
            block_xy[0], block_xy[1],
            np.cos(block_angle), np.sin(block_angle),
            goal_xy[0], goal_xy[1],
            np.cos(goal_angle), np.sin(goal_angle),
        ], dtype=np.float32)


class GoalRelativeObservation(gym.ObservationWrapper):
    """Encode pusher/block/goal geometry without absolute world coordinates.

    Output includes [agent-minus-block xy, goal-minus-block xy, symmetric
    angle cos/sin, and task-directed-push-point-minus-agent xy].
    """

    def __init__(self, env, include_push_point=True):
        super().__init__(env)
        self.include_push_point = include_push_point
        low = [-2.0] * 4 + [-1.0, -1.0]
        high = [2.0] * 4 + [1.0, 1.0]
        if include_push_point:
            low += [-2.0, -2.0]
            high += [2.0, 2.0]
        self.observation_space = gym.spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32,
        )

    def observation(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        base = cast(PushTEnv, self.unwrapped)
        agent_xy = observation[:2]
        block_xy = observation[2:4]
        goal_pose = np.asarray(base.goal_pose, dtype=np.float32)
        symmetry_order = int(getattr(base, "rotation_symmetry_order", 1))
        angle_delta = float(observation[4] - goal_pose[2])
        symmetric_angle = symmetry_order * angle_delta
        angle_difference = float(
            np.arctan2(np.sin(symmetric_angle), np.cos(symmetric_angle)) / symmetry_order
        )
        push_point = task_directed_push_point(base, block_xy, goal_pose, angle_difference)
        components = [
            (agent_xy - block_xy) / 256.0,
            (goal_pose[:2] - block_xy) / 256.0,
            [np.cos(symmetric_angle), np.sin(symmetric_angle)],
        ]
        if self.include_push_point:
            components.append((push_point - agent_xy) / 256.0)
        relative = np.concatenate(components)
        return relative.astype(np.float32)


class DistanceCurriculumAndRewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env,#: gym.Env,
        max_distance=30,
        max_angle=np.deg2rad(15),
        max_attempts=20_000,
        agent_object_weight=0.1,
        agent_object_proximity_weight=0.0,
        agent_object_approach_progress_weight=0.0,
        object_goal_weight=1.0,
        object_goal_angle_weight=1.0,
        contact_bonus=0.01,
        distance_scale=512.0,
        min_distance=15.0,
        min_angle=np.deg2rad(10),
        agent_object_progress_weight=1.0,
        object_goal_progress_weight=1.0,
        angle_progress_weight=0.25,
        agent_approach_progress_weight=0.0,
        reward_mode="legacy",
        push_point=False,
        success_bonus=50.0,
        time_penalty=-0.05,
        contact_reward_decay=0.5,
        discount_gamma=0.99,
        natural_start_probability=0.0,
        agent_start_mode="workspace",
        agent_start_clearance=5.0,
    ):
        super().__init__(env)
        self.agent_object_weight = agent_object_weight
        if not np.isfinite(agent_object_proximity_weight) or agent_object_proximity_weight < 0:
            raise ValueError("agent_object_proximity_weight must be non-negative")
        self.agent_object_proximity_weight = float(agent_object_proximity_weight)
        if (not np.isfinite(agent_object_approach_progress_weight)
                or agent_object_approach_progress_weight < 0):
            raise ValueError("agent_object_approach_progress_weight must be non-negative")
        self.agent_object_approach_progress_weight = float(
            agent_object_approach_progress_weight
        )
        self.agent_object_progress_weight = agent_object_progress_weight
        self.object_goal_progress_weight = object_goal_progress_weight
        self.angle_progress_weight = angle_progress_weight
        if reward_mode not in ("legacy", "progress"):
            raise ValueError("reward_mode must be 'legacy' or 'progress'")
        if not np.isfinite(success_bonus) or success_bonus < 0:
            raise ValueError("success_bonus must be a non-negative finite number")
        if not np.isfinite(time_penalty) or time_penalty > 0:
            raise ValueError("time_penalty must be a finite non-positive number")
        if not np.isfinite(agent_approach_progress_weight) or agent_approach_progress_weight < 0:
            raise ValueError("agent_approach_progress_weight must be non-negative")
        self.reward_mode = reward_mode
        self.success_bonus = float(success_bonus)
        self.time_penalty = float(time_penalty)
        self.agent_approach_progress_weight = float(agent_approach_progress_weight)
        if not np.isfinite(contact_bonus) or contact_bonus < 0:
            raise ValueError("contact_bonus must be a non-negative finite number")
        self.contact_bonus = float(contact_bonus)
        if not np.isfinite(contact_reward_decay) or not 0 <= contact_reward_decay <= 1:
            raise ValueError("contact_reward_decay must be between 0 and 1")
        self.contact_reward_decay = contact_reward_decay
        self._contact_events_this_episode = 0
        if not 0 <= discount_gamma <= 1:
            raise ValueError("discount_gamma must be between 0 and 1")
        self.discount_gamma = discount_gamma
        self.object_goal_weight = object_goal_weight
        self.object_goal_angle_weight = object_goal_angle_weight
        self.distance_scale = distance_scale
        if not all(np.isfinite(v) for v in (min_distance, max_distance, min_angle, max_angle)):
            raise ValueError("Curriculum limits must be finite")
        if not 0 <= min_distance <= max_distance:
            raise ValueError("Distance limits must satisfy 0 <= min_distance <= max_distance")
        if not 0 <= min_angle <= max_angle <= np.pi:
            raise ValueError("Angle limits must satisfy 0 <= min_angle <= max_angle <= pi")
        if max_distance < SUCCESS_DISTANCE and max_angle < SUCCESS_ANGLE:
            raise ValueError("Curriculum limits only allow states inside the success threshold")
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.max_attempts = max_attempts
        self.set_natural_start_probability(natural_start_probability)
        self.push_point = push_point
        if agent_start_mode not in ("workspace", "block_perimeter"):
            raise ValueError("agent_start_mode must be 'workspace' or 'block_perimeter'")
        if not np.isfinite(agent_start_clearance) or agent_start_clearance < 0:
            raise ValueError("agent_start_clearance must be a non-negative finite number")
        self.agent_start_mode = agent_start_mode
        self.agent_start_clearance = float(agent_start_clearance)

    def _apply_agent_start_mode(self, observation, info):
        if self.agent_start_mode == "workspace":
            return observation, info

        base = cast(PushTEnv, self.unwrapped)
        position = sample_agent_perimeter_position(
            base, clearance=self.agent_start_clearance
        )
        base.agent.position = tuple(position)
        base.agent.velocity = (0.0, 0.0)
        base.agent.force = (0.0, 0.0)
        if hasattr(base.space, "reindex_shapes_for_body"):
            base.space.reindex_shapes_for_body(base.agent)
        observation = np.asarray(observation, dtype=np.float32).copy()
        observation[:2] = position
        info = dict(info)
        info["pos_agent"] = position.copy()
        return observation, info

    def set_natural_start_probability(self, probability):
        probability = float(probability)
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("natural_start_probability must be between 0 and 1")
        self.natural_start_probability = probability

    def _metrics(self, info):
        agent_xy = np.asarray(info["pos_agent"][:2])
        object_xy = np.asarray(info["block_pose"][:2])
        goal_xy = np.asarray(info["goal_pose"][:2])
        angle_delta = info["block_pose"][2] - info["goal_pose"][2]

        # Check the pusher's shape against the block's shapes.
        base = cast(PushTEnv, self.unwrapped)
        symmetry_order = getattr(base, "rotation_symmetry_order", 1)
        angle_difference = float(
            np.arctan2(
                np.sin(symmetry_order * angle_delta),
                np.cos(symmetry_order * angle_delta),
            ) / symmetry_order
        )
        contact = any(
            hit.shape is not None and hit.shape.body is base.block
            for agent_shape in base.agent.shapes
            for hit in base.space.shape_query(agent_shape)
        )

        # Pymunk's point query gives the signed distance from the pusher center
        # to each block collision shape. Subtract the pusher radius to get the
        # physical clearance between the pusher's surface and the block edge.
        query_point = (float(agent_xy[0]), float(agent_xy[1]))
        block_edge_distance = min(
            shape.point_query(query_point).distance for shape in base.block.shapes
        )
        agent_radius = max(
            (float(getattr(shape, "radius", 0.0)) for shape in base.agent.shapes),
            default=0.0,
        )
        agent_object_distance = max(0.0, float(block_edge_distance) - agent_radius)
        desired_push_point = task_directed_push_point(
            base, object_xy, info["goal_pose"], angle_difference
        )
        agent_push_point_distance = float(np.linalg.norm(agent_xy - desired_push_point))

        return {
            "agent_object_distance": agent_object_distance,
            "agent_push_point_distance": agent_push_point_distance,
            "desired_push_point": desired_push_point.astype(np.float32),
            "object_goal_distance": float(np.linalg.norm(object_xy - goal_xy)),
            "object_goal_angle_difference": angle_difference,
            "object_goal_angle_error": abs(angle_difference),
            "contact": bool(contact),
        }

    def reset(self, *, seed=None, options=None):
        # Preserve the base environment's exact randomized start when requested.
        # A probability between zero and one mixes natural starts with the
        # existing distance/angle curriculum for gradual expansion.
        pre_reset = None
        if self.natural_start_probability > 0.0:
            pre_reset = self.env.reset(seed=seed, options=options)
            base = cast(PushTEnv, self.env.unwrapped)
            use_natural_start = (
                self.natural_start_probability >= 1.0
                or base.np_random.uniform() < self.natural_start_probability
            )
        else:
            use_natural_start = False
            self.env.reset(seed=seed)

        if use_natural_start:
            obs, info = pre_reset
            base = cast(PushTEnv, self.env.unwrapped)
            obs, info = self._apply_agent_start_mode(obs, info)
            info["pos_agent"] = np.asarray(base.agent.position, dtype=np.float32)
            block_xy = np.asarray(base.block.position, dtype=np.float64)
            goal_xy = np.asarray(base.goal_pose[:2], dtype=np.float64)
            actual_distance = float(np.linalg.norm(block_xy - goal_xy))
            angle_delta = base.block.angle - base.goal_pose[2]
            symmetry_order = getattr(base, "rotation_symmetry_order", 1)
            actual_angle_error = float(abs(
                np.arctan2(
                    np.sin(symmetry_order * angle_delta),
                    np.cos(symmetry_order * angle_delta),
                ) / symmetry_order
            ))
            info["initial_goal_distance"] = actual_distance
            info["initial_angle_error"] = actual_angle_error
            metrics = self._metrics(info)
            self._previous = metrics
            self._was_contact = metrics["contact"]
            self._contact_events_this_episode = 0
            return obs, {**info, **metrics}

        base = cast(PushTEnv, self.env.unwrapped)

        for _ in range(self.max_attempts):
            distance = base.np_random.uniform(self.min_distance, self.max_distance)
            angle_error = base.np_random.uniform(self.min_angle, self.max_angle)
            if base.np_random.uniform(0, 1) < 0.5:
                angle_error *= -1

            theta = base.np_random.uniform(0, 2 * np.pi)
            goal_x, goal_y, goal_angle = base.goal_pose
            new_block_x = np.clip(goal_x + distance * np.cos(theta), 80, 432)
            new_block_y = np.clip(goal_y + distance * np.sin(theta), 80, 432)
            new_block_angle = goal_angle + angle_error

            # Keep the agent away from the sampled block to avoid initial overlap.
            agent_x, agent_y = base.np_random.uniform(100, 400, size=2)
            # agent_x, agent_y = base.agent.position
            for _ in range(100):
                if np.hypot(new_block_x - agent_x, new_block_y - agent_y) > 95:
                    break
                agent_x, agent_y = base.np_random.uniform(100, 400, size=2)
            else:
                continue

            # PushT sets position before angle, shifting the origin around the
            # center of gravity. Compensate for that shift before resetting.
            cx, cy = base.block.center_of_gravity
            sin_angle, cos_angle = np.sin(new_block_angle), np.cos(new_block_angle)
            reset_block_x = new_block_x - (cx * (1 - cos_angle) + cy * sin_angle)
            reset_block_y = new_block_y - (cy * (1 - cos_angle) - cx * sin_angle)
            obs, info = self.env.reset(options={"reset_to_state": [
                agent_x, agent_y, reset_block_x, reset_block_y, new_block_angle,
            ]})
            base = cast(PushTEnv, self.env.unwrapped)
            block_xy = np.asarray(base.block.position)
            goal_xy = np.asarray(base.goal_pose[:2])
            actual_distance = float(np.linalg.norm(block_xy - goal_xy))
            angle_delta = base.block.angle - base.goal_pose[2]
            symmetry_order = getattr(base, "rotation_symmetry_order", 1)
            actual_angle_error = float(abs(
                np.arctan2(
                    np.sin(symmetry_order * angle_delta),
                    np.cos(symmetry_order * angle_delta),
                ) / symmetry_order
            ))

            # Clipping and the physics step can change the actual pose. Reject
            # states outside the requested limits or already successful in PushT.
            tolerance = 1e-8
            within_limits = (
                self.min_distance - tolerance <= actual_distance <= self.max_distance + tolerance
                and self.min_angle - tolerance <= actual_angle_error <= self.max_angle + tolerance
            )
            wrapper_success = actual_distance < SUCCESS_DISTANCE and actual_angle_error < SUCCESS_ANGLE
            if within_limits and not wrapper_success and base._get_coverage() <= base.success_threshold:
                break
        else:
            raise RuntimeError(f"Could not sample a valid curriculum state in {self.max_attempts} attempts")

        obs, info = self._apply_agent_start_mode(obs, info)
        info["initial_goal_distance"] = float(actual_distance)
        info["initial_angle_error"] = float(actual_angle_error)
        metrics = self._metrics(info)
        self._previous = metrics
        self._was_contact = metrics["contact"]
        self._contact_events_this_episode = 0

        return obs, {**info, **metrics}

    def _potential(self, metrics):
        base = cast(PushTEnv, self.unwrapped)
        angle_error_scale = np.pi / getattr(base, "rotation_symmetry_order", 1)
        if self.push_point:
            return -(
                # self.agent_object_progress_weight * metrics["agent_object_distance"] / self.distance_scale
                self.object_goal_progress_weight * metrics["object_goal_distance"] / self.distance_scale
                + self.angle_progress_weight * metrics["object_goal_angle_error"] / angle_error_scale
                + self.agent_approach_progress_weight * metrics["agent_push_point_distance"] / self.distance_scale
            )
        else:
            return -(
                self.agent_object_approach_progress_weight
                * metrics["agent_object_distance"] / self.distance_scale
                +
                self.object_goal_progress_weight * metrics["object_goal_distance"] / self.distance_scale
                + self.angle_progress_weight * metrics["object_goal_angle_error"] / angle_error_scale
            )

    def step(self, action):
        observation, base_reward, terminated, truncated, info = self.env.step(action)

        # Override info["pos_agent"] with the true physical position from pymunk
        # because the default tracks the commanded target (red crosshair).
        base = cast(PushTEnv, self.unwrapped)
        info["pos_agent"] = np.array(base.agent.position, dtype=np.float32)

        metrics = self._metrics(info)

        # to incentivize contact initially in learning, reward based off distance to object
        dist_reward = (1.0 - metrics["agent_object_distance"] / self.distance_scale)

        # INVERTED: closer distance to goal gives higher reward (1.0 is right on the goal)
        block_goal_dist = 1.0 - (metrics["object_goal_distance"] / self.distance_scale)

        # INVERTED: lower angle error gives higher reward (1.0 is perfectly aligned)
        base = cast(PushTEnv, self.unwrapped)
        angle_error_scale = np.pi / getattr(base, "rotation_symmetry_order", 1)
        angle_reward = 1.0 - (metrics["object_goal_angle_error"] / angle_error_scale)

        # negative reward for going near bounds
        bound_reward = 0

        # adjust termination condition and bonus reward
        episode_end_reward = 0
        if metrics["object_goal_distance"] < SUCCESS_DISTANCE and metrics["object_goal_angle_error"] < SUCCESS_ANGLE:
            # within 15 pixels and 10 degrees
            terminated = True
            episode_end_reward = 500  # Retained in info for old analysis scripts.

        # Decay the bonus for each new contact event within this episode.
        new_contact = metrics["contact"] and not self._was_contact
        contact_reward = (
            self.contact_bonus * self.contact_reward_decay ** self._contact_events_this_episode
            if new_contact else 0.0
        )
        if new_contact:
            self._contact_events_this_episode += 1

        step_penalty = -0.5  # Increased penalty to offset dense reward milking

        previous_potential = self._potential(self._previous)
        next_potential = 0.0 if terminated else self._potential(metrics)
        progress_reward = self.discount_gamma * next_potential - previous_potential

        if self.reward_mode == "progress":
            # Potential-based progress avoids rewarding the agent for waiting
            # near the goal. Keep only a small time cost and contact/success
            # events alongside the discounted potential difference.
            reward = (
                progress_reward
                + contact_reward
                + (self.success_bonus if episode_end_reward > 0 else 0.0)
                + self.time_penalty
                + self.agent_object_proximity_weight * dist_reward
            )
        else:
            reward = (
                self.agent_object_weight * dist_reward
                + block_goal_dist * 0.3
                + angle_reward * 0.07
                + episode_end_reward * 0.1
                + step_penalty * 0.1
                + bound_reward
                + contact_reward
                + progress_reward
            )

        info = {
            **info,
            **metrics,
            "dist_reward": float(dist_reward),
            "agent_object_weight": float(self.agent_object_weight),
            "progress_reward": float(progress_reward),
            "block_goal_dist": float(block_goal_dist),
            "angle_reward": float(angle_reward),
            "episode_end_reward": float(episode_end_reward),
            "step_penalty": float(step_penalty),
            "contact_bonus": float(self.contact_bonus),
            "contact_reward": float(contact_reward),
            "contact_events_this_episode": self._contact_events_this_episode,
        }

        self._previous = metrics
        self._was_contact = metrics["contact"]
        return observation, reward, terminated, truncated, info

class ActionSmoothnessPenaltyWrapper(gym.Wrapper):
    """Penalizes large changes in action to encourage smooth continuous behavior."""
    def __init__(self, env, penalty_weight=0.1):
        super().__init__(env)
        self.penalty_weight = penalty_weight
        self.last_action = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_action = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Vector distance penalizes changes in both direction and magnitude.
        if self.last_action is not None:
            jitter_penalty = -self.penalty_weight * np.linalg.norm(action - self.last_action)
        else:
            jitter_penalty = 0.0

        self.last_action = action.copy()

        # Add penalty to the reward
        reward = float(reward) + jitter_penalty
        info['jitter_penalty'] = float(jitter_penalty)

        return obs, reward, terminated, truncated, info
