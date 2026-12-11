"""Record mouse-controlled PushT demonstrations for PPO and SAC."""

from __future__ import annotations

import argparse
import json
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame

from env_setup import make_env
from param import params


BOARD_PIXELS = 680
WORLD_UNITS = 512.0
INFO_HEIGHT = 72


def encode_joint_action(command: np.ndarray, bins: int) -> int:
    indices = np.rint((np.clip(command, -1.0, 1.0) + 1.0) * (bins - 1) / 2.0)
    x_index, y_index = indices.astype(np.int64)
    return int(x_index * bins + y_index)


def make_episode():
    return {
        "states": [],
        "ppo_actions": [],
        "continuous_actions": [],
        "next_states": [],
        "sac_observations": [],
        "sac_next_observations": [],
        "rewards": [],
        "terminateds": [],
        "discounts": [],
        "episode_return": 0.0,
        "physical_steps": 0,
        "success": False,
    }


def stack_frames(frames: deque[np.ndarray]) -> np.ndarray:
    return np.concatenate(tuple(frames), axis=0).astype(np.float32, copy=False)


def atomic_save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **arrays)
    temporary.replace(path)


def save_collection(output_dir: Path, episodes: list[dict], metadata: dict) -> None:
    if not episodes:
        return

    states = np.concatenate([np.asarray(ep["states"], dtype=np.float32) for ep in episodes])
    ppo_actions = np.asarray(
        [action for ep in episodes for action in ep["ppo_actions"]], dtype=np.int64
    )
    continuous_actions = np.concatenate(
        [np.asarray(ep["continuous_actions"], dtype=np.float32) for ep in episodes]
    )
    next_states = np.concatenate(
        [np.asarray(ep["next_states"], dtype=np.float32) for ep in episodes]
    )
    offsets = np.zeros(len(episodes) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(ep["states"]) for ep in episodes])
    records = [
        {
            "episode": index,
            "success": bool(ep["success"]),
            "decisions": len(ep["states"]),
            "physical_steps": int(ep["physical_steps"]),
            "episode_return": float(ep["episode_return"]),
        }
        for index, ep in enumerate(episodes)
    ]

    atomic_save_npz(
        output_dir / "human_demos_ppo.npz",
        states=states,
        actions=ppo_actions,
        continuous_actions=continuous_actions,
        next_states=next_states,
        offsets=offsets,
        action_bins=np.asarray(metadata["action_bins"], dtype=np.int64),
        joint_action_space=np.asarray(True, dtype=np.bool_),
        records=np.asarray(json.dumps(records)),
    )

    sac_observations = np.concatenate(
        [np.asarray(ep["sac_observations"], dtype=np.float32) for ep in episodes]
    )
    sac_next_observations = np.concatenate(
        [np.asarray(ep["sac_next_observations"], dtype=np.float32) for ep in episodes]
    )
    rewards = np.asarray(
        [reward for ep in episodes for reward in ep["rewards"]], dtype=np.float32
    )
    terminateds = np.asarray(
        [value for ep in episodes for value in ep["terminateds"]], dtype=np.float32
    )
    discounts = np.asarray(
        [value for ep in episodes for value in ep["discounts"]], dtype=np.float32
    )
    atomic_save_npz(
        output_dir / "human_demos_sac.npz",
        observations=sac_observations,
        next_observations=sac_next_observations,
        actions=continuous_actions,
        rewards=rewards,
        terminateds=terminateds,
        discounts=discounts,
        records=np.asarray(json.dumps(records)),
    )
    (output_dir / "manifest.json").write_text(
        json.dumps({**metadata, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )


def draw_window(screen, frame, cursor_xy, font, kept, target, paused, message):
    frame_surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
    frame_surface = pygame.transform.scale(frame_surface, (BOARD_PIXELS, BOARD_PIXELS))
    screen.blit(frame_surface, (0, 0))
    x, y = cursor_xy
    pygame.draw.circle(screen, (240, 40, 40), (x, y), 10, width=2)
    pygame.draw.line(screen, (240, 40, 40), (x - 14, y), (x + 14, y), 2)
    pygame.draw.line(screen, (240, 40, 40), (x, y - 14), (x, y + 14), 2)
    pygame.draw.rect(screen, (24, 24, 24), (0, BOARD_PIXELS, BOARD_PIXELS, INFO_HEIGHT))
    mode = "PAUSED" if paused else "Mouse controls pusher"
    lines = [
        f"{mode} | Saved episodes: {kept}/{target}",
        "Move the red crosshair. N=keep episode, R=discard/reset, P=pause, S=save, Q=save and quit",
    ]
    if message:
        lines.append(message)
    for row, line in enumerate(lines):
        screen.blit(font.render(line, True, (240, 240, 240)), (10, BOARD_PIXELS + 7 + 21 * row))
    pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output folder (defaults to a new timestamped folder under ppo/experiments)",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--action-bins", type=int, default=5)
    parser.add_argument("--min-distance", type=float, default=30.0)
    parser.add_argument("--max-distance", type=float, default=50.0)
    parser.add_argument("--min-angle", type=float, default=15.0)
    parser.add_argument("--max-angle", type=float, default=30.0)
    parser.add_argument("--fps", type=int, default=10,
                        help="How often the mouse command is applied; simulation runs faster than wall time")
    args = parser.parse_args()
    if min(args.episodes, args.frame_stack, args.action_repeat, args.action_bins, args.fps) < 1:
        raise ValueError("episodes, frame-stack, action-repeat, action-bins, and fps must be positive")
    if args.action_bins < 3:
        raise ValueError("action-bins must be at least 3")

    hp = params()
    hp.seed = args.seed
    hp.reward_mode = "progress"
    hp.observation_mode = "goal_relative"
    hp.action_every_n_steps = args.action_repeat
    env = make_env(
        hp,
        seed=args.seed,
        min_dist=args.min_distance,
        max_dist=args.max_distance,
        min_angle=args.min_angle,
        max_angle=args.max_angle,
        action_repeat=args.action_repeat,
        max_episode_steps=hp.max_episode_len,
        discount_gamma=hp.discount_gamma,
        action_smoothness_wrapper=True,
        framestack_obs_wrapper=False,
        reward_mode="progress",
        observation_mode="goal_relative",
    )()

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = (
            Path(__file__).resolve().parent / "ppo" / "experiments"
            / f"human_mouse_demos_{stamp}"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source": "human mouse teleoperation",
        "block_shape": hp.block_shape,
        "observation_mode": "goal_relative",
        "action_bins": args.action_bins,
        "joint_action_space": True,
        "action_repeat": args.action_repeat,
        "frame_stack": args.frame_stack,
        "max_episode_steps_physics": hp.max_episode_len,
        "max_speed": hp.max_speed,
        "gamma": hp.discount_gamma,
        "seed": args.seed,
        "start_range": {
            "min_distance": args.min_distance,
            "max_distance": args.max_distance,
            "min_angle_degrees": args.min_angle,
            "max_angle_degrees": args.max_angle,
        },
    }

    episodes = []
    current = make_episode()
    frame_stack = deque(maxlen=args.frame_stack)
    observation = None
    episode_number = 0
    paused = False
    quit_requested = False
    message = "Position the crosshair over the pusher to begin; first action is zero velocity."
    first_action = True

    pygame.init()
    screen = pygame.display.set_mode((BOARD_PIXELS, BOARD_PIXELS + INFO_HEIGHT))
    pygame.display.set_caption("PushT mouse demonstration recorder")
    pygame.mouse.set_visible(False)
    font = pygame.font.Font(None, 21)
    clock = pygame.time.Clock()
    base = env.unwrapped

    def reset_episode():
        nonlocal current, frame_stack, observation, episode_number, first_action
        observation, _ = env.reset(seed=args.seed + episode_number)
        episode_number += 1
        current = make_episode()
        frame_stack = deque(
            [np.asarray(observation, dtype=np.float32).copy() for _ in range(args.frame_stack)],
            maxlen=args.frame_stack,
        )
        base._last_action = None
        agent_xy = np.asarray(base.agent.position, dtype=np.float64)
        pygame.mouse.set_pos((
            round(agent_xy[0] * BOARD_PIXELS / WORLD_UNITS),
            round(agent_xy[1] * BOARD_PIXELS / WORLD_UNITS),
        ))
        first_action = True

    def commit_current():
        nonlocal current
        if current["states"]:
            episodes.append(current)
            save_collection(output_dir, episodes, metadata)
            current = make_episode()
            return True
        return False

    try:
        reset_episode()
        while len(episodes) < args.episodes and not quit_requested:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    commit_current()
                    quit_requested = True
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        commit_current()
                        quit_requested = True
                    elif event.key == pygame.K_p:
                        paused = not paused
                    elif event.key == pygame.K_s:
                        save_collection(output_dir, episodes, metadata)
                        message = f"Saved {len(episodes)} completed episode(s)."
                    elif event.key == pygame.K_r:
                        current = make_episode()
                        reset_episode()
                        message = "Current episode discarded; reset."
                    elif event.key == pygame.K_n:
                        saved = commit_current()
                        if saved and len(episodes) < args.episodes:
                            reset_episode()
                        message = "Episode saved; reset." if saved else "No actions to save yet."

            if quit_requested or len(episodes) >= args.episodes:
                break

            mouse_x, mouse_y = pygame.mouse.get_pos()
            cursor_xy = (
                min(max(mouse_x, 0), BOARD_PIXELS - 1),
                min(max(mouse_y, 0), BOARD_PIXELS - 1),
            )
            frame = np.asarray(env.render(), dtype=np.uint8)
            base._last_action = None
            draw_window(screen, frame, cursor_xy, font, len(episodes), args.episodes, paused, message)
            clock.tick(args.fps)
            if paused:
                continue

            cursor_world = np.asarray(cursor_xy, dtype=np.float32) * (WORLD_UNITS / BOARD_PIXELS)
            agent_xy = np.asarray(base.agent.position, dtype=np.float32)
            delta = cursor_world - agent_xy
            distance = float(np.linalg.norm(delta))
            if first_action or distance <= 1.0:
                action = np.zeros(2, dtype=np.float32)
            else:
                desired_speed = min(
                    float(hp.max_speed),
                    distance * float(base.control_hz) / args.action_repeat,
                )
                action = (delta / max(distance, 1e-8) * desired_speed / float(hp.max_speed)).astype(np.float32)
            first_action = False

            previous_observation = np.asarray(observation, dtype=np.float32).copy()
            sac_observation = stack_frames(frame_stack)
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_observation = np.asarray(next_observation, dtype=np.float32)
            frame_stack.append(next_observation.copy())
            sac_next_observation = stack_frames(frame_stack)
            duration = int(info.get("action_repeat_steps", args.action_repeat))

            current["states"].append(previous_observation)
            current["ppo_actions"].append(encode_joint_action(action, args.action_bins))
            current["continuous_actions"].append(action.copy())
            current["next_states"].append(next_observation.copy())
            current["sac_observations"].append(sac_observation)
            current["sac_next_observations"].append(sac_next_observation)
            current["rewards"].append(float(reward))
            current["terminateds"].append(float(terminated))
            current["discounts"].append(float(hp.discount_gamma ** duration))
            current["episode_return"] += float(reward)
            current["physical_steps"] += duration
            observation = next_observation
            base._last_action = None

            current["success"] = current["success"] or bool(
                info.get("episode_end_reward", 0.0) > 0
            )
            if terminated or truncated:
                was_success = current["success"]
                saved = commit_current()
                message = "Success saved; reset." if was_success else "Episode ended and saved; reset."
                if saved and len(episodes) < args.episodes:
                    reset_episode()

        save_collection(output_dir, episodes, metadata)
        print(f"Saved {len(episodes)} episode(s) to {output_dir}")
        print(f"PPO BC data: {output_dir / 'human_demos_ppo.npz'}")
        print(f"SAC replay data: {output_dir / 'human_demos_sac.npz'}")
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
