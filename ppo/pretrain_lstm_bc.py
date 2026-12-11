"""Collect task-directed expert demonstrations and behavior-clone the LSTM."""

import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import argparse
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from env_setup import make_env
from expert_policy import heuristic_action
from param import params
from ppo_lstm import PPO
from train_lstm_experiment import write_checkpoint


def encode_teacher_action(command, hp):
    bins = np.rint(
        (np.clip(command, -1, 1) + 1) * (hp.action_bins - 1) / 2
    ).astype(np.int64)
    if hp.joint_action_space:
        return int(bins[0] * hp.action_bins + bins[1])
    return bins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None,
                        help="Load recorded states/actions instead of collecting the geometry teacher")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=76)
    parser.add_argument("--minibatch-episodes", type=int, default=16)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--action-bins", type=int, default=None)
    parser.add_argument("--joint-action-space", action="store_true",
                        help="Train a single categorical over paired 2D actions")
    parser.add_argument("--speed-fraction", type=float, default=1.0)
    parser.add_argument("--clearance-margin", type=float, default=12.0)
    parser.add_argument("--waypoint-extra", type=float, default=20.0)
    parser.add_argument("--contact-threshold", type=float, default=25.0)
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    parser.add_argument("--collect-only", action="store_true",
                        help="Save expert episodes without behavior-cloning a policy")
    args = parser.parse_args()
    if args.episodes < 2 or (not args.collect_only and args.epochs < 1):
        raise ValueError("episodes must be >= 2 and epochs must be positive unless collecting only")
    if args.dataset is not None and args.collect_only:
        raise ValueError("--collect-only applies only when collecting geometry-teacher data")

    if args.run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_dir = Path(__file__).resolve().parent / "experiments" / f"bc_{stamp}"
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    hp = params()
    hp.seed = args.seed
    hp.reward_mode = "progress"
    hp.observation_mode = "goal_relative"
    hp.lr_actor = args.bc_lr
    hp.joint_action_space = args.joint_action_space
    if args.action_bins is not None:
        if args.action_bins < 3:
            raise ValueError("action-bins must be at least 3")
        hp.action_bins = args.action_bins
    if args.min_distance is not None:
        hp.initial_min_dist = args.min_distance
    if args.max_distance is not None:
        hp.initial_max_dist = args.max_distance
    if args.min_angle is not None:
        hp.initial_min_angle = args.min_angle
    if args.max_angle is not None:
        hp.initial_max_angle = args.max_angle
    run_config = {
        "seed": args.seed, "episodes": args.episodes, "epochs": args.epochs,
        "bc_lr": args.bc_lr, "action_bins": hp.action_bins,
        "joint_action_space": hp.joint_action_space,
        "teacher": {
            "speed_fraction": args.speed_fraction,
            "clearance_margin": args.clearance_margin,
            "waypoint_extra": args.waypoint_extra,
            "contact_threshold": args.contact_threshold,
        },
        "reset_distribution": {
            "min_distance": hp.initial_min_dist, "max_distance": hp.initial_max_dist,
            "min_angle_degrees": hp.initial_min_angle,
            "max_angle_degrees": hp.initial_max_angle,
        },
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    loaded_dataset = None
    if args.dataset is not None:
        with np.load(args.dataset, allow_pickle=False) as dataset:
            stored_bins = int(dataset["action_bins"])
            stored_joint = bool(dataset["joint_action_space"])
            states_from_file = np.asarray(dataset["states"], dtype=np.float32)
            actions_from_file = np.asarray(dataset["actions"], dtype=np.int64)
            offsets_from_file = np.asarray(dataset["offsets"], dtype=np.int64)
            records_from_file = (
                json.loads(str(dataset["records"])) if "records" in dataset.files else []
            )
        if args.action_bins is not None and args.action_bins != stored_bins:
            raise ValueError("--action-bins does not match the demonstration dataset")
        if args.joint_action_space and not stored_joint:
            raise ValueError("the demonstration dataset uses factorized actions")
        hp.action_bins = stored_bins
        hp.joint_action_space = stored_joint
        run_config["action_bins"] = stored_bins
        run_config["joint_action_space"] = stored_joint
        loaded_dataset = (
            states_from_file, actions_from_file, offsets_from_file, records_from_file
        )

    env = make_env(
        hp, seed=args.seed, action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len, discount_gamma=hp.discount_gamma,
        action_smoothness_wrapper=True, framestack_obs_wrapper=False,
    )()
    model = None
    try:
        model = PPO(env, hp=hp, seed=args.seed, sequence_minibatch_size=args.minibatch_episodes)
        expert_states, expert_actions, offsets = [], [], [0]
        records = []
        if loaded_dataset is not None:
            expert_states, expert_actions, offsets_array, records = loaded_dataset
            offsets = offsets_array.tolist()
            args.episodes = len(offsets) - 1
            if len(expert_states) != len(expert_actions) or offsets[-1] != len(expert_states):
                raise ValueError("demonstration states/actions/offsets have inconsistent lengths")
            if expert_states.ndim != 2 or expert_states.shape[1] != model.state_dim:
                raise ValueError(
                    f"dataset observations have shape {expert_states.shape}; "
                    f"expected [transitions, {model.state_dim}]"
                )
            print(f"Loaded {args.episodes} demonstration episodes from {args.dataset}")
        else:
            for episode in range(args.episodes):
                observation, info = env.reset(seed=args.seed + episode)
                states, actions = [], []
                elapsed = 0
                terminated = truncated = False
                while elapsed < hp.max_episode_len and not (terminated or truncated):
                    states.append(np.asarray(observation, dtype=np.float32).copy())
                    command = heuristic_action(
                        env, info, speed_fraction=args.speed_fraction,
                        clearance_margin=args.clearance_margin,
                        waypoint_extra=args.waypoint_extra,
                        contact_threshold=args.contact_threshold,
                    )
                    actions.append(encode_teacher_action(command, hp))
                    observation, reward, terminated, truncated, info = env.step(command)
                    elapsed += int(info.get("action_repeat_steps", 1))
                records.append({
                    "seed": args.seed + episode,
                    "success": bool(terminated and float(info.get("episode_end_reward", 0)) > 0),
                    "goal_distance": float(info.get("object_goal_distance", np.nan)),
                    "goal_angle_error": float(info.get("object_goal_angle_error", np.nan)),
                    "steps": elapsed,
                })
                expert_states.extend(states)
                expert_actions.extend(actions)
                offsets.append(len(expert_states))
                if (episode + 1) % 20 == 0:
                    print(f"Collected {episode + 1}/{args.episodes} expert episodes")

        states = np.asarray(expert_states, dtype=np.float32)
        actions = np.asarray(expert_actions, dtype=np.int64)
        offsets = np.asarray(offsets, dtype=np.int64)
        np.savez_compressed(
            run_dir / "expert_demos.npz", states=states, actions=actions, offsets=offsets,
            action_bins=np.asarray(hp.action_bins, dtype=np.int64),
            joint_action_space=np.asarray(hp.joint_action_space, dtype=np.bool_),
        )
        summary = {
            "episodes": args.episodes,
            "expert_success_rate": (
                float(np.mean([r["success"] for r in records])) if records else None
            ),
            "mean_transitions_per_episode": float(np.mean(np.diff(offsets))),
            "action_bins": hp.action_bins,
            "joint_action_space": hp.joint_action_space,
            "teacher": run_config["teacher"],
            "reset_distribution": run_config["reset_distribution"],
            "records": records,
        }
        (run_dir / "expert_metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        run_config["episodes"] = args.episodes
        run_config["source_dataset"] = str(args.dataset.resolve()) if args.dataset else None
        (run_dir / "run_config.json").write_text(
            json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
        )
        if args.collect_only:
            print(
                f"Saved {args.episodes} expert episodes; "
                f"teacher success={summary['expert_success_rate']:.1%}"
            )
            return

        episode_indices = np.arange(args.episodes)
        np.random.shuffle(episode_indices)
        split = max(1, int(args.episodes * 0.8))
        train_episodes, validation_episodes = episode_indices[:split], episode_indices[split:]
        optimizer = model.optimizer
        for epoch in range(args.epochs):
            np.random.shuffle(train_episodes)
            epoch_loss, epoch_joint_accuracy, epoch_axis_accuracy, sample_count = 0.0, 0.0, 0.0, 0
            for start in range(0, len(train_episodes), args.minibatch_episodes):
                selected = train_episodes[start:start + args.minibatch_episodes]
                ranges = [(int(offsets[i]), int(offsets[i + 1])) for i in selected]
                max_length = max(end - begin for begin, end in ranges)
                batch_size = len(ranges)
                batch_states = torch.zeros(batch_size, max_length, states.shape[-1])
                action_tail = () if hp.joint_action_space else (2,)
                batch_actions = torch.zeros(
                    (batch_size, max_length) + action_tail, dtype=torch.long
                )
                mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
                for row, (begin, end) in enumerate(ranges):
                    length = end - begin
                    batch_states[row, :length] = torch.from_numpy(states[begin:end])
                    batch_actions[row, :length] = torch.from_numpy(actions[begin:end])
                    mask[row, :length] = True

                hidden = model.policy.initial_hidden(batch_size=batch_size)
                features, _ = model.policy._encode(batch_states, hidden)
                logits = model.policy.fc_actor(features)
                if hp.joint_action_space:
                    logits = logits.reshape(batch_size, max_length, hp.action_bins ** 2)
                    per_action_loss = F.cross_entropy(
                        logits.reshape(-1, hp.action_bins ** 2),
                        batch_actions.reshape(-1), reduction="none",
                    ).reshape(batch_size, max_length)
                    loss = per_action_loss[mask].mean()
                else:
                    logits = logits.reshape(
                        batch_size, max_length, model.action_dim, model.policy.num_bins
                    )
                    per_action_loss = F.cross_entropy(
                        logits.reshape(-1, model.policy.num_bins),
                        batch_actions.reshape(-1), reduction="none",
                    ).reshape(batch_size, max_length, model.action_dim)
                    loss = per_action_loss.sum(dim=-1)[mask].mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
                optimizer.step()

                with torch.no_grad():
                    predicted = logits.argmax(dim=-1)
                    if hp.joint_action_space:
                        correct = (predicted == batch_actions) & mask
                        predicted_pairs = torch.stack(
                            (predicted // hp.action_bins, predicted % hp.action_bins), dim=-1
                        )
                        target_pairs = torch.stack(
                            (batch_actions // hp.action_bins, batch_actions % hp.action_bins), dim=-1
                        )
                        epoch_axis_accuracy += float(
                            ((predicted_pairs == target_pairs).sum(dim=-1) * mask).sum()
                        )
                    else:
                        correct = (predicted == batch_actions).all(dim=-1) & mask
                        epoch_axis_accuracy += float(
                            ((predicted == batch_actions) & mask.unsqueeze(-1)).sum()
                        )
                    epoch_joint_accuracy += float(correct.sum())
                    sample_count += int(mask.sum())
                    epoch_loss += float(loss) * int(mask.sum())

            validation_accuracy = None
            if len(validation_episodes):
                correct, axis_correct, count = 0, 0, 0
                with torch.no_grad():
                    for episode in validation_episodes:
                        begin, end = int(offsets[episode]), int(offsets[episode + 1])
                        sequence = torch.from_numpy(states[begin:end]).unsqueeze(0)
                        target = torch.from_numpy(actions[begin:end])
                        hidden = model.policy.initial_hidden(batch_size=1)
                        features, _ = model.policy._encode(sequence, hidden)
                        logits = model.policy.fc_actor(features)
                        if hp.joint_action_space:
                            logits = logits.reshape(1, end - begin, hp.action_bins ** 2)[0]
                            predicted = logits.argmax(dim=-1)
                            correct += int((predicted == target).sum())
                            predicted_pairs = torch.stack(
                                (predicted // hp.action_bins, predicted % hp.action_bins), dim=-1
                            )
                            target_pairs = torch.stack(
                                (target // hp.action_bins, target % hp.action_bins), dim=-1
                            )
                            axis_correct += int((predicted_pairs == target_pairs).sum())
                        else:
                            logits = logits.reshape(
                                1, end - begin, model.action_dim, model.policy.num_bins
                            )[0]
                            correct += int((logits.argmax(dim=-1) == target).all(dim=-1).sum())
                            axis_correct += int((logits.argmax(dim=-1) == target).sum())
                        count += end - begin
                validation_accuracy = (correct / max(count, 1), axis_correct / max(2 * count, 1))
            print(
                f"BC epoch {epoch + 1}/{args.epochs} | loss={epoch_loss / max(sample_count, 1):.4f} "
                f"| train joint/axis accuracy={epoch_joint_accuracy / max(sample_count, 1):.1%}/"
                f"{epoch_axis_accuracy / max(2 * sample_count, 1):.1%} "
                f"| validation={validation_accuracy if validation_accuracy is None else f'{validation_accuracy[0]:.1%}/{validation_accuracy[1]:.1%}'}"
            )

        model.policy_old.load_state_dict(model.policy.state_dict())
        write_checkpoint(
            run_dir / "bc_checkpoint.pt", model, optimizer, 0, -1.0, hp, torch.device("cpu")
        )
        print(f"Behavior-cloned checkpoint: {run_dir / 'bc_checkpoint.pt'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
