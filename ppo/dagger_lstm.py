"""Dataset aggregation: label the learner's visited states with the teacher."""

import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from env_setup import make_env
from evaluate_lstm import evaluate_model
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
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "experiments/bc_pushpoint8_seed76/expert_demos.npz")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=80000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--speed-fraction", type=float, default=1.0)
    parser.add_argument("--clearance-margin", type=float, default=12.0)
    parser.add_argument("--waypoint-extra", type=float, default=20.0)
    parser.add_argument("--contact-threshold", type=float, default=25.0)
    parser.add_argument("--joint-action-space", action="store_true",
                        help="Use a single categorical over paired 2D actions")
    parser.add_argument("--action-bins", type=int, default=None)
    parser.add_argument("--min-distance", type=float, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--min-angle", type=float, default=None)
    parser.add_argument("--max-angle", type=float, default=None)
    args = parser.parse_args()

    hp = params()
    hp.seed = args.seed
    hp.observation_mode = "goal_relative"
    hp.reward_mode = "progress"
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
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset.resolve()),
        "episodes": args.episodes, "epochs": args.epochs,
        "seed": args.seed, "learning_rate": args.lr,
        "action_bins": hp.action_bins,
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
    base = np.load(args.dataset)
    old_states = base["states"].astype(np.float32)
    old_actions = base["actions"].astype(np.int64)
    old_offsets = base["offsets"].astype(np.int64)
    source_bins = int(base["action_bins"]) if "action_bins" in base else hp.action_bins
    source_joint = (
        bool(base["joint_action_space"])
        if "joint_action_space" in base else old_actions.ndim == 1
    )
    if source_joint:
        source_pairs = np.stack(
            (old_actions // source_bins, old_actions % source_bins), axis=-1
        )
    else:
        source_pairs = old_actions
    normalized_pairs = source_pairs.astype(np.float32) / (source_bins - 1) * 2.0 - 1.0
    target_pairs = np.rint(
        (normalized_pairs + 1.0) * (hp.action_bins - 1) / 2.0
    ).astype(np.int64)
    old_actions = (
        target_pairs[:, 0] * hp.action_bins + target_pairs[:, 1]
        if hp.joint_action_space else target_pairs
    )

    env = make_env(
        hp, seed=args.seed, action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len, discount_gamma=hp.discount_gamma,
        action_smoothness_wrapper=True, framestack_obs_wrapper=False,
    )()
    try:
        model = PPO(env, hp=hp, seed=args.seed, sequence_minibatch_size=16)
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        weights = payload.get("policy_state", payload)
        model.policy.load_state_dict(weights)
        model.policy_old.load_state_dict(weights)
        model.policy.eval()
        model.policy_old.eval()

        new_states, new_actions, new_offsets = [], [], [0]
        expert_records = []
        for episode in range(args.episodes):
            observation, info = env.reset(seed=args.seed + episode)
            hidden = model.policy_old.initial_hidden()
            episode_states, episode_actions = [], []
            elapsed = 0
            terminated = truncated = False
            while elapsed < hp.max_episode_len and not (terminated or truncated):
                state = model._observation_tensor(observation, model.policy_old)
                teacher_command = heuristic_action(
                    env, info, speed_fraction=args.speed_fraction,
                    clearance_margin=args.clearance_margin,
                    waypoint_extra=args.waypoint_extra,
                    contact_threshold=args.contact_threshold,
                )
                labels = encode_teacher_action(teacher_command, hp)
                episode_states.append(observation.copy())
                episode_actions.append(labels)

                with torch.inference_mode():
                    features, hidden = model.policy_old._encode(state, hidden)
                    distribution = model.policy_old._distributions(features[:, 0, :])
                    student_action = distribution.logits.argmax(dim=-1)
                observation, reward, terminated, truncated, info = env.step(
                    model._to_environment_action(student_action)
                )
                elapsed += int(info.get("action_repeat_steps", 1))

            new_states.extend(episode_states)
            new_actions.extend(episode_actions)
            new_offsets.append(len(new_states))
            expert_records.append({
                "seed": args.seed + episode,
                "student_success": bool(terminated and float(info.get("episode_end_reward", 0)) > 0),
                "teacher_labelled_steps": len(episode_states),
            })
            if (episode + 1) % 20 == 0:
                print(f"Collected DAgger states {episode + 1}/{args.episodes}")

        states = np.concatenate((old_states, np.asarray(new_states, dtype=np.float32)), axis=0)
        actions = np.concatenate((old_actions, np.asarray(new_actions, dtype=np.int64)), axis=0)
        offsets = np.concatenate((old_offsets, old_offsets[-1] + np.asarray(new_offsets[1:], dtype=np.int64)))
        np.savez_compressed(
            run_dir / "aggregated_demos.npz", states=states, actions=actions, offsets=offsets,
            action_bins=np.asarray(hp.action_bins, dtype=np.int64),
            joint_action_space=np.asarray(hp.joint_action_space, dtype=np.bool_),
        )

        episode_ids = np.arange(len(offsets) - 1)
        np.random.shuffle(episode_ids)
        split = max(1, int(0.9 * len(episode_ids)))
        training_ids, validation_ids = episode_ids[:split], episode_ids[split:]
        optimizer = model.optimizer
        for group_index, group in enumerate(optimizer.param_groups):
            group["lr"] = args.lr if group_index == 0 else hp.lr_critic
        for epoch in range(args.epochs):
            np.random.shuffle(training_ids)
            epoch_loss, epoch_correct, epoch_axis_correct, count = 0.0, 0, 0, 0
            for start in range(0, len(training_ids), 16):
                selected = training_ids[start:start + 16]
                ranges = [(int(offsets[i]), int(offsets[i + 1])) for i in selected]
                max_length = max(end - begin for begin, end in ranges)
                batch_states = torch.zeros(len(ranges), max_length, states.shape[-1])
                action_tail = () if hp.joint_action_space else (2,)
                batch_actions = torch.zeros(
                    (len(ranges), max_length) + action_tail, dtype=torch.long
                )
                mask = torch.zeros(len(ranges), max_length, dtype=torch.bool)
                for row, (begin, end) in enumerate(ranges):
                    length = end - begin
                    batch_states[row, :length] = torch.from_numpy(states[begin:end])
                    batch_actions[row, :length] = torch.from_numpy(actions[begin:end])
                    mask[row, :length] = True
                features, _ = model.policy._encode(
                    batch_states, model.policy.initial_hidden(batch_size=len(ranges))
                )
                logits = model.policy.fc_actor(features)
                if hp.joint_action_space:
                    logits = logits.reshape(len(ranges), max_length, hp.action_bins ** 2)
                    per_action_loss = F.cross_entropy(
                        logits.reshape(-1, hp.action_bins ** 2), batch_actions.reshape(-1),
                        reduction="none",
                    ).reshape(len(ranges), max_length)
                    loss = per_action_loss[mask].mean()
                else:
                    logits = logits.reshape(len(ranges), max_length, 2, hp.action_bins)
                    per_action_loss = F.cross_entropy(
                        logits.reshape(-1, hp.action_bins), batch_actions.reshape(-1), reduction="none"
                    ).reshape(len(ranges), max_length, 2)
                    loss = per_action_loss.sum(dim=-1)[mask].mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
                optimizer.step()
                with torch.no_grad():
                    predicted = logits.argmax(dim=-1)
                    if hp.joint_action_space:
                        epoch_correct += int(((predicted == batch_actions) & mask).sum())
                        predicted_pairs = torch.stack(
                            (predicted // hp.action_bins, predicted % hp.action_bins), dim=-1
                        )
                        target_pairs = torch.stack(
                            (batch_actions // hp.action_bins, batch_actions % hp.action_bins), dim=-1
                        )
                        epoch_axis_correct += int(
                            ((predicted_pairs == target_pairs).sum(dim=-1) * mask).sum()
                        )
                    else:
                        epoch_correct += int(((predicted == batch_actions).all(dim=-1) & mask).sum())
                        epoch_axis_correct += int(
                            ((predicted == batch_actions) & mask.unsqueeze(-1)).sum()
                        )
                    count += int(mask.sum())
                    epoch_loss += float(loss) * int(mask.sum())

            val_joint = val_axis = val_count = 0
            with torch.no_grad():
                for episode in validation_ids:
                    begin, end = int(offsets[episode]), int(offsets[episode + 1])
                    sequence = torch.from_numpy(states[begin:end]).unsqueeze(0)
                    target = torch.from_numpy(actions[begin:end])
                    features, _ = model.policy._encode(sequence, model.policy.initial_hidden())
                    logits = model.policy.fc_actor(features)
                    if hp.joint_action_space:
                        logits = logits.reshape(1, end - begin, hp.action_bins ** 2)[0]
                        predicted = logits.argmax(dim=-1)
                        val_joint += int((predicted == target).sum())
                        predicted_pairs = torch.stack(
                            (predicted // hp.action_bins, predicted % hp.action_bins), dim=-1
                        )
                        target_pairs = torch.stack(
                            (target // hp.action_bins, target % hp.action_bins), dim=-1
                        )
                        val_axis += int((predicted_pairs == target_pairs).sum())
                    else:
                        logits = logits.reshape(1, end - begin, 2, hp.action_bins)[0]
                        predicted = logits.argmax(dim=-1)
                        val_joint += int((predicted == target).all(dim=-1).sum())
                        val_axis += int((predicted == target).sum())
                    val_count += end - begin
            print(
                f"DAgger epoch {epoch + 1}/{args.epochs} | loss={epoch_loss / max(count, 1):.4f} "
                f"| train joint={epoch_correct / max(count, 1):.1%} "
                f"| val joint/axis={val_joint / max(val_count, 1):.1%}/"
                f"{val_axis / max(2 * val_count, 1):.1%}"
            )

        model.policy_old.load_state_dict(model.policy.state_dict())
        model.optimizer = optimizer
        checkpoint_path = run_dir / "dagger_checkpoint.pt"
        write_checkpoint(checkpoint_path, model, optimizer, 0, -1.0, hp, torch.device("cpu"))
        (run_dir / "student_states.json").write_text(
            json.dumps({"episodes": args.episodes, "records": expert_records}, indent=2) + "\n",
            encoding="utf-8",
        )
        evaluation = evaluate_model(
            model, hp, episodes=args.eval_episodes, seed=70000, device="cpu"
        )
        (run_dir / "eval_seed70000.json").write_text(
            json.dumps(evaluation, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"DAgger evaluation: success={evaluation['success_rate']:.1%}, "
            f"coverage={evaluation['mean_coverage']:.3f}, "
            f"median distance={evaluation['median_goal_distance']:.1f}"
        )
        print(f"Saved DAgger policy: {checkpoint_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
