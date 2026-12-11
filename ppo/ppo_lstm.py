import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import copy
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np
import cv2
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
from torch.distributions import Categorical
import time
import gymnasium as gym
import gym_pusht
from gymnasium.wrappers import FrameStackObservation
from gymnasium.wrappers import FlattenObservation
from gymnasium.wrappers import GrayscaleObservation
from gymnasium import ActionWrapper, spaces

from param import params
from env_setup import make_env
from env_setup import DistanceCurriculumAndRewardWrapper, ActionWrapper, PushTVelocityWrapper, ActionSmoothnessPenaltyWrapper, NormalizeObservation
from agents import ActorCritic, ActorCriticCNN, ActorCriticDiscreteWithHistory, ActorCriticWithHistory

from matplotlib.collections import LineCollection

class PPO_LSTM(nn.Module):

    def __init__(
        self, hp: params, state_dim: int, action_dim: int,
        num_bins: int = 11, *, lr_actor: float | None = None, lr_critic: float | None = None,
    ):
        super().__init__()
        self.hp = hp
        self.action_dim = action_dim
        self.num_bins = num_bins
        self.joint_action_space = bool(getattr(hp, "joint_action_space", False))
        self.hidden_dim = int(getattr(hp, "lstm_hidden_dim", 32))

        self.fc1 = nn.Linear(state_dim, 64)
        self.lstm = nn.LSTM(64, self.hidden_dim, batch_first=True)
        self.fc_critic = nn.Linear(self.hidden_dim, 1)
        actor_outputs = num_bins ** action_dim if self.joint_action_space else action_dim * num_bins
        self.fc_actor = nn.Linear(self.hidden_dim, actor_outputs)

        actor_rate = hp.lr_actor if lr_actor is None else lr_actor
        if lr_critic is None:
            self.optimizer = optim.Adam(self.parameters(), lr=actor_rate)
        else:
            # The shared encoder follows the actor rate. The critic head has its own rate.
            self.optimizer = optim.Adam([
                {"params": [*self.fc1.parameters(), *self.lstm.parameters(),
                            *self.fc_actor.parameters()]},
                {"params": self.fc_critic.parameters(), "lr": lr_critic},
            ], lr=actor_rate)

    def _encode(self, state, hidden):
        # Accept either [batch, state_dim] for acting or [batch, time, state_dim]
        # for sequence training. Hidden states are [1, batch, hidden_dim].
        if state.ndim == 2:
            state = state.unsqueeze(1)
        features = F.relu(self.fc1(state))
        output, hidden_out = self.lstm(features, hidden)
        return output, hidden_out

    def initial_hidden(self, batch_size=1, device=None):
        parameter = next(self.parameters())
        device = parameter.device if device is None else device
        shape = (1, batch_size, self.hidden_dim)
        return tuple(parameter.new_zeros(shape, device=device) for _ in range(2))

    def _distributions(self, features):
        logits = self.fc_actor(features)
        if not self.joint_action_space:
            logits = logits.reshape(
                *features.shape[:-1], self.action_dim, self.num_bins
            )
        return Categorical(logits=logits)

    def act(self, state, hidden):
        features, hidden_out = self._encode(state, hidden)
        features = features[:, 0, :]
        distribution = self._distributions(features)
        action = distribution.sample()
        if self.joint_action_space:
            action = action.unsqueeze(-1)
            log_prob = distribution.log_prob(action.squeeze(-1))
        else:
            log_prob = distribution.log_prob(action).sum(dim=-1)
        value = self.fc_critic(features).squeeze(-1)
        return action, log_prob, value, hidden_out

    def critic(self, state, hidden):
        features, _ = self._encode(state, hidden)
        if state.ndim == 2:
            features = features[:, 0, :]
        return self.fc_critic(features).squeeze(-1)

    def evaluate(self, state, action, hidden):
        features, _ = self._encode(state, hidden)
        if state.ndim == 2:
            features = features[:, 0, :]
        distribution = self._distributions(features)
        if self.joint_action_space:
            log_prob = distribution.log_prob(action.squeeze(-1))
            entropy = distribution.entropy()
        else:
            log_prob = distribution.log_prob(action).sum(dim=-1)
            entropy = distribution.entropy().sum(dim=-1)
        value = self.fc_critic(features).squeeze(-1)
        return log_prob, value, entropy

class RolloutBuffer:
    def __init__(self, buffer_size: int = 1000):
        self.buffer_size = buffer_size
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.next_states = []
        self.hidden_states = []
        self.next_hidden_states = []
        self.durations = []
        self.terminateds = []
        self.truncateds = []

    def __len__(self) -> int:
        return len(self.actions)

    def clear(self):
        self.actions.clear()
        self.states.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.state_values.clear()
        self.next_states.clear()
        self.hidden_states.clear()
        self.next_hidden_states.clear()
        self.durations.clear()
        self.terminateds.clear()
        self.truncateds.clear()

    def add(
        self, state, action, log_prob, reward, value, next_state, duration,
        terminated, truncated, hidden, next_hidden,
    ):
        """Store one policy decision, including its recurrent context."""
        self.states.append(state.detach().clone())
        self.actions.append(action.detach().clone())
        self.logprobs.append(log_prob.detach().clone())
        self.rewards.append(float(reward))
        self.state_values.append(value.detach().clone())
        self.next_states.append(next_state.detach().clone())
        self.hidden_states.append(tuple(t.detach().clone() for t in hidden))
        self.next_hidden_states.append(tuple(t.detach().clone() for t in next_hidden))
        self.durations.append(int(duration))
        self.terminateds.append(bool(terminated))
        self.truncateds.append(bool(truncated))

    # def sample_batch(self, batch_size: int) -> Batch:
    #     """Samples transitions uniformly at random, with replacement.

    #     Args:
    #         batch_size: Number of transitions.

    #     Returns:
    #         The transitions, stacked into tensors.
    #     """
    #     transitions = random.choices(self._transitions, k=batch_size)
    #     return Batch(
    #         states=torch.stack([tr.obs for tr in transitions]),
    #         actions=torch.tensor([[tr.act] for tr in transitions]),
    #         rewards=torch.tensor([[tr.reward] for tr in transitions], dtype=torch.float32),
    #         next_states=torch.stack([tr.next_obs for tr in transitions]),
    #         dones=torch.tensor([[tr.done] for tr in transitions]),
    #     )


class PPO:
    def __init__(
        self,
        env,
        hp: params,
        # policy_type: str = "mlp",
        # state_dim: int = 5,
        # action_dim: int = 2,
        # lr_actor: float | None = None,
        # lr_critic: float = 0.0003,
        # max_ppo_steps: int = 100,
        # max_episode_len: int = 200,
        discrete_actions: bool = True,
        seed: int | None = None,
        sequence_minibatch_size: int = 8,
    ) -> None:
        self.env = env
        self.hp = hp
        # The policy input must match the wrapped observation (including stacked frames).
        self.state_dim = int(np.prod(env.observation_space.shape))
        env_action_dim = env.action_space.shape[0]
        self.action_dim = env_action_dim if hp.action_dim is None else hp.action_dim

        if self.action_dim != env_action_dim:
            raise ValueError("action_dim must match the environment action space")
        self.max_steps = hp.max_ppo_steps
        self.MAX_EPISODE_LEN = hp.max_episode_len
        self.clip = hp.clip
        self.discount_gamma = hp.discount_gamma
        self.gae_lambda = hp.gae_lambda
        self.update_epochs = hp.update_epochs
        self.num_rollouts = hp.batch_size
        if self.num_rollouts < 1 or self.MAX_EPISODE_LEN < 1:
            raise ValueError("batch_size and max_episode_len must be at least 1")
        self._reset_seed = hp.seed
        self.sequence_minibatch_size = sequence_minibatch_size
        self.entropy_coefficient = hp.entropy_coefficient
        self.action_every_n_steps = hp.action_every_n_steps
        self.discrete_actions = discrete_actions
        self.buffer = RolloutBuffer()
        self.last_success_count = 0
        self.last_avg_contacts = 0.0

        self.ppo_lstm = PPO_LSTM(
            self.hp, self.state_dim, self.action_dim, num_bins=hp.action_bins,
            lr_actor=hp.lr_actor, lr_critic=hp.lr_critic,
        )
        self.policy = self.ppo_lstm
        self.optimizer = self.policy.optimizer
        self.policy_old = copy.deepcopy(self.policy)
        self.policy_old.eval()
        self.reference_policy = None
        self.reference_kl_coefficient = 0.0

        self.loss_fn = nn.MSELoss()

    def _to_environment_action(self, action: torch.Tensor) -> np.ndarray:
        # convert raw action tensor output to usable action numpy array
        action_array = action.detach().cpu().numpy()
        if action_array.ndim == 2:
            action_array = action_array[0]

        if self.discrete_actions:
            # Map categorical indices uniformly onto normalized velocity.
            if self.policy_old.joint_action_space:
                joint_index = int(action_array.reshape(-1)[0])
                bins = self.policy_old.num_bins
                action_array = np.asarray(
                    [joint_index // bins, joint_index % bins], dtype=np.float32
                )
            action_array = (action_array / (self.policy_old.num_bins - 1.0)) * 2.0 - 1.0

        low = np.asarray(self.env.action_space.low, dtype=np.float32)
        high = np.asarray(self.env.action_space.high, dtype=np.float32)
        scaled = low + (high - low) * (np.clip(action_array, -1.0, 1.0) + 1.0) / 2.0
        return scaled.astype(np.float32)

    def collect_dataset(self):
        self.buffer.clear()
        self.policy_old.eval()

        capture_rollout = getattr(self, "capture_rollout", True)
        start_pose = None
        end_pose = None
        trajectory = []
        total_rewards = []
        episode_lengths = []
        successful_runs = 0
        total_contacts = 0

        for i in range(self.num_rollouts):
            h_out = self.policy_old.initial_hidden()
            observation, _ = self.env.reset(seed=self._reset_seed)
            self._reset_seed = None
            if i == 0 and capture_rollout:
                start_pose = self.env.render()

            ep_reward = 0
            ep_len = 0
            ep_contacts = 0
            ep_success = False

            while ep_len < self.MAX_EPISODE_LEN:
                state = self._observation_tensor(observation, self.policy_old).clone()

                h_in = tuple(t.detach() for t in h_out)
                with torch.no_grad():
                    action, log_prob, state_value, h_out = self.policy_old.act(state, h_in)

                environment_action = self._to_environment_action(action)
                next_observation, reward, terminated, truncated, info = self.env.step(environment_action)
                duration = int(info.get("action_repeat_steps", 1))
                ep_len += duration
                ep_reward += float(info.get("undiscounted_reward", reward))
                ep_contacts += int(info.get("contact_events", False))
                ep_success = ep_success or float(info.get("episode_end_reward", 0.0)) > 0 or bool(info.get("is_success", False))
                if i == 0 and capture_rollout and "pos_agent" in info:
                    trajectory.append(np.asarray(info["pos_agent"]).copy())
                # if i == 0 and ep_len % 100 < duration:
                    # print(
                    #     f'dist_reward {info.get("dist_reward", 0.0):.4f} '
                    #     f'| block_goal_dist: {info.get("block_goal_dist", 0.0):.4f} '
                    #     f'| angle_reward: {info.get("angle_reward", 0.0):.4f} '
                    #     f'| episode_end_reward: {info.get("episode_end_reward", 0.0):.4f}'
                    # )

                if ep_len >= self.MAX_EPISODE_LEN and not (terminated or truncated):
                    truncated = True

                # The wrapper returns the next observation after its repeated steps.
                next_state = self._observation_tensor(next_observation, self.policy_old).squeeze(0)

                self.buffer.add(
                    state.squeeze(0), action.squeeze(0), log_prob.squeeze(0),
                    reward, state_value.squeeze(0), next_state, duration,
                    terminated, truncated, h_in, h_out,
                )
                observation = next_observation

                if terminated or truncated:
                    break

            if i == 0 and capture_rollout:
                end_pose = self.env.render()

            total_rewards.append(ep_reward)
            episode_lengths.append(ep_len)
            total_contacts += ep_contacts
            successful_runs += int(ep_success)

        self.last_success_count = successful_runs
        self.last_completed_run_count = len(episode_lengths)
        self.last_avg_contacts = total_contacts / max(len(episode_lengths), 1)
        return (self.buffer, float(np.mean(total_rewards)), float(np.mean(episode_lengths)),
            start_pose, end_pose, trajectory)

    def update_policy_clip(self):
        if len(self.buffer) == 0:
            return

        parameter = next(self.policy.parameters())
        device = parameter.device
        states = torch.stack(self.buffer.states).detach().to(parameter)
        actions = torch.stack(self.buffer.actions).detach().long().to(device)
        old_logprobs = torch.stack(self.buffer.logprobs).detach().reshape(-1).to(device)
        values = torch.stack(self.buffer.state_values).detach().float().reshape(-1).to(device)
        rewards = torch.as_tensor(self.buffer.rewards, dtype=torch.float32, device=device)
        old_parameter = next(self.policy_old.parameters())
        next_states = torch.stack(self.buffer.next_states).detach().to(old_parameter)
        next_hiddens = tuple(
            torch.cat([hidden[index] for hidden in self.buffer.next_hidden_states], dim=1).to(old_parameter)
            for index in range(2)
        )
        with torch.no_grad():
            next_values = self.policy_old.critic(next_states, next_hiddens).reshape(-1).to(device)
        durations = torch.as_tensor(self.buffer.durations, dtype=torch.float32, device=device)
        terminateds = torch.as_tensor(self.buffer.terminateds, dtype=torch.bool, device=device)
        truncateds = torch.as_tensor(self.buffer.truncateds, dtype=torch.bool, device=device)
        episode_ends = terminateds | truncateds

        # GAE runs over the collected transitions in order. Episode boundaries
        # stop the trace; truncations still bootstrap from their final state.
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros((), dtype=torch.float32, device=device)
        for t in reversed(range(len(rewards))):
            bootstrap_mask = 1.0 - terminateds[t].float()
            trace_mask = 1.0 - episode_ends[t].float()
            delta = (
                rewards[t]
                + self.discount_gamma ** durations[t] * next_values[t] * bootstrap_mask
                - values[t]
            )
            gae = delta + (
                (self.discount_gamma * self.gae_lambda) ** durations[t]
                * trace_mask
                * gae
            )
            advantages[t] = gae

        returns = advantages + values

        # Split the ordered rollout into complete episode sequences. Each
        # sequence starts from its recorded hidden state and never crosses a reset.
        sequences = []
        sequence_start = 0
        for transition_index, done in enumerate(episode_ends.tolist()):
            if done:
                sequences.append((sequence_start, transition_index + 1))
                sequence_start = transition_index + 1
        if sequence_start < len(self.buffer):
            sequences.append((sequence_start, len(self.buffer)))

        # Shuffle sequences between minibatches, while preserving order within
        # each sequence so gradients flow through the LSTM over time.
        for _ in range(self.update_epochs):
            permutation = torch.randperm(len(sequences)).tolist()
            for batch_start in range(0, len(permutation), self.sequence_minibatch_size):
                selected = [
                    sequences[index]
                    for index in permutation[batch_start:batch_start + self.sequence_minibatch_size]
                ]
                batch_size = len(selected)
                max_length = max(end - start for start, end in selected)
                batch_states = torch.zeros(
                    batch_size, max_length, states.shape[-1], dtype=states.dtype, device=device
                )
                batch_actions = torch.zeros(
                    batch_size, max_length, actions.shape[-1], dtype=actions.dtype, device=device
                )
                batch_logprobs = torch.zeros(batch_size, max_length, dtype=old_logprobs.dtype, device=device)
                batch_returns = torch.zeros(batch_size, max_length, dtype=returns.dtype, device=device)
                batch_advantages = torch.zeros(batch_size, max_length, dtype=advantages.dtype, device=device)
                mask = torch.zeros(batch_size, max_length, dtype=torch.bool, device=device)

                for row, (start, end) in enumerate(selected):
                    length = end - start
                    batch_states[row, :length] = states[start:end]
                    batch_actions[row, :length] = actions[start:end]
                    batch_logprobs[row, :length] = old_logprobs[start:end]
                    batch_returns[row, :length] = returns[start:end]
                    batch_advantages[row, :length] = advantages[start:end]
                    mask[row, :length] = True

                initial_hidden = tuple(
                    torch.cat([self.buffer.hidden_states[start][part] for start, _ in selected], dim=1).to(parameter)
                    for part in range(2)
                )
                logprobs, predicted_values, entropy = self.policy.evaluate(
                    batch_states, batch_actions, initial_hidden
                )

                valid_advantages = batch_advantages[mask]
                if valid_advantages.numel() > 1:
                    valid_advantages = (valid_advantages - valid_advantages.mean()) / (
                        valid_advantages.std(unbiased=False) + 1e-8
                    )
                ratios = torch.exp(logprobs[mask] - batch_logprobs[mask])
                surrogate_one = ratios * valid_advantages
                surrogate_two = torch.clamp(
                    ratios, 1.0 - self.clip, 1.0 + self.clip
                ) * valid_advantages

                policy_loss = -torch.minimum(surrogate_one, surrogate_two).mean()
                value_loss = self.loss_fn(predicted_values[mask], batch_returns[mask])
                entropy_loss = -self.entropy_coefficient * entropy[mask].mean()
                reference_kl = torch.zeros((), dtype=policy_loss.dtype, device=device)
                if self.reference_policy is not None and self.reference_kl_coefficient > 0:
                    with torch.no_grad():
                        reference_features, _ = self.reference_policy._encode(
                            batch_states, initial_hidden
                        )
                        reference_distribution = self.reference_policy._distributions(reference_features)
                    current_features, _ = self.policy._encode(batch_states, initial_hidden)
                    current_distribution = self.policy._distributions(current_features)
                    per_action_kl = (
                        reference_distribution.probs
                        * (reference_distribution.logits - current_distribution.logits)
                    ).sum(dim=-1)
                    reference_kl = per_action_kl[mask].mean()
                loss = (
                    policy_loss + 0.5 * value_loss + entropy_loss
                    + self.reference_kl_coefficient * reference_kl
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.policy_old.eval()
        self.buffer.clear()

    def run(self, ax=None):
        x_data = []
        y_data = []

        for i in range(self.max_steps):

            # linear decay
            progress = i / max(self.max_steps - 1, 1)
            weight = self.hp.initial_agent_object_weight + progress * (self.hp.final_agent_object_weight - self.hp.initial_agent_object_weight)
            contact_bonus = self.hp.initial_contact_bonus + progress * (
                self.hp.final_contact_bonus - self.hp.initial_contact_bonus
            )
            self.env.set_wrapper_attr("agent_object_weight", weight, force=False)
            self.env.set_wrapper_attr("contact_bonus", contact_bonus, force=False)
            # self.entropy_coefficient = self.entropy_coefficient + progress * (self.hp.entropy_coefficient_min - self.entropy_coefficient)

            self.capture_rollout = (i + 1) % 3 == 0
            start_time = time.perf_counter()
            _, avg_reward, avg_ep_len, start_pose, end_pose, trajectory = self.collect_dataset()
            end_time = time.perf_counter()
            # completed_runs = getattr(self, "last_completed_run_count", self.num_rollouts)
            print(
                f'Step {i:03d}/{self.max_steps} | Avg Reward: {avg_reward:.4f} '
                f'| Avg Episode Length: {avg_ep_len:.1f} | Distance Weight: {weight:.4f} '
                f'| Contact Bonus: {contact_bonus:.4f} '
                # f'| Successful Runs: {self.last_success_count}/{completed_runs} '
                f'| Avg Block Contacts/Run: {self.last_avg_contacts:.2f} '
                f'| collect time: {(end_time - start_time):.2f} s'
            )

            x_data.append(i)
            y_data.append(avg_reward)

            rewards = self.buffer.rewards.copy()
            if (i + 1) % 3 == 0 and start_pose is not None and end_pose is not None and len(trajectory) > 0:
                self.save_rollout_as_jpg(start_pose, end_pose, trajectory, i, rewards)

            self.update_policy_clip()

        return x_data, y_data

    def _observation_tensor(self, observation, policy):
        parameter = next(policy.parameters())
        state = torch.as_tensor(observation, dtype=parameter.dtype, device=parameter.device)
        if self.hp.policy_type == "conv":
            state = state / 255.0
        return state.reshape(1, -1)

    def act(self, state, hidden=None):
        state = self._observation_tensor(state, self.policy_old)
        if hidden is None:
            hidden = self.policy_old.initial_hidden()
        with torch.inference_mode():
            action, log_prob, state_value, next_hidden = self.policy_old.act(state, hidden)
        return action, log_prob, state_value, next_hidden

    def save_rollout_as_jpg(self, start_pose, end_pose, trajectory, step, rewards):
        overlay = np.clip(0.5*start_pose + 0.5 * end_pose, 0, 255).astype(np.uint8)
        trajectory = np.asarray(trajectory, dtype=np.float64)
        rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
        if trajectory.ndim != 2 or trajectory.shape[1] != 2 or trajectory.shape[0] == 0:
            raise ValueError("trajectory must contain at least one 2D position")
        if rewards.size == 0:
            raise ValueError("Cannot plot a reward histogram with no collected rewards")

        fig, (ax, reward_ax) = plt.subplots(
            1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.25, 1]}
        )
        ax.imshow(overlay, extent=(0, 512, 512, 0))
        time_steps = np.arange(len(trajectory), dtype=np.float64)
        color_norm = Normalize(vmin=0, vmax=max(len(trajectory) - 1, 1))
        color_map = "viridis"

        if len(trajectory) > 1:
            segments = np.stack((trajectory[:-1], trajectory[1:]), axis=1)
            segment_times = (time_steps[:-1] + time_steps[1:]) / 2.0
            line = LineCollection(
                segments, cmap=color_map, norm=color_norm, linewidths=2.5, zorder=3
            )
            line.set_array(segment_times)
            ax.add_collection(line)
            fig.colorbar(line, ax=ax, label="Policy decision")
        else:
            point = ax.scatter(
                trajectory[:, 0], trajectory[:, 1], c=time_steps,
                cmap=color_map, norm=color_norm, s=18, zorder=3,
            )
            fig.colorbar(point, ax=ax, label="Policy decision")

        ax.scatter(
            *trajectory[0], color="white", edgecolors="black", marker="o",
            s=55, zorder=5, label="Start",
        )
        ax.scatter(
            *trajectory[-1], color="red", edgecolors="black", marker="X",
            s=65, zorder=5, label="End",
        )
        ax.legend(loc="upper right")

        ax.set_xlim(0, 512)
        ax.set_ylim(0, 512)
        ax.set_aspect('equal')
        ax.set_title(f'Rollout {step}')

        reward_ax.hist(rewards, bins="auto", color="tab:orange", edgecolor="black")
        reward_ax.set_title(f'Reward Distribution - PPO Iteration {step}')
        reward_ax.set_xlabel('Collected reward per PPO action')
        reward_ax.set_ylabel('Count')
        reward_ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        visualization_dir = Path(__file__).resolve().parent / "visualizations"
        visualization_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(visualization_dir / f"rollout_square_lstm_asdf_{step:03d}.jpg")
        plt.close(fig)

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.policy_old.load_state_dict(state_dict)
        self.policy_old.eval()
        self.policy.load_state_dict(state_dict)


def main():
    hp = params()
    torch.manual_seed(hp.seed)
    env = make_env(
        hp, seed=hp.seed, action_repeat=hp.action_every_n_steps,
        max_episode_steps=hp.max_episode_len, discount_gamma=hp.discount_gamma,
        action_smoothness_wrapper=True, framestack_obs_wrapper=False
    )()
    try:
        print(f"Observation Space: {env.observation_space}")
        print(f"Action Space: {env.action_space}")
        model = PPO(env, hp=hp, seed=hp.seed, discrete_actions=True, sequence_minibatch_size=8)
        
        # checkpoint = Path(__file__).resolve().parent.parent / "ppo_lstm_1.pt"
        # if not checkpoint.is_file():
        #     raise FileNotFoundError(f"Could not find policy checkpoint: {checkpoint}")
        # model.load(str(checkpoint))
        x, y = model.run()
        plt.plot(x, y)
        plt.title("rewards during training")
        plt.xlabel('iteration')
        plt.ylabel('reward')
        visualization_dir = Path(__file__).resolve().parent / "visualizations"
        visualization_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(visualization_dir / "rewards_nov_bob.png", dpi=300, bbox_inches="tight")

        checkpoint_dir = Path(__file__).resolve().parent / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(checkpoint_dir / "ppo_lstm_bob.pt"))
    finally:
        env.close()


if __name__ == "__main__": 
    main()
