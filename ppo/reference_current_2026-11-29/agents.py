import copy
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.lines import Line2D
import numpy as np
import cv2
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import time
import gymnasium as gym
import gym_pusht
from gymnasium.wrappers import FrameStackObservation
from gymnasium.wrappers import FlattenObservation
from gymnasium.wrappers import GrayscaleObservation
from gymnasium import ActionWrapper, spaces

class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, action_std: float = 0.5):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), np.log(action_std)))

    def get_distribution(self, state: torch.Tensor) -> Normal:
        mean = self.actor(state)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def act(self, state: torch.Tensor):
        dist = self.get_distribution(state)
        action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), self.critic(state).squeeze(-1)

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        dist = self.get_distribution(state)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return log_prob, value, entropy

class ActorCriticWithHistory(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, history_len: int=8, action_std: float = 0.3):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 100),
            nn.Tanh(),
            nn.Linear(100, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 100),
            nn.Tanh(),
            nn.Linear(100, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), np.log(action_std)))

    def get_distribution(self, state: torch.Tensor) -> Normal:
        mean = self.actor(state)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def act(self, state: torch.Tensor):
        dist = self.get_distribution(state)
        action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), self.critic(state).squeeze(-1)

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        dist = self.get_distribution(state)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return log_prob, value, entropy

class ActorCriticDiscreteWithHistory(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, history_len: int=8, num_bins: int=11):
        super().__init__()
        self.num_bins = num_bins
        self.action_dim = action_dim
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 100),
            nn.Tanh(),
            nn.Linear(100, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim * num_bins),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 100),
            nn.Tanh(),
            nn.Linear(100, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def get_distribution(self, state: torch.Tensor):
        logits = self.actor(state)
        # Split logits into action_dim parts
        logits_split = torch.split(logits, self.num_bins, dim=-1)
        dists = [torch.distributions.Categorical(logits=l) for l in logits_split]
        return dists

    def act(self, state: torch.Tensor):
        dists = self.get_distribution(state)
        actions = [dist.sample() for dist in dists]
        log_probs = [dist.log_prob(a) for dist, a in zip(dists, actions)]

        action = torch.stack(actions, dim=-1)
        log_prob = torch.stack(log_probs, dim=-1).sum(dim=-1)
        return action, log_prob, self.critic(state).squeeze(-1)

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        dists = self.get_distribution(state)
        log_probs = []
        entropies = []
        for i, dist in enumerate(dists):
            log_probs.append(dist.log_prob(action[..., i]))
            entropies.append(dist.entropy())

        log_prob = torch.stack(log_probs, dim=-1).sum(dim=-1)
        entropy = torch.stack(entropies, dim=-1).sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return log_prob, value, entropy


# @title
class ActorCriticCNN(nn.Module):
    def __init__(self, in_channels: int = 4, action_dim: int = 2, action_std: float = 0.4):
        super().__init__()

        # Shared feature extractor for spatial processing of 96x96 frames
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        # Compute flattened feature dimension dynamically for a 96x96 input image
        # Shape progression: 96x96 -> (with 8x8 s=4) 23x23 -> (with 4x4 s=2) 10x10 -> (with 3x3 s=1) 8x8
        # Flat features: 64 * 8 * 8 = 4096
        flat_features_dim = 4096

        # Policy Head (Actor)
        self.actor = nn.Sequential(
            nn.Linear(flat_features_dim, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh() # Continuous actions bound between [-1, 1]
        )

        # Value Head (Critic)
        self.critic_net = nn.Sequential(
            nn.Linear(flat_features_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        self.log_std = nn.Parameter(torch.full((action_dim,), np.log(action_std)))

    def critic(self, state: torch.Tensor) -> torch.Tensor:
        # If input state is a 4D raw image batch [Batch, Channels, Height, Width], extract features first
        if state.ndim == 4:
            features = self.feature_extractor(state)
        else:
            features = state
        return self.critic_net(features)

    def get_distribution(self, state: torch.Tensor) -> Normal:
        # Expects state shape: [Batch, Channels, Height, Width]
        features = self.feature_extractor(state)
        mean = self.actor(features)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def act(self, state: torch.Tensor):
        features = self.feature_extractor(state)
        dist = Normal(self.actor(features), self.log_std.exp().expand_as(self.actor(features)))
        action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), self.critic_net(features).squeeze(-1)

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        features = self.feature_extractor(state)
        mean = self.actor(features)
        std = self.log_std.exp().expand_as(mean)
        dist = Normal(mean, std)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_net(features).squeeze(-1)
        return log_prob, value, entropy


class PPO_LSTM(nn.Module):

    def __init__(self, state_dim: int, action_dim: int, history_len: int=8, num_bins: int=11):
        super().__init__()
        self.data = []
        self.K_epoch = 5

        self.fc1 = nn.Linear(state_dim, 64)
        self.lstm = nn.LSTM(64,32)
        # Value function/critic / v
        self.fc_critic = nn.Linear(32,1)
        # policy/actor / pi
        self.fc_actor = nn.Linear(32, action_dim*num_bins)

        self.optimizer = optim.Adam(self.parameters(), lr=LR)

    def actor(self, x, hidden):
        x = F.relu(self.fc1(x))
        x = x.view(-1, 1, 64)
        x, lstm_hidden = self.lstm(x, hidden)
        x = self.fc_actor(x)
        prob = F.softmax(x, dim=2)
        return prob, lstm_hidden

    def critic(self, x, hidden):
        x = F.relu(self.fc1(x))
        x = x.view(-1, 1, 64)
        x, lstm_hidden = self.lstm(x, hidden)
        v = self.fc_critic(x)
        return v

    def put_data(self, transition):
        self.data.append(transition)

    def make_batch(self):
        s_lst, a_lst, r_lst, s_prime_lst, prob_a_lst, h_in_lst, h_out_lst, done_lst = [], [], [], [], [], [], [], []

        for transition in self.data:
            s, a, r, s_prime, prob_a, h_in, h_out, done = transition

            s_lst.append(s)
            a_lst.append([a])
            r_lst.append([r])
            s_prime_lst.append(s_prime)
            prob_a_lst.append([prob_a])
            h_in_lst.append(h_in)
            h_out_lst.append(h_out)
            done_mask = 0 if done else 1
            done_lst.append([done_mask])

        s,a,r,s_prime,done_mask,prob_a = torch.tensor(s_lst, dtype=torch.float), torch.tensor(a_lst), \
                                         torch.tensor(r_lst), torch.tensor(s_prime_lst, dtype=torch.float), \
                                         torch.tensor(done_lst, dtype=torch.float), torch.tensor(prob_a_lst)
        self.data = []

        return s, a, r, s_prime, done_mask, prob_a, h_in_lst[0], h_out_lst[0]

    def train_net(self):
        # update policy with gradient ascent

        s,a,r,s_prime,done_mask,prob_a, (h1_in, h2_in), (h1_out, h2_out) = self.make_batch()

        first_hidden = (h1_in.detach(), h2_in.detach())
        second_hidden = (h1_out.detach(), h2_out.detach())

        for i in range(self.K_epoch):
            # update policy with clip objective
            v_prime = self.critic(s_prime, second_hidden).squeeze(1)
            td_target = r + gamma * v_prime, * done_mask
            v_s = self.critic(s, first_hidden).squeeze(1)
            delta = td_target - v_s
            
            delta = delta.detach().numpy()

            # calculate advantage
            advantage_lst = []
            advantage = 0.0
            for item in delta[::-1]:
                advantage = gamma * lmbda * advantage + item[0]
                advantage_lst.append(advantage)
            advantage_lst.reverse()
            advantage = torch.tensor(advantage_lst, dtype=torch.float)

            actor, _ = self.actor(s, first_hidden)
            pi_a = actor.squeeze(1).gather(1, a)
            ratio = torch.exp(torch.log(pi_a) - torch.log(prob_a)) # a/b = log(exp(a) - exp(b))

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1-eps_clip, 1+eps_clip) * advantage
            loss = -torch.min(surr1, surr2) + F.smooth_l1_loss(v_s, td_target.detach())
            # doesn't include entropy loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            
