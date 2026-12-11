"""Recurrent SAC for PushT with persistent LSTMs and sequence replay.

Unlike the existing `--architecture lstm` frame-window encoder, this variant
carries actor and critic LSTM state across environment decisions and samples
contiguous sequences from replay with a short burn-in prefix.
"""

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
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

faulthandler.enable(all_threads=True)
if os.name == "nt":
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from train_sac import Config as SACEnvConfig, make_sac_env


def atomic_save(payload, path: Path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@dataclass
class Config:
    seed: int = 401
    total_steps: int = 500_000
    replay_capacity: int = 500_000
    learning_starts: int = 5_000
    random_steps: int = 5_000
    updates_per_step: float = 0.25
    batch_sequences: int = 16
    burn_in: int = 8
    learn_length: int = 16
    hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    alpha_min: float = 0.0
    gamma: float = 0.99
    tau: float = 0.005
    alpha_init: float = 0.2
    target_entropy_scale: float = 1.0
    eval_interval: int = 25_000
    eval_episodes: int = 50
    final_eval_episodes: int = 300
    max_episode_steps: int = 500
    observation_mode: str = "world_v2"
    frame_stack: int = 1
    reward_mode: str = "progress"
    contact_bonus: float = 0.1
    block_shape: str = "rectangle"
    agent_start_mode: str = "block_perimeter"
    agent_start_clearance: float = 5.0
    wide_agent_start_clearance: float = 10.0
    min_distance: float = 30.0
    max_distance: float = 50.0
    min_angle: float = 15.0
    max_angle: float = 30.0
    curriculum_success_threshold: float = 0.70
    curriculum_consecutive_evals: int = 2


class RecurrentActor(nn.Module):
    def __init__(self, obs_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(obs_dim, hidden_dim, batch_first=True)
        self.mean = nn.Linear(hidden_dim, 2)
        self.log_std = nn.Linear(hidden_dim, 2)

    def initial_state(self, batch, device):
        p = next(self.parameters())
        h = p.new_zeros((1, batch, self.lstm.hidden_size), device=device)
        return h, h.clone()

    def sequence_features(self, obs, burn_in=0):
        if burn_in:
            with torch.no_grad():
                _, state = self.lstm(obs[:, :burn_in])
            state = tuple(x.detach() for x in state)
            features, _ = self.lstm(obs[:, burn_in:], state)
        else:
            features, _ = self.lstm(obs)
        return features

    def step(self, obs, state, deterministic=False):
        features, next_state = self.lstm(obs[:, None, :], state)
        mean = self.mean(features[:, 0])
        log_std = self.log_std(features[:, 0]).clamp(-5.0, 2.0)
        dist = Normal(mean, log_std.exp())
        latent = mean if deterministic else dist.rsample()
        action = torch.tanh(latent)
        logp = dist.log_prob(latent).sum(-1)
        logp -= torch.log(1.0 - action.square() + 1e-6).sum(-1)
        return action, logp, next_state

    def from_features(self, features):
        mean = self.mean(features)
        log_std = self.log_std(features).clamp(-5.0, 2.0)
        return Normal(mean, log_std.exp())


class RecurrentCritic(nn.Module):
    def __init__(self, obs_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(obs_dim, hidden_dim, batch_first=True)
        self.q = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
        )

    def sequence_features(self, obs, burn_in=0):
        if burn_in:
            with torch.no_grad():
                _, state = self.lstm(obs[:, :burn_in])
            state = tuple(x.detach() for x in state)
            features, _ = self.lstm(obs[:, burn_in:], state)
        else:
            features, _ = self.lstm(obs)
        return features

    def step(self, obs, action, state):
        features, next_state = self.lstm(obs[:, None, :], state)
        q = self.q(torch.cat((features[:, 0], action), dim=-1)).squeeze(-1)
        return q, next_state

    def from_features(self, features, actions):
        return self.q(torch.cat((features, actions), dim=-1)).squeeze(-1)


class EpisodeSequenceReplay:
    """Episode-preserving replay that yields burn-in + learning sequences."""

    def __init__(self, capacity, obs_dim, burn_in, learn_length):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.burn_in = int(burn_in)
        self.learn_length = int(learn_length)
        self.finished = deque()
        self.current = self._new_episode()
        self.transitions = 0

    @staticmethod
    def _new_episode():
        return {"obs": [], "actions": [], "rewards": [], "terminated": [], "discounts": []}

    def add(self, obs, action, reward, next_obs, terminated, discount):
        if not self.current["obs"]:
            self.current["obs"].append(np.asarray(obs, dtype=np.float32).copy())
        self.current["actions"].append(np.asarray(action, dtype=np.float32).copy())
        self.current["rewards"].append(float(reward))
        self.current["terminated"].append(float(terminated))
        self.current["discounts"].append(float(discount))
        self.current["obs"].append(np.asarray(next_obs, dtype=np.float32).copy())
        self.transitions += 1
        if self.transitions > self.capacity:
            while self.finished and self.transitions > self.capacity:
                old = self.finished.popleft()
                self.transitions -= len(old["actions"])

    def finish_truncated(self):
        self._finish()

    def _finish(self):
        if self.current["actions"]:
            self.finished.append(self.current)
        self.current = self._new_episode()

    def add_boundary(self, terminated, truncated):
        if terminated or truncated:
            self._finish()

    def _candidates(self):
        candidates = [ep for ep in self.finished if len(ep["actions"]) > self.burn_in]
        if len(self.current["actions"]) > self.burn_in:
            candidates.append(self.current)
        return candidates

    def sample(self, batch_size, device):
        candidates = self._candidates()
        if not candidates:
            raise RuntimeError("replay has no complete burn-in sequence yet")
        burn, learn = self.burn_in, self.learn_length
        seq_len = burn + learn
        obs_batch = np.zeros((batch_size, seq_len + 1, self.obs_dim), dtype=np.float32)
        action_batch = np.zeros((batch_size, seq_len, 2), dtype=np.float32)
        reward_batch = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        term_batch = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        discount_batch = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        mask_batch = np.zeros((batch_size, seq_len), dtype=np.float32)
        for row in range(batch_size):
            ep = random.choice(candidates)
            n = len(ep["actions"])
            start = random.randrange(burn, n)
            first = start - burn
            final_obs = min(first + seq_len, n)
            obs_values = ep["obs"][first:final_obs + 1]
            count_obs = len(obs_values)
            obs_batch[row, :count_obs] = np.asarray(obs_values, dtype=np.float32)
            if count_obs < seq_len + 1:
                obs_batch[row, count_obs:] = obs_batch[row, count_obs - 1]
            final_transition = min(first + seq_len, n)
            count = final_transition - first
            if count:
                action_batch[row, :count] = np.asarray(ep["actions"][first:final_transition], dtype=np.float32)
                reward_batch[row, :count, 0] = ep["rewards"][first:final_transition]
                term_batch[row, :count, 0] = ep["terminated"][first:final_transition]
                discount_batch[row, :count, 0] = ep["discounts"][first:final_transition]
                learn_valid = max(0, count - burn)
                mask_batch[row, burn:burn + learn_valid] = 1.0
        return tuple(torch.as_tensor(x, device=device) for x in (
            obs_batch, action_batch, reward_batch, term_batch, discount_batch, mask_batch
        ))


class RecurrentSAC:
    def __init__(self, obs_dim, config, device):
        self.device = device
        self.actor = RecurrentActor(obs_dim, config.hidden_dim).to(device)
        self.critic1 = RecurrentCritic(obs_dim, config.hidden_dim).to(device)
        self.critic2 = RecurrentCritic(obs_dim, config.hidden_dim).to(device)
        self.target1 = RecurrentCritic(obs_dim, config.hidden_dim).to(device)
        self.target2 = RecurrentCritic(obs_dim, config.hidden_dim).to(device)
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        self.target1.requires_grad_(False); self.target2.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_opt = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=config.critic_lr
        )
        self.log_alpha = torch.tensor(math.log(config.alpha_init), device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.alpha_min = float(config.alpha_min)
        self.target_entropy = -2.0 * config.target_entropy_scale
        self.tau = config.tau

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, state, deterministic=False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        action, _, next_state = self.actor.step(x, state, deterministic)
        return action[0].cpu().numpy().astype(np.float32), next_state

    def update(self, batch, burn_in):
        obs, actions, rewards, terminated, discounts, mask = batch
        with torch.no_grad():
            af = self.actor.sequence_features(obs, burn_in)
            next_dist = self.actor.from_features(af[:, 1:])
            next_latent = next_dist.rsample()
            next_action = torch.tanh(next_latent)
            next_logp = next_dist.log_prob(next_latent).sum(-1, keepdim=True)
            next_logp -= torch.log(1.0 - next_action.square() + 1e-6).sum(-1, keepdim=True)
            tf1 = self.target1.sequence_features(obs, burn_in)[:, 1:]
            tf2 = self.target2.sequence_features(obs, burn_in)[:, 1:]
            next_q = torch.minimum(
                self.target1.from_features(tf1, next_action),
                self.target2.from_features(tf2, next_action),
            ).unsqueeze(-1) - self.alpha.detach() * next_logp
            target = (rewards[:, burn_in:] + discounts[:, burn_in:]
                      * (1.0 - terminated[:, burn_in:]) * next_q)

        learn_actions = actions[:, burn_in:]
        learn_rewards = rewards[:, burn_in:]
        learn_terminated = terminated[:, burn_in:]
        learn_discounts = discounts[:, burn_in:]
        learn_mask = mask[:, burn_in:].unsqueeze(-1)
        current_obs = obs[:, :-1]
        cf1 = self.critic1.sequence_features(obs, burn_in)[:, :-1]
        cf2 = self.critic2.sequence_features(obs, burn_in)[:, :-1]
        q1 = self.critic1.from_features(cf1, learn_actions)
        q2 = self.critic2.from_features(cf2, learn_actions)
        target_learn = target
        denom = learn_mask.sum().clamp_min(1.0)
        critic_loss = (((q1.unsqueeze(-1)-target_learn).square() +
                        (q2.unsqueeze(-1)-target_learn).square()) * learn_mask).sum() / denom
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), 10.0
        )
        self.critic_opt.step()

        for p in (*self.critic1.parameters(), *self.critic2.parameters()):
            p.requires_grad_(False)
        af_current = self.actor.sequence_features(obs, burn_in)[:, :-1]
        dist = self.actor.from_features(af_current)
        latent = dist.rsample()
        action = torch.tanh(latent)
        logp = dist.log_prob(latent).sum(-1, keepdim=True)
        logp -= torch.log(1.0-action.square()+1e-6).sum(-1, keepdim=True)
        with torch.no_grad():
            policy_cf1 = self.critic1.sequence_features(obs, burn_in)[:, :-1]
            policy_cf2 = self.critic2.sequence_features(obs, burn_in)[:, :-1]
        q_pi = torch.minimum(
            self.critic1.from_features(policy_cf1, action),
            self.critic2.from_features(policy_cf2, action),
        ).unsqueeze(-1)
        actor_loss = ((self.alpha.detach() * logp - q_pi) * learn_mask).sum() / denom
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()
        for p in (*self.critic1.parameters(), *self.critic2.parameters()):
            p.requires_grad_(True)

        alpha_loss = -((self.log_alpha * (logp.detach() + self.target_entropy)) * learn_mask).sum() / denom
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        if self.alpha_min > 0.0:
            with torch.no_grad():
                self.log_alpha.clamp_(min=math.log(self.alpha_min))

        with torch.no_grad():
            for tgt, src in ((self.target1, self.critic1), (self.target2, self.critic2)):
                for tp, sp in zip(tgt.parameters(), src.parameters()):
                    tp.lerp_(sp, self.tau)
        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": float(self.alpha.detach()),
            "entropy": float((-logp.detach() * learn_mask).sum().detach() / denom),
            "q_mean": float(((q1.detach()+q2.detach()) * learn_mask.squeeze(-1)).sum() / denom),
        }


def env_config(config, seed):
    return SACEnvConfig(
        seed=seed, total_steps=config.total_steps, gamma=config.gamma,
        frame_stack=1, max_distance=config.max_distance, min_distance=config.min_distance,
        max_angle=config.max_angle, min_angle=config.min_angle,
        max_episode_steps=config.max_episode_steps, observation_mode=config.observation_mode,
        reward_mode=config.reward_mode, contact_bonus=config.contact_bonus,
        push_point=False, push_point_observation=False,
        agent_object_proximity_weight=0.0, agent_object_approach_progress_weight=0.0,
        agent_start_mode=config.agent_start_mode, agent_start_clearance=config.agent_start_clearance,
        block_shape=config.block_shape, natural_starts=False, curriculum=False,
    )


def set_curriculum_stage(env, stage, config):
    wrapper = getattr(env, "_reset_curriculum_wrapper", None)
    if wrapper is None:
        raise RuntimeError("environment is missing its reset curriculum wrapper")
    if stage >= 1:
        wrapper.set_natural_start_probability(1.0)
        wrapper.agent_start_clearance = config.wide_agent_start_clearance
    else:
        wrapper.set_natural_start_probability(0.0)
        wrapper.agent_start_clearance = config.agent_start_clearance


@torch.no_grad()
def evaluate(agent, config, seed, episodes, curriculum_stage=0):
    env = make_sac_env(env_config(config, seed), seed)
    set_curriculum_stage(env, curriculum_stage, config)
    rows=[]
    try:
        for ep in range(episodes):
            obs, info = env.reset(seed=seed+ep)
            hidden=agent.actor.initial_state(1, agent.device)
            total=0.0; length=0; contacts=0; term=trunc=False
            while not (term or trunc):
                action, hidden = agent.act(obs, hidden, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                total += float(info.get("undiscounted_reward", reward))
                length += int(info.get("action_repeat_steps", 4))
                contacts += int(info.get("contact_events", 0))
            rows.append({
                "seed":seed+ep,"success":bool(float(info.get("episode_end_reward",0.0))>0),
                "return":total,"length_physics_steps":length,
                "initial_goal_distance":float(info.get("initial_goal_distance",np.nan)),
                "initial_angle_error":float(info.get("initial_angle_error",np.nan)),
                "final_goal_distance":float(info.get("object_goal_distance",np.nan)),
                "coverage":float(info.get("coverage",env.unwrapped._get_coverage())),
                "contact_events":contacts,
            })
    finally:
        env.close()
    n=max(len(rows),1); succ=sum(r["success"] for r in rows); rate=succ/n; z=1.96; denom=1+z*z/n
    center=(rate+z*z/(2*n))/denom
    margin=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denom
    return {"episodes":len(rows),"successes":succ,"success_rate":rate,
            "wilson_95_ci":[max(0,center-margin),min(1,center+margin)],
            "mean_return":float(np.mean([r["return"] for r in rows])),
            "mean_coverage":float(np.mean([r["coverage"] for r in rows])),
            "median_goal_distance":float(np.median([r["final_goal_distance"] for r in rows])),
            "mean_contact_events":float(np.mean([r["contact_events"] for r in rows])),
            "seed_start":seed,"records":rows}


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--seed",type=int,default=401)
    p.add_argument("--total-steps",type=int,default=500_000)
    p.add_argument("--batch-sequences",type=int,default=16)
    p.add_argument("--burn-in",type=int,default=8)
    p.add_argument("--learn-length",type=int,default=16)
    p.add_argument("--updates-per-step",type=float,default=0.25)
    p.add_argument("--alpha-min",type=float,default=0.0)
    p.add_argument("--eval-interval",type=int,default=25_000)
    p.add_argument("--eval-episodes",type=int,default=50)
    p.add_argument("--final-eval-episodes",type=int,default=300)
    p.add_argument("--resume-checkpoint",type=Path,default=None)
    return p.parse_args()


def main():
    args=parse_args()
    if args.total_steps>500_000:
        raise ValueError("this trainer is capped at 500,000 environment decisions")
    if args.alpha_min < 0.0:
        raise ValueError("--alpha-min must be non-negative")
    config=Config(total_steps=args.total_steps,batch_sequences=args.batch_sequences,
                  burn_in=args.burn_in,learn_length=args.learn_length,
                  updates_per_step=args.updates_per_step,eval_interval=args.eval_interval,
                  alpha_min=args.alpha_min,eval_episodes=args.eval_episodes,final_eval_episodes=args.final_eval_episodes,
                  seed=args.seed)
    run_dir=args.run_dir.resolve(); run_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env=make_sac_env(env_config(config,config.seed),config.seed)
    obs_dim=int(np.prod(env.observation_space.shape))
    if obs_dim!=10: raise ValueError(f"world_v2 must be 10 values, received {obs_dim}")
    agent=RecurrentSAC(obs_dim,config,device)
    replay=EpisodeSequenceReplay(config.replay_capacity,obs_dim,config.burn_in,config.learn_length)
    resume_payload=None; start_step=0; curriculum_stage=0; success_streak=0
    best=-1.0; updates=0
    if args.resume_checkpoint is not None:
        resume_payload=torch.load(args.resume_checkpoint,map_location=device,weights_only=False)
        weights=resume_payload["agent"]
        agent.actor.load_state_dict(weights["actor"])
        agent.critic1.load_state_dict(weights["critic1"])
        agent.critic2.load_state_dict(weights["critic2"])
        agent.target1.load_state_dict(weights["target1"])
        agent.target2.load_state_dict(weights["target2"])
        with torch.no_grad():
            agent.log_alpha.copy_(weights["log_alpha"].to(device))
            if config.alpha_min > 0.0:
                agent.log_alpha.clamp_(min=math.log(config.alpha_min))
        if "actor_optimizer" in resume_payload:
            agent.actor_opt.load_state_dict(resume_payload["actor_optimizer"])
            agent.critic_opt.load_state_dict(resume_payload["critic_optimizer"])
            agent.alpha_opt.load_state_dict(resume_payload["alpha_optimizer"])
        start_step=int(resume_payload["step"])
        curriculum_stage=int(resume_payload.get("curriculum_stage",0))
        success_streak=int(resume_payload.get("curriculum_success_streak",0))
        updates=int(resume_payload.get("updates",0))
        best=float(resume_payload.get("best_success_rate",
                                     resume_payload.get("evaluation",{}).get("success_rate",-1.0)))
    set_curriculum_stage(env,curriculum_stage,config)
    meta=asdict(config); meta.update({
        "device":str(device),"observation_shape":[obs_dim],"action_shape":[2],
        "recurrent_memory":"persistent actor and critic LSTMs; contiguous sequence replay with burn-in",
        "sequence_batch":{"burn_in":config.burn_in,"learn_length":config.learn_length,
                          "batch_sequences":config.batch_sequences},
        "updates_per_environment_decision":config.updates_per_step,
        "environment":"Rectangle PushT; world_v2 cos/sin angles; block-perimeter pusher start at 5px; narrow 30-50px / 15-30deg block starts; progress reward + 0.1 contact bonus; no push-point; action repeat 4",
        "curriculum":{"promotion_success_rate":config.curriculum_success_threshold,
                      "consecutive_evaluations":config.curriculum_consecutive_evals,
                      "wide_block_starts":"native PushT reset distribution",
                      "wide_pusher_clearance_px":config.wide_agent_start_clearance},
        "resume_checkpoint":str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "training_step_offset":start_step,
        "replay_on_resume":"empty; recollect 5,000 transitions before updates" if args.resume_checkpoint else None,
        "max_episode_steps_unit":"physics frames","policy_initialization":"random" if not args.resume_checkpoint else "resumed weights; replay reset","demonstrations":None,
    })
    (run_dir/"config.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    shutil.copy2(__file__,run_dir/Path(__file__).name)
    mpath=run_dir/"metrics.csv"; epath=run_dir/"episodes.csv"
    obs,info=env.reset(seed=config.seed+start_step); hidden=agent.actor.initial_state(1,device)
    episode=0; ep_return=0.0; ep_length=0; ep_success=False; update_credit=0.0; losses={}; started=time.time(); next_eval=(start_step//config.eval_interval+1)*config.eval_interval
    random_until=max(config.random_steps,start_step+5_000 if args.resume_checkpoint else config.random_steps)
    learning_starts=max(config.learning_starts,start_step+5_000 if args.resume_checkpoint else config.learning_starts)
    with mpath.open("w",newline="",encoding="utf-8") as mf, epath.open("w",newline="",encoding="utf-8") as ef:
        mw=csv.DictWriter(mf,fieldnames=["step","curriculum_stage","episode","episode_return","episode_length","episode_success","critic_loss","actor_loss","alpha_loss","alpha","entropy","q_mean","eval_success","eval_ci_low","eval_ci_high","eval_coverage","eval_goal_distance"])
        ew=csv.DictWriter(ef,fieldnames=["step","curriculum_stage","episode","episode_return","episode_length_physics","success"])
        mw.writeheader(); ew.writeheader()
        for step in range(start_step+1,config.total_steps+1):
            if step<=random_until:
                action=env.action_space.sample()
                _,hidden=agent.act(obs,hidden,deterministic=True)  # advance state during warm-up
            else:
                action,hidden=agent.act(obs,hidden,deterministic=False)
            nxt,reward,terminated,truncated,info=env.step(action)
            duration=int(info.get("action_repeat_steps",4)); discount=config.gamma**duration
            replay.add(obs,action,float(reward),nxt,bool(terminated),discount)
            replay.add_boundary(bool(terminated),bool(truncated))
            obs=nxt; ep_return+=float(info.get("undiscounted_reward",reward)); ep_length+=duration
            ep_success |= float(info.get("episode_end_reward",0.0))>0
            if step>=learning_starts and replay._candidates():
                update_credit += config.updates_per_step
                while update_credit>=1.0:
                    losses=agent.update(replay.sample(config.batch_sequences,device),config.burn_in)
                    updates+=1; update_credit-=1.0
            if terminated or truncated:
                ew.writerow({"step":step,"curriculum_stage":curriculum_stage,"episode":episode,"episode_return":ep_return,
                             "episode_length_physics":ep_length,"success":int(ep_success)}); ef.flush()
                mw.writerow({"step":step,"curriculum_stage":curriculum_stage,"episode":episode,"episode_return":ep_return,
                             "episode_length":ep_length,"episode_success":int(ep_success),**losses})
                mf.flush(); episode+=1; ep_return=0.0; ep_length=0; ep_success=False
                obs,_=env.reset(seed=config.seed+episode)
                hidden=agent.actor.initial_state(1,device)
            if step>=next_eval or step==config.total_steps:
                evaluated_stage=curriculum_stage
                result=evaluate(agent,config,800_000,config.eval_episodes,evaluated_stage)
                result["curriculum_stage_evaluated"]=evaluated_stage
                if curriculum_stage==0 and result["success_rate"]>=config.curriculum_success_threshold:
                    success_streak+=1
                else:
                    success_streak=0
                promoted=(curriculum_stage==0 and success_streak>=config.curriculum_consecutive_evals)
                if promoted:
                    curriculum_stage=1
                    set_curriculum_stage(env,curriculum_stage,config)
                result["curriculum_stage_next"]=curriculum_stage
                (run_dir/f"eval_{step:09d}.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
                mw.writerow({"step":step,"curriculum_stage":evaluated_stage,"episode":episode,"eval_success":result["success_rate"],
                             "eval_ci_low":result["wilson_95_ci"][0],"eval_ci_high":result["wilson_95_ci"][1],
                             "eval_coverage":result["mean_coverage"],"eval_goal_distance":result["median_goal_distance"],**losses})
                mf.flush()
                cp={"step":step,"agent":{"actor":agent.actor.state_dict(),"critic1":agent.critic1.state_dict(),
                     "critic2":agent.critic2.state_dict(),"target1":agent.target1.state_dict(),"target2":agent.target2.state_dict(),
                     "log_alpha":agent.log_alpha.detach().cpu()},"config":meta,"evaluation":result,
                     "updates":updates,"actor_optimizer":agent.actor_opt.state_dict(),
                     "critic_optimizer":agent.critic_opt.state_dict(),"alpha_optimizer":agent.alpha_opt.state_dict(),
                     "curriculum_stage":curriculum_stage,"curriculum_success_streak":success_streak,
                     "best_success_rate":max(best,result["success_rate"])}
                atomic_save(cp,run_dir/"latest.pt")
                if result["success_rate"]>=best:
                    best=result["success_rate"]; atomic_save(cp,run_dir/"best.pt")
                if promoted:
                    print(f"curriculum promoted: stage 1 starts now use native block resets and "
                          f"{config.wide_agent_start_clearance:.1f}px pusher clearance",flush=True)
                print(f"step={step} stage={evaluated_stage} updates={updates} eval={result['successes']}/{result['episodes']} "
                      f"alpha={agent.alpha.detach().item():.3f} coverage={result['mean_coverage']:.3f} "
                      f"elapsed={time.time()-started:.0f}s",flush=True)
                next_eval+=config.eval_interval
        final=evaluate(agent,config,700_000,config.final_eval_episodes,curriculum_stage)
        final["curriculum_stage_evaluated"]=curriculum_stage
        (run_dir/"eval_final_300.json").write_text(json.dumps(final,indent=2)+"\n",encoding="utf-8")
        atomic_save({"step":config.total_steps,"agent":{"actor":agent.actor.state_dict(),
                     "critic1":agent.critic1.state_dict(),"critic2":agent.critic2.state_dict(),
                     "target1":agent.target1.state_dict(),"target2":agent.target2.state_dict(),
                     "log_alpha":agent.log_alpha.detach().cpu()},"config":meta,"evaluation":final,"updates":updates,
                     "curriculum_stage":curriculum_stage,"curriculum_success_streak":success_streak,
                     "best_success_rate":max(best,final["success_rate"])},run_dir/"final.pt")
        print(f"FINAL step={config.total_steps} updates={updates} success={final['successes']}/{final['episodes']} "
              f"CI={final['wilson_95_ci']}",flush=True)
    env.close()


if __name__=="__main__":
    main()
