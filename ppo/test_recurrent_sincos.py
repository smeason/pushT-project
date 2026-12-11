"""Behavioral checks for the persistent recurrent PPO trainer."""

import unittest

import numpy as np
import torch

from parallel_envs import make_parallel_envs
from ppo_recurrent_sincos_parallel import (
    Config, ContinuousActorCritic, compute_gae, make_env_config, milestone_should_stop,
    make_sac_env, set_curriculum_stage,
)


class RecurrentPPOTest(unittest.TestCase):
    def test_conditional_stop_requires_wide_and_strictly_more_than_threshold(self):
        self.assertFalse(milestone_should_stop(0, 1.0, 0.90))
        self.assertFalse(milestone_should_stop(1, 0.90, 0.90))
        self.assertTrue(milestone_should_stop(1, 0.92, 0.90))

    def test_recurrent_rollout_matches_sequence_update_and_resets_memory(self):
        torch.manual_seed(4)
        config = Config(hidden_dim=16)
        policy = ContinuousActorCritic(6, config)
        actor_state = policy.initial_state(2, torch.device("cpu"))
        critic_state = policy.initial_state(2, torch.device("cpu"))
        initial_actor = tuple(x.clone() for x in actor_state)
        initial_critic = tuple(x.clone() for x in critic_state)
        observations, latents, old_logps, values, entropies = [], [], [], [], []
        for _ in range(8):
            obs = torch.randn(2, 6)
            _, latent, logp, value, entropy, actor_state, critic_state = policy.step(
                obs, actor_state, critic_state
            )
            observations.append(obs)
            latents.append(latent)
            old_logps.append(logp)
            values.append(value)
            entropies.append(entropy)
        observations = torch.stack(observations, dim=1)
        latents = torch.stack(latents, dim=1)
        logp, value, entropy, std = policy.evaluate_sequences(
            observations, latents, initial_actor, initial_critic
        )
        torch.testing.assert_close(logp, torch.stack(old_logps, dim=1), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(value, torch.stack(values, dim=1), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(entropy, torch.stack(entropies, dim=1), atol=2e-5, rtol=2e-5)
        self.assertTrue(bool(torch.all(std >= config.min_std)))
        (logp.mean() + value.mean() + entropy.mean()).backward()
        self.assertGreater(float(policy.log_std.weight.grad.abs().sum()), 0)
        reset = policy._zero_done(actor_state, torch.tensor([1.0, 0.0]))
        self.assertTrue(bool(torch.all(reset[0][:, 0] == 0)))
        torch.testing.assert_close(reset[0][:, 1], actor_state[0][:, 1])

    def test_truncation_bootstraps_but_does_not_carry_advantage_across_reset(self):
        rewards = torch.tensor([[1.0], [50.0]])
        values = torch.zeros(2, 1)
        next_values = torch.tensor([[2.0], [0.0]])
        durations = torch.tensor([[4.0], [4.0]])
        terminated = torch.tensor([[False], [True]])
        truncated = torch.tensor([[True], [False]])
        advantages, _ = compute_gae(rewards, values, next_values, durations,
                                    terminated, truncated, 0.99, 0.95)
        self.assertAlmostEqual(float(advantages[0, 0]), 1 + 2 * 0.99**4, places=5)

    def test_both_curriculum_stages_match_in_parallel_and_local_envs(self):
        config = Config(num_envs=1, max_episode_steps=40)
        env_config = make_env_config(config, 123)
        local = make_sac_env(env_config, 123)
        remotes = []
        try:
            remotes = make_parallel_envs(env_config, 123, 1)
            for stage in (0, 1):
                for env in (local, remotes[0]):
                    set_curriculum_stage(env, stage, config)
                a, a_info = local.reset(seed=800000 + stage)
                b, b_info = remotes[0].reset(seed=800000 + stage)
                np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
                self.assertAlmostEqual(float(a_info["object_goal_distance"]),
                                       float(b_info["object_goal_distance"]), places=5)
                max_distance = 50.0 if stage == 0 else 80.0
                self.assertLessEqual(float(a_info["object_goal_distance"]), max_distance + 0.1)
                np.testing.assert_allclose(a.shape, (6,))
        finally:
            local.close()
            for env in remotes:
                env.close()


if __name__ == "__main__":
    unittest.main()
