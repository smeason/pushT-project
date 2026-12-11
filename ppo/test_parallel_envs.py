"""Compare subprocess rollouts with the original in-process environments."""

import math
import unittest

import numpy as np

from parallel_envs import make_parallel_envs
from ppo_state_dependent_native import PPOConfig, make_env_config, make_sac_env


class ParallelEnvironmentTest(unittest.TestCase):
    def test_rollouts_and_curriculum_resets_match(self):
        config = PPOConfig(frame_stack=1, observation_mode="world_block_sincos", max_episode_steps=40)
        env_config = make_env_config(config, 123, natural_starts=False)
        envs = [make_sac_env(env_config, 123 + i) for i in range(2)]
        parallel = []
        try:
            parallel = make_parallel_envs(env_config, 123, 2)
            for episode in range(2):
                # Exercise both an initial reset and an altered curriculum reset.
                for i, (local, remote) in enumerate(zip(envs, parallel)):
                    for wrapper in (local._reset_curriculum_wrapper,
                                    remote._reset_curriculum_wrapper):
                        wrapper.max_distance = 40.0 + 10 * episode
                        wrapper.max_angle = math.radians(20.0 + 10 * episode)
                        wrapper.agent_start_clearance = 5.0 + episode
                        wrapper.set_natural_start_probability(0.0)
                    a, _ = local.reset(seed=500 + episode * 2 + i)
                    b, _ = remote.reset(seed=500 + episode * 2 + i)
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)

                for step in range(10):
                    actions = [np.array([0.2, -0.1], dtype=np.float32),
                               np.array([-0.1, 0.2], dtype=np.float32)]
                    for remote, action in zip(parallel, actions):
                        remote.step_async(action)
                    done = False
                    for local, remote, action in zip(envs, parallel, actions):
                        expected = local.step(action)
                        actual = remote.step_wait()
                        np.testing.assert_allclose(expected[0], actual[0], rtol=0, atol=1e-6)
                        self.assertAlmostEqual(expected[1], actual[1], places=6)
                        self.assertEqual(expected[2:4], actual[2:4])
                        self.assertEqual(expected[4]["action_repeat_steps"],
                                         actual[4]["action_repeat_steps"])
                        done = done or expected[2] or expected[3]
                    if done:
                        break
        finally:
            for env in parallel + envs:
                env.close()

    def test_block_angle_encoding_omits_goal(self):
        old_config = PPOConfig(frame_stack=1, observation_mode="world_v1")
        new_config = PPOConfig(frame_stack=1, observation_mode="world_block_sincos")
        old = make_sac_env(make_env_config(old_config, 123), 123)
        new = make_sac_env(make_env_config(new_config, 123), 123)
        try:
            original, _ = old.reset(seed=123)
            actual, _ = new.reset(seed=123)
            self.assertEqual(actual.shape, (6,))
            np.testing.assert_allclose(actual[:4], original[:4], atol=1e-6)
            np.testing.assert_allclose(
                actual[4:], [np.cos(original[4] * np.pi), np.sin(original[4] * np.pi)],
                atol=1e-6,
            )
        finally:
            old.close()
            new.close()


if __name__ == "__main__":
    unittest.main()
