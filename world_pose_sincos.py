"""Pusher and block world pose with a continuous block-angle encoding."""

import gymnasium as gym
import numpy as np


class WorldPoseSinCosObservation(gym.ObservationWrapper):
    """[pusher x/y, block x/y, cos(block angle), sin(block angle)]."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )

    def observation(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        position = observation[:4] / 256.0 - 1.0
        angle = float(observation[4])
        return np.asarray(
            [*position, np.cos(angle), np.sin(angle)], dtype=np.float32
        )
