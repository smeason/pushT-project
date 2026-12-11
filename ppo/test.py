# example.py
import sys
from pathlib import Path

PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PUSH_T_ROOT))
sys.path.insert(0, str(PPO_DIR))

import gymnasium as gym
import gym_pusht
from ppo import PPO

env = gym.make("gym_pusht/PushT-v0", 
               render_mode="human",
               obs_type="state")
observation, info = env.reset()

# for _ in range(1000):
#     action = env.action_space.sample()
#     observation, reward, terminated, truncated, info = env.step(action)
#     image = env.render()

#     if terminated or truncated:
#         observation, info = env.reset()

# env.close()

model = PPO(env)
model.run()
