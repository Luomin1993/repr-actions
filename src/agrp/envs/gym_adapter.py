"""Optional real Gymnasium adapter. Install with: pip install -e '.[gym]'."""

import gymnasium as gym
import numpy as np
from .traffic_env import TrafficEnv


class GymTrafficEnv(gym.Env):
    metadata = TrafficEnv.metadata

    def __init__(self, config=None, render_mode=None, assets_dir=None):
        self.core = TrafficEnv(config, render_mode, assets_dir)
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(12,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        result = self.core.reset(seed=seed, options=options)
        if self.render_mode == "human":
            self.render()
        return result

    def step(self, action):
        result = self.core.step(action)
        if self.render_mode == "human":
            self.render()
        return result

    def render(self):
        return self.core.render()

    def close(self):
        self.core.close()
