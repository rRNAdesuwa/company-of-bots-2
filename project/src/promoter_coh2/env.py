from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .reward import RewardWeights, calculate_reward


class PromoterCOH2Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, grid_size: int = 64, scalar_size: int = 16, max_steps: int = 300, **_: object):
        self.grid_size, self.scalar_size, self.max_steps = grid_size, scalar_size, max_steps
        self.observation_space = spaces.Dict({
            "spatial": spaces.Box(0, 1, (10, grid_size, grid_size), np.float32),
            "scalars": spaces.Box(-1, 1, (scalar_size,), np.float32),
            "goal": spaces.Box(-1, 1, (8,), np.float32),
        })
        self.action_space = spaces.MultiDiscrete([8, grid_size, grid_size, 16])
        self.weights = RewardWeights()
        self.steps = 0

    def _observation(self):
        return {"spatial": np.zeros((10, self.grid_size, self.grid_size), np.float32),
                "scalars": self.np_random.uniform(-1, 1, self.scalar_size).astype(np.float32),
                "goal": np.zeros(8, np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); self.steps = 0
        return self._observation(), {"source": "mock"}

    def step(self, action):
        self.steps += 1
        terminated = self.steps >= self.max_steps
        events = {"captures": int(self.np_random.random() < .02), "won": terminated and bool(self.np_random.integers(2))}
        events["lost"] = terminated and not events["won"]
        reward, parts = calculate_reward(events, self.weights)
        return self._observation(), reward, terminated, False, {"reward_parts": parts}
