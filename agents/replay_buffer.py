"""Replay buffer storing the next-state safety mask for masked TD targets."""
from __future__ import annotations

from typing import Dict
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape, seed: int = 0):
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)
        shape = (self.capacity,) + self.obs_shape
        self.obs = np.zeros(shape, dtype=np.float32)
        self.next_obs = np.zeros(shape, dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.truncated = np.zeros(self.capacity, dtype=np.float32)
        self.next_safe_mask = np.zeros((self.capacity, 5), dtype=bool)

    def add(self, obs, action, reward, next_obs, terminated, next_safe_mask, truncated=False):
        i = self.position
        self.obs[i] = np.asarray(obs, dtype=np.float32)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32)
        # Bootstrap strictly on terminated, never on truncated.
        self.terminated[i] = float(bool(terminated))
        self.truncated[i] = float(bool(truncated))
        self.next_safe_mask[i] = np.asarray(next_safe_mask, dtype=bool)
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
            "truncated": self.truncated[idx],
            "next_safe_mask": self.next_safe_mask[idx],
        }
