"""Heuristic kinematic action mask and its Gymnasium info wrapper.

The mask is deliberately empirical: it uses a K-slot local observation,
subtracts vehicle length from longitudinal gaps, and keeps SLOWER available as
a fallback. It is not a formally verified safety shield.
"""
from __future__ import annotations

import gymnasium as gym

from envs.kinematics import (  # noqa: F401
    LANE_WIDTH,
    VEHICLE_LENGTH,
    compute_safe_mask,
    feature_ranges_from_env,
    own_front_state,
    parse_observation,
)


class SafetyMaskInfoWrapper(gym.Wrapper):
    """Attach the current-state safe action mask to info as a length-5 bool array."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.feature_ranges = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.feature_ranges = feature_ranges_from_env(self.env)
        info["safe_mask"] = compute_safe_mask(obs, self.feature_ranges)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.feature_ranges is None:
            self.feature_ranges = feature_ranges_from_env(self.env)
        info["safe_mask"] = compute_safe_mask(obs, self.feature_ranges)
        return obs, reward, terminated, truncated, info
