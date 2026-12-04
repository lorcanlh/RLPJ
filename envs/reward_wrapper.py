"""Decoupled reward and source-normalized reward compatibility wrapper."""
from __future__ import annotations

import numpy as np
import gymnasium as gym


class RewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        crash_penalty: float = 3.0,
        lc_penalty: float = 0.05,
        speed_weight: float = 1.0,
        right_lane_weight: float = 0.1,
        speed_range=(15.0, 30.0),
        mode: str = "decoupled",
    ):
        super().__init__(env)
        self.crash_penalty = float(crash_penalty)
        self.lc_penalty = float(lc_penalty)
        self.speed_weight = float(speed_weight)
        self.right_lane_weight = float(right_lane_weight)
        self.speed_range = tuple(map(float, speed_range))
        self.mode = mode
        self._previous_target_lane = None

    @staticmethod
    def _target_lane(env: gym.Env) -> int:
        return int(env.unwrapped.vehicle.target_lane_index[2])

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._previous_target_lane = self._target_lane(self.env)
        return obs, info

    def step(self, action):
        before = self._previous_target_lane
        if before is None:
            before = self._target_lane(self.env)
        obs, source_reward, terminated, truncated, info = self.env.step(action)
        after = self._target_lane(self.env)
        self._previous_target_lane = after

        act = int(action)
        lc_command = int(act in (0, 2))
        actual_lc = int(before != after)
        invalid_lc = int(lc_command and not actual_lc)
        vehicle = self.env.unwrapped.vehicle
        vx = float(vehicle.velocity[0])
        crashed = bool(vehicle.crashed)
        speed_term = float(np.clip((vx - self.speed_range[0]) / (self.speed_range[1] - self.speed_range[0]), 0.0, 1.0))
        lane_term = float(after / 3.0)
        decoupled_reward = (
            self.speed_weight * speed_term
            + self.right_lane_weight * lane_term
            - self.crash_penalty * float(crashed)
            - self.lc_penalty * float(actual_lc)
        )
        reward = float(source_reward) if self.mode == "source" else decoupled_reward
        info.update({
            "custom_reward": reward,
            "source_reward": float(source_reward),
            "decoupled_reward": float(decoupled_reward),
            "crashed": crashed,
            "ego_vx": vx,
            "actual_lc": actual_lc,
            "invalid_lc": invalid_lc,
            "lc_command": lc_command,
            "target_lane": after,
            "reward_mode": self.mode,
        })
        return obs, reward, terminated, truncated, info
