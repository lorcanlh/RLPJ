"""Per-frame safety, efficiency, observability and shield-trigger metrics."""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import gymnasium as gym

from envs.kinematics import feature_ranges_from_env, front_occlusion_flags, own_front_state

OCCLUSION_KS = (5, 8, 10)


class MetricsWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, record_metrics: bool = True, record_occlusion: bool = True):
        super().__init__(env)
        self.record_metrics = bool(record_metrics)
        self.record_occlusion = bool(record_occlusion)
        self._last_obs = None
        self._pending_shield_trigger = False
        self._reset_counters()

    def _reset_counters(self):
        self.frames = 0
        self.cumulative_return = 0.0
        self.speed_sum = 0.0
        self.danger_frames = 0
        self.shield_trigger_frames = 0
        self.actual_lc = 0
        self.lc_commands = 0
        self.invalid_lc = 0
        self.min_front_gap = 60.0
        self.occlusion_counts: Dict[int, float] = {k: 0.0 for k in OCCLUSION_KS}
        self.occlusion_frames: Dict[int, int] = {k: 0 for k in OCCLUSION_KS}
        self.last_crashed = False
        self.last_terminated = False
        self.last_truncated = False

    def set_shield_trigger(self, triggered: bool):
        self._pending_shield_trigger = bool(triggered)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = np.asarray(obs, dtype=np.float32).copy()
        self._pending_shield_trigger = False
        self._reset_counters()
        return obs, info

    def _observe_step(self, action, obs, reward, terminated, truncated, info, front, occlusion_flags):
        self.last_crashed = bool(info.get("crashed", self.env.unwrapped.vehicle.crashed))
        self.last_terminated = bool(terminated)
        self.last_truncated = bool(truncated)
        if not self.record_metrics:
            return
        self.frames += 1
        self.cumulative_return += float(reward)
        self.speed_sum += float(info.get("ego_vx", 0.0))
        self.danger_frames += int(front["danger"])
        self.min_front_gap = min(self.min_front_gap, float(front["gap_capped"]))
        self.shield_trigger_frames += int(self._pending_shield_trigger)
        self.actual_lc += int(info.get("actual_lc", 0))
        self.lc_commands += int(info.get("lc_command", 0))
        self.invalid_lc += int(info.get("invalid_lc", 0))
        if self.record_occlusion and occlusion_flags is not None:
            for k, flag in occlusion_flags.items():
                if flag is None:
                    continue
                self.occlusion_frames[k] += 1
                self.occlusion_counts[k] += float(flag)

    def step(self, action):
        # Ground-truth road state must be read BEFORE stepping so that it aligns
        # with pre_obs; otherwise every occlusion check compares two time points.
        pre_obs = self._last_obs if self._last_obs is not None else np.zeros((1, 5), dtype=np.float32)
        front, occlusion_flags = None, None
        if self.record_metrics:
            ranges = feature_ranges_from_env(self.env)
            front = own_front_state(pre_obs, ranges)
            if self.record_occlusion:
                occlusion_flags = front_occlusion_flags(self.env, pre_obs, OCCLUSION_KS, feature_ranges=ranges)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._observe_step(action, obs, reward, terminated, truncated, info, front, occlusion_flags)
        self._last_obs = np.asarray(obs, dtype=np.float32).copy()
        self._pending_shield_trigger = False
        if self.record_metrics and (terminated or truncated):
            info["episode_metrics"] = self.get_episode_metrics()
        return obs, reward, terminated, truncated, info

    def _occlusion_rate(self, k: int) -> float:
        n = self.occlusion_frames.get(k, 0)
        return float(100.0 * self.occlusion_counts.get(k, 0.0) / n) if n else float("nan")

    def get_episode_metrics(self) -> Dict[str, float]:
        frames = max(self.frames, 1)
        rate = float(self.env.unwrapped.config.get("policy_frequency", 1.0))
        seconds = frames / rate
        crashed = self.last_crashed
        metrics = {
            "crash_rate_pct": 100.0 if crashed else 0.0,
            "full_survival_pct": 100.0 if (self.last_truncated and not crashed) else 0.0,
            "danger_ttc_pct": 100.0 * self.danger_frames / frames,
            "min_front_gap_m": float(self.min_front_gap),
            "mean_speed_ms": float(self.speed_sum / frames),
            "actual_lc_per_min": float(60.0 * self.actual_lc / max(seconds, 1e-6)),
            "invalid_lc_pct": float(100.0 * self.invalid_lc / max(self.lc_commands, 1)),
            "shield_trigger_pct": float(100.0 * self.shield_trigger_frames / frames),
            "front_occlusion_pct": self._occlusion_rate(8 if self.occlusion_frames.get(8, 0) else 5),
            "cumulative_return": float(self.cumulative_return),
            "episode_length": int(frames),
            "terminated": float(self.last_terminated),
            "truncated": float(self.last_truncated),
            "crashed": float(crashed),
            "lc_commands": int(self.lc_commands),
            "actual_lc": int(self.actual_lc),
        }
        for k in OCCLUSION_KS:
            metrics[f"front_occlusion_k{k}_pct"] = self._occlusion_rate(k)
        return metrics
