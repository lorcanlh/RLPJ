"""Gymnasium vector-environment terminal-transition extraction.

Gymnasium >= 1.0 defaults to NEXT_STEP autoresets. This project explicitly
uses SAME_STEP: on a terminal decision step, next_obs is the freshly reset
state, while the true terminal observation and its safe action mask live in
info["final_obs"] and info["final_info"]["safe_mask"].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from envs.kinematics import compute_safe_mask


def _at(info_obj: Any, key: str, index: int):
    """Read info[key][index] from batched or object-array final_info layouts."""
    if info_obj is None:
        return None
    if isinstance(info_obj, dict):
        arr = info_obj.get(key)
        if arr is None:
            return None
        try:
            return np.asarray(arr[index])
        except Exception:
            return None
    arr = np.asarray(info_obj, dtype=object)
    try:
        entry = arr[index]
    except Exception:
        return None
    if isinstance(entry, dict):
        return entry.get(key)
    return None


def get_final_observation(infos: dict, index: int):
    for key in ("final_obs", "final_observation"):
        if key in infos:
            value = infos[key]
            try:
                return np.asarray(value[index], dtype=np.float32)
            except Exception:
                return None
    return None


def get_final_safe_mask(infos: dict, index: int):
    for key in ("final_info", "final_observation_info"):
        if key in infos:
            value = _at(infos[key], "safe_mask", index)
            if value is not None:
                return np.asarray(value, dtype=bool).reshape(-1)[:5]
    return None


@dataclass
class ProcessedVectorStep:
    next_obs: np.ndarray
    current_obs: np.ndarray
    next_safe_mask: np.ndarray
    current_safe_mask: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid: np.ndarray
    autoreset_mode: str


class VectorTransitionProcessor:
    def __init__(self, num_envs: int, autoreset_mode: str = "SameStep"):
        self.num_envs = int(num_envs)
        self.autoreset_mode = str(autoreset_mode)
        self.pending_cross_episode = np.zeros(self.num_envs, dtype=bool)

    def process(
        self,
        next_obs: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        infos: dict,
    ) -> ProcessedVectorStep:
        # current_obs is what the vector env actually returned (the reset state
        # under SAME_STEP); next_obs is the replay-buffer transition target and
        # is replaced by final_obs at terminal steps.
        current_obs = np.asarray(next_obs, dtype=np.float32).copy()
        next_obs = current_obs.copy()
        terminated = np.asarray(terminated, dtype=bool).copy()
        truncated = np.asarray(truncated, dtype=bool).copy()
        done = terminated | truncated
        # In SAME_STEP this is the freshly reset state's mask and is the mask
        # for the NEXT action. final_info["safe_mask"] belongs to the terminal
        # transition and is used only for the masked TD target in replay.
        current_mask = np.asarray(infos.get("safe_mask"), dtype=bool)
        if current_mask.ndim == 1:
            current_mask = np.tile(current_mask, (self.num_envs, 1))
        next_mask = current_mask.copy()

        # A NEXT_STEP autoreset emits a zero-reward reset transition on the
        # following call. Such transitions must never enter the replay buffer.
        valid = ~self.pending_cross_episode.copy()
        new_pending = np.zeros(self.num_envs, dtype=bool)

        for i in range(self.num_envs):
            if done[i]:
                final_obs = get_final_observation(infos, i)
                final_mask = get_final_safe_mask(infos, i)
                if self.autoreset_mode.lower().startswith("same"):
                    if final_obs is not None:
                        next_obs[i] = final_obs
                    if final_mask is None:
                        final_mask = compute_safe_mask(next_obs[i])
                    next_mask[i] = final_mask
                elif self.autoreset_mode.lower().startswith("next"):
                    # next_obs is already the terminal state; the reset pseudo
                    # transition on the next call is marked invalid below.
                    new_pending[i] = True
                    if final_mask is not None:
                        next_mask[i] = final_mask
                elif final_obs is not None:
                    next_obs[i] = final_obs
                    next_mask[i] = final_mask if final_mask is not None else compute_safe_mask(final_obs)

        self.pending_cross_episode = new_pending if self.autoreset_mode.lower().startswith("next") else np.zeros(self.num_envs, dtype=bool)
        return ProcessedVectorStep(
            next_obs=next_obs,
            current_obs=current_obs,
            next_safe_mask=np.asarray(next_mask, dtype=bool),
            current_safe_mask=np.asarray(current_mask, dtype=bool),
            terminated=terminated,
            truncated=truncated,
            valid=valid,
            autoreset_mode=self.autoreset_mode,
        )
