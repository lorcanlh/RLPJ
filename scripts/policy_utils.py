"""Shared deterministic policy rollout used by checkpoint selection and evaluation."""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np


def rollout_episode(
    agent,
    env,
    episode_seed: int,
    *,
    alpha_eval: float = 1.0,
    shield_mode: str = "no",
    collect_frames: bool = False,
    render_frame: bool = False,
) -> Dict:
    obs, info = env.reset(seed=int(episode_seed))
    frames = []
    metrics = None
    for step in range(40):
        state_mask = np.asarray(info.get("safe_mask", np.ones(5, bool)), dtype=bool)
        action_mask = np.ones(5, dtype=bool) if shield_mode == "no" else state_mask
        actions, raw_actions, q_values = agent.select_actions(
            obs[None],
            action_mask[None],
            epsilon=0.0,
            alpha_eval=float(alpha_eval),
        )
        executed = int(actions[0])
        raw = int(np.argmax(q_values[0]))
        triggered = shield_mode != "no" and executed != raw
        attention = None
        if collect_frames and agent.config.get("encoder") == "ego_attention":
            weights = agent.attention_weights(obs[None], alpha_eval=float(alpha_eval))
            attention = None if weights is None else weights[0].copy()
        env.set_shield_trigger(triggered)
        next_obs, reward, terminated, truncated, info = env.step(executed)
        if collect_frames:
            frame = {
                "step": step,
                "obs": np.asarray(obs, dtype=np.float32).copy(),
                "action": executed,
                "raw_action": raw,
                "q_values": q_values[0].copy(),
                "safe_mask": state_mask.copy(),
                "shield_triggered": bool(triggered),
                "stochastic_brake": bool(info.get("stochastic_brake", False)),
                "reward": float(reward),
                "attention": attention,
                "speed": float(info.get("ego_vx", 0.0)),
                "crashed": bool(info.get("crashed", False)),
            }
            if render_frame:
                frame["rgb"] = env.render()
            frames.append(frame)
        obs = next_obs
        if terminated or truncated:
            metrics = dict(info.get("episode_metrics", env.get_episode_metrics()))
            break
    if metrics is None:
        metrics = env.get_episode_metrics()
    return {"metrics": metrics, "frames": frames if collect_frames else None}
