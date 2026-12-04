"""Highway-v0 environment factory with calibrated wrappers and DR/braking."""
from __future__ import annotations

from functools import partial
from typing import Optional
import gymnasium as gym
import highway_env  # noqa: F401  Registers highway-v0 when imported in a fresh process.
from gymnasium.utils import seeding
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

from configs.exp_registry import ENV_PRESETS, get_base_env_config
from envs.metrics_wrapper import MetricsWrapper
from envs.reward_wrapper import RewardWrapper
from envs.safety_shield import SafetyMaskInfoWrapper


class DomainRandomizationWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, counts=(25, 50, 75), density_range=(0.7, 1.5)):
        super().__init__(env)
        self.counts = tuple(int(x) for x in counts)
        self.density_range = tuple(map(float, density_range))
        self._rng = None

    def _seed_rng(self, seed):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)

    def reset(self, *, seed=None, options=None):
        self._seed_rng(seed)
        count = int(self._rng.choice(self.counts))
        density = float(self._rng.uniform(*self.density_range))
        base = self.env.unwrapped
        base.config["vehicles_count"] = count
        base.config["vehicles_density"] = density
        obs, info = self.env.reset(seed=seed, options=options)
        info["dr_vehicles_count"] = count
        info["dr_vehicles_density"] = density
        return obs, info


class StochasticBrakeWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, p_brake: float = 0.0, speed_drop: float = 5.0, front_range: float = 40.0):
        super().__init__(env)
        self.p_brake = float(p_brake)
        self.speed_drop = float(speed_drop)
        self.front_range = float(front_range)
        self._rng = None

    def _seed_rng(self, seed):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)

    def reset(self, *, seed=None, options=None):
        self._seed_rng(seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        braked = None
        old_speed = None
        if self.p_brake > 0.0 and self._rng is not None and float(self._rng.random()) < self.p_brake:
            base = self.env.unwrapped
            ego = base.vehicle
            candidates = []
            for vehicle in base.road.vehicles:
                if vehicle is ego or not hasattr(vehicle, "target_speed"):
                    continue
                dx = float(vehicle.position[0] - ego.position[0])
                dy = float(vehicle.position[1] - ego.position[1])
                if 0.0 < dx < self.front_range and abs(dy) < 8.0:
                    candidates.append((dx, vehicle))
            if candidates:
                _, target = min(candidates, key=lambda x: x[0])
                old_speed = float(target.target_speed)
                target.target_speed = max(0.0, old_speed - self.speed_drop)
                braked = target
        obs, reward, terminated, truncated, info = self.env.step(action)
        if braked is not None and old_speed is not None:
            braked.target_speed = old_speed
        info["stochastic_brake"] = bool(braked is not None)
        return obs, reward, terminated, truncated, info


def make_env(
    preset: str = "Nominal",
    *,
    k: int = 8,
    crash_penalty: float = 3.0,
    lc_penalty: float = 0.05,
    reward_mode: str = "decoupled",
    normalize_reward: bool = False,
    collision_reward: float = -1.0,
    p_brake_override: Optional[float] = None,
    record_metrics: bool = False,
    record_occlusion: bool = False,
    render_mode: Optional[str] = None,
    rank: int = 0,
) -> gym.Env:
    if preset not in ENV_PRESETS:
        raise KeyError(f"Unknown environment preset: {preset}")
    cfg = get_base_env_config(preset, k=k)
    cfg["normalize_reward"] = bool(normalize_reward)
    cfg["collision_reward"] = float(collision_reward)
    if render_mode is not None:
        cfg["offscreen_rendering"] = True
    preset_cfg = ENV_PRESETS[preset]
    p_brake = float(preset_cfg.get("p_brake", 0.0)) if p_brake_override is None else float(p_brake_override)
    env = gym.make("highway-v0", config=cfg, render_mode=render_mode, disable_env_checker=True)

    if preset_cfg.get("domain_randomization", False):
        env = DomainRandomizationWrapper(
            env,
            counts=preset_cfg["dr_vehicle_counts"],
            density_range=preset_cfg["dr_density_range"],
        )
    env = StochasticBrakeWrapper(env, p_brake=p_brake)
    env = RewardWrapper(
        env,
        crash_penalty=crash_penalty,
        lc_penalty=lc_penalty,
        speed_range=tuple(cfg["reward_speed_range"]),
        mode=reward_mode,
    )
    env = SafetyMaskInfoWrapper(env)
    env = MetricsWrapper(env, record_metrics=record_metrics, record_occlusion=record_occlusion)
    return env


def make_async_vector_env(
    num_envs: int,
    *,
    preset: str = "Nominal",
    context: str = "fork",
    **env_kwargs,
) -> AsyncVectorEnv:
    """Create the explicitly SAME_STEP vector environment used by training."""
    env_fns = [partial(make_env, preset=preset, rank=i, **env_kwargs) for i in range(int(num_envs))]
    return AsyncVectorEnv(
        env_fns,
        context=context,
        shared_memory=True,
        copy=True,
        daemon=True,
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
