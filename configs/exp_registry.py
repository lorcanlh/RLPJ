"""Locked environment configuration and experiment registry.

The values below were audited against highway-env 1.12.2 and gymnasium 1.4.0.
K denotes observation slots; M denotes the number of road vehicles.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

N_ACTIONS = 5
K_OBS = 8
K_E0 = 10
LANE_WIDTH = 4.0
VEHICLE_LENGTH = 5.0
VEHICLE_WIDTH = 2.0
MAX_SPEED = 40.0
N_TAU = 32

BASE_ENV_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": K_OBS,
        "features": ["presence", "x", "y", "vx", "vy"],
        "absolute": False,
        "normalize": True,
        "clip": True,
        "order": "sorted",
        "see_behind": True,
    },
    "action": {
        "type": "DiscreteMetaAction",
        "target_speeds": [15, 20, 25, 30],
    },
    "lanes_count": 4,
    "duration": 40,
    "simulation_frequency": 15,
    "policy_frequency": 1,
    "vehicles_count": 50,
    "vehicles_density": 1.0,
    "reward_speed_range": [15, 30],
    "normalize_reward": False,
    "collision_reward": -1.0,
    "offroad_terminal": False,
}

ENV_PRESETS = {
    "Sparse": {"vehicles_count": 25, "vehicles_density": 0.7, "p_brake": 0.0},
    "Nominal": {"vehicles_count": 50, "vehicles_density": 1.0, "p_brake": 0.0},
    "Dense": {"vehicles_count": 75, "vehicles_density": 1.5, "p_brake": 0.0},
    "Ultra-Dense": {"vehicles_count": 90, "vehicles_density": 1.8, "p_brake": 0.0},
    "DR": {
        "vehicles_count": 50,
        "vehicles_density": 1.0,
        "p_brake": 0.0,
        "domain_randomization": True,
        "dr_vehicle_counts": [25, 50, 75],
        "dr_density_range": [0.7, 1.5],
    },
    "Nominal-Stoch": {"vehicles_count": 50, "vehicles_density": 1.0, "p_brake": 0.08},
}

SEEDS_TRAIN = [0, 1, 2]
SEEDS_VAL = list(range(10000, 10020))
SEEDS_TEST = list(range(20000, 20100))
# Fixed before the replication. Never used for tuning or checkpoint selection.
SEEDS_HOLDOUT = list(range(30000, 30100))


def training_reset_seed(seed: int, num_envs: int, *, legacy: bool = False) -> int:
    """Gymnasium adds worker indices to this scalar on the initial reset."""
    if not 0 < num_envs <= 10000 or seed < 0:
        raise ValueError("Use a nonnegative training seed and 1 to 10000 workers")
    start = (0 if legacy else 1000000) + seed * 10000 + 1
    reserved = set(SEEDS_VAL + SEEDS_TEST + SEEDS_HOLDOUT)
    if not legacy and reserved.intersection(range(start, start + num_envs)):
        raise ValueError("Training resets collide with evaluation seeds")
    return start


TRAIN_HYPERPARAMS = {
    "total_timesteps": 30_000,
    "replay_capacity": 50_000,
    "learning_starts": 1_200,
    "batch_size": 64,
    "utd": 0.5,
    "polyak_rho": 0.005,
    "max_grad_norm": 10.0,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_steps": 12_000,
    "gamma": 0.90,
    "learning_rate": 5e-4,
    "checkpoint_every": 3_000,
    "alpha_eval_validation": 1.0,
    "alpha_eval_grid": [1.0, 0.5, 0.25, 0.1],
}


def _group(tier, algorithm, train_env, **kwargs):
    data = {
        "tier": tier,
        "algorithm": algorithm,
        "encoder": "mlp",
        "train_env": train_env,
        "val_env": train_env,
        "k": K_OBS,
        "alpha_train": 1.0,
        "crash_penalty": 3.0,
        "lc_penalty": 0.05,
        "speed_weight": 1.0,
        "right_lane_weight": 0.1,
        "reward_mode": "decoupled",
        "normalize_reward": False,
        "collision_reward": -1.0,
        "train_shield": False,
        "p_brake_override": None,
    }
    data.update(kwargs)
    return data


TRAIN_GROUPS = {
    "T2-base": _group("P0", "ddqn", "Nominal"),
    "T3-iqn": _group("P0", "iqn", "Nominal"),
    "T4-align": _group("P0", "iqn", "Nominal", alpha_train=0.25),
    "T6-shield": _group("P0", "iqn", "Nominal", train_shield=True),
    "T2-sweep-clc0": _group("P1", "ddqn", "Nominal", lc_penalty=0.0),
    "T2-sweep-crash1": _group("P1", "ddqn", "Nominal", crash_penalty=1.0),
    "T2-sweep-crash5": _group("P1", "ddqn", "Nominal", crash_penalty=5.0),
    "T3-stoch-ddqn": _group("P1", "ddqn", "Nominal-Stoch"),
    "T3-stoch-iqn": _group("P1", "iqn", "Nominal-Stoch"),
    "T5-dr": _group("P2", "iqn", "DR", val_env="Nominal"),
    "T7-attn": _group("P2", "iqn", "Nominal", encoder="ego_attention"),
    "T1-norm": _group(
        "P2",
        "ddqn",
        "Nominal",
        reward_mode="source",
        normalize_reward=True,
        collision_reward=-3.0,
    ),
}

TIER_GROUPS = {
    "P0": [g for g, c in TRAIN_GROUPS.items() if c["tier"] == "P0"],
    "P1": [g for g, c in TRAIN_GROUPS.items() if c["tier"] == "P1"],
    "P2": [g for g, c in TRAIN_GROUPS.items() if c["tier"] == "P2"],
}

# Only worker counts that divide 30,000 exactly are eligible; this preserves
# the specified total number of environment interactions without overshoot.
BENCHMARK_WORKER_GRID = [1, 2, 4, 8, 12, 16, 24, 30]


def get_base_env_config(preset: str = "Nominal", k: int = K_OBS) -> dict:
    cfg = deepcopy(BASE_ENV_CONFIG)
    preset_cfg = ENV_PRESETS[preset]
    cfg["observation"]["vehicles_count"] = int(k)
    cfg["vehicles_count"] = int(preset_cfg["vehicles_count"])
    cfg["vehicles_density"] = float(preset_cfg["vehicles_density"])
    return cfg


def benchmark_decision_path() -> Path:
    return Path(__file__).resolve().parents[1] / "results" / "benchmark_decision.json"


def get_num_envs(default: int = 8) -> int:
    path = benchmark_decision_path()
    if not path.exists():
        return default
    try:
        return int(json.loads(path.read_text(encoding="utf-8"))["parallel_envs"])
    except Exception:
        return default
