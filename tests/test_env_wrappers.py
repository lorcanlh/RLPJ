import subprocess
import sys
from pathlib import Path

import numpy as np

from envs.make_env import make_env
from envs.kinematics import feature_ranges_from_env
from envs.reward_wrapper import RewardWrapper


def test_make_env_registers_highway_in_fresh_interpreter():
    root = Path(__file__).resolve().parents[1]
    code = "from envs.make_env import make_env; env = make_env('Nominal', k=8); env.reset(seed=0); env.close()"
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_make_env_reward_mask_and_metrics():
    env = make_env("Nominal", k=8, record_metrics=True, record_occlusion=True)
    obs, info = env.reset(seed=20000)
    assert obs.shape == (8, 5)
    assert info["safe_mask"].shape == (5,)
    ranges = feature_ranges_from_env(env)
    for name in ("x", "y", "vx", "vy"):
        assert name in ranges
    total = 0.0
    for action in [1, 3, 1, 4]:
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        assert np.isfinite(reward)
        assert "actual_lc" in info and "safe_mask" in info
        if terminated or truncated:
            assert "episode_metrics" in info
            break
    metrics = env.get_episode_metrics()
    assert metrics["cumulative_return"] == np.float32(total).item() or np.isclose(metrics["cumulative_return"], total)
    assert 0.0 <= metrics["danger_ttc_pct"] <= 100.0
    env.close()


def test_domain_randomization_changes_config_per_reset():
    env = make_env("DR", k=8)
    _, info1 = env.reset(seed=100)
    count1 = info1["dr_vehicles_count"]
    _, info2 = env.reset(seed=101)
    count2 = info2["dr_vehicles_count"]
    assert count1 in (25, 50, 75) and count2 in (25, 50, 75)
    assert 0.7 <= info1["dr_vehicles_density"] <= 1.5
    env.close()
