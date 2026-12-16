import inspect
import numpy as np
import torch

from agents.encoders import EgoAttentionEncoder
from agents.iqn_agent import build_agent
from configs.exp_registry import get_base_env_config
from envs.kinematics import DEFAULT_FEATURE_RANGES, compute_safe_mask, denormalize_observation
from highway_env.envs.highway_env import HighwayEnv, HighwayEnvFast
from highway_env.envs.common.observation import KinematicObservation
from highway_env.vehicle.controller import MDPVehicle
from scripts.audit_sources import reward_scaling_rows


def test_local_source_audit_claims():
    cfg = HighwayEnv.default_config()
    assert cfg["normalize_reward"] is True
    assert cfg["lane_change_reward"] == 0
    assert cfg["lanes_count"] == 4 and cfg["vehicles_count"] == 50
    assert cfg["simulation_frequency"] == 15 and cfg["policy_frequency"] == 1
    assert cfg["duration"] == 40
    assert np.allclose(MDPVehicle.DEFAULT_TARGET_SPEEDS, [20.0, 25.0, 30.0])
    signature = inspect.signature(KinematicObservation.__init__)
    assert signature.parameters["vehicles_count"].default == 5
    assert signature.parameters["see_behind"].default is False
    assert signature.parameters["order"].default == "sorted"
    assert "only check collision" in (HighwayEnvFast.__doc__ or "").lower()
    fast = HighwayEnvFast.default_config()
    assert fast["lanes_count"] == 3 and fast["vehicles_count"] == 20 and fast["simulation_frequency"] == 5


def test_e1a_reward_ranges_match_highway_env():
    """Check the exact installed reward implementation at both on-road endpoints."""
    scaling = reward_scaling_rows().set_index("collision_reward")
    assert set(scaling.index) == {-1, -3, -5}
    env = HighwayEnv(config={"vehicles_count": 0, "reward_speed_range": [15, 30]})
    try:
        env.reset(seed=0)
        vehicle = env.vehicle
        assert vehicle.on_road and not vehicle.crashed
        for penalty, row in scaling.iterrows():
            env.config["collision_reward"] = penalty
            vehicle.target_lane_index = (*vehicle.lane_index[:2], 0)
            vehicle.speed = 15.0
            low = env._reward(1)
            vehicle.target_lane_index = (*vehicle.lane_index[:2], 3)
            vehicle.speed = 30.0
            high = env._reward(1)
            assert high == 1.0
            np.testing.assert_allclose(
                [row.normalized_zero_speed_baseline, row.normalized_full_speed_baseline,
                 row.normalized_absolute_range],
                [low, high, high - low],
            )
    finally:
        env.close()
    relative = scaling.normalized_absolute_range / scaling.loc[-1, "normalized_absolute_range"]
    np.testing.assert_allclose(scaling.speed_plus_lane_dynamic_range, relative)
    np.testing.assert_allclose(scaling.compression_vs_crash_minus1 * relative, 1.0)
    np.testing.assert_allclose(scaling.decoupled_dynamic_range, 1.1)
    np.testing.assert_allclose(scaling.decoupled_relative_range, 1.0)


def test_base_config_and_denormalization():
    cfg = get_base_env_config("Nominal", k=8)
    assert cfg["observation"]["vehicles_count"] == 8
    assert cfg["observation"]["see_behind"] is True
    assert cfg["action"]["target_speeds"] == [15, 20, 25, 30]
    assert cfg["normalize_reward"] is False
    obs = np.zeros((8, 5), dtype=np.float32)
    obs[0, 0] = 1.0
    obs[0, 2] = 0.25  # y / 16 = 0.25 -> y = 4 m -> lane 1
    obs[1, 0] = 1.0
    obs[1, 1] = 0.1   # dx = 20 m
    obs[1, 2] = 0.0   # same lane
    obs[1, 3] = -0.125  # dvx = -10 m/s
    raw = denormalize_observation(obs, DEFAULT_FEATURE_RANGES)
    assert np.isclose(raw[0, 2], 4.0)
    assert np.isclose(raw[1, 1], 20.0)
    assert np.isclose(raw[1, 3], -10.0)
    mask = compute_safe_mask(obs, DEFAULT_FEATURE_RANGES)
    assert mask.shape == (5,) and mask.dtype == bool
    assert mask[4]  # SLOWER fallback always remains available


def test_ego_attention_is_permutation_invariant():
    torch.manual_seed(0)
    encoder = EgoAttentionEncoder(k=8).eval()
    obs = np.zeros((2, 8, 5), dtype=np.float32)
    obs[:, 0, 0] = 1.0
    obs[:, 1:6, 0] = 1.0
    obs[:, 1:, 1:] = torch.randn(2, 7, 4).numpy() * 0.1
    perm = np.array([0, 4, 2, 7, 1, 5, 3, 6])
    with torch.no_grad():
        a, wa = encoder(torch.as_tensor(obs), return_attention=True)
        b, wb = encoder(torch.as_tensor(obs[:, perm]), return_attention=True)
    assert torch.allclose(a, b, atol=1e-6)
    # obs[:, perm][j] is obs[perm[j]], so attention columns follow the same index map.
    assert torch.allclose(wa[:, :, perm], wb, atol=1e-6)


def test_iqn_deterministic_midpoint_grid_and_parameter_budget():
    torch.manual_seed(0)
    agent = build_agent("iqn", "mlp", 8, alpha_train=1.0, seed=0)
    obs = np.zeros((3, 8, 5), dtype=np.float32)
    obs[:, 0, 0] = 1.0
    q1 = agent.q_values(obs, alpha_eval=0.25)
    q2 = agent.q_values(obs, alpha_eval=0.25)
    q_mean = agent.q_values(obs, alpha_eval=1.0)
    assert q1.shape == q_mean.shape == (3, 5)
    assert np.allclose(q1, q2)
    assert agent.count_parameters() < 100_000
