"""Denormalization, TTC, front-vehicle occlusion and action-mask primitives.

All rule-based components read only the normalized Kinematics observation,
except front_occlusion_flags(), which intentionally uses the underlying road
state as ground truth for the E0 observability diagnosis.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Sequence
import numpy as np

FEATURE_NAMES = ("presence", "x", "y", "vx", "vy")
LANE_WIDTH = 4.0
N_LANES = 4
VEHICLE_LENGTH = 5.0
MAX_SPEED = 40.0
EPS = 1e-3

DEFAULT_FEATURE_RANGES = {
    "x": [-5.0 * MAX_SPEED, 5.0 * MAX_SPEED],
    "y": [-LANE_WIDTH * N_LANES, LANE_WIDTH * N_LANES],
    "vx": [-2.0 * MAX_SPEED, 2.0 * MAX_SPEED],
    "vy": [-2.0 * MAX_SPEED, 2.0 * MAX_SPEED],
}


def feature_ranges_from_env(env) -> Dict[str, Sequence[float]]:
    base = env.unwrapped
    observer = getattr(base, "observation_type", None)
    ranges = getattr(observer, "features_range", None)
    if ranges:
        return {k: [float(v[0]), float(v[1])] for k, v in ranges.items()}
    lanes = int(base.config.get("lanes_count", N_LANES))
    return {
        "x": [-5.0 * MAX_SPEED, 5.0 * MAX_SPEED],
        "y": [-LANE_WIDTH * lanes, LANE_WIDTH * lanes],
        "vx": [-2.0 * MAX_SPEED, 2.0 * MAX_SPEED],
        "vy": [-2.0 * MAX_SPEED, 2.0 * MAX_SPEED],
    }


def denormalize_observation(obs, feature_ranges=None) -> np.ndarray:
    """Map [-1, 1] kinematics features back to SI units.

    presence is not part of features_range in highway-env and stays as 0/1.
    """
    arr = np.asarray(obs, dtype=np.float32).copy()
    ranges = DEFAULT_FEATURE_RANGES if feature_ranges is None else feature_ranges
    for idx, name in enumerate(FEATURE_NAMES[1:], start=1):
        if name not in ranges:
            continue
        lo, hi = float(ranges[name][0]), float(ranges[name][1])
        arr[:, idx] = (arr[:, idx] + 1.0) * 0.5 * (hi - lo) + lo
    return arr


def ego_lane_from_observation(obs, feature_ranges=None) -> int:
    raw = denormalize_observation(np.asarray(obs)[:1], feature_ranges)
    return int(np.clip(np.round(raw[0, 2] / LANE_WIDTH), 0, N_LANES - 1))


def parse_observation(obs, feature_ranges=None) -> dict:
    """Return ego state plus per-lane nearest front/rear kinematic summaries."""
    raw = denormalize_observation(obs, feature_ranges)
    ego_y = float(raw[0, 2])
    ego_vx = float(raw[0, 3])
    ego_lane = int(np.clip(np.round(ego_y / LANE_WIDTH), 0, N_LANES - 1))
    vehicles = []
    for i in range(1, raw.shape[0]):
        if raw[i, 0] <= 0.5:
            continue
        dx, dy, dvx, dvy = [float(raw[i, j]) for j in range(1, 5)]
        lane = int(np.clip(np.round((ego_y + dy) / LANE_WIDTH), 0, N_LANES - 1))
        gap = max(abs(dx) - VEHICLE_LENGTH, 0.0)
        vehicles.append({
            "row": i,
            "lane": lane,
            "dx": dx,
            "dy": dy,
            "dvx": dvx,
            "dvy": dvy,
            "gap": gap,
        })
    lanes: Dict[int, dict] = {}
    for lane in range(N_LANES):
        front, rear = None, None
        for v in vehicles:
            if v["lane"] != lane:
                continue
            if v["dx"] > 0:
                ttc = v["gap"] / max(-v["dvx"], EPS)
                item = {**v, "ttc": float(ttc)}
                if front is None or item["gap"] < front["gap"]:
                    front = item
            elif v["dx"] < 0:
                closing = max(v["dvx"], EPS)
                ttc = v["gap"] / closing
                item = {**v, "ttc": float(ttc)}
                if rear is None or item["gap"] < rear["gap"]:
                    rear = item
        lanes[lane] = {"front": front, "rear": rear}
    return {
        "raw": raw,
        "ego_y": ego_y,
        "ego_vx": ego_vx,
        "ego_lane": ego_lane,
        "vehicles": vehicles,
        "lanes": lanes,
    }


def own_front_state(obs, feature_ranges=None) -> dict:
    state = parse_observation(obs, feature_ranges)
    front = state["lanes"][state["ego_lane"]]["front"]
    if front is None:
        return {"present": False, "gap": 60.0, "gap_capped": 60.0, "ttc": np.inf, "danger": False}
    gap = float(front["gap"])
    ttc = float(front["ttc"])
    return {
        "present": True,
        "gap": gap,
        "gap_capped": min(gap, 60.0),
        "ttc": ttc,
        "danger": bool(ttc < 1.5),
    }


def _compute_speed_aware_mask(obs, feature_ranges=None) -> np.ndarray:
    """速度/接近速度相关阈值的掩码，仅由 PJ_SPEED_AWARE_MASK=1 启用。

    d = 12 + closing^2/(2*6) + max(0, v-20)*0.4，TTC 下限随 d/v 提高；
    自车道的加速/保持阈值按同一增量放大。默认训练与评估不走这里。
    """
    state = parse_observation(obs, feature_ranges)
    ego_lane = state["ego_lane"]
    v = float(state["ego_vx"])
    mask = np.ones(5, dtype=bool)
    for action, target_lane in ((0, ego_lane - 1), (2, ego_lane + 1)):
        if not (0 <= target_lane < N_LANES):
            mask[action] = False
            continue
        front = state["lanes"][target_lane]["front"]
        rear = state["lanes"][target_lane]["rear"]
        d_front, ttc_front = 12.0, 2.0
        if front is not None:
            closing = max(0.0, -float(front["dvx"]))
            d_front += closing * closing / (2 * 6.0) + max(0.0, v - 20.0) * 0.4
            ttc_front = max(2.0, d_front / max(v, 1.0))
        front_safe = front is None or (front["gap"] > d_front and front["ttc"] > ttc_front)
        rear_safe = rear is None or (
            rear["gap"] > 8.0 and (rear["dvx"] <= 0.0 or rear["ttc"] > 2.0)
        )
        if not (front_safe and rear_safe):
            mask[action] = False
    own = state["lanes"][ego_lane]["front"]
    if own is not None:
        d_own = 15.0
        closing = max(0.0, -float(own["dvx"]))
        d_own += closing * closing / (2 * 6.0) + max(0.0, v - 20.0) * 0.4
        if own["gap"] < d_own or own["ttc"] < 2.0:
            mask[3] = False
        if own["gap"] < d_own * 0.67 or own["ttc"] < 1.3:
            mask[1] = False
    mask[4] = True
    return mask


def compute_safe_mask(obs, feature_ranges=None) -> np.ndarray:
    """Five-dimensional heuristic kinematic action mask.

    Actions: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER.
    This is an empirical mask, not a formally verified shield.
    Setting PJ_SPEED_AWARE_MASK=1 switches to the speed-aware variant for
    the isolated retraining experiment; all existing runs keep the fixed rule.
    """
    if os.environ.get("PJ_SPEED_AWARE_MASK") == "1":
        return _compute_speed_aware_mask(obs, feature_ranges)
    state = parse_observation(obs, feature_ranges)
    ego_lane = state["ego_lane"]
    mask = np.ones(5, dtype=bool)

    for action, target_lane in ((0, ego_lane - 1), (2, ego_lane + 1)):
        if not (0 <= target_lane < N_LANES):
            mask[action] = False
            continue
        front = state["lanes"][target_lane]["front"]
        rear = state["lanes"][target_lane]["rear"]
        front_safe = front is None or (front["gap"] > 12.0 and front["ttc"] > 2.0)
        rear_safe = rear is None or (
            rear["gap"] > 8.0 and (rear["dvx"] <= 0.0 or rear["ttc"] > 2.0)
        )
        if not (front_safe and rear_safe):
            mask[action] = False

    own = state["lanes"][ego_lane]["front"]
    if own is not None:
        if own["gap"] < 15.0 or own["ttc"] < 2.0:
            mask[3] = False
        if own["gap"] < 10.0 or own["ttc"] < 1.3:
            mask[1] = False

    mask[4] = True
    if not np.any(mask):
        mask[4] = True
    return mask


def front_occlusion_flags(
    env,
    obs,
    k_values: Iterable[int] = (5, 8, 10),
    max_distance: float = 60.0,
    tolerance: float = 2.0,
    feature_ranges=None,
) -> Dict[int, Optional[float]]:
    """Check whether the true nearest front vehicle appears in each prefix.

    Returns 1.0 for occluded, 0.0 for observed and None when no true front
    vehicle exists within the audit distance. The ground-truth scan is used
    only for diagnosis; the evaluated policy never sees it.
    """
    base = env.unwrapped
    ego = base.vehicle
    ego_lane = int(ego.lane_index[2])
    candidates = []
    for vehicle in base.road.vehicles:
        if vehicle is ego:
            continue
        if int(vehicle.lane_index[2]) != ego_lane:
            continue
        dx = float(vehicle.position[0] - ego.position[0])
        if 0.0 < dx <= max_distance:
            candidates.append((dx, vehicle.position[1] - ego.position[1], vehicle))
    result: Dict[int, Optional[float]] = {int(k): None for k in k_values}
    if not candidates:
        return result
    dx_true, dy_true, _ = min(candidates, key=lambda x: x[0])
    raw = denormalize_observation(obs, feature_ranges)
    for k in k_values:
        k = int(k)
        prefix = raw[:k]
        observed = False
        for row in prefix[1:]:
            if row[0] <= 0.5:
                continue
            if abs(row[1] - dx_true) <= tolerance and abs(row[2] - dy_true) <= tolerance:
                observed = True
                break
        result[k] = 0.0 if observed else 1.0
    return result
