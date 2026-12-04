"""TTC rule baseline sharing the kinematic primitives with the action mask."""
from __future__ import annotations

import numpy as np

from envs.kinematics import compute_safe_mask, parse_observation


class RuleBaseline:
    """Fixed-priority highway lane-change heuristic.

    It uses the same denormalized gaps and TTC values as the action mask, but
    outputs one action instead of constraining the learned value ordering.
    """

    def __init__(self, feature_ranges=None):
        self.feature_ranges = feature_ranges

    def select_action(self, obs, safe_mask=None) -> int:
        state = parse_observation(obs, self.feature_ranges)
        mask = compute_safe_mask(obs, self.feature_ranges) if safe_mask is None else np.asarray(safe_mask, dtype=bool)
        ego_lane = state["ego_lane"]
        own = state["lanes"][ego_lane]["front"]
        front_gap = 60.0 if own is None else float(own["gap"])
        front_ttc = np.inf if own is None else float(own["ttc"])

        if front_gap < 30.0 or front_ttc < 3.0:
            candidates = []
            for action, lane in ((0, ego_lane - 1), (2, ego_lane + 1)):
                if not (0 <= lane < 4) or not mask[action]:
                    continue
                neighbor = state["lanes"][lane]["front"]
                neighbor_gap = 60.0 if neighbor is None else float(neighbor["gap"])
                if neighbor_gap > front_gap + 10.0:
                    candidates.append((neighbor_gap, action))
            if candidates:
                return int(max(candidates)[1])
            if front_gap < 18.0 or front_ttc < 2.5:
                return 4
            return 1

        if float(state["ego_vx"]) < 29.0 and mask[3]:
            return 3
        return 1
