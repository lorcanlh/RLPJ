"""A calibrated longitudinal intervention is independent of any test outcome."""
import numpy as np
import pandas as pd
import pytest

from scripts import evaluate_tradeoff as experiment
from scripts import analyze_tradeoff as analysis


class GreedyPolicy:
    def __init__(self, action):
        self.action = action

    def select_actions(self, obs, safe_mask, epsilon, alpha_eval):
        actions = np.array([self.action])
        return actions, actions, np.eye(5)[actions]


@pytest.mark.parametrize("raw,expected", [(0, 0), (1, 4), (2, 2), (3, 4), (4, 4)])
def test_intervention_changes_only_idle_and_faster(raw, expected):
    gov = experiment.SpeedGovernor(GreedyPolicy(raw), 22.5)
    obs = np.zeros((1, 8, 5), np.float32)
    obs[0, 0, 3] = 22.5 / 80
    mask = np.ones((1, 5), bool)
    assert gov.select_actions(obs, mask)[0][0] == raw  # strict "above"
    obs[0, 0, 3] = 25 / 80
    obs[0, 1:] = 0.85  # no neighbour enters the intervention
    action, original, q = gov.select_actions(obs, mask)
    assert action[0] == expected and original[0] == q.argmax() == raw
    assert gov.overrides == int(expected != raw)
    mask[0, 0] = False
    with pytest.raises(ValueError):
        gov.select_actions(obs, mask)


def test_matching_brackets_by_speed_and_clips_without_extrapolation():
    candidates = {"a": 23., "b": 19., "c": 21., "d": 25.}
    fit = experiment.fit_by_speed(candidates, 20.5)
    assert (fit["low"], fit["high"], fit["weight_high"]) == ("b", "c", 0.75)
    for v, nearest in [(10, "b"), (30, "d"), (21, "c")]:
        f = experiment.fit_by_speed(candidates, v)
        assert f["low"] == f["high"] == nearest
        assert f["weight_high"] == 0. and f["in_range"] == (v == 21)


def test_fixed_fit_and_refit_ignore_crash_labels():
    data = pd.DataFrame([dict(train_seed=s, episode_seed=r, condition=c, mean_speed_ms=v+s, crashed=0)
                         for s in range(3) for r in range(40000, 40100)
                         for c, v in zip(analysis.CANDIDATES + ["target"], (17., 22., 23., 24., 20.))])
    fit = experiment.calibrate(data)
    data["crashed"] = np.arange(len(data)) % 2
    assert experiment.calibrate(data) == fit
    weights = analysis.locked_weights(fit)
    np.testing.assert_allclose(weights, np.tile([0.4, 0.6, 0., 0.], (3, 1)))
    refit = analysis.resampled_weights(data)
    np.testing.assert_allclose(refit, np.broadcast_to(weights, refit.shape))


def test_average_over_policy_randomization_before_pairing():
    branches = {c: {k: np.full((3, 2), j % 2, float) for k in analysis.MEASURES}
                for j, c in enumerate(analysis.CANDIDATES)}
    controls = analysis.combine(branches, np.array([[1, 0, 0, 0], [.25, .75, 0, 0], [0, 1, 0, 0]]))
    np.testing.assert_allclose(controls["crashed"], [[0, 0], [.75, .75], [1, 1]])
    assert controls["crashed"].size == 6


def test_time_weighted_speed_and_rule_denominator():
    frame = pd.DataFrame(dict(episode_seed=[22, 21], mean_speed_ms=[30, 15], episode_length=[5, 40], crashed=[1, 0]))
    d = analysis.arrays(frame, [21, 22], rule=True)
    p = analysis.statistics_for_point("test", "rule", "", d)
    assert (p["n"], p["crashes"], p["mean_speed_ms"]) == (2, 1, 22.5)
    assert p["time_weighted_speed_ms"] == pytest.approx(750 / 45)
    assert p["est_distance_m"] == 375
    assert p["episode_speed_sd_ms"] == 7.5
    with pytest.raises(ValueError):
        analysis.arrays(frame, [21, 21], rule=True)


def test_mixed_speed_spread_includes_within_cell_variance():
    # All cells have conditional mean 20, but each physical trip runs at 15 or 25.
    branches = {}
    for j, key in enumerate(analysis.CANDIDATES):
        speed = 15. if j == 0 else 25.
        f = pd.DataFrame(dict(episode_seed=[20000], mean_speed_ms=[speed], episode_length=[40], crashed=[0]))
        branches[key] = analysis.arrays(f, [20000], rule=True)
    mixed = analysis.combine(branches, np.array([[.5, .5, 0, 0]]))
    point = analysis.statistics_for_point("test", "matched", "", mixed)
    assert point["mean_speed_ms"] == 20. and point["episode_speed_sd_ms"] == 5.
    assert point["crashes"] is None and point["n"] == 1


def test_disjoint_calibration_and_exact_new_episode_counts(monkeypatch):
    # A lightweight checkout contains the manifests but not the trained weights.
    monkeypatch.setattr("scripts.evaluate.artifact_path", lambda _: __file__)
    jobs = {split: list(experiment.tasks(split)) for split in [*experiment.SEEDS, *experiment.DDQN]}
    assert [sum(len(j["episode_seeds"]) for j in tasks) for tasks in jobs.values()] == [1500, 1500, 2100, 300, 300]
    assert not (set(experiment.SEEDS["calibration"]) & set(experiment.SEEDS_VAL +
                experiment.SEEDS_TEST + experiment.SEEDS_HOLDOUT))
