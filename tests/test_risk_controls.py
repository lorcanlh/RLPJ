"""Regression tests for the reset split, paired metrics and slide data."""
import numpy as np
import pandas as pd
import pytest

from configs.exp_registry import (
    SEEDS_TEST, SEEDS_TRAIN, SEEDS_VAL, SEEDS_HOLDOUT, training_reset_seed,
)
from scripts.analyze_risk_controls import (
    decision_rows, ensure_same_model, interval, matrix, panel, point_set, seed_audit, rule_frame,
)
from scripts.replay_pair import recorded_pair, verify


def test_default_vector_seeds_disjoint_and_legacy_overlap_reproducible():
    for workers in (8, 30):
        seen = set(SEEDS_VAL + SEEDS_TEST + SEEDS_HOLDOUT)
        for seed in SEEDS_TRAIN:
            start = training_reset_seed(seed, workers)
            block = set(range(start, start + workers))
            assert seen.isdisjoint(block)
            seen.update(block)
    legacy = seed_audit([dict(group_id="T3-iqn", num_envs=8, seed=s) for s in SEEDS_TRAIN])
    assert legacy[1]["validation_overlap"] == list(range(10001, 10009))
    assert legacy[2]["test_overlap"] == list(range(20001, 20009))
    assert not any(row["holdout_overlap"] for row in legacy)


def paired_fixture():
    return pd.DataFrame([dict(group_id="T3-iqn", train_env="Nominal", eval_env="Nominal",
                              train_seed=i, episode_seed=s, alpha_train=1., alpha_eval=a,
                              shield_mode="no", crashed=float(s == 20000 and a == 1.0),
                              episode_length=40, mean_speed_ms=20.0, checkpoint_step=30000)
                         for i in SEEDS_TRAIN for s in SEEDS_TEST for a in (0.25, 1.0)])


def test_missing_duplicate_changed_model_or_wrong_rule_budget():
    df = paired_fixture()
    with pytest.raises(ValueError):
        panel(df.iloc[:-1], SEEDS_TEST)
    with pytest.raises(ValueError):
        panel(pd.concat([df, df.tail(1)]), SEEDS_TEST)
    a, b = panel(df, SEEDS_TEST), panel(df, SEEDS_TEST, alpha=0.25)
    b.loc[(1, 20023), "checkpoint_step"] = 24000
    with pytest.raises(ValueError):
        ensure_same_model(a, b)
    rule = pd.DataFrame([dict(scenario="Nominal", episode_seed=s, k=10,
                              crashed=0.0, mean_speed_ms=20) for s in SEEDS_TEST])
    with pytest.raises(ValueError):
        rule_frame(rule, "Nominal", SEEDS_TEST)


def test_pairing_after_shuffle_and_final_second_collision_sign():
    df = paired_fixture().sample(frac=1, random_state=12)
    a, b = panel(df, SEEDS_TEST), panel(df, SEEDS_TEST, alpha=0.25)
    dots = point_set(a, b)
    assert dots["times"][0][0::100] == [-40, -40, -40]
    assert dots["times"][1] == [40] * 300
    assert dots["stats"]["prevented"] == 3
    assert dots["stats"]["added"] == 0
    assert dots["stats"]["delta_pp"] == -1
    assert matrix(a).shape == (3, 100)
    np.testing.assert_array_equal(interval(matrix(b)), [0, 0])


def test_first_decisions_rejoin_by_seed_and_reject_impossible_times():
    data = paired_fixture()
    left, right = panel(data, SEEDS_TEST), panel(data, SEEDS_TEST, alpha=0.25)
    records = left[["checkpoint_step"]].reset_index()
    records[["step", "mean_action", "tail_action"]] = [1, 3, 4]
    records.loc[1, ["step", "mean_action", "tail_action"]] = [0, -1, -1]
    assert decision_rows(records.sample(frac=1, random_state=9), left, right)[:2] == [
        [1, 3, 4], [0, -1, -1]]
    for bad in ([41, 3, 4], [1, 3, 3], [1, -1, 4], [0, -1, -1]):
        records.loc[0, ["step", "mean_action", "tail_action"]] = bad
        with pytest.raises(ValueError):
            decision_rows(records, left, right)


def test_classroom_example_and_counterexample_are_different_paired_outcomes():
    for train, start, expected in ((0, 20002, (6, 40)), (1, 20016, (40, 9)), (0, 30003, (19, 40))):
        rows = recorded_pair(train, start)
        assert tuple(int(rows[a]["episode_length"]) for a in (1.0, 0.25)) == expected
        verify(rows[1.0], rows[1.0])
        with pytest.raises(ValueError, match="crashed"):
            verify(rows[1.0], rows[0.25])
    with pytest.raises(ValueError):
        recorded_pair(0, 29999)
