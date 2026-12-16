"""Complete the Nominal IQN curves and evaluate a speed-only intervention.

Run the calibration stage before the two evaluation stages. All three thresholds
are evaluated, even if their fitted probability is zero. The analyst can thus
inspect the entire operating curve without selecting points on the test sets.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from configs.exp_registry import SEEDS_HOLDOUT, SEEDS_TEST, SEEDS_TRAIN, SEEDS_VAL, training_reset_seed
from envs.kinematics import denormalize_observation
from scripts.evaluate import RESULTS, build_tasks, eval_id, load_eval_policy, run_eval_task
from scripts.policy_utils import rollout_episode

DEST = RESULTS / "tradeoff"
GROUP = "T3-iqn"
DDQN = {"ddqn": "T2-base", "ddqn_norm": "T1-norm"}
SEEDS = {"calibration": list(range(40000, 40100)), "test": SEEDS_TEST, "holdout": SEEDS_HOLDOUT}
THRESHOLDS = (17.5, 22.5, 27.5)  # midpoints of HighwayEnv's four target speeds
REFERENCE_ALPHA = 0.25
SPEED_MARGIN = 0.5  # m/s, descriptive tolerance for the absolute mean difference
KEYS = ["condition", "train_seed", "episode_seed"]


class SpeedGovernor:
    """One episode at a time. Change only IDLE or FASTER to SLOWER above theta."""

    def __init__(self, policy, threshold):
        self.policy = policy
        self.threshold = threshold
        self.overrides = 0

    def select_actions(self, obs, safe_mask, epsilon=0.0, alpha_eval=1.0):
        if len(obs) != 1 or alpha_eval != 1.0 or epsilon or not safe_mask.all():
            raise ValueError("This control requires a single greedy unmasked alpha=1 observation")
        actions, raw, q = self.policy.select_actions(obs, safe_mask, epsilon=epsilon, alpha_eval=alpha_eval)
        vx = float(denormalize_observation(obs[0, :1])[0, 3])
        if int(actions[0]) in (1, 3) and vx > self.threshold:
            actions = actions.copy()
            actions[0] = 4
            self.overrides += 1
        return actions, raw, q


def name(theta):
    return f"brake_{theta:g}" if theta is not None else "unmodified"


def conditions(split):
    for theta in THRESHOLDS:
        yield name(theta), 1.0, "no", theta
    if split == "calibration":
        yield name(None), 1.0, "no", None
        yield "target", REFERENCE_ALPHA, "no", None
    else:
        for mask in (["test_only"] if split == "test" else ["no", "test_only"]):
            for alpha in (0.5, 0.1):
                yield f"iqn_{mask}_{alpha:g}", alpha, mask, None


def validate_splits(manifest):
    used = set(SEEDS_VAL) | set(SEEDS_TEST) | set(SEEDS_HOLDOUT)
    for entry in manifest:
        count = entry["num_envs"]
        first = entry.get("initial_reset_seed", training_reset_seed(entry["seed"], count, legacy=True))
        used.update(range(first, first + count))
    if used.intersection(SEEDS["calibration"]):
        raise ValueError("Calibration seeds overlap a previous reset range")


def tasks(split):
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text())
    validate_splits(manifest)
    if split in DDQN:
        spec = dict(group_id=DDQN[split], eval_env="Nominal", alpha_eval=1.0, shield_mode="no",
                    eval_id=eval_id(DDQN[split], "Nominal", 1.0, "no"), experiments="Holdout")
        models = build_tasks([spec], manifest, [])
        for task in models:
            task["model_hash"] = hashlib.sha256(Path(task["checkpoint_path"]).read_bytes()).hexdigest()
            for start in range(0, len(SEEDS_HOLDOUT), 5):
                yield dict(task, episode_seeds=SEEDS_HOLDOUT[start:start + 5])
        return
    yield from iqn_tasks(split, manifest, SEEDS_TRAIN, SEEDS[split], list(conditions(split)))


def iqn_tasks(split, manifest, train_ids, road_ids, plan):
    models = build_tasks([dict(group_id=GROUP, eval_env="Nominal")], manifest, [])
    if sorted(t["train_seed"] for t in models) != list(train_ids):
        raise ValueError("Expected three validation-selected IQN policies")
    for task in models:
        task["model_hash"] = hashlib.sha256(Path(task["checkpoint_path"]).read_bytes()).hexdigest()
    for start in range(0, len(road_ids), 2):
        for condition, alpha, mask, theta in plan:
            for task in models:
                yield dict(task, split=split, episode_seeds=road_ids[start:start + 2], condition=condition,
                           alpha_eval=alpha, shield_mode=mask, threshold_ms=theta,
                           eval_id=eval_id(GROUP, "Nominal", alpha, mask) if theta is None else condition)


def run_batch(task):
    agent, env = load_eval_policy(task)
    rows = []
    try:
        for seed in task["episode_seeds"]:
            theta = task["threshold_ms"]
            policy = SpeedGovernor(agent, theta) if theta is not None else agent
            result = rollout_episode(policy, env, seed, alpha_eval=task["alpha_eval"],
                                     shield_mode=task["shield_mode"])
            info = {k: task[k] for k in ("split", "condition", "group_id", "eval_env", "alpha_eval",
                                         "shield_mode", "threshold_ms", "train_seed", "checkpoint_step")}
            rows.append(dict(**info, episode_seed=seed, overrides=policy.overrides if theta else 0,
                             **result["metrics"]))
    finally:
        env.close()
    return rows


def check_panel(data, split, *, train_ids=SEEDS_TRAIN, road_ids=None, plan=None):
    plan = list(conditions(split)) if plan is None else plan
    road_ids = SEEDS[split] if road_ids is None else road_ids
    expected = {(c, s, e) for c, *_ in plan for s in train_ids for e in road_ids}
    if len(data) != len(expected) or set(data[KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Missing, repeated or unexpected rows in {split}")
    if not data.split.eq(split).all() or not data.eval_env.eq("Nominal").all() or not data.group_id.eq(GROUP).all():
        raise ValueError(f"Mixed experiment in {split}")
    for c, a, mode, theta in plan:
        block = data[data.condition == c]
        if not block.alpha_eval.eq(a).all() or not block.shield_mode.eq(mode).all():
            raise ValueError(f"Wrong IQN setting for {c}")
        if theta is not None:
            if not block.threshold_ms.eq(theta).all() or not block.overrides.between(0, block.episode_length).all():
                raise ValueError(f"Invalid intervention for {c}")
        elif not block.threshold_ms.isna().all() or not block.overrides.eq(0).all():
            raise ValueError(f"Unexpected intervention for {c}")


def fit_by_speed(speeds, target):
    """Bracket by calibrated speed alone. Clip to an endpoint outside support."""
    ordered = sorted(speeds, key=lambda key: (speeds[key], key))
    low = max((k for k in ordered if speeds[k] <= target), key=speeds.get, default=ordered[0])
    high = min((k for k in ordered if speeds[k] >= target), key=speeds.get, default=ordered[-1])
    delta = speeds[high] - speeds[low]
    weight = (target - speeds[low]) / delta if delta > 0 else 0.0
    return dict(target_ms=target, candidates_ms=speeds, low=low, high=high,
                weight_high=weight, in_range=bool(speeds[low] <= target <= speeds[high]))


def calibrate(data):
    # The fit takes only these three fields. No episode outcomes other than speed.
    speeds = data[["train_seed", "condition", "mean_speed_ms"]].groupby(
        ["train_seed", "condition"]).mean().unstack("condition")["mean_speed_ms"]
    result = {}
    for seed in speeds.index:
        curve = speeds.loc[seed].to_dict()
        target = curve.pop("target")
        result[str(seed)] = fit_by_speed(curve, target)
    bounds = [int(data.episode_seed.min()), int(data.episode_seed.max())]
    return dict(target_alpha=REFERENCE_ALPHA, tolerance_ms=SPEED_MARGIN, calibration_ids=bounds, fits=result)


def collect(split, jobs, workers, resume):
    """Cache only completed batches, keyed by the full evaluation task and weight hash."""
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for task in jobs:
            key = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
            path = resume / f"{key}.json" if resume else None
            if path and path.is_file():
                rows.extend(json.loads(path.read_text()))
            else:
                pending[pool.submit(run_eval_task if split in DDQN else run_batch, task)] = path
        print(split, "resumed", len(rows), flush=True)
        for job in as_completed(pending):
            batch = job.result()
            path = pending[job]
            if path:
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(batch))
                temp.replace(path)
            rows.extend(batch)
            if len(rows) % 100 == 0:
                print(split, len(rows), flush=True)
    return rows


def run(split, workers, resume):
    if split in ("test", "holdout") and not (DEST / "calibration.json").exists():
        raise ValueError("Run --stage calibration first")
    rows = collect(split, tasks(split), workers, resume)
    if split in DDQN:
        data = pd.DataFrame(rows).sort_values(KEYS[1:])
        if list(zip(data.train_seed, data.episode_seed)) != [(s, k) for s in SEEDS_TRAIN for k in SEEDS_HOLDOUT]:
            raise ValueError("Missing or repeated Double DQN episodes")
        data.to_csv(DEST / f"{split}_holdout.csv", index=False)
        print(data.groupby("eval_id").agg({"crashed": "sum", "mean_speed_ms": "mean"}), flush=True)
        return
    data = pd.DataFrame(rows).sort_values(KEYS)
    check_panel(data, split)
    data.to_csv(DEST / f"{split}_episodes.csv", index=False)
    if split == "calibration":
        fit = calibrate(data)
        (DEST / "calibration.json").write_text(json.dumps(fit, indent=2) + "\n")
        print(json.dumps(fit["fits"], indent=2), flush=True)
    else:
        print(data.groupby("condition").agg({"crashed": "sum", "mean_speed_ms": "mean"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume-dir", type=Path, help="Empty directory for each new run or code revision")
    parser.add_argument("--stage", choices=["all", *SEEDS, *DDQN], default="all")
    args = parser.parse_args()
    if os.getenv("PJ_SPEED_AWARE_MASK") == "1":
        raise ValueError("Unset PJ_SPEED_AWARE_MASK to use the original test mask")
    DEST.mkdir(exist_ok=True, parents=True)
    if args.resume_dir:
        args.resume_dir.mkdir(exist_ok=True, parents=True)
    for split in [*SEEDS, *DDQN] if args.stage == "all" else [args.stage]:
        run(split, args.workers, args.resume_dir)


if __name__ == "__main__":
    main()
