"""Fill the missing IQN evaluation cells without selecting or training new models.

Combine these five cells with eval_episodes.csv to compare both risk settings
across density, and both risk settings x both test masks on Nominal and Dense.
Uses the same evaluator, validation-selected checkpoints and 100 test resets.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from configs.exp_registry import SEEDS_TEST, SEEDS_TRAIN, SEEDS_VAL, SEEDS_HOLDOUT, training_reset_seed
from scripts.evaluate_matched_rule import episodes as rule_episodes
from scripts.evaluate import RESULTS, build_tasks, eval_id, run_eval_task

CELLS = (
    ("Ultra-Dense", "no"),
    ("Dense", "no"),
    ("Dense", "test_only"),
    ("Nominal", "test_only"),
    ("Sparse", "no"),
)


def tasks(holdout=False, mask_only=False):
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text())
    group = "T3-iqn"
    seeds = SEEDS_HOLDOUT if holdout else SEEDS_TEST
    if holdout:
        previous = set(SEEDS_TEST + SEEDS_VAL)
        for entry in manifest:
            n = entry["num_envs"]
            start = entry.get("initial_reset_seed", training_reset_seed(entry["seed"], n, legacy=True))
            previous.update(range(start, start + n))
        if previous.intersection(seeds):
            raise ValueError("Holdout overlaps a previous seed range")
        plan = [("Nominal", a, "test_only" if mask_only else "no") for a in (1.0, 0.25)]
    else:
        plan = [(env, 0.25, mode) for env, mode in CELLS]
    specs = [dict(eval_id=eval_id(group, env, alpha, mode),
                  experiments="Holdout" if holdout else "Transfer",
                  eval_env=env, group_id=group, alpha_eval=alpha, shield_mode=mode)
             for env, alpha, mode in plan]
    base_tasks = build_tasks(specs, manifest, seeds)
    if len(base_tasks) != len(plan) * len(SEEDS_TRAIN):
        raise ValueError("Missing a validation-selected T3-iqn checkpoint")
    for task in base_tasks:
        task["model_hash"] = hashlib.sha256(Path(task["checkpoint_path"]).read_bytes()).hexdigest()
    for start in range(0, len(seeds), 5):
        if holdout and not mask_only:
            yield dict(rule=True, episode_seeds=seeds[start:start + 5])
        for task in base_tasks:
            yield dict(task, episode_seeds=seeds[start:start + 5])


def run_batch(task):
    if task.get("rule"):
        return rule_episodes("Nominal", task["episode_seeds"])
    return run_eval_task(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume-dir", type=Path, help="Use an empty directory for each new experiment")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--holdout", action="store_true",
                        help="Replicate the primary comparison and K=8 rule on 100 new resets")
    target.add_argument("--holdout-mask", action="store_true",
                        help="Complete the test-mask comparison on the same 100 new resets")
    args = parser.parse_args()
    fresh = args.holdout or args.holdout_mask
    if os.getenv("PJ_SPEED_AWARE_MASK") == "1":
        raise ValueError("Unset PJ_SPEED_AWARE_MASK for the original fixed test mask")
    if args.resume_dir:
        args.resume_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for task in tasks(fresh, args.holdout_mask):
            key = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
            path = args.resume_dir / f"{key}.json" if args.resume_dir else None
            if path and path.is_file():
                rows.extend(json.loads(path.read_text()))
            else:
                jobs[pool.submit(run_batch, task)] = path
        print("resumed episodes", len(rows), flush=True)
        for job in as_completed(jobs):
            batch = job.result()
            path = jobs[job]
            if path:
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(batch))
                temp.replace(path)
            rows.extend(batch)
            if len(rows) % 100 == 0:
                print("episodes", len(rows), flush=True)
    if args.holdout:
        rule = pd.DataFrame([r for r in rows if "k" in r]).sort_values("episode_seed")
        if rule.episode_seed.tolist() != SEEDS_HOLDOUT or not (rule.k == 8).all():
            raise ValueError("Incomplete holdout rule")
        rule.to_csv(RESULTS / "controls/holdout_rule.csv", index=False)
        print(rule.groupby("scenario").agg({"crashed": "sum", "mean_speed_ms": "mean"}))
        rows = [r for r in rows if "eval_id" in r]
    data = pd.DataFrame(rows).sort_values(["eval_id", "train_seed", "episode_seed"])
    if data.eval_id.nunique() != (2 if fresh else len(CELLS)):
        raise ValueError("Incomplete conditions")
    for _, group in data.groupby("eval_id"):
        if list(zip(group.train_seed, group.episode_seed)) != [
            (s, k) for s in SEEDS_TRAIN for k in (SEEDS_HOLDOUT if fresh else SEEDS_TEST)
        ]:
            raise ValueError("Missing, repeated or unexpected episode seeds")
    output = "controls/risk_transfer_episodes.csv"
    if fresh:
        output = "controls/holdout_mask_episodes.csv" if args.holdout_mask else "controls/holdout_episodes.csv"
    data.to_csv(RESULTS / output, index=False)
    print(data.groupby("eval_id").agg({"crashed": "sum", "mean_speed_ms": "mean"}))


if __name__ == "__main__":
    main()
