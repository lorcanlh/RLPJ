"""Evaluate the fixed TTC policy with the same observation budget as IQN.

Run from pj with PYTHONPATH=.  No learning or checkpoint selection is involved.
Each rule episode is evaluated once, not once per training seed.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd
from agents.rule_baseline import RuleBaseline
from configs.exp_registry import K_OBS, SEEDS_TEST
from envs.kinematics import feature_ranges_from_env
from envs.make_env import make_env

RESULTS = Path(__file__).resolve().parents[1] / "results"
SCENARIOS = ("Nominal", "Dense", "Sparse", "Ultra-Dense", "Nominal-Stoch")


def episodes(scenario, seeds, k=K_OBS):
    env = make_env(scenario, k=k, record_metrics=True, record_occlusion=False)
    rows = []
    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            rule = RuleBaseline(feature_ranges_from_env(env))
            for _ in range(40):
                assert obs.shape == (k, 5)
                action = rule.select_action(obs, info["safe_mask"])
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    metrics = info["episode_metrics"]
                    rows.append(dict(scenario=scenario, episode_seed=seed, k=k,
                                     **{key: metrics[key] for key in (
                                         "crashed", "mean_speed_ms", "episode_length",
                                         "actual_lc", "invalid_lc_pct", "danger_ttc_pct")}))
                    break
            else:
                raise RuntimeError(f"Missing episode end for {scenario}, {seed}")
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume-dir", type=Path, help="Cache completed batches for this run")
    args = parser.parse_args()
    if args.resume_dir:
        args.resume_dir.mkdir(exist_ok=True, parents=True)
    if os.getenv("PJ_SPEED_AWARE_MASK") == "1":
        raise ValueError("This control requires the fixed rule, unset PJ_SPEED_AWARE_MASK")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for i in range(0, len(SEEDS_TEST), 5):
            for name in SCENARIOS:
                cache = args.resume_dir / f"{name}-{i}.json" if args.resume_dir else None
                if cache and cache.is_file():
                    rows.extend(json.loads(cache.read_text()))
                else:
                    jobs[pool.submit(episodes, name, SEEDS_TEST[i:i+5])] = cache
        print("resumed episodes", len(rows), flush=True)
        for job in as_completed(jobs):
            batch = job.result()
            cache = jobs[job]
            if cache:
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(batch))
                temp.replace(cache)
            rows.extend(batch)
            if len(rows) % 50 == 0:
                print("episodes", len(rows), flush=True)
    data = pd.DataFrame(rows).sort_values(["scenario", "episode_seed"])
    for scenario in SCENARIOS:
        assert data[data.scenario == scenario].episode_seed.tolist() == list(SEEDS_TEST)
    data.to_csv(RESULTS / "controls/matched_rule_episodes.csv", index=False)
    print(data.groupby("scenario").agg({"crashed": "sum", "mean_speed_ms": "mean"}))


if __name__ == "__main__":
    main()
