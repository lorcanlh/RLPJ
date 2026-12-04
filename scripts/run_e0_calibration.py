"""Checkpoint 1: source audit, E0 TTC baseline and K=5/8/10 occlusion."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd

from agents.rule_baseline import RuleBaseline
from configs.exp_registry import K_E0, SEEDS_TEST
from envs.kinematics import feature_ranges_from_env
from envs.make_env import make_env
from scripts.audit_sources import main as audit_main

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DENSITIES = ["Sparse", "Nominal", "Dense", "Ultra-Dense"]
CHUNK_SIZE = 20


def run_chunk(density: str, seeds: List[int]) -> List[dict]:
    env = make_env(density, k=K_E0, record_metrics=True, record_occlusion=True)
    rule = None
    rows = []
    for episode_seed in seeds:
        obs, info = env.reset(seed=int(episode_seed))
        if rule is None:
            rule = RuleBaseline(feature_ranges_from_env(env))
        done = False
        for _ in range(40):
            action = rule.select_action(obs, info["safe_mask"])
            env.set_shield_trigger(False)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                metrics = dict(info.get("episode_metrics", env.get_episode_metrics()))
                done = True
                break
        if not done:
            metrics = env.get_episode_metrics()
        rows.append({"experiment": "E0", "baseline": "TTC-rule", "density": density, "observation_k": K_E0, "see_behind": True, "episode_seed": int(episode_seed), "done": bool(done), **metrics})
    env.close()
    return rows


def _run_task(task):
    return run_chunk(*task)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    audit_main()
    tasks = []
    for density in DENSITIES:
        for start in range(0, len(SEEDS_TEST), CHUNK_SIZE):
            tasks.append((density, SEEDS_TEST[start:start + CHUNK_SIZE]))
    with ProcessPoolExecutor(max_workers=8) as pool:
        chunks = pool.map(_run_task, tasks)
        rows = [row for chunk in chunks for row in chunk]
    episodes = pd.DataFrame(rows)
    episodes.to_csv(RESULTS / "e0_calibration.csv", index=False)
    metric_cols = ["crash_rate_pct", "full_survival_pct", "danger_ttc_pct", "min_front_gap_m", "mean_speed_ms", "actual_lc_per_min", "invalid_lc_pct", "front_occlusion_pct", "cumulative_return", "episode_length"]
    summary = episodes.groupby("density")[metric_cols].agg(["mean", "std"]).round(4)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(RESULTS / "e0_summary.csv", index=False)
    occlusion_rows = []
    for density, group in episodes.groupby("density"):
        for k in (5, 8, 10):
            col = f"front_occlusion_k{k}_pct"
            values = group[col].dropna().to_numpy()
            occlusion_rows.append({"density": density, "prefix_k": k, "mean_front_occlusion_pct": float(values.mean()) if values.size else float("nan"), "std_front_occlusion_pct": float(values.std(ddof=1)) if values.size > 1 else float("nan"), "audited_episodes": int(values.size)})
    pd.DataFrame(occlusion_rows).to_csv(RESULTS / "e0_occlusion.csv", index=False)
    print(episodes.shape, summary.shape, "checkpoint1_e0_complete")


if __name__ == "__main__":
    main()
