"""Ten-minute real throughput benchmark on calibrated highway-v0."""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import psutil

from configs.exp_registry import BENCHMARK_WORKER_GRID
from envs.make_env import make_async_vector_env

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOTAL_SECONDS = 600.0
GRID_SECONDS = 60.0


def measure(num_envs: int, seconds: float, seed: int) -> dict:
    vec = make_async_vector_env(num_envs, preset="Nominal", k=8, record_metrics=False, record_occlusion=False)
    rng = np.random.default_rng(seed)
    try:
        vec.reset(seed=seed)
        vec.step(rng.integers(0, 5, size=num_envs, dtype=np.int64))
        start = time.perf_counter()
        steps = 0
        while time.perf_counter() - start < seconds:
            actions = rng.integers(0, 5, size=num_envs, dtype=np.int64)
            vec.step(actions)
            steps += int(num_envs)
        elapsed = time.perf_counter() - start
        return {"workers": int(num_envs), "seconds": float(elapsed), "env_steps": int(steps), "steps_per_second": float(steps / elapsed), "steps_per_worker_per_second": float(steps / elapsed / num_envs)}
    finally:
        vec.close()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    script_start = time.perf_counter()
    rows = []
    for i, workers in enumerate(BENCHMARK_WORKER_GRID):
        row = measure(workers, GRID_SECONDS, seed=9000 + i)
        row["phase"] = "worker_grid"
        rows.append(row)
        print(json.dumps(row), flush=True)
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["steps_per_second"].idxmax()].to_dict()
    chosen = int(best["workers"])
    cpu_count = int(psutil.cpu_count(logical=True) or os.cpu_count() or 1)
    remaining = max(90.0, TOTAL_SECONDS - (time.perf_counter() - script_start))
    final = measure(chosen, remaining, seed=9999)
    final["phase"] = "chosen_worker_validation"
    rows.append(final)
    print(json.dumps(final), flush=True)
    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(RESULTS / "benchmark_speed.csv", index=False)
    decision = {
        "parallel_envs": chosen,
        "max_concurrent_runs": max(1, cpu_count // chosen),
        "benchmark_seconds": float(time.perf_counter() - script_start),
        "grid_seconds_per_setting": GRID_SECONDS,
        "worker_grid": BENCHMARK_WORKER_GRID,
        "chosen_grid_steps_per_second": float(best["steps_per_second"]),
        "chosen_validation_steps_per_second": float(final["steps_per_second"]),
        "cpu_count_logical": cpu_count,
        "selection_rule": "maximum measured absolute env steps/s among counts dividing total_timesteps=30000",
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (RESULTS / "benchmark_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
