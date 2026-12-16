"""Fixed-seed evaluation, summary statistics and paired Bootstrap 95% CIs."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy import stats

torch.set_num_threads(1)

from agents.iqn_agent import build_agent
from configs.exp_registry import SEEDS_TEST, TRAIN_GROUPS, TRAIN_HYPERPARAMS
from envs.make_env import make_env
from scripts.manifest_paths import artifact_path
from scripts.policy_utils import rollout_episode

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRIC_COLUMNS = [
    "crash_rate_pct", "full_survival_pct", "danger_ttc_pct", "min_front_gap_m",
    "mean_speed_ms", "actual_lc_per_min", "invalid_lc_pct", "shield_trigger_pct",
    "front_occlusion_pct", "cumulative_return", "episode_length",
]


def clean(value) -> str:
    return str(value).replace("-", "_").replace(".", "p").replace(" ", "_")


def eval_id(group_id: str, env_preset: str, alpha_eval: float, shield_mode: str) -> str:
    return f"{clean(group_id)}__{clean(env_preset)}__alpha{clean(alpha_eval)}__{clean(shield_mode)}"


def build_specs(manifest):
    available = {(e["group_id"], int(e["seed"])) for e in manifest if e.get("status") == "ok"}
    groups_available = sorted({g for g, _ in available})
    specs_by_key = {}

    def add(experiment, group_id, env_preset, alpha_eval=1.0, shield_mode="no"):
        if (group_id, 0) not in available:
            return
        key = (group_id, env_preset, float(alpha_eval), shield_mode)
        if key not in specs_by_key:
            specs_by_key[key] = {
                "eval_id": eval_id(group_id, env_preset, alpha_eval, shield_mode),
                "experiments": [],
                "group_id": group_id,
                "eval_env": env_preset,
                "alpha_eval": float(alpha_eval),
                "shield_mode": shield_mode,
            }
        if experiment not in specs_by_key[key]["experiments"]:
            specs_by_key[key]["experiments"].append(experiment)

    # E1a / E1b: reward normalization and soft-penalty Pareto frontier.
    for group in ["T1-norm", "T2-base", "T2-sweep-clc0", "T2-sweep-crash1", "T2-sweep-crash5"]:
        add("E1a" if group == "T1-norm" else "E1b", group, "Nominal")

    # E2: expectation baseline, zero-retraining alpha sweep, risk-target and stochastic-risk boundary.
    add("E2", "T2-base", "Nominal")
    for alpha in TRAIN_HYPERPARAMS["alpha_eval_grid"]:
        add("E2", "T3-iqn", "Nominal", alpha)
        add("E2", "T3-stoch-iqn", "Nominal-Stoch", alpha)
    for alpha in (1.0, 0.25):
        add("E2", "T4-align", "Nominal", alpha)
        add("E2", "T3-iqn", "Nominal-Stoch", alpha)
        add("E2", "T3-stoch-iqn", "Nominal", alpha)
    add("E2", "T3-stoch-ddqn", "Nominal-Stoch")

    # E3: cross-density and genuine OOD generalization.
    for density in ("Sparse", "Nominal", "Dense", "Ultra-Dense"):
        add("E3", "T3-iqn", density)
        add("E3", "T5-dr", density)

    # E4: no / test-only / train+test shield coupling.
    for density in ("Nominal", "Dense"):
        add("E4", "T3-iqn", density, 1.0, "no")
        add("E4", "T3-iqn", density, 1.0, "test_only")
        add("E4", "T6-shield", density, 1.0, "train_test")
        add("E4", "T6-shield", density, 1.0, "test_only")
        add("E4", "T6-shield", density, 1.0, "no")

    # E5: permutation-invariant representation comparison.
    for density in ("Nominal", "Dense", "Ultra-Dense"):
        add("E5", "T7-attn", density)

    specs = []
    for spec in specs_by_key.values():
        spec["experiments"] = "+".join(spec["experiments"])
        specs.append(spec)
    return sorted(specs, key=lambda s: s["eval_id"]), groups_available


def build_tasks(specs, manifest, episode_seeds):
    by_key = {(e["group_id"], int(e["seed"])): e for e in manifest if e.get("status") == "ok"}
    tasks = []
    for spec in specs:
        for (group_id, seed), entry in by_key.items():
            if group_id != spec["group_id"]:
                continue
            cfg = TRAIN_GROUPS[group_id]
            tasks.append({
                **spec,
                "train_seed": int(seed),
                "checkpoint_path": str(artifact_path(entry["best_checkpoint"])),
                "checkpoint_step": int(entry["best_step"]),
                "algorithm": cfg["algorithm"],
                "encoder": cfg["encoder"],
                "train_env": cfg["train_env"],
                "alpha_train": cfg["alpha_train"],
                "train_shield": cfg["train_shield"],
                "crash_penalty": cfg["crash_penalty"],
                "lc_penalty": cfg["lc_penalty"],
                "reward_mode": cfg["reward_mode"],
                "normalize_reward": cfg["normalize_reward"],
                "collision_reward": cfg["collision_reward"],
                "p_brake_override": cfg["p_brake_override"],
                "k": cfg["k"],
                "episode_seeds": episode_seeds,
            })
    return tasks


def load_eval_policy(task: dict):
    """Build the selected model and the exact evaluation environment."""
    torch.set_num_threads(1)
    torch.manual_seed(int(task["train_seed"]))
    agent = build_agent(
        task["algorithm"], task["encoder"], task["k"],
        alpha_train=task["alpha_train"], seed=int(task["train_seed"]),
        gamma=TRAIN_HYPERPARAMS["gamma"], lr=TRAIN_HYPERPARAMS["learning_rate"],
        rho=TRAIN_HYPERPARAMS["polyak_rho"], max_grad_norm=TRAIN_HYPERPARAMS["max_grad_norm"],
    )
    agent.load(task["checkpoint_path"])
    env = make_env(
        task["eval_env"], k=task["k"],
        crash_penalty=task["crash_penalty"], lc_penalty=task["lc_penalty"],
        reward_mode=task["reward_mode"], normalize_reward=task["normalize_reward"],
        collision_reward=task["collision_reward"], p_brake_override=task["p_brake_override"],
        record_metrics=True, record_occlusion=True,
    )
    return agent, env


def run_eval_task(task: dict):
    agent, env = load_eval_policy(task)
    rows = []
    for episode_seed in task["episode_seeds"]:
        result = rollout_episode(
            agent, env, int(episode_seed),
            alpha_eval=float(task["alpha_eval"]), shield_mode=task["shield_mode"],
        )
        row = {
            "eval_id": task["eval_id"],
            "experiments": task["experiments"],
            "group_id": task["group_id"],
            "algorithm": task["algorithm"],
            "encoder": task["encoder"],
            "train_seed": int(task["train_seed"]),
            "checkpoint_step": int(task["checkpoint_step"]),
            "train_env": task["train_env"],
            "eval_env": task["eval_env"],
            "alpha_train": float(task["alpha_train"]),
            "alpha_eval": float(task["alpha_eval"]),
            "shield_mode": task["shield_mode"],
            "episode_seed": int(episode_seed),
            **result["metrics"],
        }
        rows.append(row)
    env.close()
    return rows


def summarize(episodes: pd.DataFrame):
    records = []
    for eval_id_value, group in episodes.groupby("eval_id"):
        record = {"eval_id": eval_id_value, "n_episodes": int(len(group)), "n_train_seeds": int(group["train_seed"].nunique())}
        for metric in METRIC_COLUMNS:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            record[f"{metric}_mean"] = float(values.mean()) if values.size else np.nan
            record[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else np.nan
            seed_means = group.groupby("train_seed")[metric].mean().to_numpy(dtype=float)
            seed_means = seed_means[np.isfinite(seed_means)]
            if seed_means.size > 1:
                center = float(seed_means.mean())
                sem = float(stats.sem(seed_means))
                if np.isfinite(sem) and sem > 0.0:
                    lo, hi = stats.t.interval(0.95, seed_means.size - 1, loc=center, scale=sem)
                else:
                    lo, hi = center, center
            else:
                lo, hi = (seed_means.mean(), seed_means.mean()) if seed_means.size else (np.nan, np.nan)
            record[f"{metric}_seed_ci_low"] = float(lo)
            record[f"{metric}_seed_ci_high"] = float(hi)
        records.append(record)
    return pd.DataFrame(records).sort_values("eval_id")


def paired_curve(episodes: pd.DataFrame, eval_id_value: str, metric: str) -> np.ndarray:
    group = episodes[episodes["eval_id"] == eval_id_value]
    return group.groupby("episode_seed")[metric].mean().sort_index().to_numpy(dtype=float)


def comparison_pairs():
    iqn = lambda env, alpha: eval_id("T3-iqn", env, alpha, "no")
    stoch = lambda env, alpha: eval_id("T3-stoch-iqn", env, alpha, "no")
    return [
        ("E2_Nominal_alpha0p25_minus_alpha1", "crash_rate_pct", iqn("Nominal", 0.25), iqn("Nominal", 1.0)),
        ("E2_Nominal_alpha0p25_minus_alpha1", "mean_speed_ms", iqn("Nominal", 0.25), iqn("Nominal", 1.0)),
        ("E2_Nominal_IQN_minus_DDQN", "crash_rate_pct", iqn("Nominal", 1.0), eval_id("T2-base", "Nominal", 1.0, "no")),
        ("E2_Nominal_IQN_minus_DDQN", "mean_speed_ms", iqn("Nominal", 1.0), eval_id("T2-base", "Nominal", 1.0, "no")),
        ("E2_Stoch_alpha0p25_minus_alpha1", "crash_rate_pct", stoch("Nominal-Stoch", 0.25), stoch("Nominal-Stoch", 1.0)),
        ("E2_Stoch_alpha0p25_minus_alpha1", "mean_speed_ms", stoch("Nominal-Stoch", 0.25), stoch("Nominal-Stoch", 1.0)),
        ("E2_Align_minus_ZeroRetrain", "crash_rate_pct", eval_id("T4-align", "Nominal", 0.25, "no"), iqn("Nominal", 0.25)),
        ("E4_Dense_TestOnly_minus_No", "crash_rate_pct", eval_id("T3-iqn", "Dense", 1.0, "test_only"), iqn("Dense", 1.0)),
        ("E4_Dense_TestOnly_minus_No", "mean_speed_ms", eval_id("T3-iqn", "Dense", 1.0, "test_only"), iqn("Dense", 1.0)),
        ("E4_Dense_TrainTest_minus_TestOnly", "crash_rate_pct", eval_id("T6-shield", "Dense", 1.0, "train_test"), eval_id("T3-iqn", "Dense", 1.0, "test_only")),
        ("E4_Dense_TrainTest_minus_TestOnly", "mean_speed_ms", eval_id("T6-shield", "Dense", 1.0, "train_test"), eval_id("T3-iqn", "Dense", 1.0, "test_only")),
        ("E3_UltraDense_DR_minus_NominalTrain", "crash_rate_pct", eval_id("T5-dr", "Ultra-Dense", 1.0, "no"), eval_id("T3-iqn", "Ultra-Dense", 1.0, "no")),
        ("E5_Dense_Attention_minus_MLP", "crash_rate_pct", eval_id("T7-attn", "Dense", 1.0, "no"), iqn("Dense", 1.0)),
    ]


def paired_bootstrap(episodes: pd.DataFrame, n_bootstrap: int = 10000, seed: int = 20261201):
    rng = np.random.default_rng(seed)
    rows = []
    valid_ids = set(episodes["eval_id"])
    for name, metric, left, right in comparison_pairs():
        if left not in valid_ids or right not in valid_ids:
            continue
        a = paired_curve(episodes, left, metric)
        b = paired_curve(episodes, right, metric)
        n = min(len(a), len(b))
        if n == 0:
            continue
        delta = a[:n] - b[:n]
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        boot = delta[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({
            "comparison": name,
            "metric": metric,
            "left_id": left,
            "right_id": right,
            "mean_diff_left_minus_right": float(delta.mean()),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "n_paired_episode_seeds": int(n),
            "n_bootstrap": int(n_bootstrap),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parallel", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    manifest_path = RESULTS / "checkpoint_manifest.json"
    if not manifest_path.exists():
        raise SystemExit("results/checkpoint_manifest.json not found; run training first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episode_seeds = SEEDS_TEST[:args.episodes]
    specs, groups_available = build_specs(manifest)
    tasks = build_tasks(specs, manifest, episode_seeds)
    parallel = args.parallel or min(24, max(4, (os.cpu_count() or 8) // 2))
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=parallel, mp_context=context) as pool:
        chunks = pool.map(run_eval_task, tasks)
        rows = [row for chunk in chunks for row in chunk]
    episodes = pd.DataFrame(rows)
    episodes.to_csv(RESULTS / "eval_episodes.csv", index=False)
    pd.DataFrame(specs).to_csv(RESULTS / "eval_manifest.csv", index=False)

    summary = summarize(episodes)
    paired = paired_bootstrap(episodes, n_bootstrap=args.bootstrap)
    paired.to_csv(RESULTS / "paired_bootstrap.csv", index=False)
    crash_pairs = paired[paired["metric"] == "crash_rate_pct"].drop_duplicates("left_id")
    if not crash_pairs.empty:
        crash_pairs = crash_pairs.rename(columns={
            "comparison": "paired_comparison",
            "right_id": "paired_reference_id",
            "mean_diff_left_minus_right": "paired_crash_mean_diff",
            "ci95_low": "paired_crash_ci95_low",
            "ci95_high": "paired_crash_ci95_high",
            "ci_excludes_zero": "paired_crash_ci_excludes_zero",
        })[["left_id", "paired_comparison", "paired_reference_id", "paired_crash_mean_diff", "paired_crash_ci95_low", "paired_crash_ci95_high", "paired_crash_ci_excludes_zero"]]
        summary = summary.merge(crash_pairs, left_on="eval_id", right_on="left_id", how="left").drop(columns=["left_id"])
    summary.to_csv(RESULTS / "eval_summary.csv", index=False)
    print(json.dumps({
        "groups_available": groups_available,
        "eval_specs": len(specs),
        "eval_tasks": len(tasks),
        "episode_rows": len(episodes),
        "paired_comparisons": len(paired),
        "episode_seeds": [int(episode_seeds[0]), int(episode_seeds[-1])],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
