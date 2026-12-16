"""Unified P0/P1/P2 training with validation-selected checkpoints."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

from agents.iqn_agent import build_agent
from agents.replay_buffer import ReplayBuffer
from configs.exp_registry import (
    SEEDS_TRAIN, SEEDS_VAL, TIER_GROUPS, TRAIN_GROUPS, TRAIN_HYPERPARAMS,
    get_num_envs, benchmark_decision_path, training_reset_seed,
)
from envs.make_env import make_async_vector_env, make_env
from envs.vector_transitions import VectorTransitionProcessor
from scripts.manifest_paths import manifest_path
from scripts.policy_utils import rollout_episode

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_agent(agent, env, seeds, alpha_eval: float, shield_mode: str):
    returns = []
    crash_rates = []
    for episode_seed in seeds:
        result = rollout_episode(agent, env, int(episode_seed), alpha_eval=alpha_eval, shield_mode=shield_mode)
        returns.append(float(result["metrics"]["cumulative_return"]))
        crash_rates.append(float(result["metrics"]["crash_rate_pct"]))
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_crash_rate_pct": float(np.mean(crash_rates)),
        "returns": [float(x) for x in returns],
    }


def run_one(task: dict, *, validate=validate_agent, recovery=None) -> dict:
    group_id = task["group_id"]
    seed = int(task["seed"])
    num_envs = int(task["num_envs"])
    total_timesteps = int(task["total_timesteps"])
    checkpoint_every = int(task["checkpoint_every"])
    outdir = Path(task["checkpoint_dir"]).absolute()
    logdir = Path(task["log_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    logdir.mkdir(parents=True, exist_ok=True)
    summary_path = outdir / "run_summary.json"
    log_path = logdir / f"{group_id}_seed{seed}.jsonl"
    started = time.perf_counter()
    cfg = TRAIN_GROUPS[group_id]
    hp = TRAIN_HYPERPARAMS
    set_seed(seed)

    env_kwargs = dict(
        k=cfg["k"],
        crash_penalty=cfg["crash_penalty"],
        lc_penalty=cfg["lc_penalty"],
        reward_mode=cfg["reward_mode"],
        normalize_reward=cfg["normalize_reward"],
        collision_reward=cfg["collision_reward"],
        p_brake_override=cfg["p_brake_override"],
        record_metrics=False,
        record_occlusion=False,
    )
    try:
        vec = make_async_vector_env(num_envs, preset=cfg["train_env"], **env_kwargs)
        processor = VectorTransitionProcessor(num_envs, "SameStep")
        initial_seed = training_reset_seed(seed, num_envs, legacy=task.get("legacy_reset_seeds", False))
        obs, infos = vec.reset(seed=initial_seed)
        masks = np.asarray(infos["safe_mask"], dtype=bool)
        agent = build_agent(
            cfg["algorithm"], cfg["encoder"], cfg["k"],
            alpha_train=cfg["alpha_train"], seed=seed,
            gamma=hp["gamma"], lr=hp["learning_rate"], rho=hp["polyak_rho"],
            max_grad_norm=hp["max_grad_norm"], device="cpu",
        )
        buffer = ReplayBuffer(hp["replay_capacity"], (cfg["k"], 5), seed=seed * 31 + 7)
        val_env = make_env(
            cfg["val_env"], record_metrics=True, record_occlusion=False, **{
                key: value for key, value in env_kwargs.items()
                if key not in ("record_metrics", "record_occlusion")
            }
        )
        val_seeds = task["validation_seeds"]
        val_alpha = float(hp["alpha_eval_validation"])
        val_shield = "train_test" if cfg["train_shield"] else "no"

        global_steps = 0
        gradient_budget = 0
        updates = 0
        next_checkpoint = checkpoint_every
        best_step = None
        best_return = -np.inf
        best_path = None
        final_path = None
        final_validation = None
        recent_losses = []
        # Only the independent replication opts into local interruption recovery.
        restored = recovery.restore(vec, log_path) if recovery is not None else None
        if restored is not None:
            (agent, buffer, processor, obs, masks, global_steps, gradient_budget, updates,
             next_checkpoint, best_step, best_return, best_path, final_validation,
             recent_losses, elapsed) = restored
            started -= elapsed
            del restored
            print(f"训练种子 {seed} 已恢复至第 {global_steps:,} 步。", flush=True)
        log_file = log_path.open("a" if global_steps else "w", encoding="utf-8")

        while global_steps < total_timesteps:
            epsilon = float(max(
                hp["epsilon_end"],
                hp["epsilon_start"] + (hp["epsilon_end"] - hp["epsilon_start"]) * min(global_steps / hp["epsilon_decay_steps"], 1.0),
            ))
            train_mask = masks if cfg["train_shield"] else np.ones_like(masks, dtype=bool)
            actions, raw_actions, q_values = agent.select_actions(
                obs, train_mask, epsilon=epsilon, alpha_eval=cfg["alpha_train"]
            )
            env_obs, rewards, terminated, truncated, infos = vec.step(actions)
            processed = processor.process(env_obs, terminated, truncated, infos)
            for i in range(num_envs):
                if not processed.valid[i]:
                    continue
                terminal_mask = processed.next_safe_mask[i] if cfg["train_shield"] else np.ones(5, dtype=bool)
                buffer.add(
                    obs[i], actions[i], rewards[i], processed.next_obs[i],
                    processed.terminated[i], terminal_mask,
                    truncated=processed.truncated[i],
                )
            obs = processed.current_obs
            masks = processed.current_safe_mask
            global_steps += num_envs
            gradient_budget += num_envs

            if buffer.size >= hp["learning_starts"]:
                while gradient_budget >= 2:
                    batch = buffer.sample(hp["batch_size"])
                    loss = agent.update(batch)
                    recent_losses.append(float(loss))
                    updates += 1
                    gradient_budget -= 2

            while global_steps >= next_checkpoint:
                validation = validate(agent, val_env, val_seeds, val_alpha, val_shield)
                ckpt_path = outdir / f"ckpt_{next_checkpoint:06d}.pt"
                agent.save(str(ckpt_path))
                if validation["mean_return"] > best_return:
                    best_return = validation["mean_return"]
                    best_step = next_checkpoint
                    best_path = manifest_path(ckpt_path)
                log_file.write(json.dumps({
                    "step": next_checkpoint,
                    "validation_mean_return": validation["mean_return"],
                    "validation_std_return": validation["std_return"],
                    "validation_crash_rate_pct": validation["mean_crash_rate_pct"],
                    "mean_loss": float(np.mean(recent_losses)) if recent_losses else None,
                    "updates": updates,
                    "buffer_size": buffer.size,
                    "epsilon": epsilon,
                    "elapsed_seconds": time.perf_counter() - started,
                }, ensure_ascii=False) + "\n")
                log_file.flush()
                recent_losses = []
                final_validation = validation
                next_checkpoint += checkpoint_every

            if recovery is not None and global_steps % 600 == 0:
                recovery.save(vec, log_path, (
                    agent, buffer, processor, obs, masks, global_steps, gradient_budget, updates,
                    next_checkpoint, best_step, best_return, best_path, final_validation,
                    recent_losses, time.perf_counter() - started))

        if final_path is None and best_path is not None:
            final_path = outdir / f"final_{total_timesteps:06d}.pt"
            shutil.copy2(outdir / f"ckpt_{total_timesteps:06d}.pt", final_path)
            final_path = manifest_path(final_path)
        log_file.close()
        vec.close()
        val_env.close()

        summary = {
            "status": "ok",
            "group_id": group_id,
            "seed": seed,
            "tier": cfg["tier"],
            "algorithm": cfg["algorithm"],
            "encoder": cfg["encoder"],
            "train_env": cfg["train_env"],
            "val_env": cfg["val_env"],
            "alpha_train": cfg["alpha_train"],
            "train_shield": cfg["train_shield"],
            "num_envs": num_envs,
            "initial_reset_seed": initial_seed,
            "total_timesteps": total_timesteps,
            "gradient_updates": updates,
            "parameter_count": agent.count_parameters(),
            "best_step": best_step,
            "best_validation_return": best_return,
            "best_checkpoint": best_path,
            "final_step": total_timesteps,
            "final_validation_return": None if final_validation is None else final_validation["mean_return"],
            "final_checkpoint": final_path,
            "wall_seconds": time.perf_counter() - started,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    except Exception as exc:
        summary = {
            "status": "failed",
            "group_id": group_id,
            "seed": seed,
            "error": repr(exc),
            "wall_seconds": time.perf_counter() - started,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


def merge_manifest(summaries, smoke: bool = False):
    stem = "smoke_checkpoint_manifest" if smoke else "checkpoint_manifest"
    path = RESULTS / f"{stem}.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    by_key = {(e["group_id"], int(e["seed"])): e for e in entries}
    for summary in summaries:
        if summary.get("status") == "ok":
            by_key[(summary["group_id"], int(summary["seed"]))] = summary
    merged = sorted(by_key.values(), key=lambda e: (e["group_id"], int(e["seed"])))
    # Partial retraining may mix older absolute entries with the current results.
    for entry in merged:
        for key in ("best_checkpoint", "final_checkpoint"):
            if entry.get(key):
                entry[key] = manifest_path(entry[key])
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(merged).to_csv(RESULTS / f"{stem}.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("P0", "P1", "P2"), default="P0")
    parser.add_argument("--groups", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--parallel", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--legacy-reset-seeds", action="store_true",
                        help="Only for historical replication. Initial resets can overlap evaluation.")
    args = parser.parse_args()

    groups = [x.strip() for x in args.groups.split(",") if x.strip()] if args.groups else TIER_GROUPS[args.tier]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else SEEDS_TRAIN
    decision = json.loads(benchmark_decision_path().read_text(encoding="utf-8")) if benchmark_decision_path().exists() else {}
    num_envs = args.num_envs or int(decision.get("parallel_envs", get_num_envs()))
    parallel = args.parallel or int(decision.get("max_concurrent_runs", 4))
    total_timesteps = args.timesteps or (200 if args.smoke else TRAIN_HYPERPARAMS["total_timesteps"])
    checkpoint_every = min(TRAIN_HYPERPARAMS["checkpoint_every"], total_timesteps) if args.smoke else TRAIN_HYPERPARAMS["checkpoint_every"]
    validation_seeds = SEEDS_VAL[:3] if args.smoke else SEEDS_VAL
    if total_timesteps % num_envs != 0:
        raise ValueError(f"total_timesteps={total_timesteps} must be divisible by num_envs={num_envs}")
    checkpoint_root = RESULTS / ("smoke_checkpoints" if args.smoke else "checkpoints")
    log_root = RESULTS / ("smoke_logs" if args.smoke else "training_logs")
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    tasks = []
    for group_id in groups:
        for seed in seeds:
            tasks.append({
                "group_id": group_id,
                "seed": int(seed),
                "legacy_reset_seeds": args.legacy_reset_seeds,
                "num_envs": num_envs,
                "total_timesteps": total_timesteps,
                "checkpoint_every": checkpoint_every,
                "validation_seeds": validation_seeds,
                "checkpoint_dir": str(checkpoint_root / f"{group_id}_seed{seed}"),
                "log_dir": str(log_root),
            })
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=max(1, parallel), mp_context=context) as pool:
        summaries = list(pool.map(run_one, tasks))
    merge_manifest(summaries, smoke=args.smoke)
    failed = [s for s in summaries if s.get("status") != "ok"]
    print(json.dumps({
        "runs": len(summaries),
        "ok": len(summaries) - len(failed),
        "failed": len(failed),
        "parallel": parallel,
        "num_envs": num_envs,
        "total_timesteps": total_timesteps,
        "manifest": str(RESULTS / ("smoke_checkpoint_manifest.json" if args.smoke else "checkpoint_manifest.json")),
    }, ensure_ascii=False))
    if failed:
        print(json.dumps(failed, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
