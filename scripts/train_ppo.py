"""训练三个离散 PPO 模型，并按验证集平均累计奖励选择各自的模型。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import torch

from agents.ppo_agent import ActorCritic, PPO, PPOConfig
from configs.exp_registry import (
    SEEDS_HOLDOUT, SEEDS_TEST, SEEDS_TRAIN, SEEDS_VAL, TRAIN_GROUPS,
    TRAIN_HYPERPARAMS, get_base_env_config, training_reset_seed,
)
from envs.make_env import make_env
from scripts.manifest_paths import manifest_path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {"decoupled": "T3-iqn", "source": "T1-norm"}
GROUP_IDS = {"decoupled": "PPO", "source": "PPO-norm"}
PRESET = TRAIN_GROUPS["T3-iqn"]["train_env"]
N_ENVS = 5
HORIZON = 100
ROLLOUT = N_ENVS * HORIZON
TOTAL = TRAIN_HYPERPARAMS["total_timesteps"]
PERIOD = TRAIN_HYPERPARAMS["checkpoint_every"]
CONFIG = PPOConfig()


def default_output(reward_mode):
    return ROOT / "results" / ("ppo_norm" if reward_mode == "source" else "ppo")


def env_kwargs(reward_mode):
    reference = TRAIN_GROUPS[REFERENCES[reward_mode]]
    if reference["train_env"] != PRESET or reference["reward_mode"] != reward_mode:
        raise ValueError("基准组的奖励或车流配置与 PPO 对照不一致")
    return {key: reference[key] for key in (
        "k", "crash_penalty", "lc_penalty", "reward_mode", "normalize_reward",
        "collision_reward", "p_brake_override",
    )}


def environment_config(reward_mode):
    options = env_kwargs(reward_mode)
    cfg = get_base_env_config(PRESET, k=options["k"])
    for key in ("normalize_reward", "collision_reward"):
        cfg[key] = options[key]
    return cfg


def runtime():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def training_seeds():
    result = {}
    for seed in SEEDS_TRAIN:
        first = training_reset_seed(seed, N_ENVS)
        result[seed] = list(range(first, first + N_ENVS))
    all_seeds = sum(result.values(), []) + SEEDS_VAL + SEEDS_TEST + SEEDS_HOLDOUT
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("训练、验证和测试种子有重叠")
    return result


def new_env(metrics=False, occlusion=False, reward_mode="decoupled"):
    options = env_kwargs(reward_mode)
    env = make_env(PRESET, record_metrics=metrics, record_occlusion=occlusion, **options)
    actual = env.unwrapped.config
    if (env.get_wrapper_attr("mode") != reward_mode
            or actual["normalize_reward"] != options["normalize_reward"]
            or actual["collision_reward"] != options["collision_reward"]):
        env.close()
        raise ValueError("仿真进程的奖励配置与所选实验不一致")
    return env


def as_arrays(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def restore_model(weights):
    model = ActorCritic(CONFIG)
    model.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
    return model.eval()


@torch.inference_mode()
def collect(task, reward_mode="decoupled"):
    """One uninterrupted simulator stream. The environment survives policy updates."""
    weights, state, initial_seed, sampler_seed = task
    model = restore_model(weights)
    torch.manual_seed(sampler_seed)
    if state is None:
        env = new_env(reward_mode=reward_mode)
        obs, _ = env.reset(seed=initial_seed)
    else:
        env, obs = state
    rows = []
    for _ in range(HORIZON):
        distribution, value = model(torch.as_tensor(obs, dtype=torch.float32)[None])
        action = distribution.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action.item())
        # Evaluate the pre-reset observation even on a time-limit step.
        next_value = model.critic(torch.as_tensor(next_obs, dtype=torch.float32)[None])
        rows.append((obs.copy(), action.item(), distribution.log_prob(action).item(),
                     value.item(), next_value.item(), reward, terminated, truncated))
        obs = env.reset()[0] if terminated or truncated else next_obs

    keys = ("obs", "actions", "log_probs", "values", "next_values", "rewards",
            "terminated", "truncated")
    batch = {key: np.asarray(col) for key, col in zip(keys, zip(*rows))}
    return batch, (env, obs)


def stack_batch(parts):
    batch = {}
    for key in parts[0]:
        dtype = {"actions": torch.long, "terminated": torch.bool, "truncated": torch.bool}
        batch[key] = torch.as_tensor(np.stack([p[key] for p in parts], axis=1),
                                     dtype=dtype.get(key, torch.float32))
    return batch


def action_sampling_seed(train_seed: int, episode_seed: int) -> int:
    """A separate stream for each test episode, independent of process scheduling."""
    return 2_000_000 + 100_000 * train_seed + episode_seed


def run_episode(task, policy="mode", reward_mode="decoupled"):
    """All validation uses the policy mode. Sampled actions are a test-only diagnostic."""
    weights, train_seed, step, split, seed = task
    if policy not in ("mode", "sample") or (split == "validation" and policy != "mode"):
        raise ValueError("验证集仅用于按策略众数评估模型")
    model = restore_model(weights)
    sampling_seed = action_sampling_seed(train_seed, seed) if policy == "sample" else None
    rng = None if sampling_seed is None else torch.Generator().manual_seed(sampling_seed)
    actions, maxima, acceleration = [], [], []
    env = new_env(metrics=True, occlusion=(split != "validation"), reward_mode=reward_mode)
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(int(env.unwrapped.config["duration"])):
            action = model.mode(obs) if rng is None else model.sample(obs, rng)
            actions.append(action)
            if split != "validation":
                # An extra read-only pass cannot change either decision or the sampling generator.
                with torch.inference_mode():
                    x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    probabilities = model.actor(x).softmax(dim=-1)[0]
                    maxima.append(float(probabilities.max()))
                    acceleration.append(float(probabilities[3]))
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                metrics = dict(info["episode_metrics"])
                for k, v in metrics.items():
                    if not np.isfinite(v):
                        if not k.startswith("front_occlusion"):
                            raise ValueError(f"{k} 不是有限值")
                        metrics[k] = None
                if split != "validation":
                    metrics.update(policy=policy, sampling_seed=sampling_seed,
                                   mean_max_action_probability=float(np.mean(maxima)),
                                   mean_accelerate_probability=float(np.mean(acceleration)),
                                   action_sequence=" ".join(map(str, actions)))
                    for index in range(CONFIG.actions):
                        metrics[f"action_{index}_count"] = actions.count(index)
                return {
                    "algorithm": "ppo", "train_seed": train_seed, "checkpoint_step": step,
                    "train_env": PRESET, "eval_env": PRESET, "split": split,
                    "episode_seed": seed, "shield_mode": "no", **metrics,
                }
        raise RuntimeError(f"回合未按预期结束，测试种子为 {seed}")
    finally:
        env.close()


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def best_candidate(rows):
    return max((row for row in rows if "validation_mean_return" in row),
               key=lambda row: (row["validation_mean_return"], -row["step"]))


def selection(learner, rows, validation, seed, step, output):
    row = rows[-1]
    scores = [r["cumulative_return"] for r in validation]
    row.update(validation_mean_return=float(np.mean(scores)),
               validation_std_return=float(np.std(scores)),
               validation_crash_rate_pct=float(np.mean([r["crash_rate_pct"] for r in validation])))
    row["selected_at_step"] = best_candidate(rows)["step"] == step
    if row["selected_at_step"]:
        dest = output / "checkpoints" / f"ppo_seed{seed}.pt"
        temp = dest.with_suffix(".pt.tmp")
        torch.save({"model": learner.model.state_dict(), "config": asdict(CONFIG),
                    "train_seed": seed, "checkpoint_step": step,
                    "validation_mean_return": row["validation_mean_return"]}, temp)
        temp.replace(dest)


def train(output, workers, resume, reward_mode="decoupled"):
    seeds = training_seeds()
    if TOTAL % PERIOD or PERIOD % ROLLOUT or ROLLOUT % CONFIG.minibatch:
        raise ValueError("训练、验证和批次长度不匹配")
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    manifest = output / "checkpoint_manifest.json"
    scratch = output / ".training_state.tmp"
    if manifest.exists():
        raise FileExistsError("已有完整训练结果，请用 --output 指定新的目录")
    if resume:
        # Private, local simulator snapshots only. Never distribute or load downloaded pickle files.
        with scratch.open("rb") as fh:
            state = pickle.load(fh)
        # Existing snapshots from the first, decoupled run contain five elements.
        learners, streams, logs, validations, start, *saved_mode = state
        if (saved_mode or ["decoupled"]) != [reward_mode]:
            raise ValueError("恢复训练时必须使用原来的奖励设置")
    else:
        if scratch.exists():
            raise FileExistsError("已有未完成的训练，请用 --resume 恢复或更换输出目录")
        random.seed(0)
        np.random.seed(0)
        learners = {s: PPO(s, CONFIG) for s in seeds}
        streams = {s: [None] * N_ENVS for s in seeds}
        logs = {s: [] for s in seeds}
        validations, start = [], 0
    print(f"{GROUP_IDS[reward_mode]} 训练使用 {workers} 个进程，从每个种子的第 {start} 步开始。",
          flush=True)
    last_time = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for step in range(start + ROLLOUT, TOTAL + 1, ROLLOUT):
            tasks = []
            for s in seeds:
                weights = as_arrays(learners[s].model)
                for i, initial in enumerate(seeds[s]):
                    sampling_seed = 10_000 * s + (step // ROLLOUT - 1) * N_ENVS + i
                    tasks.append((weights, streams[s][i], initial, sampling_seed))
            results = list(pool.map(partial(collect, reward_mode=reward_mode), tasks))
            for idx, s in enumerate(seeds):
                group = results[idx * N_ENVS:(idx + 1) * N_ENVS]
                streams[s] = [state for _, state in group]
                batch = stack_batch([b for b, _ in group])
                if batch["obs"].shape != (HORIZON, N_ENVS, CONFIG.k, 5):
                    raise ValueError("采样长度或观测维度不符合实验设置")
                losses = learners[s].update(batch)
                logs[s].append({
                    "train_seed": s, "step": step, "updates": learners[s].updates,
                    "rollout_steps": int(batch["rewards"].numel()),
                    "reward_mean": float(batch["rewards"].mean()),
                    "terminated": int(batch["terminated"].sum()),
                    "truncated": int(batch["truncated"].sum()),
                    "action_counts": torch.bincount(batch["actions"].flatten(),
                                                    minlength=CONFIG.actions).tolist(),
                    **losses,
                })
            if step % PERIOD == 0:
                checks = [(as_arrays(learners[s].model), s, step, "validation", v)
                          for s in seeds for v in SEEDS_VAL]
                rows = list(pool.map(partial(run_episode, reward_mode=reward_mode), checks))
                validations.extend(rows)
                for s in seeds:
                    matches = [r for r in rows if r["train_seed"] == s]
                    if [r["episode_seed"] for r in matches] != SEEDS_VAL:
                        raise ValueError("验证种子与实验设置不一致")
                    selection(learners[s], logs[s], matches, s, step, output)
                write_csv(output / "validation.csv", validations)
                values = [round(logs[s][-1]["validation_mean_return"], 4) for s in seeds]
                print(f"第 {step:,} 步各训练种子的验证集平均累计奖励为 {values}", flush=True)
            for s in seeds:
                path = output / f"training_seed{s}.jsonl"
                path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in logs[s]),
                                encoding="utf-8")
            tmp = output / ".writing_state.tmp"
            with tmp.open("wb") as fh:
                pickle.dump((learners, streams, logs, validations, step, reward_mode), fh, protocol=5)
            tmp.replace(scratch)
            now = time.monotonic()
            print(f"各训练种子已完成 {step:,}/{TOTAL:,} 步，本轮耗时 {now-last_time:.1f} 秒。",
                  flush=True)
            last_time = now

    entries = []
    for s in seeds:
        best = best_candidate(logs[s])
        ckpt = output / "checkpoints" / f"ppo_seed{s}.pt"
        selected = torch.load(ckpt, map_location="cpu", weights_only=True)
        if selected["checkpoint_step"] != best["step"] or selected["train_seed"] != s:
            raise RuntimeError("选定模型与验证记录不符")
        entries.append({
            "status": "ok", "algorithm": "ppo", "group_id": GROUP_IDS[reward_mode], "seed": s,
            "train_env": PRESET, "val_env": PRESET, "train_shield": False,
            "environment": environment_config(reward_mode), "env_kwargs": env_kwargs(reward_mode),
            "initial_reset_seeds": seeds[s], "num_envs": N_ENVS, "rollout_length": HORIZON,
            "total_timesteps": TOTAL, "gradient_updates": learners[s].updates,
            "config": asdict(CONFIG), "checkpoint_every": PERIOD, "validation_seeds": SEEDS_VAL,
            "parameter_count": sum(p.numel() for p in learners[s].model.parameters()),
            "best_step": best["step"], "best_validation_return": best["validation_mean_return"],
            "best_checkpoint": manifest_path(ckpt), "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            "training_log": manifest_path(output / f"training_seed{s}.jsonl"),
            "validation_log": manifest_path(output / "validation.csv"),
            "python_version": sys.version.split()[0], "torch_version": str(torch.__version__),
        })
    write_json(manifest, entries)
    scratch.unlink()
    print(f"已保存 {len(entries)} 个模型和选模记录 {manifest_path(manifest)}。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", choices=REFERENCES, default="decoupled",
                        help="默认采用分项奖励。source 采用 T1-norm 的环境原始归一化奖励")
    parser.add_argument("--output", type=Path, help="训练结果的保存目录，默认按奖励设置分别保存")
    parser.add_argument("--workers", type=int, default=15, help="并行仿真进程数")
    parser.add_argument("--resume", action="store_true", help="恢复本机未完成的可信训练记录")
    args = parser.parse_args()
    runtime()
    output = (args.output or default_output(args.reward)).resolve()
    train(output, args.workers, args.resume, args.reward)


if __name__ == "__main__":
    main()
