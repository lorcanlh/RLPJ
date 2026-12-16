"""在标准车流的两批测试种子上评估已选定的 PPO 模型。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, pstdev

from scripts.train_ppo import (
    CONFIG, GROUP_IDS, N_ENVS, PERIOD, PRESET, REFERENCES, ROLLOUT, SEEDS_HOLDOUT, SEEDS_TEST,
    SEEDS_TRAIN, SEEDS_VAL, TOTAL, action_sampling_seed, best_candidate, default_output,
    env_kwargs, environment_config, new_env, restore_model, run_episode, runtime, training_seeds,
    write_csv, write_json,
)
from scripts.manifest_paths import artifact_path
import torch


SPLITS = {"test": SEEDS_TEST, "holdout": SEEDS_HOLDOUT}
ACTION_KEYS = [f"action_{i}_count" for i in range(CONFIG.actions)]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validate_selection(output, reward_mode="decoupled"):
    """Verify the validation records before exposing any test seed to a model."""
    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    if [r["seed"] for r in manifest] != SEEDS_TRAIN:
        raise ValueError("训练种子缺失或重复")
    initial = training_seeds()
    validation = read_csv(output / "validation.csv")
    periods = list(range(PERIOD, TOTAL + 1, PERIOD))
    if len(validation) != len(periods) * len(SEEDS_VAL) * len(SEEDS_TRAIN):
        raise ValueError("验证回合总数不正确")
    models = {}
    for item in manifest:
        s = item["seed"]
        if (item["status"] != "ok" or item["algorithm"] != "ppo" or item["val_env"] != PRESET
                or item["total_timesteps"] != TOTAL or item["initial_reset_seeds"] != initial[s]
                or item["gradient_updates"] != TOTAL // CONFIG.minibatch * CONFIG.epochs
                or item["checkpoint_every"] != PERIOD or item["rollout_length"] * N_ENVS != ROLLOUT
                or item["validation_seeds"] != SEEDS_VAL or item["train_shield"]
                or item["group_id"] != GROUP_IDS[reward_mode]
                or item["environment"] != environment_config(reward_mode)
                or item["env_kwargs"] != env_kwargs(reward_mode) or item["config"] != asdict(CONFIG)
                or item["num_envs"] != N_ENVS or item["train_env"] != PRESET):
            raise ValueError("训练设置与清单不一致")
        logs = [json.loads(line) for line in artifact_path(item["training_log"]).read_text().splitlines()]
        if [r["step"] for r in logs] != list(range(ROLLOUT, TOTAL + 1, ROLLOUT)):
            raise ValueError("训练步数不连续")
        for row in logs:
            if (row["train_seed"] != s or row["rollout_steps"] != ROLLOUT
                    or sum(row["action_counts"]) != ROLLOUT
                    or row["updates"] != row["step"] // CONFIG.minibatch * CONFIG.epochs):
                raise ValueError("训练记录不完整")
        candidates = [r for r in logs if "validation_mean_return" in r]
        if [r["step"] for r in candidates] != periods:
            raise ValueError("验证间隔与训练设置不一致")
        for i, row in enumerate(candidates):
            entries = [v for v in validation if int(v["train_seed"]) == s
                       and int(v["checkpoint_step"]) == row["step"] and v["split"] == "validation"]
            if ([int(v["episode_seed"]) for v in entries] != SEEDS_VAL
                    or any(v["eval_env"] != PRESET or v["shield_mode"] != "no" for v in entries)):
                raise ValueError("验证种子不正确")
            scores = [float(v["cumulative_return"]) for v in entries]
            reported = {
                "validation_mean_return": fmean(scores),
                "validation_std_return": pstdev(scores),
                "validation_crash_rate_pct": fmean(float(v["crash_rate_pct"]) for v in entries),
            }
            if any(not math.isclose(value, row[k], abs_tol=1e-12, rel_tol=0)
                   for k, value in reported.items()):
                raise ValueError("逐回合数据与验证统计量不符")
            if row["selected_at_step"] != (best_candidate(candidates[:i+1])["step"] == row["step"]):
                raise ValueError("验证日志中的模型选择记录不一致")
        selected = best_candidate(logs)
        path = artifact_path(item["best_checkpoint"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"权重文件的 SHA-256 校验失败，训练种子为 {s}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["train_seed"] != s or data["config"] != asdict(CONFIG)
                or data["checkpoint_step"] != selected["step"] or item["best_step"] != selected["step"]
                or data["validation_mean_return"] != selected["validation_mean_return"]
                or item["best_validation_return"] != selected["validation_mean_return"]):
            raise ValueError("选定权重与验证集最优记录不符")
        models[s] = (selected["step"], {k: v.numpy() for k, v in data["model"].items()})
    return models


def check_episodes(rows, selected, policy):
    by_key = {(r["split"], int(r["train_seed"]), int(r["episode_seed"])): r for r in rows}
    expected = {(split, s, e) for split, seeds in SPLITS.items() for s in SEEDS_TRAIN for e in seeds}
    if len(rows) != len(expected) or expected != set(by_key):
        raise ValueError("存在遗漏、重复或不属于测试集的回合")
    for (_, s, episode), row in by_key.items():
        if (row["eval_env"] != PRESET or int(row["checkpoint_step"]) != selected[s]
                or row["shield_mode"] != "no" or float(row["shield_trigger_pct"]) != 0):
            raise ValueError("测试环境、模型或动作掩码设置不正确")
        crash = float(row["crashed"])
        terminated, truncated = float(row["terminated"]), float(row["truncated"])
        length = int(row["episode_length"])
        if (row["policy"] != policy or (policy == "mode" and row["sampling_seed"] not in (None, ""))
                or (policy == "sample" and int(row["sampling_seed"]) != action_sampling_seed(s, episode))):
            raise ValueError("动作选择方式或动作采样种子不一致")
        peak = float(row["mean_max_action_probability"])
        acceleration = float(row["mean_accelerate_probability"])
        if not 0 <= acceleration <= peak <= 1 or peak < 1 / CONFIG.actions - 1e-6:
            raise ValueError("记录的动作概率超出允许范围")
        actions = list(map(int, row["action_sequence"].split()))
        if (len(actions) != length or not set(actions) <= set(range(CONFIG.actions))
                or [actions.count(i) for i in range(CONFIG.actions)] != [int(row[k]) for k in ACTION_KEYS]
                or actions.count(0) + actions.count(2) != int(row["lc_commands"])):
            raise ValueError("逐步动作与计数不一致")
        if (not 1 <= length <= 40 or crash not in (0, 1) or crash != terminated
                or not (terminated or truncated) or (truncated and length != 40)
                or float(row["crash_rate_pct"]) != 100.0 * crash):
            raise ValueError("回合长度或结束原因不一致")
        if not all(math.isfinite(float(row[k])) for k in ("cumulative_return", "mean_speed_ms")):
            raise ValueError("平均车速或累计奖励缺失")


def aggregate(rows, policy, reward_mode="decoupled"):
    def stats(part):
        crashes = sum(int(float(r["crashed"])) for r in part)
        means = {key: fmean(float(r[key]) for r in part) for key in (
            "mean_speed_ms", "episode_length", "cumulative_return", "danger_ttc_pct",
            "actual_lc_per_min", "invalid_lc_pct", "min_front_gap_m",
            "mean_max_action_probability", "mean_accelerate_probability",
        )}
        counts = {key: sum(int(r[key]) for r in part) for key in ACTION_KEYS}
        return {"episodes": len(part), "crashes": crashes,
                "crash_rate_pct": 100 * crashes / len(part), **means, **counts}

    result = {"algorithm": "ppo", "eval_env": PRESET, "policy": policy, "splits": {},
              "group_id": GROUP_IDS[reward_mode], "reward_mode": reward_mode}
    if policy == "sample":
        result["sampling_seed_rule"] = "2000000 + 100000 * train_seed + episode_seed"
    for split in SPLITS:
        part = [r for r in rows if r["split"] == split]
        per_seed = []
        for seed in SEEDS_TRAIN:
            subset = [r for r in part if int(r["train_seed"]) == seed]
            per_seed.append({"train_seed": seed, "checkpoint_step": int(subset[0]["checkpoint_step"]),
                             **stats(subset)})
        result["splits"][split] = {**stats(part), "per_seed": per_seed}
    return result


def evaluate(output, workers, verify_only, models, policy, reward_mode="decoupled"):
    if reward_mode == "source" and policy != "mode":
        raise ValueError("原始归一化奖励对照仅评估策略众数")
    chosen = {s: step for s, (step, _) in models.items()}
    prefix = "sampled_" if policy == "sample" else ""
    dest = output / f"{prefix}episodes.csv"
    summary_path = output / f"{prefix}summary.json"
    if verify_only:
        records = read_csv(dest)
        check_episodes(records, chosen, policy)
        if aggregate(records, policy, reward_mode) != json.loads(summary_path.read_text(encoding="utf-8")):
            raise ValueError("汇总结果与回合记录不一致")
        print(f"已核对所有训练日志、验证记录、选定权重和 {len(records)} 个测试回合。")
        return

    cache = output / f".{policy}_evaluation.tmp"
    manifest_sha = hashlib.sha256((output / "checkpoint_manifest.json").read_bytes()).hexdigest()
    records = []
    if cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached["manifest"] == manifest_sha:
            records = cached["rows"]
    complete = {(r["train_seed"], r["episode_seed"]) for r in records}
    tasks = [(weights, s, step, split, e) for split, seeds in SPLITS.items() for e in seeds
             for s, (step, weights) in models.items() if (s, e) not in complete]
    total = len(tasks) + len(complete)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        jobs = [pool.submit(run_episode, task, policy, reward_mode) for task in tasks]
        for job in as_completed(jobs):
            records.append(job.result())
            if len(records) % 25 == 0:
                write_json(cache, {"manifest": manifest_sha, "rows": records})
                print(f"已完成 {len(records)}/{total} 个测试回合。", flush=True)

    check_episodes(records, chosen, policy)
    records.sort(key=lambda row: (row["train_seed"], row["episode_seed"]))
    write_csv(dest, records)
    summary = aggregate(records, policy, reward_mode)
    write_json(summary_path, summary)
    cache.unlink(missing_ok=True)
    for split, group in summary["splits"].items():
        print(f"{split} 共 {group['episodes']} 个回合，碰撞 {group['crashes']} 个回合，"
              f"平均车速 {group['mean_speed_ms']:.3f} m/s。", flush=True)


@torch.inference_mode()
def action_example(output, models, split="test"):
    """Replay both policies from one starting observation and compare the saved outcomes."""
    train_seed, episode_seed = 1, SPLITS[split][0]
    step, weights = models[train_seed]
    model = restore_model(weights)
    sample_seed = action_sampling_seed(train_seed, episode_seed)
    result = {
        "train_seed": train_seed, "episode_seed": episode_seed, "checkpoint_step": step,
        "eval_env": PRESET, "sampling_seed": sample_seed,
        "action_names": ["向左换道", "保持", "向右换道", "加速", "减速"],
    }
    for policy, filename in (("mode", "episodes.csv"), ("sample", "sampled_episodes.csv")):
        found = [r for r in read_csv(output / filename)
                 if int(r["train_seed"]) == train_seed and int(r["episode_seed"]) == episode_seed]
        if (len(found) != 1 or found[0]["split"] != split or int(found[0]["checkpoint_step"]) != step
                or found[0]["policy"] != policy):
            raise ValueError(f"{filename} 中的示例回合或权重信息不符")
        saved = found[0]
        if saved["sampling_seed"] != (str(sample_seed) if policy == "sample" else ""):
            raise ValueError("示例回合的动作采样种子不符")
        rng = torch.Generator().manual_seed(sample_seed)
        env = new_env(metrics=True, occlusion=True)
        actions, maxima, acceleration = [], [], []
        try:
            obs, _ = env.reset(seed=episode_seed)
            for _ in range(int(env.unwrapped.config["duration"])):
                x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                probs = model.actor(x).softmax(dim=-1)[0]
                if not actions:
                    first = probs.tolist()
                    if result.setdefault("probabilities", first) != first:
                        raise ValueError("两种动作选择方式的初始概率不一致")
                action = probs.argmax() if policy == "mode" else torch.multinomial(probs, 1, generator=rng)
                actions.append(int(action.item()))
                acceleration.append(float(probs[3]))
                maxima.append(float(probs.max()))
                obs, _, terminated, truncated, info = env.step(actions[-1])
                if terminated or truncated:
                    metrics = dict(info["episode_metrics"])
                    break
            else:
                raise RuntimeError("示例回合未按预期结束")
        finally:
            env.close()
        metrics.update(mean_accelerate_probability=fmean(acceleration),
                       mean_max_action_probability=fmean(maxima))
        if actions != [int(a) for a in saved["action_sequence"].split()]:
            raise ValueError("示例回合重放时的动作序列与记录不符")
        for name, number in metrics.items():
            if not math.isfinite(number) and saved[name] == "":
                continue
            if not math.isclose(number, float(saved[name]), abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"示例回合的 {name} 与记录不符")
        result[f"{policy}_actions"] = actions
        result[f"{policy}_accelerate_probabilities"] = acceleration
        result[f"{policy}_crashed"] = bool(metrics["crashed"])
        result[f"{policy}_mean_speed_ms"] = metrics["mean_speed_ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", choices=REFERENCES, default="decoupled",
                        help="默认评估分项奖励组。source 评估 T1-norm 对应的 PPO 对照")
    parser.add_argument("--output", type=Path, help="含模型清单的目录，也是测试结果的保存目录")
    parser.add_argument("--workers", type=int, default=15, help="并行评测进程数")
    parser.add_argument("--policy", choices=("both", "mode", "sample"),
                        help="分项奖励组默认运行众数与采样两种评测。原始归一化奖励组只用众数")
    parser.add_argument("--action-example", action="store_true", help="仅重放第 15 页两批测试中的四条示例轨迹")
    parser.add_argument("--verify-only", action="store_true",
                        help="只核对已有文件。若同时指定 --action-example，则重放示例并核对记录")
    args = parser.parse_args()
    runtime()
    output = (args.output or default_output(args.reward)).resolve()
    selection = args.policy or ("mode" if args.reward == "source" else "both")
    if args.reward == "source" and selection != "mode":
        parser.error("原始归一化奖励对照仅评估策略众数")
    models = validate_selection(output, args.reward)
    if args.action_example:
        if args.reward != "decoupled" or selection != "both":
            parser.error("动作示例需要分项奖励组的策略众数和动作采样两种结果")
        example = {s: action_example(output, models, s) for s in SPLITS}
        path = output / "action_example.json"
        if args.verify_only:
            if example != json.loads(path.read_text(encoding="utf-8")):
                raise ValueError("已保存的动作示例与独立重放结果不一致")
            print("已核对两组初始动作概率、四条完整动作序列及其回合指标。")
        else:
            write_json(path, example)
            print("已重放四条轨迹，并生成 action_example.json。")
        return
    for policy in (("mode", "sample") if selection == "both" else (selection,)):
        print("按策略众数评估" if policy == "mode" else "按策略概率采样的补充诊断", flush=True)
        evaluate(output, args.workers, args.verify_only, models, policy, args.reward)


if __name__ == "__main__":
    main()
