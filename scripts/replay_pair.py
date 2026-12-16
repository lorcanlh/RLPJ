"""Reproduce one paired dot from slide 17, without training or changing results."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from configs.exp_registry import SEEDS_HOLDOUT, SEEDS_TEST, SEEDS_TRAIN
from scripts.manifest_paths import artifact_path

RESULTS = ROOT / "results"
ALPHAS = (1.0, 0.25)
ACTIONS = ("向左换道", "保持", "向右换道", "加速", "减速")


@lru_cache(maxsize=2)
def pairs_by_seed(table):
    # Each process reads each table at most once during a batch export.
    groups = {}
    with table.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if (r["group_id"] == "T3-iqn" and r["eval_env"] == "Nominal" and
                    r["shield_mode"] == "no" and float(r["alpha_eval"]) in ALPHAS):
                groups.setdefault((int(r["train_seed"]), int(r["episode_seed"])), []).append(r)
    return groups


def recorded_pair(train_seed, episode_seed):
    if episode_seed in SEEDS_HOLDOUT:
        table = RESULTS / "controls/holdout_episodes.csv"
    elif episode_seed in SEEDS_TEST:
        table = RESULTS / "eval_episodes.csv"
    else:
        raise ValueError("测试种子应在原测试范围 20000–20099 或复测范围 30000–30099 内")
    rows = pairs_by_seed(table).get((train_seed, episode_seed), [])
    pair = {float(row["alpha_eval"]): row for row in rows}
    if len(rows) != 2 or set(pair) != set(ALPHAS) or len({r["checkpoint_step"] for r in rows}) != 1:
        raise ValueError(f"{table.name} 中同一模型的配对记录不完整，或存在重复的回合记录")
    return pair


def summarize(alpha, metrics):
    outcome = "碰撞" if float(metrics["crashed"]) else "未碰撞"
    return (f"α = {alpha:.2f}   {int(metrics['episode_length']):2d} 秒   {outcome}   "
            f"平均车速 {float(metrics['mean_speed_ms']):.2f} m/s")


def verify(metrics, record):
    for key in ("crashed", "episode_length", "mean_speed_ms", "cumulative_return"):
        if not math.isclose(float(metrics[key]), float(record[key]), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"α = {record['alpha_eval']} 时，指标 {key} 与原始记录不符"
                             f"（本次仿真为 {metrics[key]}，原始记录为 {record[key]}）")


@lru_cache(maxsize=3)
def load_model(train_seed, checkpoint_step):
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    runs = [r for r in manifest if r["group_id"] == "T3-iqn" and r["seed"] == train_seed]
    if len(runs) != 1 or runs[0]["best_step"] != checkpoint_step:
        raise ValueError("权重清单与评估选用的模型不符")
    run = runs[0]
    path = artifact_path(run["best_checkpoint"])
    if not path.is_file():
        raise ValueError(f"未找到 {path.name}。请在完整提交包中运行，或使用 --records-only 查看原始记录")

    import torch
    from scripts.render_demo import make_agent

    torch.set_num_threads(1)
    return make_agent("T3-iqn", train_seed, path, run["alpha_train"])


def replay(train_seed, episode_seed, pair, *, verbose=False):
    agent = load_model(train_seed, int(pair[1.0]["checkpoint_step"]))
    import numpy as np
    from scripts.render_demo import make_demo_env
    from scripts.policy_utils import rollout_episode

    traces = []
    for alpha in ALPHAS:
        env = make_demo_env("Nominal", "T3-iqn")
        try:
            result = rollout_episode(agent, env, episode_seed, alpha_eval=alpha, collect_frames=True)
        finally:
            env.close()
        if verbose:
            print(summarize(alpha, result["metrics"]))
        verify(result["metrics"], pair[alpha])
        traces.append(result["frames"])
    for step, (a, b) in enumerate(zip(*traces), 1):
        if not np.array_equal(a["obs"], b["obs"]):
            raise ValueError(f"第 {step} 步选择动作前，两种策略的观测已不一致")
        if a["action"] != b["action"]:
            if verbose:
                print(f"第 {step} 步，两种策略在相同的观测下首次选择了不同的动作。")
                for alpha, frame in zip(ALPHAS, (a, b)):
                    scores = "  ".join(f"{label} {q:+.3f}" for label, q in
                                       zip(ACTIONS, frame["q_values"], strict=True))
                    print(f"α = {alpha:.2f}   所选动作为“{ACTIONS[frame['action']]}”   {scores}")
            return step, a["action"], b["action"]
    if len(traces[0]) != len(traces[1]):
        raise ValueError("相同的指令产生了不同的回合长度")
    if verbose:
        print("在这两个回合中，两种策略每一步选择的动作均相同。")
    return 0, -1, -1


def export_one(key):
    train, seed = key
    pair = recorded_pair(train, seed)
    return train, seed, pair[1.0]["checkpoint_step"], *replay(train, seed, pair)


def export_all(workers, resume_dir=None):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    if resume_dir:
        resume_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        for p in (Path(__file__), RESULTS / "eval_episodes.csv", RESULTS / "controls/holdout_episodes.csv",
                  RESULTS / "checkpoint_manifest.json"):
            digest.update(p.read_bytes())
        for r in json.loads((RESULTS / "checkpoint_manifest.json").read_text()):
            if r["group_id"] == "T3-iqn":
                digest.update(artifact_path(r["best_checkpoint"]).read_bytes())
    keys = [(t, s) for t in SEEDS_TRAIN for s in SEEDS_TEST + SEEDS_HOLDOUT]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows, jobs = {}, {}
        for key in keys:
            cache = resume_dir / f"{digest.hexdigest()}-{key[0]}-{key[1]}.json" if resume_dir else None
            if cache and cache.is_file():
                rows[key] = json.loads(cache.read_text(encoding="utf-8"))
            else:
                jobs[pool.submit(export_one, key)] = key, cache
        print(f"读取已有记录 {len(rows)}/{len(keys)} 对", flush=True)
        for job in as_completed(jobs):
            key, cache = jobs[job]
            rows[key] = job.result()
            if cache:
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(rows[key]), encoding="utf-8")
                temp.replace(cache)
            if len(rows) % 20 == 0:
                print(f"已核对 {len(rows)}/{len(keys)} 对", flush=True)
    path = RESULTS / "controls/first_decisions.csv"
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["train_seed", "episode_seed", "checkpoint_step", "step", "mean_action", "tail_action"])
        writer.writerows(rows[key] for key in keys)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="复现第 17 页中同一 IQN 模型在 α = 1 和 α = 0.25 下的配对测试")
    parser.add_argument("--train-seed", type=int, choices=SEEDS_TRAIN, default=0, help="训练种子，默认为 0")
    parser.add_argument("--episode-seed", type=int, default=20002,
                        help="测试种子，默认为 20002。原测试使用 20000–20099，复测使用 30000–30099")
    parser.add_argument("--records-only", action="store_true", help="仅查看原始记录，无需模型权重和第三方库")
    parser.add_argument("--export", action="store_true", help="复现全部 600 对测试回合，导出首次选择不同动作的步数及相应动作")
    parser.add_argument("--workers", type=int, default=8, help="批量导出时的并行进程数")
    parser.add_argument("--resume-dir", type=Path, help="保存已复现的回合记录，仅供本次批量导出中断后继续使用")
    options = parser.parse_args()
    try:
        if options.export:
            if options.records_only:
                parser.error("--export 需要重新仿真，不能同时选择 --records-only")
            export_all(options.workers, options.resume_dir)
            return
        pair = recorded_pair(options.train_seed, options.episode_seed)
        print(f"标准车流   训练种子 {options.train_seed}   测试种子 {options.episode_seed}   "
              f"选定模型的训练步数 {pair[1.0]['checkpoint_step']}   未使用动作掩码")
        if options.records_only:
            print("以下为原始记录，本次未运行仿真。")
            for alpha in ALPHAS:
                print(summarize(alpha, pair[alpha]))
        else:
            replay(options.train_seed, options.episode_seed, pair, verbose=True)
            print("✓ 两个回合的碰撞情况、回合时长、平均车速和累计奖励均与原始记录一致。")
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(1, f"无法完成核对，{exc}\n")


if __name__ == "__main__":
    main()
