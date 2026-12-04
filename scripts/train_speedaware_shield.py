"""隔离的「速度相关阈值重训 Train+Test Shield」实验 + 两层 Bootstrap。

与正式 36 run 完全隔离：通过 PJ_SPEED_AWARE_MASK=1 打开 envs/kinematics.py
里的速度相关掩码（默认关闭），独立 checkpoint 目录与独立 manifest，
不写 results/checkpoint_manifest.json。

流程：3 个训练种子重训 T6-shield 配置 -> Dense 上 100 个固定测试回合 ->
与正式 T6_shield__Dense__alpha1p0__train_test 的 3x100 结果配对 ->
两层 Bootstrap（训练种子 + 测试种子同时重采样，B=10,000）。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["PJ_SPEED_AWARE_MASK"] = "1"
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.exp_registry import SEEDS_TEST, SEEDS_VAL
from envs.make_env import make_env
from scripts.policy_utils import rollout_episode
from scripts.render_demo import make_agent
from scripts.train import run_one

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
TABLES = ROOT / "report" / "tables"
SUFFIX = os.environ.get("PJ_SA_SUFFIX", "")
CKPT = RESULTS / ("speedaware_checkpoints" + SUFFIX)
LOGS = RESULTS / ("speedaware_training_logs" + SUFFIX)
MANIFEST = RESULTS / ("speedaware_checkpoint_manifest" + SUFFIX + ".json")
GROUP = "T6-shield"
TOTAL_TIMESTEPS = int(os.environ.get("PJ_SA_TIMESTEPS", "6000"))
NUM_ENVS = 8
CHECKPOINT_EVERY = 3000
B = 10000
BOOT_SEED = 20261204
BASELINE_ID = "T6_shield__Dense__alpha1p0__train_test"


def train_all():
    CKPT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    tasks = [{
        "group_id": GROUP,
        "seed": int(seed),
        "num_envs": NUM_ENVS,
        "total_timesteps": TOTAL_TIMESTEPS,
        "checkpoint_every": CHECKPOINT_EVERY,
        "validation_seeds": SEEDS_VAL,
        "checkpoint_dir": str(CKPT / f"speedaware_seed{seed}"),
        "log_dir": str(LOGS),
    } for seed in (0, 1, 2)]
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=3, mp_context=context) as pool:
        summaries = list(pool.map(run_one, tasks))
    MANIFEST.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    failed = [s for s in summaries if s.get("status") != "ok"]
    print("training done", len(summaries) - len(failed), "ok /", len(summaries), flush=True)
    if failed:
        print(json.dumps(failed, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit("speed-aware retraining failed")
    return summaries


def eval_seed(seed: int):
    summaries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entry = next(s for s in summaries if int(s["seed"]) == seed)
    agent = make_agent(GROUP, seed, entry["best_checkpoint"], float(entry["alpha_train"]))
    env = make_env("Dense", k=8, crash_penalty=3.0, lc_penalty=0.05,
                   reward_mode="decoupled", normalize_reward=False,
                   collision_reward=-1.0, p_brake_override=None,
                   record_metrics=True)
    rows = []
    for episode_seed in SEEDS_TEST:
        result = rollout_episode(agent, env, int(episode_seed),
                                 alpha_eval=1.0, shield_mode="train_test")
        metrics = dict(result["metrics"])
        rows.append({"train_seed": seed, "episode_seed": int(episode_seed),
                     "crash_rate_pct": float(metrics.get("crash_rate_pct", 0.0)),
                     "mean_speed_ms": float(metrics.get("mean_speed_ms", 0.0)),
                     "shield_trigger_pct": float(metrics.get("shield_trigger_pct", 0.0)),
                     "episode_length": float(metrics.get("episode_length", 0.0))})
    env.close()
    print("eval seed", seed, "done", flush=True)
    return rows


def two_level_bootstrap(delta: np.ndarray):
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty(B)
    for k in range(B):
        si = rng.choice(3, 3, replace=True)
        ei = rng.choice(100, 100, replace=True)
        draws[k] = delta[np.ix_(si, ei)].mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    tail = min(int(np.count_nonzero(draws >= 0) + 1), int(np.count_nonzero(draws <= 0) + 1))
    p = min(1.0, 2.0 * tail / (B + 1))
    return float(lo), float(hi), float(p), draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if not args.eval_only:
        train_all()

    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=3, mp_context=context) as pool:
        parts = list(pool.map(eval_seed, (0, 1, 2)))
    ours = pd.DataFrame([r for part in parts for r in part])
    ours.to_csv(RESULTS / ("speedaware_eval_episodes" + SUFFIX + ".csv"), index=False)

    ep = pd.read_csv(RESULTS / "eval_episodes.csv")
    base = ep[ep.eval_id == BASELINE_ID].pivot_table(
        index="train_seed", columns="episode_seed", values="crash_rate_pct")
    new = ours.pivot_table(index="train_seed", columns="episode_seed",
                           values="crash_rate_pct")
    if base.shape != (3, 100) or new.shape != (3, 100) or not base.columns.equals(new.columns):
        raise SystemExit("panel misaligned: " + str((base.shape, new.shape)))
    delta = new.to_numpy() - base.to_numpy()
    lo, hi, p, draws = two_level_bootstrap(delta)

    per_seed = []
    for s in (0, 1, 2):
        per_seed.append({
            "train_seed": s,
            "fixed_crash_pct": round(float(base.loc[s].mean()), 2),
            "speed_aware_crash_pct": round(float(new.loc[s].mean()), 2),
            "fixed_speed_ms": round(float(ep[(ep.eval_id == BASELINE_ID) &
                                             (ep.train_seed == s)].mean_speed_ms.mean()), 2),
            "speed_aware_speed_ms": round(float(ours[ours.train_seed == s].mean_speed_ms.mean()), 2),
        })
    summary = {
        "point_estimate_pp": round(float(delta.mean()), 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "p_two_sided": round(p, 6),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "n_train_seeds": 3, "n_paired_episode_seeds": 100, "n_bootstrap": B,
        "bootstrap_seed": BOOT_SEED,
        "total_timesteps_per_run": TOTAL_TIMESTEPS,
        "baseline_id": BASELINE_ID,
        "per_seed": per_seed,
        "caveats": [
            "这是真正重新训练的实验：训练探索、回放 TD 目标与评估掩码全部使用速度相关阈值（PJ_SPEED_AWARE_MASK=1），3 个独立训练种子。",
            f"重训预算为 {TOTAL_TIMESTEPS:,} 环境步（正式组为 30,000 步 / 15,000 updates）；"
            + ("短预算下 epsilon 衰减未完成、探索率偏高，只作方向性对照。"
               if TOTAL_TIMESTEPS < 30000 else "与正式组同预算，可直接比较绝对性能。"),
            "两层 Bootstrap 同时重采样 3 个训练种子与 100 个配对测试回合，B=10,000，固定种子 20261204；p 值加一校正。",
            "只有 3 个独立训练重复，训练层重采样信息有限；区间仍偏乐观，结论限定在该训练预算与 Dense 设定。",
            "单组单对比，未做多重比较校正；这不是对全部 8 组碰撞率结论的重新检验。",
        ],
    }
    (RESULTS / ("speedaware_retrain" + SUFFIX + ".json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# 速度相关阈值重训 Train+Test Shield（两层 Bootstrap）", "",
             f"- 3 个训练种子 × {TOTAL_TIMESTEPS:,} 步重训；Dense 上 3 × 100 个固定测试回合；对照组 {BASELINE_ID}。",
             f"- 碰撞率差（重训 − 固定阈值训练）= {summary['point_estimate_pp']} 个百分点，"
             f"两层 95% CI [{lo:.2f}, {hi:.2f}]，双侧 p = {p:.4f}。",
             "", "| 训练种子 | 固定阈值碰撞率 % | 速度相关重训碰撞率 % | 固定阈值速度 | 重训速度 |",
             "| --- | --- | --- | --- | --- |"]
    for r in per_seed:
        lines.append(f"| {r['train_seed']} | {r['fixed_crash_pct']} | {r['speed_aware_crash_pct']} | "
                     f"{r['fixed_speed_ms']} | {r['speed_aware_speed_ms']} |")
    lines += ["", "## 口径与边界", ""] + ["- " + c for c in summary["caveats"]]
    (RESULTS / ("speedaware_retrain" + SUFFIX + ".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/train_speedaware_shield.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize",
           r"\caption{速度相关阈值重训 Train+Test Shield 与固定阈值组的逐训练种子对照。}",
           r"\begin{tabular}{ccccc}\toprule",
           r"种子 & 固定阈值碰撞率 \% & 重训碰撞率 \% & 固定阈值速度 & 重训速度 \\\midrule"]
    for r in per_seed:
        tex.append(f"{r['train_seed']} & {r['fixed_crash_pct']} & {r['speed_aware_crash_pct']} & "
                   f"{r['fixed_speed_ms']} & {r['speed_aware_speed_ms']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / ("speedaware_retrain" + SUFFIX + "_table.tex")).write_text("\n".join(tex) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    x = np.arange(3)
    w = 0.36
    axes[0].bar(x - w / 2, [r["fixed_crash_pct"] for r in per_seed], w,
                label="fixed-threshold training", color="#526579")
    axes[0].bar(x + w / 2, [r["speed_aware_crash_pct"] for r in per_seed], w,
                label="speed-aware retraining", color="#178f85")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["seed 0", "seed 1", "seed 2"], fontsize=9)
    axes[0].set_ylabel("crash rate (%)", fontsize=11)
    axes[0].set_title("Per-training-seed crash rate (Dense)", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].hist(draws, bins=55, color="#9fb8cb", edgecolor="none")
    axes[1].axvline(float(delta.mean()), color="#178f85", lw=2, label="point estimate")
    axes[1].axvline(0, color="#13263d", lw=1.2, ls="--")
    axes[1].set_xlabel("crash-rate difference (pp), two-level bootstrap", fontsize=10)
    axes[1].set_title(f"95% CI [{lo:.2f}, {hi:.2f}]", fontsize=11)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / ("fig_speedaware_retrain" + SUFFIX + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / ("fig_speedaware_retrain" + SUFFIX + ".pdf"), bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({"point_estimate_pp": summary["point_estimate_pp"],
                      "ci95": summary["ci95"], "p": summary["p_two_sided"],
                      "per_seed": per_seed}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
