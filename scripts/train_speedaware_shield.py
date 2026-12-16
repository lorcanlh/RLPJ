"""比较固定车距阈值与随车速变化的阈值在训练和测试中的效果。

补充实验使用独立的权重目录和模型清单。三个训练种子各对应一个 IQN 模型，
每个模型在拥挤车流中使用同一组测试种子，与主实验的固定阈值组配对。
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

from configs.exp_registry import SEEDS_TEST, SEEDS_VAL, TRAIN_HYPERPARAMS
from envs.make_env import make_env
from scripts.policy_utils import rollout_episode
from scripts.render_demo import make_agent
from scripts.train import run_one

if __package__:
    from .report_plot_style import ACCENT, INK, MUTED, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, INK, MUTED, save_report_figure, use_report_fonts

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


def train_all(legacy_reset_seeds=False):
    CKPT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    tasks = [{
        "group_id": GROUP,
        "seed": int(seed),
        "legacy_reset_seeds": legacy_reset_seeds,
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


def training_note(steps: int) -> str:
    hp = TRAIN_HYPERPARAMS
    baseline = hp["total_timesteps"]
    decay = hp["epsilon_decay_steps"]
    updates = int(baseline * hp["utd"])
    if steps == baseline:
        return (f"两组每次训练均与环境交互 {baseline:,} 步，更新参数 {updates:,} 次。"
                f"探索概率 ε 在前 {decay:,} 步内由 {hp['epsilon_start']} 线性降至 {hp['epsilon_end']}，此后保持不变。")
    note = (f"固定阈值组每次训练 {baseline:,} 步，更新参数 {updates:,} 次。"
            f"可变阈值组每次训练 {steps:,} 步。")
    if steps < decay:
        progress = "一半" if 2 * steps == decay else f" {steps / decay:.1%}"
        note += (f"按训练设置，探索概率 ε 在前 {decay:,} 步内由 {hp['epsilon_start']} 线性降至 {hp['epsilon_end']}。"
                 f"可变阈值组结束训练时，这一衰减过程仅完成了{progress}。")
    return note + "两组训练步数不同，结果仅供探索性比较，无法将差异单独归因于车距阈值。"


def write_summary(summary: dict) -> None:
    """Write the two readable summaries from the saved paired results."""
    steps = summary["total_timesteps_per_run"]
    trains = summary["n_train_seeds"]
    tests = summary["n_paired_episode_seeds"]
    summary["caveats"] = [
        "可变阈值组根据本车车速和接近前车的速度调整所需净距。训练和测试时均按此规则选择动作，经验回放也保存了下一状态对应的动作掩码。",
        training_note(steps),
        "每次训练均选取验证集平均累计奖励最高的模型。训练步数指每次训练的总步数，选定的模型可能来自更早的训练阶段。",
        f"对训练种子和测试种子均相同的回合进行配对，再分别对 {trains} 个训练种子和 {tests} 个测试种子有放回地抽样。"
        f"双向重采样共进行 {summary['n_bootstrap']:,} 次，随机种子为 {summary['bootstrap_seed']}。双侧 p 值采用加一校正。",
        f"每组仅有 {trains} 次独立训练，置信区间可能偏窄。主实验针对 8 组碰撞率比较进行的 Holm 校正未包括本项比较。结果限于上述训练条件和拥挤车流。",
    ]
    stem = "speedaware_retrain" + SUFFIX
    (RESULTS / (stem + ".json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lo, hi = summary["ci95"]
    lines = [
        f"# 随车速调整车距阈值的 IQN 训练实验（{steps:,} 步）", "",
        "两组 IQN 均在标准车流中训练，在拥挤车流中测试。训练和测试时均使用动作掩码。"
        f"固定阈值组采用主实验配置 `{summary['baseline_id']}`，可变阈值组使用随车速变化的阈值重新训练。", "",
        f"每组使用 {trains} 个训练种子。各模型使用相同的 {tests} 个测试种子，因此每组共测试 {trains * tests} 个回合。"
        f"两组碰撞率之差（可变阈值组减去固定阈值组）为 {summary['point_estimate_pp']} 个百分点，"
        f"95% 置信区间为 [{lo:.2f}, {hi:.2f}] 个百分点，双侧 p 值为 {summary['p_two_sided']}。", "",
        "| 训练种子 | 固定阈值组碰撞率（%） | 可变阈值组碰撞率（%） | 固定阈值组平均车速（m/s） | 可变阈值组平均车速（m/s） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in summary["per_seed"]:
        lines.append(f"| {r['train_seed']} | {r['fixed_crash_pct']} | {r['speed_aware_crash_pct']} | "
                     f"{r['fixed_speed_ms']} | {r['speed_aware_speed_ms']} |")
    lines += ["", "## 训练设置与结果解释", ""] + ["- " + c for c in summary["caveats"]]
    (RESULTS / (stem + ".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_retraining(summary: dict, draws: np.ndarray, point: float) -> None:
    """比较各训练种子的碰撞率，并绘制配对差值的双向重采样分布。"""
    use_report_fonts()
    fig, (rates, hist) = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    rows = summary["per_seed"]
    x = np.arange(len(rows))
    for offset, field, name, steps, color in (
        (-0.18, "fixed_crash_pct", "固定阈值", TRAIN_HYPERPARAMS["total_timesteps"], MUTED),
        (0.18, "speed_aware_crash_pct", "可变阈值", summary["total_timesteps_per_run"], ACCENT),
    ):
        bars = rates.bar(x + offset, [r[field] for r in rows], 0.32, color=color,
                         label=f"{name}（{steps:,} 步）")
        rates.bar_label(bars, fmt="%g%%", padding=3, fontsize=10, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
    rates.set_xticks(x, [f"训练种子 {r['train_seed']}" for r in rows])
    rates.set_ylabel("碰撞率（%）")
    rates.set_ylim(0, 115)
    rates.set_yticks([0, 25, 50, 75, 100])
    rates.set_title("拥挤车流中各训练种子的碰撞率", pad=26)

    lo, hi = summary["ci95"]
    hist.hist(draws, bins=55, color="#94BEBB", edgecolor="none")
    hist.axvline(point, color=ACCENT, lw=2, label=f"点估计 {point:.2f}".replace("-", "−"))
    hist.axvspan(lo, hi, color=ACCENT, alpha=0.12, zorder=0,
                 label=f"95% 置信区间 [{lo:.2f}, {hi:.2f}]".replace("-", "−"))
    hist.axvline(0, color=MUTED, lw=1.2, ls="--")
    hist.set_xlabel("碰撞率之差（可变阈值组 − 固定阈值组，百分点）")
    hist.set_ylabel("重采样次数")
    hist.set_title("碰撞率之差的双向重采样分布", pad=26)
    for ax in (rates, hist):
        ax.grid(axis="y")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2,
                  handlelength=1.3, handletextpad=0.5, columnspacing=1.3, borderaxespad=0)
    save_report_figure(fig, "fig_speedaware_retrain" + SUFFIX, FIGS)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--legacy-reset-seeds", action="store_true",
                        help="Reproduce the original vector reset seeds, including the documented overlap.")
    args = parser.parse_args()
    if not args.eval_only:
        train_all(args.legacy_reset_seeds)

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
    }
    write_summary(summary)

    tex = ["% 由 scripts/train_speedaware_shield.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{5pt}",
           r"\caption{拥挤车流下各训练种子的测试结果。固定阈值组训练 30,000 步，"
           rf"阈值随速度变化的组训练 {TOTAL_TIMESTEPS:,} 步。}}",
           r"\begin{tabular}{crrrr}\toprule",
           r"训练种子 & \multicolumn{2}{c}{碰撞率 (\%)} & \multicolumn{2}{c}{平均车速 (m/s)} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r" & 固定阈值 & 阈值随速度变化 & 固定阈值 & 阈值随速度变化 \\\midrule"]
    for r in per_seed:
        tex.append(f"{r['train_seed']} & {r['fixed_crash_pct']} & {r['speed_aware_crash_pct']} & "
                   f"{r['fixed_speed_ms']} & {r['speed_aware_speed_ms']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / ("speedaware_retrain" + SUFFIX + "_table.tex")).write_text("\n".join(tex) + "\n", encoding="utf-8")

    plot_retraining(summary, draws, float(delta.mean()))

    print(json.dumps({"point_estimate_pp": summary["point_estimate_pp"],
                      "ci95": summary["ci95"], "p": summary["p_two_sided"],
                      "per_seed": per_seed}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
