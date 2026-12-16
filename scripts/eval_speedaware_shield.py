"""固定 T6-shield 的模型权重，比较拥挤车流中两种动作掩码阈值的测试结果。

本实验仅在测试时改变阈值。使用随车速变化的阈值重新训练模型的实验见
scripts/train_speedaware_shield.py。
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.exp_registry import SEEDS_TEST
from envs.kinematics import compute_safe_mask, feature_ranges_from_env
from envs.make_env import make_env
from scripts.analyze_shield_mechanism import compute_mask as speed_mask
from scripts.render_demo import make_agent

if __package__:
    from .report_plot_style import ACCENT, INK, MUTED, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, INK, MUTED, save_report_figure, use_report_fonts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
TABLES = ROOT / "report" / "tables"
N_EPISODES = 40
GROUP = "T6-shield"
SEED = 0


def load_agent():
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    entry = next(e for e in manifest
                 if e.get("group_id") == GROUP and int(e.get("seed")) == SEED
                 and e.get("status") == "ok")
    return make_agent(GROUP, SEED, entry["best_checkpoint"], float(entry["alpha_train"]))


def run(speed_aware: bool) -> pd.DataFrame:
    agent = load_agent()
    env = make_env("Dense", k=8, crash_penalty=3.0, lc_penalty=0.05,
                   reward_mode="decoupled", normalize_reward=False,
                   collision_reward=-1.0, p_brake_override=None,
                   record_metrics=True)
    ranges = feature_ranges_from_env(env)
    rows = []
    for episode_seed in SEEDS_TEST[:N_EPISODES]:
        obs, info = env.reset(seed=int(episode_seed))
        for _ in range(40):
            mask = (speed_mask(obs, ranges, True) if speed_aware
                    else compute_safe_mask(obs, ranges))
            actions, _, q_values = agent.select_actions(
                obs[None], mask[None], epsilon=0.0, alpha_eval=1.0)
            executed = int(actions[0])
            raw = int(np.argmax(q_values[0]))
            env.set_shield_trigger(executed != raw)
            obs, _, terminated, truncated, info = env.step(executed)
            if terminated or truncated:
                break
        metrics = dict(info.get("episode_metrics") or env.get_episode_metrics())
        rows.append({"rule": "speed-aware" if speed_aware else "fixed",
                     "episode_seed": int(episode_seed), **metrics})
    env.close()
    print("done", "speed-aware" if speed_aware else "fixed", flush=True)
    return pd.DataFrame(rows)


def plot_test_thresholds(summary: pd.DataFrame) -> None:
    """固定模型权重，比较不同测试阈值下的碰撞率。"""
    use_report_fonts()
    fig, ax = plt.subplots(figsize=(6.3, 3.4), layout="constrained")
    rates = summary.set_index("rule").loc[["fixed", "speed-aware"], "crash_pct"]
    x = np.arange(len(rates))
    bars = ax.bar(x, rates, 0.52, color=[MUTED, ACCENT])
    ax.bar_label(bars, fmt="%.1f%%", padding=3, color=INK, fontsize=11,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
    ax.set_xticks(x, ["固定车距阈值", "车距阈值随车速变化"])
    ax.set_xlim(-0.56, 1.56)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("碰撞率（%）")
    ax.grid(axis="y")
    ax.set_title("拥挤车流中的车距阈值与碰撞率", pad=25)
    ax.text(0.5, 1.02, f"两组使用同一个 {GROUP} 模型和相同的 {N_EPISODES} 个测试种子。",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=10, color=MUTED)
    save_report_figure(fig, "fig_shield_inference_threshold", FIGS)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        parts = list(pool.map(run, (False, True)))
    both = pd.concat(parts, ignore_index=True)
    both.to_csv(RESULTS / "analysis/shield_inference_threshold.csv", index=False)
    summary = (both.groupby("rule")
               .agg(crash_pct=("crash_rate_pct", "mean"),
                    speed_ms=("mean_speed_ms", "mean"),
                    danger_pct=("danger_ttc_pct", "mean"),
                    trigger_pct=("shield_trigger_pct", "mean"),
                    length=("episode_length", "mean"))
               .reset_index().round(2))
    fixed = float(summary.loc[summary.rule == "fixed", "crash_pct"].iloc[0])
    aware = float(summary.loc[summary.rule == "speed-aware", "crash_pct"].iloc[0])
    out = {
        "group": GROUP, "train_seed": SEED, "eval_env": "Dense",
        "episodes_per_rule": N_EPISODES,
        "summary": summary.to_dict("records"),
        "fixed_crash_pct": fixed, "speed_aware_crash_pct": aware,
        "difference_pp": round(aware - fixed, 2),
        "caveats": [
            "两组都使用同一个 T6-shield 模型，仅在测试时改变动作掩码的阈值。",
            "可变阈值根据本车车速和两车的接近速度调整所需净距。",
            f"本实验仅使用 1 个训练种子，每组测试 {N_EPISODES} 个回合。结果仅供探索性比较，未纳入主实验的配对统计检验。",
            "另有一组实验在训练时也采用了可变阈值。使用 3 个训练种子重新训练的结果见 results/speedaware_retrain_full.md。",
        ],
    }
    (RESULTS / "analysis/shield_inference_threshold.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    labels = {"fixed": "固定", "speed-aware": "随速度变化"}
    lines = ["# 固定模型权重时不同动作掩码阈值的比较", "",
             f"本实验采用 {GROUP} 组中训练种子为 {SEED} 的模型，按验证集平均累计奖励最高的原则选取权重。"
             f"两组均在拥挤车流中使用相同的 {N_EPISODES} 个测试种子。", "",
             f"采用固定阈值时，碰撞率为 {fixed}%。采用随速度变化的阈值时，碰撞率为 {aware}%。"
             f"后者与前者的差值为 {out['difference_pp']} 个百分点。", "",
             "| 车距阈值 | 碰撞率（%） | 平均车速（m/s） | 危险步占比（%） | 掩码触发率（%） | 平均回合长度（步） |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in summary.to_dict("records"):
        lines.append(f"| {labels[r['rule']]} | {r['crash_pct']} | {r['speed_ms']} | "
                     f"{r['danger_pct']} | {r['trigger_pct']} | {r['length']} |")
    lines += ["", "## 比较方法与适用范围", ""] + ["- " + c for c in out["caveats"]]
    (RESULTS / "analysis/shield_inference_threshold.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/eval_speedaware_shield.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{固定 T6-shield 模型参数时，两种车距阈值下的测试结果。两组使用相同的 40 个测试种子。}",
           r"\begin{tabular}{lccccc}\toprule",
           r"车距阈值 & 碰撞率 (\%) & 平均车速 (m/s) & 危险步占比 (\%) & 掩码触发率 (\%) & 回合长度（步） \\\midrule"]
    for r in summary.to_dict("records"):
        label = {"fixed": "固定", "speed-aware": "随速度变化"}[r["rule"]]
        tex.append(f"{label} & {r['crash_pct']} & {r['speed_ms']} & {r['danger_pct']} & "
                   f"{r['trigger_pct']} & {r['length']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "shield_inference_threshold_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    plot_test_thresholds(summary)
    print(json.dumps({"fixed": fixed, "speed_aware": aware, "difference": out["difference_pp"]}))


if __name__ == "__main__":
    main()
