"""第三轮 P2：Shield 反常结果的机制分析与速度相关阈值实验。

两部分数据都是真实计算：
1) 从 results/eval_episodes.csv 按速度分层，检查暴露量与危险 TTC 分母偏差；
2) 不重训，在同一批固定测试种子上比较固定 12 m 阈值与速度/接近速度相关阈值的
   TTC 规则基线（4 密度 x 2 规则 x 100 回合）。
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.rule_baseline import RuleBaseline
from configs.exp_registry import K_E0, SEEDS_TEST
from envs.kinematics import feature_ranges_from_env, parse_observation
from envs.make_env import make_env

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
TABLES = ROOT / "report" / "tables"
DENSITIES = ["Sparse", "Nominal", "Dense", "Ultra-Dense"]
KEY_IDS = {
    "无护栏": "T3_iqn__Dense__alpha1p0__no",
    "Test-Only": "T3_iqn__Dense__alpha1p0__test_only",
    "Train+Test": "T6_shield__Dense__alpha1p0__train_test",
}
LABEL_EN = {"无护栏": "no shield", "Test-Only": "test-only", "Train+Test": "train+test"}


def compute_mask(obs, ranges, speed_aware: bool) -> np.ndarray:
    """固定阈值 / 速度相关阈值的安全掩码。

    速度相关版本只在前车正在接近或自车高速时增大所需净距：
    d = 12 + closing^2/(2*6) + max(0, v-20)*0.4，TTC 下限随 d/v 同步提高。
    """
    state = parse_observation(obs, ranges)
    ego_lane = state["ego_lane"]
    v = float(state["ego_vx"])
    mask = np.ones(5, dtype=bool)
    for action, lane in ((0, ego_lane - 1), (2, ego_lane + 1)):
        if not (0 <= lane < 4):
            mask[action] = False
            continue
        front = state["lanes"][lane]["front"]
        rear = state["lanes"][lane]["rear"]
        d_front, ttc_front = 12.0, 2.0
        if speed_aware and front is not None:
            closing = max(0.0, -float(front["dvx"]))
            d_front += closing * closing / (2 * 6.0) + max(0.0, v - 20.0) * 0.4
            ttc_front = max(2.0, d_front / max(v, 1.0))
        front_safe = front is None or (front["gap"] > d_front and front["ttc"] > ttc_front)
        rear_safe = rear is None or (rear["gap"] > 8.0 and
                                    (rear["dvx"] <= 0.0 or rear["ttc"] > 2.0))
        if not (front_safe and rear_safe):
            mask[action] = False
    own = state["lanes"][ego_lane]["front"]
    if own is not None:
        d_own = 15.0
        if speed_aware:
            closing = max(0.0, -float(own["dvx"]))
            d_own += closing * closing / (2 * 6.0) + max(0.0, v - 20.0) * 0.4
        if own["gap"] < d_own or own["ttc"] < 2.0:
            mask[3] = False
        if own["gap"] < d_own * 0.67 or own["ttc"] < 1.3:
            mask[1] = False
    mask[4] = True
    return mask


N_EPISODES = 30


def run_rule(density: str, speed_aware: bool) -> pd.DataFrame:
    rows = []
    env = make_env(density, k=K_E0, record_metrics=True)
    ranges = feature_ranges_from_env(env)
    rule = RuleBaseline(ranges)
    for seed in SEEDS_TEST[:N_EPISODES]:
        obs, info = env.reset(seed=int(seed))
        for _ in range(40):
            action = rule.select_action(obs, compute_mask(obs, ranges, speed_aware))
            env.set_shield_trigger(False)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        metrics = dict(info.get("episode_metrics") or env.get_episode_metrics())
        rows.append({"density": density,
                     "rule": "speed_aware" if speed_aware else "fixed",
                     "episode_seed": int(seed), **metrics})
    env.close()
    print(density, "speed_aware" if speed_aware else "fixed", "done", flush=True)
    return pd.DataFrame(rows)


def _run_task(args):
    return run_rule(args[0], args[1])


def main() -> None:
    ep = pd.read_csv(RESULTS / "eval_episodes.csv")
    sub = ep[ep.eval_id.isin(KEY_IDS.values())].copy()
    sub["mode"] = sub.eval_id.map({v: k for k, v in KEY_IDS.items()})
    sub["speed_bin"] = pd.cut(sub.mean_speed_ms, [0, 20, 24, 28, 100],
                              labels=["<20", "20-24", "24-28", ">=28"])
    strat = (sub.groupby(["mode", "speed_bin"], observed=True)
             .agg(n=("episode_seed", "size"), crash_pct=("crash_rate_pct", "mean"),
                  length=("episode_length", "mean"), danger_pct=("danger_ttc_pct", "mean"),
                  trigger_pct=("shield_trigger_pct", "mean"))
             .reset_index())
    strat["danger_frames_abs"] = strat.danger_pct / 100.0 * strat.length
    strat = strat.round(2)

    experiment_csv = RESULTS / "shield_threshold_experiment.csv"
    if experiment_csv.exists():
        # 已跑过的探索性仿真直接复用，重跑脚本只重建表格与图
        both = pd.read_csv(experiment_csv)
    else:
        tasks = [(d, flag) for d in DENSITIES for flag in (False, True)]
        with ProcessPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(_run_task, tasks))
        both = pd.concat(parts, ignore_index=True)
        both.to_csv(experiment_csv, index=False)
    rule_summary = (both.groupby(["density", "rule"])
                    .agg(crash_pct=("crash_rate_pct", "mean"),
                         speed_ms=("mean_speed_ms", "mean"),
                         danger_pct=("danger_ttc_pct", "mean"),
                         length=("episode_length", "mean"))
                    .reset_index().round(2))

    out = {
        "stratified": strat.to_dict("records"),
        "rule_experiment": rule_summary.to_dict("records"),
        "caveats": [
            "速度分层使用回合级 mean_speed_ms，是策略结果而非外生处理，不能作因果解释。",
            "危险 TTC 帧占比的分母是实际存活帧数；以 danger_pct/100 x episode_length 估算绝对危险帧数，仅用于观察分母偏差。",
            "速度相关阈值实验不重训任何策略，只检验启发式阈值本身的能力边界；不能据此判定 Train+Test Shield 的反常是否消失。",
            "固定阈值为 12 m / TTC 2 s；速度相关版本按接近速度与自车速度增大所需净距。",
        ],
    }
    (RESULTS / "shield_mechanism.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Shield 失效机制：分层分析与阈值实验", "",
             "## 按速度分层的回合级结果（Dense）", "",
             "| 模式 | 速度箱 m/s | 回合数 | 碰撞率 % | 回合长度 | 危险 TTC % | 绝对危险帧 | 护栏触发 % |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in strat.to_dict("records"):
        lines.append(f"| {r['mode']} | {r['speed_bin']} | {r['n']} | {r['crash_pct']} | "
                     f"{r['length']} | {r['danger_pct']} | {r['danger_frames_abs']} | {r['trigger_pct']} |")
    lines += ["", f"## 固定阈值 vs 速度相关阈值（TTC 规则基线，每规则每密度 {N_EPISODES} 回合，探索性）", "",
              "| 密度 | 规则 | 碰撞率 % | 平均速度 m/s | 危险 TTC % | 回合长度 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in rule_summary.to_dict("records"):
        lines.append(f"| {r['density']} | {r['rule']} | {r['crash_pct']} | "
                     f"{r['speed_ms']} | {r['danger_pct']} | {r['length']} |")
    lines += ["", "## 口径与边界", ""] + ["- " + c for c in out["caveats"]]
    (RESULTS / "shield_mechanism.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/analyze_shield_mechanism.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{固定阈值与速度相关阈值的 TTC 规则基线对照（各密度每规则 30 回合，探索性）。}",
           r"\begin{tabular}{lccccc}\toprule",
           r"密度 & 规则 & 碰撞率 \% & 速度 m/s & 危险 TTC \% & 回合长度 \\\midrule"]
    for r in rule_summary.to_dict("records"):
        rule_label = "speed-aware" if r["rule"] == "speed_aware" else r["rule"]
        tex.append(f"{r['density'].replace('-', '--')} & {rule_label} & {r['crash_pct']} & "
                   f"{r['speed_ms']} & {r['danger_pct']} & {r['length']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "shield_mechanism_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for mode, part in strat.groupby("mode"):
        axes[0].plot(np.arange(len(part)), part.crash_pct, "o-",
                     label=LABEL_EN.get(mode, mode), linewidth=2)
    axes[0].set_xticks(np.arange(4))
    axes[0].set_xticklabels(["<20", "20-24", "24-28", ">=28"], fontsize=10)
    axes[0].set_ylabel("crash rate (%)", fontsize=11)
    axes[0].set_xlabel("episode mean speed (m/s)", fontsize=11)
    axes[0].set_title("Dense: crash rate by speed bin", fontsize=12)
    axes[0].legend(frameon=False, fontsize=9)
    x = np.arange(len(DENSITIES))
    w = 0.36
    for offset, rule, color in ((-w / 2, "fixed", "#526579"), (w / 2, "speed_aware", "#178f85")):
        part = rule_summary[rule_summary.rule == rule]
        axes[1].bar(x + offset, part.crash_pct, w, label=rule, color=color)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(DENSITIES, fontsize=9)
    axes[1].set_ylabel("crash rate (%)", fontsize=11)
    axes[1].set_title("Fixed vs speed-aware threshold", fontsize=12)
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_shield_mechanism.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "fig_shield_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)

    print("wrote shield_mechanism.json/md, shield_threshold_experiment.csv, "
          "shield_mechanism_table.tex, fig_shield_mechanism")


if __name__ == "__main__":
    main()
