"""按回合平均车速汇总 IQN 的测试结果，并比较规则策略的两种车距阈值。"""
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

if __package__:
    from .report_plot_style import ACCENT, MUTED, NEG, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, MUTED, NEG, save_report_figure, use_report_fonts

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
MASK_LABELS = {"无护栏": "未使用", "Test-Only": "仅测试时使用", "Train+Test": "训练和测试均使用"}
DENSITY_LABELS = {"Sparse": "稀疏", "Nominal": "标准", "Dense": "拥挤", "Ultra-Dense": "超密"}
RULE_LABELS = {"fixed": "固定", "speed_aware": "随车速变化"}
# Keep the stored category keys. pd.cut uses intervals closed on the right.
SPEED_BINS = {"<20": "(0, 20]", "20-24": "(20, 24]", "24-28": "(24, 28]", ">=28": "(28, 100]"}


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
                              labels=list(SPEED_BINS))
    strat = (sub.groupby(["mode", "speed_bin"], observed=True)
             .agg(n=("episode_seed", "size"), crash_pct=("crash_rate_pct", "mean"),
                  length=("episode_length", "mean"), danger_pct=("danger_ttc_pct", "mean"),
                  trigger_pct=("shield_trigger_pct", "mean"))
             .reset_index())
    strat["danger_frames_abs"] = strat.danger_pct / 100.0 * strat.length
    strat = strat.round(2)

    experiment_csv = RESULTS / "analysis/shield_threshold_experiment.csv"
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
            "回合平均车速受策略选择和回合时长影响。按平均车速分组的结果只能说明相关性，无法据此推断车速变化对碰撞率的因果效应。",
            "危险步占比以每个回合实际经历的决策步数为分母。表中每回合危险步数由组内平均危险步占比乘以平均回合长度估算，与直接计算每回合危险步数再求平均可能有差异。",
            "车距阈值实验使用规则策略。对固定 IQN 模型更换阈值的比较见 shield_inference_threshold.md。",
            "固定阈值要求换道时目标车道的前车净距大于 12 米，预计碰撞时间大于 2 秒。可变阈值还根据本车车速和接近前车的速度调整所需净距和预计碰撞时间下限。",
        ],
    }
    (RESULTS / "analysis/shield_mechanism.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# 动作掩码、平均车速与碰撞率", "",
             "## 拥挤车流中 IQN 按回合平均车速分组的结果", "",
             "每种动作掩码设置均测试了 300 个回合。车速区间不含左端点，包含右端点。"
             "训练和测试均使用掩码时，所有回合的平均车速都超过了 20 m/s，因此第一个区间没有碰撞率估计值。", "",
             "| 动作掩码 | 平均车速区间（m/s） | 回合数 | 碰撞率（%） | 平均回合长度（步） | 危险步占比（%） | 每回合危险步数估计值 | 掩码触发率（%） |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in strat.to_dict("records"):
        lines.append(f"| {MASK_LABELS[r['mode']]} | {SPEED_BINS[r['speed_bin']]} | {r['n']} | {r['crash_pct']} | "
                     f"{r['length']} | {r['danger_pct']} | {r['danger_frames_abs']} | {r['trigger_pct']} |")
    lines += ["", "## 规则策略在两种车距阈值下的表现", "",
              f"在每种车流中，两种阈值均使用相同的 {N_EPISODES} 个测试种子。"
              "在四种车流中，两种阈值下的碰撞率均相同。", "",
              "| 测试车流 | 车距阈值 | 碰撞率（%） | 平均车速（m/s） | 危险步占比（%） | 平均回合长度（步） |",
              "| --- | --- | --- | --- | --- | --- |"]
    ordered_rules = rule_summary.set_index(["density", "rule"]).loc[
        pd.MultiIndex.from_product([DENSITIES, list(RULE_LABELS)])].reset_index()
    for r in ordered_rules.to_dict("records"):
        lines.append(f"| {DENSITY_LABELS[r['density']]} | {RULE_LABELS[r['rule']]} | {r['crash_pct']} | "
                     f"{r['speed_ms']} | {r['danger_pct']} | {r['length']} |")
    lines += ["", "## 指标定义与适用范围", ""] + ["- " + c for c in out["caveats"]]
    (RESULTS / "analysis/shield_mechanism.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/analyze_shield_mechanism.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{两种车距阈值下规则策略的测试结果。每种车流中，每套规则各测试 30 个回合。}",
           r"\begin{tabular}{lccccc}\toprule",
           r"车流 & 车距阈值 & 碰撞率 (\%) & 平均车速 (m/s) & 危险步占比 (\%) & 回合长度（步） \\\midrule"]
    densities = {"Sparse": "稀疏", "Nominal": "标准", "Dense": "拥挤", "Ultra-Dense": "超密"}
    for r in rule_summary.to_dict("records"):
        rule_label = {"speed_aware": "随速度变化", "fixed": "固定"}[r["rule"]]
        tex.append(f"{densities[r['density']]} & {rule_label} & {r['crash_pct']} & "
                   f"{r['speed_ms']} & {r['danger_pct']} & {r['length']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "shield_mechanism_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    use_report_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    ax = axes[0]
    ax.set_title("不同动作掩码设置下 IQN 的碰撞率")
    speeds = np.arange(len(SPEED_BINS))
    # 分组前固定区间的顺序。没有样本的区间保留空位，不记为零碰撞率。
    for offset, mode, color in ((-0.26, "无护栏", MUTED), (0, "Test-Only", ACCENT),
                                (0.26, "Train+Test", NEG)):
        rates = strat[strat["mode"] == mode].set_index("speed_bin").crash_pct.reindex(SPEED_BINS)
        ax.bar(speeds + offset, rates, 0.235, color=color, label=MASK_LABELS[mode])
        for x in speeds[rates.isna()]:
            ax.text(x + offset, 4, "无样本", rotation=90, ha="center", va="bottom",
                    color=color, fontsize=9)
    ax.set_xticks(speeds, list(SPEED_BINS.values()))
    ax.set_ylim(0, 106)
    ax.set_xlabel("拥挤车流中的回合平均车速区间（m/s）")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.23),
              handlelength=1.1, handletextpad=0.5, columnspacing=1)

    ax = axes[1]
    ax.set_title("不同车距阈值下规则策略的碰撞率")
    x = np.arange(len(DENSITIES))
    for offset, rule, color in ((-0.205, "fixed", MUTED), (0.205, "speed_aware", ACCENT)):
        rates = ordered_rules[ordered_rules.rule == rule].crash_pct
        bars = ax.bar(x + offset, rates, 0.38, label=RULE_LABELS[rule], color=color)
        ax.bar_label(bars, fmt="%g", padding=3, fontsize=9)
    ax.set_ylim(0, 31)
    ax.set_xticks(x, [DENSITY_LABELS[d] for d in DENSITIES])
    ax.set_xlabel("测试车流")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.23), handlelength=1.3)
    for ax in axes:
        ax.set_ylabel("碰撞率（%）")
        ax.grid(axis="y")
    save_report_figure(fig, "fig_shield_mechanism", FIGS)
    plt.close(fig)

    print("wrote shield_mechanism.json/md, shield_threshold_experiment.csv, "
          "shield_mechanism_table.tex, fig_shield_mechanism")


if __name__ == "__main__":
    main()
