"""用主实验保存的逐回合统计、训练记录和注意力权重绘制报告插图。"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

if __package__:
    from .report_plot_style import ACCENT, GOLD, INK, MUTED, NEG, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, GOLD, INK, MUTED, NEG, save_report_figure, use_report_fonts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
GENERATED = []
DENSITIES = {"Sparse": "稀疏", "Nominal": "标准", "Dense": "拥挤", "Ultra-Dense": "超密"}

use_report_fonts()


def save(fig, stem: str):
    FIGS.mkdir(parents=True, exist_ok=True)
    try:
        save_report_figure(fig, stem, FIGS)
    finally:
        plt.close(fig)
    GENERATED.append({"stem": stem, **{
        ext: (FIGS / f"{stem}.{ext}").relative_to(ROOT).as_posix()
        for ext in ("pdf", "png")
    }})


def read_csv(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def evaluation_table():
    summary = read_csv("eval_summary.csv")
    manifest = read_csv("eval_manifest.csv")
    if summary is None or manifest is None:
        return None
    return summary.merge(manifest, on="eval_id", how="left", validate="one_to_one")


def plot_throughput():
    df = read_csv("benchmark_speed.csv")
    if df is None:
        return
    grid = df[df["phase"] == "worker_grid"].sort_values("workers")
    if grid.empty:
        return
    fig, ax = plt.subplots(figsize=(5.9, 3.5), layout="constrained")
    ax.plot(grid.workers, grid.steps_per_second, "o-", color=ACCENT, markersize=5)
    ax.set_xticks(grid.workers)
    ax.set_xlim(0, grid.workers.max() + 1.5)
    ax.set_ylim(0, grid.steps_per_second.max() * 1.15)
    peak = grid.loc[grid.steps_per_second.idxmax()]
    ax.annotate(f"{peak.steps_per_second:.1f}", (peak.workers, peak.steps_per_second),
                xytext=(-4, 5), textcoords="offset points", ha="right", color=ACCENT,
                fontweight="bold")
    ax.set_xlabel("并行环境数")
    ax.set_ylabel("每秒仿真步数")
    ax.set_title("highway-v0 在不同并行环境数下的仿真速度")
    ax.grid(axis="y")
    save(fig, "fig_throughput")


def plot_e0_occlusion():
    df = read_csv("e0_occlusion.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.18, top=0.78)
    x, width = np.arange(len(DENSITIES)), 0.275
    for j, (k, color) in enumerate(((5, MUTED), (8, ACCENT), (10, GOLD))):
        group = df[df.prefix_k == k].set_index("density").reindex(DENSITIES)
        values = group.mean_front_occlusion_pct.to_numpy()
        se = (group.std_front_occlusion_pct / np.sqrt(group.audited_episodes)).fillna(0).to_numpy()
        centers = x + (j - 1) * width
        ax.bar(centers, values, width * 0.88, color=color, label=f"K = {k}",
               yerr=se, capsize=2.3, error_kw={"elinewidth": 1, "ecolor": INK})
        for center, value, error in zip(centers, values, se):
            if np.isfinite(value):
                ax.annotate(f"{value:.2f}", (center, value + error),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8)
    ax.set_xticks(x, DENSITIES.values())
    ax.set_xlim(-0.50, len(x) - 0.50)
    ax.set_ylim(0, 41.5)
    ax.set_ylabel("前车漏检率（%）")
    ax.set_xlabel("车流密度")
    ax.grid(axis="y")
    fig.suptitle("E0   不同观测行数下的前车漏检率", y=1.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, handlelength=1.2,
              columnspacing=1.6, borderaxespad=0)
    ax.text(1, 1.055, "误差线表示标准误", transform=ax.transAxes, ha="right",
            va="center", color=MUTED, fontsize=9)
    save(fig, "fig_e0_occlusion")


def plot_e1a_scaling():
    df = read_csv("e1a_reward_scaling.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(5.9, 3.5), layout="constrained")
    x = df.collision_reward
    y = df.speed_plus_lane_dynamic_range
    ax.plot(x, y, "o-", lw=2, color=ACCENT, label="默认归一化", zorder=3)
    ax.plot(x, df.decoupled_relative_range, "--", lw=1.8, color=MUTED, label="分项奖励")
    for penalty, fraction in zip(x, y):
        ax.annotate(f"{fraction:.3f}", (penalty, fraction), ha="center",
                    xytext=(0, -17), textcoords="offset points", color=INK)
    ax.set_xticks(x)
    ax.set_xlim(-0.6, -5.4)
    ax.set_ylim(0, 1.27)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("碰撞系数")
    ax.set_ylabel("相对分差（以碰撞系数 −1 为基准）", fontsize=9)
    ax.set_title("E1a   速度奖励与靠右奖励之和的相对分差")
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=2)
    save(fig, "fig_e1a_reward_scaling")


def plot_e1b_pareto():
    df = evaluation_table()
    if df is None:
        return
    subset = df[df.group_id.str.startswith("T2") & (df.eval_env == "Nominal") & (df.shield_mode == "no")]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(5.9, 3.5), layout="constrained")
    for row in subset.itertuples():
        x, y = row.mean_speed_ms_mean, row.crash_rate_pct_mean
        # The three fastest configurations have nearly the same speed.
        right = x < subset.mean_speed_ms_mean.mean()
        color = ACCENT if row.group_id == "T2-base" else MUTED
        ax.scatter(x, y, s=48, color=color, zorder=3)
        ax.annotate(row.group_id, (x, y), xytext=(8 if right else -8, 0),
                    textcoords="offset points", ha="left" if right else "right", va="center",
                    color=color, fontweight="bold" if row.group_id == "T2-base" else "normal")
    ax.margins(x=0.09, y=0.18)
    ax.set_xlabel("平均车速（m/s）")
    ax.set_ylabel("碰撞率（%）")
    ax.set_title("E1b   调整碰撞惩罚和换道惩罚后的测试结果")
    ax.grid()
    save(fig, "fig_e1b_pareto")


def paired_panels(title):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.20, top=0.75, wspace=0.34)
    fig.suptitle(title, y=1)
    for ax, label in zip(axes, ("碰撞率（%）", "平均车速（m/s）")):
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.margins(x=0.065, y=0.11)
    return fig, axes


def plot_series(axes, x, part, marker, color, label):
    # Two estimates can nearly coincide, so the first series has hollow markers.
    hollow = marker.startswith("o")
    for ax, col in zip(axes, ("crash_rate_pct_mean", "mean_speed_ms_mean")):
        ax.plot(x, part[col], marker, color=color, label=label,
                markersize=6.8 if hollow else 4.2, markeredgewidth=1.4 if hollow else 1,
                markerfacecolor="none" if hollow else color, zorder=3 if hollow else 2)


def plot_e2_alpha():
    df = evaluation_table()
    if df is None:
        return
    fig, axes = paired_panels("E2   IQN 的碰撞率和平均车速随 α 的变化")
    for group, env, label, marker, color in (
        ("T3-iqn", "Nominal", "在标准车流中训练和测试", "o-", ACCENT),
        ("T3-stoch-iqn", "Nominal-Stoch", "在随机减速车流中训练和测试", "s--", GOLD),
    ):
        part = df[(df.group_id == group) & (df.eval_env == env) &
                  (df.shield_mode == "no")].sort_values("alpha_eval")
        plot_series(axes, part.alpha_eval, part, marker, color, label)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1.0], ["0.10", "0.25", "0.50", "1.00"])
        ax.minorticks_off()
        ax.set_xlabel("测试参数 α（对数刻度）")
    axes[0].set_ylim(-2, max(60, axes[0].dataLim.ymax * 1.1))
    axes[0].set_yticks(np.arange(0, axes[0].get_ylim()[1] + 0.1, 10))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.91), ncol=2)
    save(fig, "fig_e2_alpha")


def plot_e3_density():
    df = evaluation_table()
    if df is None:
        return
    fig, axes = paired_panels("E3   两种训练方式在不同车流中的测试结果（α = 1）")
    for group, label, marker, color in (
        ("T3-iqn", "标准车流训练（T3-iqn）", "o-", ACCENT),
        ("T5-dr", "混合密度训练（T5-dr）", "s--", GOLD),
    ):
        part = df[(df.group_id == group) & (df.alpha_eval == 1) &
                  (df.shield_mode == "no")].set_index("eval_env").reindex(DENSITIES)
        plot_series(axes, range(len(DENSITIES)), part, marker, color, label)
    for ax in axes:
        ax.set_xticks(range(len(DENSITIES)), DENSITIES.values())
        ax.set_xlabel("测试车流")
    axes[0].set_ylim(0, 100)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.91), ncol=2)
    save(fig, "fig_e3_density")


COMPARISONS = {
    "E2_Nominal_alpha0p25_minus_alpha1": ("标准", "α = 0.25 与 α = 1"),
    "E2_Nominal_IQN_minus_DDQN": ("标准", "IQN 与 Double DQN"),
    "E2_Stoch_alpha0p25_minus_alpha1": ("随机减速", "α = 0.25 与 α = 1"),
    "E2_Align_minus_ZeroRetrain": ("标准", "训练时 α = 0.25 与 α = 1"),
    "E4_Dense_TestOnly_minus_No": ("拥挤", "掩码（仅测试）与无掩码"),
    "E4_Dense_TrainTest_minus_TestOnly": ("拥挤", "掩码（训练和测试）与掩码（仅测试）"),
    "E3_UltraDense_DR_minus_NominalTrain": ("超密", "混合密度训练与标准车流训练"),
    "E5_Dense_Attention_minus_MLP": ("拥挤", "注意力编码器与 MLP"),
}


def plot_paired_ci():
    """碰撞率差以百分点计。车速差以 m/s 计，只有条件置信区间。"""
    df = read_csv("paired_bootstrap.csv")
    if df is None or df.empty:
        return
    boot = {}
    path = RESULTS / "analysis/statistical_rigor.json"
    if path.exists():
        boot = {row["comparison"]: row for row in json.loads(path.read_text(encoding="utf-8"))["bootstrap"]}
    crash = df[df.metric == "crash_rate_pct"]
    speed = df[df.metric == "mean_speed_ms"]
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.75),
                             gridspec_kw={"height_ratios": [len(crash), len(speed)]})
    fig.subplots_adjust(top=0.83, bottom=0.075, left=0.415, right=0.90, hspace=0.40)
    fig.suptitle("各组配对差值及其 95% 置信区间（前者减后者）", y=1)
    keys = [
        Line2D([], [], color=INK, marker="o", linestyle="none", label="平均差值", markersize=5),
        Line2D([], [], color=MUTED, lw=1.6, label="条件置信区间"),
    ]
    if boot:
        keys.append(Line2D([], [], color=ACCENT, lw=3.8, label="双向重采样置信区间"))
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 0.963), ncol=len(keys))
    for ax, rows, name in zip(axes, (crash, speed), ("碰撞率差（百分点）", "平均车速差（m/s）")):
        ax.axvline(0, color=MUTED, lw=0.9, ls="--", zorder=0)
        trans = ax.get_yaxis_transform()
        ax.set_ylim(len(rows) - 0.47, -0.53)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        for xpos, txt, align in ((-0.837, "车流", "left"), (-0.62, "比较对象", "left"),
                                 (0.50, name, "center"), (1.16, "差值", "right")):
            ax.text(xpos, 1.04, txt, ha=align, va="bottom", transform=ax.transAxes,
                    fontsize=10.5, fontweight="bold")
        for y, row in enumerate(rows.itertuples()):
            scenario, methods = COMPARISONS[row.comparison]
            ax.text(-0.837, y, scenario, transform=trans, va="center", color=MUTED)
            ax.text(-0.62, y, methods, transform=trans, va="center")
            extra = boot.get(row.comparison) if row.metric == "crash_rate_pct" else None
            offset = 0.115 if extra else 0
            ax.plot([row.ci95_low, row.ci95_high], [y - offset] * 2, color=MUTED,
                    lw=1.6, solid_capstyle="butt")
            if extra:
                ax.plot(extra["two_level_ci"], [y + offset] * 2, color=ACCENT, lw=3.8,
                        solid_capstyle="butt")
            delta = row.mean_diff_left_minus_right
            ax.scatter(delta, y, color=INK, s=32, zorder=3, edgecolors="white", linewidth=0.65)
            ax.text(1.16, y, f"{delta:+.2f}".replace("-", "−"), ha="right", va="center",
                    transform=trans, fontsize=10.5)
            if extra and extra["holm_reject_005"]:
                ax.text(1.17, y, "*", transform=trans, va="center", fontweight="bold")
    if boot:
        fig.text(0.01, 0.005, "* 表示碰撞率差经 Holm 校正后 p < 0.05。车速差仅列条件置信区间。",
                 fontsize=9, color=MUTED)
    save(fig, "fig_paired_ci")


def plot_e4_shield():
    df = evaluation_table()
    if df is None:
        return
    # A T6-shield policy was trained with a mask, even when testing with mode "no".
    groups = (
        ("不使用", "T3-iqn", "no"),
        ("仅测试时使用", "T3-iqn", "test_only"),
        ("训练和测试均使用", "T6-shield", "train_test"),
        ("仅训练时使用", "T6-shield", "no"),
    )
    dense = df[(df.eval_env == "Dense") & (df.alpha_eval == 1)].set_index(["group_id", "shield_mode"])
    labels = [label for label, _, _ in groups]
    ordered = dense.loc[[(group, mode) for _, group, mode in groups]]
    fig, axes = plt.subplots(1, 3, figsize=(7.9, 3.0), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.75, bottom=0.14, wspace=0.22)
    fig.suptitle("E4   拥挤车流中不同动作掩码设置的测试结果（α = 1）", y=1)
    for ax, (name, col, ticks, limit, color) in zip(axes, (
        ("碰撞率（%）", "crash_rate_pct_mean", [0, 50, 100], 140, NEG),
        ("平均车速（m/s）", "mean_speed_ms_mean", [0, 10, 20, 30], 37, ACCENT),
        ("掩码触发率（%）", "shield_trigger_pct_mean", [0, 20, 40], 65, MUTED),
    )):
        bars = ax.barh(range(len(labels)), ordered[col], color=color, height=0.48)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9.5)
        ax.set_xticks(ticks)
        ax.set_xlim(0, limit)
        ax.grid(axis="x")
        ax.set_title(name, fontsize=10.5, pad=7)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - 0.5, -0.5)
    save(fig, "fig_e4_shield")


def plot_training_curves():
    records = []
    for path in sorted((RESULTS / "training_logs").glob("*_seed*.jsonl")):
        group = path.stem.split("_seed")[0]
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            records.append((group, int(item["step"]), float(item["validation_mean_return"])))
    if not records:
        return
    df = pd.DataFrame(records, columns=["group", "step", "reward"])
    mean = df.groupby(["group", "step"], sort=True)["reward"].mean().reset_index()
    groups = list(mean.groupby("group"))
    # A separate labelled panel for each group keeps all 120 sample means visible.
    cols = min(4, len(groups))
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7.6, 1.145 * rows + 0.75),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.989, bottom=0.116, top=0.85, wspace=0.21, hspace=0.58)
    fig.suptitle("各组验证回合的平均累计奖励（按训练种子取平均）", y=1.0)
    fig.supxlabel("训练步数（千步）", fontsize=10, y=0.005)
    for ax, (group, part) in zip(axes.flat, groups):
        ax.plot(part.step / 1000, part.reward, "o-", markersize=2.8, lw=1.5, color=ACCENT)
        ax.set_title(group, fontsize=9.4, pad=5)
        ax.set_xticks([3, 15, 30])
        ax.grid(axis="y")
        ax.set_yticks([0, 15, 30])
        ax.set_ylim(min(0, mean.reward.min()), max(32, mean.reward.max() + 2))
        ax.tick_params(axis="both", labelsize=8.6, pad=2.5)
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    save(fig, "fig_training_curves")


def plot_attention():
    path = RESULTS / "attention_demo.npz"
    if not path.exists():
        return
    with np.load(path) as data:
        weights = data["attention"]
    heads, vehicles = weights.shape
    fig, ax = plt.subplots(figsize=(6.7, 2.75))
    fig.subplots_adjust(left=0.134, right=0.99, bottom=0.39, top=0.82)
    cmap = LinearSegmentedColormap.from_list("weight", ["#f7f7f1", "#8bc9bf", "#00665f"])
    image = ax.imshow(weights, aspect="auto", cmap=cmap, vmin=0)
    ax.set_yticks(np.arange(heads), [f"注意力头 {i + 1}" for i in range(heads)])
    ax.set_xticks(np.arange(vehicles), ["本车"] + [f"邻车 {i}" for i in range(1, vehicles)])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (row, col), w in np.ndenumerate(weights):
        label = "<0.0001" if 0 < w < 0.0001 else f"{w:.4f}"
        ax.text(col, row, label, va="center", ha="center", fontsize=9.2,
                color="white" if image.norm(w) > 0.68 else INK)
    fig.suptitle("E5   同一观测下各车辆的注意力权重", y=1.00)
    cbar = fig.colorbar(image, cax=fig.add_axes([0.24, 0.125, 0.52, 0.055]), orientation="horizontal")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8.5, pad=2.5)
    cbar.ax.text(-0.05, 0.5, "权重", ha="right", va="center", transform=cbar.ax.transAxes, fontsize=9)
    save(fig, "fig_e5_attention")


def main():
    GENERATED.clear()
    plot_throughput()
    plot_e0_occlusion()
    plot_e1a_scaling()
    plot_e1b_pareto()
    plot_e2_alpha()
    plot_paired_ci()
    plot_e3_density()
    plot_e4_shield()
    plot_training_curves()
    plot_attention()
    manifest = RESULTS / "figure_manifest.json"
    manifest.write_text(json.dumps({"figures": GENERATED, "count": len(GENERATED)},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"figures": len(GENERATED), "manifest": manifest.relative_to(ROOT).as_posix()}))


if __name__ == "__main__":
    main()
