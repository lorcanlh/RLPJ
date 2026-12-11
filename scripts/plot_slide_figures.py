"""为课堂幻灯片重绘图表，输出到 slides/figs/，不改动 report/figs/ 与 notebook。

数据全部来自 results/ 下已生成的 CSV/JSON，数值一字不改；只换视觉：
与版式同一套字体（思源黑体子集）、白底、细线、单一强调色、图内不写标题
（标题由幻灯片版式承担）。

尺寸按幻灯片里图表框的实际像素 1:1 设计（1600×900 设计稿坐标），再以 2 倍
分辨率存盘，这样字在投影上不会被缩小到看不清。

运行：.venv/bin/python scripts/plot_slide_figures.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "slides" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# ---- 设计令牌：与 slides/index.html 的版式保持一致 ----
SURFACE = "#FFFFFF"      # 图表画布（卡片表面）
INK = "#14202B"          # 主文字
INK2 = "#4A5560"         # 次要文字（轴标题、图例）
INK3 = "#7C858E"         # 刻度
GRID = "#E6E2DA"         # 发丝网格
AXIS = "#B9B2A5"         # 基线
ACCENT = "#00918A"       # 强调色；与 NEG 成对通过色觉校验（validate_palette.js）
ACCENT_L = "#A9D8D4"     # 强调色的浅阶
MUTED = "#B9B3A8"        # 对照系列（暖灰，表示「不是本图重点」）
NEG = "#B4412F"          # 只用于「恶化 / 反常」语义

DESIGN_DPI = 100         # 设计稿坐标：1 英寸 = 100 px
SAVE_DPI = 200           # 存盘 2 倍，投影放大时不糊
PX = 72 / DESIGN_DPI     # 1 设计像素 = 0.72 pt


def px(n: float) -> float:
    """设计像素 → matplotlib 磅值。"""
    return n * PX


# 显式注册三个字重：字体内部族名不一致（Medium 带后缀），不能靠 addfont 自动匹配
for _name, _weight in (("Regular", 400), ("Medium", 500), ("Bold", 700)):
    font_manager.fontManager.ttflist.append(font_manager.FontEntry(
        fname=str(ROOT / "slides" / "fonts" / f"NotoSansSC-{_name}.ttf"),
        name="PJ Sans", style="normal", variant="normal", weight=_weight,
        stretch="normal", size="scalable"))

matplotlib.rcParams.update({
    "font.family": "PJ Sans",
    "font.size": px(15),
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": px(1),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK2,
    "axes.labelsize": px(15),
    "axes.titlesize": px(17),
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "xtick.color": INK3,
    "ytick.color": INK3,
    "xtick.labelsize": px(15),
    "ytick.labelsize": px(15),
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": px(7),
    "ytick.major.pad": px(7),
    "grid.color": GRID,
    "grid.linewidth": px(1),
    "grid.alpha": 1.0,
    "legend.frameon": False,
    "legend.fontsize": px(15),
    "legend.labelcolor": INK2,
    "lines.linewidth": px(2),
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": DESIGN_DPI,
})

GENERATED: list[str] = []


def canvas(width: int, height: int, ncols: int = 1):
    """按图表框的实际像素建画布；constrained 保证标签不被裁。

    ncols=1 时 axes 是单个 Axes，否则是数组。
    """
    nrows = 2 if ncols == "stack" else 1
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(width / DESIGN_DPI, height / DESIGN_DPI),
                             layout="constrained")
    return fig, axes


def save(fig, stem: str) -> None:
    path = OUT / f"{stem}.png"
    fig.savefig(path, dpi=SAVE_DPI)
    plt.close(fig)
    GENERATED.append(stem)


def style(ax, *, xgrid=False, ygrid=True, baseline=True):
    ax.set_axisbelow(True)
    ax.grid(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=px(1))
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=px(1))
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(baseline)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(px(1))
    ax.tick_params(length=0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(INK3)


def panel_title(ax, text):
    """分面小标题：左对齐、墨色。"""
    ax.set_title(text, loc="left", pad=px(10), fontsize=px(17), fontweight="bold", color=INK)


def panel_title_below_note(ax, text):
    """标题放在补充说明的下一行。"""
    ax.set_title(text, loc="left", pad=px(26), fontsize=px(17), fontweight="bold", color=INK)


def panel_note(ax, text):
    """面板标题上方的一行补充说明，不占绘图区、不与标题相撞。"""
    ax.text(0.0, 1.0, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=px(12.5), color=INK3)
    ax.title.set_position((0.0, 1.0))
    ax.title.set_y(1.0)
    ax._panel_note = True


def legend_above(ax, ncol=1):
    """单面板图：图例紧贴绘图区上沿，不压数据。"""
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, handlelength=1.2,
              columnspacing=1.4, handletextpad=0.5, borderaxespad=0, fontsize=px(15))


def legend_inside(ax, loc="upper left"):
    """多面板图：图例放在第一个面板的空白角。"""
    ax.legend(loc=loc, handlelength=1.2, handletextpad=0.5, borderaxespad=0.4,
              fontsize=px(14))


def bar_labels(ax, bars, values, fmt="{:.0f}", dy=0.02, size=14, color=INK2):
    top = ax.get_ylim()[1]
    for b, v in zip(bars, values):
        if not np.isfinite(v):
            continue
        ax.text(b.get_x() + b.get_width() / 2, v + top * dy, fmt.format(v),
                ha="center", va="bottom", fontsize=px(size), color=color)


def marker_kwargs(color):
    return dict(ms=px(7), mec=SURFACE, mew=px(1.6), color=color)


def read_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def evaluation_table() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "eval_summary.csv").merge(
        pd.read_csv(RESULTS / "eval_manifest.csv"), on="eval_id", how="left")


def pick(table, group, env, alpha=1.0, shield="no"):
    row = table[(table.group_id == group) & (table.eval_env == env)
                & (table.alpha_eval == alpha) & (table.shield_mode == shield)]
    return None if row.empty else row.iloc[0]


DENSITIES = ["Sparse", "Nominal", "Dense", "Ultra-Dense"]
DENSITY_ZH = {"Sparse": "稀疏", "Nominal": "标准", "Dense": "拥挤", "Ultra-Dense": "超密"}


# ---------------------------------------------------------------- E0 槽位漏检
def fig_e0_occlusion():
    df = pd.read_csv(RESULTS / "e0_occlusion.csv")
    ks = [5, 8, 10]
    fig, ax = canvas(660, 455)
    width = 0.24
    for j, k in enumerate(ks):
        vals, errs = [], []
        for d in DENSITIES:
            row = df[(df.density == d) & (df.prefix_k == k)]
            vals.append(float(row.mean_front_occlusion_pct.iloc[0]))
            errs.append(float(row.std_front_occlusion_pct.iloc[0])
                        / np.sqrt(int(row.audited_episodes.iloc[0])))
        x = np.arange(len(DENSITIES)) + (j - 1) * width
        ax.bar(x, vals, width * 0.84, yerr=errs, capsize=0,
               color=ACCENT if k == 8 else MUTED, label=f"K={k}",
               error_kw=dict(ecolor=INK3, lw=px(1)))
        for xi, v in zip(x, vals):
            # 全部标注：K=8 接近 0 的柱子必须让读图人看见数值
            ax.text(xi, v + 1.2, f"{v:.2f}" if v < 10 else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=px(13),
                    color=INK if k == 8 else INK3)
    ax.set_xticks(np.arange(len(DENSITIES)))
    ax.set_xticklabels([DENSITY_ZH[d] for d in DENSITIES])
    ax.set_ylim(0, 40)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("前车漏检率（%）")
    legend_above(ax, ncol=3)
    style(ax)
    save(fig, "fig_e0_occlusion")


# ------------------------------------------------------------ E1a 归一化尺度
def fig_e1a_reward_scaling():
    df = pd.read_csv(RESULTS / "e1a_reward_scaling.csv")
    fig, ax = canvas(660, 455)
    ax.plot(df.collision_reward, df.speed_plus_lane_dynamic_range, "o-",
            label="源码归一化奖励", zorder=3, **marker_kwargs(ACCENT))
    ax.axhline(float(df.decoupled_dynamic_range.iloc[0]), color=INK3, lw=px(1.4),
               label="解耦奖励（不随惩罚变化）", zorder=2)
    ax.annotate("1.00", (df.collision_reward.iloc[0], 1.0), xytext=(-4, -22),
                textcoords="offset points", ha="center", fontsize=px(15), color=INK)
    ax.annotate("0.27", (df.collision_reward.iloc[-1], df.speed_plus_lane_dynamic_range.iloc[-1]),
                xytext=(4, -22), textcoords="offset points", ha="center", fontsize=px(15), color=INK)
    ax.set_xticks([-1, -3, -5])
    ax.set_xticklabels(["−1", "−3", "−5"])
    ax.set_xlim(-0.4, -5.6)  # 反转：越往右碰撞惩罚越大，曲线随之下降
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.4, 0.8, 1.2])
    ax.set_xlabel("碰撞惩罚 c_crash（越往右惩罚越大）")
    ax.set_ylabel("速度 + 车道奖励动态范围")
    legend_above(ax)
    style(ax)
    save(fig, "fig_e1a_reward_scaling")


# --------------------------------------------------------------- E2 alpha 扫描
def fig_e2_alpha():
    t = evaluation_table()
    series = [("T3-iqn", "Nominal", "标准车流", ACCENT, "o"),
              ("T3-stoch-iqn", "Nominal-Stoch", "随机急刹车流", NEG, "s")]
    fig, axes = canvas(765, 480, ncols=2)
    for group, env, label, color, mk in series:
        part = t[(t.group_id == group) & (t.eval_env == env) & (t.shield_mode == "no")] \
            .sort_values("alpha_eval")
        axes[0].plot(part.alpha_eval, part.crash_rate_pct_mean, mk + "-", label=label,
                     **marker_kwargs(color))
        axes[1].plot(part.alpha_eval, part.mean_speed_ms_mean, mk + "-",
                     **marker_kwargs(color))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1.0])
        ax.set_xticklabels(["0.1", "0.25", "0.5", "1"])
        ax.minorticks_off()
        ax.set_xlabel("评估期 CVaR α（权重不变）")
        ax.set_xlim(0.085, 1.18)
    axes[0].set_ylabel("碰撞率（%）")
    axes[1].set_ylabel("平均速度（m/s）")
    axes[0].set_ylim(-2, 58)
    axes[1].set_ylim(18.6, 24.6)
    panel_title(axes[0], "安全性")
    panel_title(axes[1], "效率")
    legend_inside(axes[0])
    for ax in axes:
        style(ax)
    save(fig, "fig_e2_alpha")


# ------------------------------------------------------------------ E3 密度泛化
def fig_e3_density():
    t = evaluation_table()
    fig, axes = canvas(660, 455, ncols=2)
    for group, label, color in (("T3-iqn", "标准密度训练", MUTED),
                                ("T5-dr", "混合密度 DR 训练", ACCENT)):
        crash, speed = [], []
        for d in DENSITIES:
            row = pick(t, group, d)
            crash.append(np.nan if row is None else row.crash_rate_pct_mean)
            speed.append(np.nan if row is None else row.mean_speed_ms_mean)
        x = np.arange(len(DENSITIES))
        axes[0].plot(x, crash, "o-", label=label, **marker_kwargs(color))
        axes[1].plot(x, speed, "o-", **marker_kwargs(color))
    for ax in axes:
        ax.set_xticks(np.arange(len(DENSITIES)))
        ax.set_xticklabels([DENSITY_ZH[d] for d in DENSITIES])
        ax.set_xlim(-0.3, 3.3)
        ax.axvspan(2.55, 3.3, color="#F4F1EB", lw=0, zorder=0)
    axes[0].text(2.92, 4, "分布外", ha="center", va="bottom", fontsize=px(13), color=INK3)
    axes[0].set_ylabel("碰撞率（%）")
    axes[1].set_ylabel("平均速度（m/s）")
    axes[0].set_ylim(-3, 96)
    axes[1].set_ylim(18.5, 27.5)
    panel_title(axes[0], "安全性")
    panel_title(axes[1], "效率")
    legend_inside(axes[0])
    for ax in axes:
        style(ax)
    save(fig, "fig_e3_density")


# ------------------------------------------------------------------ E4 护栏模式
def fig_e4_shield():
    t = evaluation_table()
    keys = [("无护栏", "T3-iqn", "no"),
            ("仅测试期", "T3-iqn", "test_only"),
            ("训测同时", "T6-shield", "train_test")]
    labels, crash, speed, trigger = [], [], [], []
    for label, group, mode in keys:
        row = pick(t, group, "Dense", 1.0, mode)
        labels.append(label)
        crash.append(row.crash_rate_pct_mean)
        speed.append(row.mean_speed_ms_mean)
        trigger.append(row.shield_trigger_pct_mean)
    fig, axes = canvas(660, 455, ncols=2)
    x = np.arange(len(labels))
    for ax, vals, ylabel, color, top, fmt in (
            (axes[0], crash, "碰撞率（%）", ACCENT, 122, "{:.2f}"),
            (axes[1], speed, "平均速度（m/s）", MUTED, 34, "{:.2f}")):
        bars = ax.bar(x, vals, 0.44, color=color)
        bar_labels(ax, bars, vals, fmt)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=px(14))
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, top)
        style(ax)
    panel_note(axes[0], "护栏触发率 " + " · ".join(
        f"{lab} {tr:.1f}%" for lab, tr in zip(labels, trigger) if tr > 0))
    panel_title_below_note(axes[0], "安全性")
    panel_title(axes[1], "效率")
    save(fig, "fig_e4_shield")


# ------------------------------------------------------------------ E5 注意力
def fig_e5_attention():
    data = np.load(RESULTS / "attention_demo.npz")
    w = data["attention"]
    fig, ax = canvas(765, 500)
    im = ax.imshow(w, aspect="auto", cmap="BuGn", vmin=0, vmax=float(w.max()))
    ax.set_xticks(np.arange(w.shape[1]))
    ax.set_xticklabels(["本车"] + [str(i) for i in range(1, w.shape[1])])
    ax.set_yticks(np.arange(w.shape[0]))
    ax.set_yticklabels([f"头 {i + 1}" for i in range(w.shape[0])])
    ax.set_xlabel("观测行（本车 + 按距离排序的周车）")
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            v = w[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=px(15),
                    color="#FFFFFF" if v > 0.55 * w.max() else INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=px(13), colors=INK3)
    save(fig, "fig_e5_attention")


# ------------------------------------------------------------- 13 组配对比较
def fig_paired_ci():
    df = pd.read_csv(RESULTS / "paired_bootstrap.csv")
    boot = {b["comparison"]: b for b in read_json("statistical_rigor.json")["bootstrap"]}
    zh = {
        "E2_Nominal_alpha0p25_minus_alpha1": "α=0.25 − α=1 · 标准",
        "E2_Nominal_IQN_minus_DDQN": "IQN − DDQN · 标准",
        "E2_Stoch_alpha0p25_minus_alpha1": "α=0.25 − α=1 · 急刹",
        "E2_Align_minus_ZeroRetrain": "风险对齐 − 零重训",
        "E4_Dense_TestOnly_minus_No": "仅测试护栏 − 无 · 拥挤",
        "E4_Dense_TrainTest_minus_TestOnly": "训测同时 − 仅测试 · 拥挤",
        "E3_UltraDense_DR_minus_NominalTrain": "DR − 标准训练 · 超密",
        "E5_Dense_Attention_minus_MLP": "Attention − MLP · 拥挤",
    }
    crash = df[df.metric == "crash_rate_pct"].reset_index(drop=True)
    speed = df[df.metric == "mean_speed_ms"].reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(765 / DESIGN_DPI, 470 / DESIGN_DPI),
                             layout="constrained", gridspec_kw={"height_ratios": [8, 5]})

    ax = axes[0]
    for y, row in crash.iterrows():
        b = boot.get(row.comparison)
        sig = bool(b["holm_reject_005"]) if b else bool(row.ci_excludes_zero)
        color = (ACCENT if row.mean_diff_left_minus_right < 0 else NEG) if sig else MUTED
        ax.plot([row.ci95_low, row.ci95_high], [y + 0.17] * 2, color=ACCENT_L, lw=px(2),
                solid_capstyle="butt", zorder=2)
        if b:
            lo, hi = b["two_level_ci"]
            ax.plot(lo, hi, [y - 0.17] * 2, color=color, lw=px(3.6), solid_capstyle="butt", zorder=3)
        ax.scatter([row.mean_diff_left_minus_right], [y], color=color, s=px(9) ** 2, zorder=4,
                   ec=SURFACE, lw=px(1.4))
        ax.text(1.0, y, f"{row.mean_diff_left_minus_right:+.2f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=px(14), color=INK2)
    ax.axvline(0, color=INK, lw=px(1), zorder=1)
    ax.set_yticks(np.arange(len(crash)))
    ax.set_yticklabels([zh.get(r.comparison, r.comparison) for r in crash.itertuples()],
                       fontsize=px(15), color=INK)
    ax.set_ylim(-0.7, len(crash) - 0.3)
    ax.set_xlim(-82, 72)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}"))
    ax.set_xlabel("碰撞率差值（百分点，左 − 右）")
    panel_title(ax, "碰撞率：8 组对比")
    style(ax, xgrid=True, ygrid=False, baseline=False)

    ax = axes[1]
    for y, row in speed.iterrows():
        color = (ACCENT if row.mean_diff_left_minus_right < 0 else NEG) \
            if bool(row.ci_excludes_zero) else MUTED
        ax.plot([row.ci95_low, row.ci95_high], [y] * 2, color=color, lw=px(3),
                solid_capstyle="butt", zorder=3)
        ax.scatter([row.mean_diff_left_minus_right], [y], color=color, s=px(9) ** 2, zorder=4,
                   ec=SURFACE, lw=px(1.4))
        ax.text(1.0, y, f"{row.mean_diff_left_minus_right:+.2f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=px(14), color=INK2)
    ax.axvline(0, color=INK, lw=px(1), zorder=1)
    ax.set_yticks(np.arange(len(speed)))
    ax.set_yticklabels([zh.get(r.comparison, r.comparison) for r in speed.itertuples()],
                       fontsize=px(15), color=INK)
    ax.set_ylim(-0.7, len(speed) - 0.3)
    ax.set_xlim(-7.2, 7.2)
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}"))
    ax.set_xlabel("平均速度差值（m/s，左 − 右）")
    panel_title(ax, "平均速度：5 组对比")
    style(ax, xgrid=True, ygrid=False, baseline=False)
    save(fig, "fig_paired_ci")


# ------------------------------------------------------------- RQ1 奖励切换
def fig_rq1_reward():
    rq1 = read_json("rq1_reward_comparison.json")
    lc = read_json("invalid_lc_analysis.json")
    fig, axes = canvas(765, 480, ncols=2)

    ax = axes[0]
    t1, t2 = rq1["t1_norm"], rq1["t2_base"]
    ax.scatter([x["speed"] for x in rq1["sweep"]], [x["crash"] for x in rq1["sweep"]],
               s=px(10) ** 2, color=ACCENT_L, ec=SURFACE, lw=px(1.2),
               label="解耦奖励 · 惩罚扫描 4 组", zorder=2)
    ax.scatter([t1["speed"]], [t1["crash"]], s=px(15) ** 2, color=MUTED, ec=SURFACE,
               lw=px(1.6), label="源码归一化 T1-norm", zorder=3)
    ax.scatter([t2["speed"]], [t2["crash"]], s=px(15) ** 2, color=ACCENT, ec=SURFACE,
               lw=px(1.6), label="解耦奖励 T2-base", zorder=4)
    ax.annotate(f"{t1['crash']:.2f}%", (t1["speed"], t1["crash"]), xytext=(12, -2),
                textcoords="offset points", fontsize=px(14), color=INK2, va="center")
    ax.annotate(f"{t2['crash']:.2f}%", (t2["speed"], t2["crash"]), xytext=(-12, 4),
                textcoords="offset points", fontsize=px(14), color=INK2, ha="right", va="center")
    ax.set_xlabel("平均速度（m/s）")
    ax.set_ylabel("碰撞率（%）")
    ax.set_xlim(19.0, 29.8)
    ax.set_ylim(-8, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    panel_title(ax, "同一 DDQN，换奖励")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, handlelength=1.2,
              handletextpad=0.5, borderaxespad=0, fontsize=px(13))
    style(ax, xgrid=True)

    ax = axes[1]
    rows = lc["rows"]
    short = ["无护栏 · IQN 标准", "无护栏 · IQN 拥挤", "无护栏 · DR 拥挤",
             "无护栏 · Attention 拥挤", "仅测试期 · IQN 拥挤", "训测同时 · Shield 拥挤"]
    vals = [r["invalid_lc"] for r in rows]
    colors = [MUTED if r["mode"] == "no" else ACCENT for r in rows]
    # 横向条形：标签在左侧，6 行不会互相挤压
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, 0.52, color=colors)
    for yi, v in zip(y, vals):
        ax.text(v + 1.8, yi, f"{v:.1f}", va="center", ha="left",
                fontsize=px(13), color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(short, fontsize=px(13), color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("无效换道指令占比（%）")
    panel_title(ax, "无效换道指令")
    style(ax, xgrid=True, ygrid=False, baseline=False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    save(fig, "fig_rq1_reward")


# ------------------------------------------------------------- 规则基线对照
def fig_rule_baseline():
    base = read_json("review_round3.json")["rule_baseline"]
    fig, axes = canvas(765, 455, ncols=2)
    x = np.arange(len(base))
    w = 0.34
    rule_c = [r["rule_crash_pct"] for r in base]
    learn_c = [r["learned_crash_pct"] for r in base]
    rule_v = [r["rule_speed_ms"] for r in base]
    learn_v = [r["learned_speed_ms"] for r in base]
    for ax, a, b, ylabel, top in ((axes[0], rule_c, learn_c, "碰撞率（%）", 112),
                                  (axes[1], rule_v, learn_v, "平均速度（m/s）", 36)):
        b1 = ax.bar(x - w / 2 - 0.02, a, w, color=MUTED, label="TTC 规则（不学习）")
        b2 = ax.bar(x + w / 2 + 0.02, b, w, color=ACCENT, label="IQN α=1")
        if ax is axes[0]:
            bar_labels(ax, b1, a, "{:.0f}", size=13)
            bar_labels(ax, b2, b, "{:.0f}", size=13)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, top)
        ax.set_xticks(x)
        ax.set_xticklabels([DENSITY_ZH[r["density"]] for r in base])
        style(ax)
    panel_title(axes[0], "安全性")
    panel_title(axes[1], "效率")
    legend_inside(axes[0])
    save(fig, "fig_rule_baseline")


# ------------------------------------------------- 速度相关阈值重训（逐种子）
def fig_speedaware_retrain_full():
    j = read_json("speedaware_retrain_full.json")
    per = j["per_seed"]
    fig, ax = canvas(765, 455)
    x = np.arange(len(per))
    w = 0.3
    fixed = [r["fixed_crash_pct"] for r in per]
    aware = [r["speed_aware_crash_pct"] for r in per]
    b1 = ax.bar(x - w / 2 - 0.02, fixed, w, color=MUTED, label="固定阈值训练")
    b2 = ax.bar(x + w / 2 + 0.02, aware, w, color=ACCENT, label="速度相关阈值重训")
    bar_labels(ax, b1, fixed, "{:.0f}")
    bar_labels(ax, b2, aware, "{:.0f}")
    ax.axhline(42.67, color=NEG, lw=px(1.4), zorder=1)
    # 参考线说明放在图右侧空白处（柱子都在左侧），不压柱子；右侧留足空间避免被裁
    ax.set_xlim(-0.55, len(per) - 0.02)
    ax.text(len(per) - 0.44, 42.67, "仅测试期\n护栏\n42.67%", ha="left", va="center",
            fontsize=px(12.5), color=NEG, linespacing=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"种子 {r['train_seed']}" for r in per])
    ax.set_ylabel("碰撞率（%）")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    legend_above(ax, ncol=2)
    style(ax)
    save(fig, "fig_speedaware_retrain_full")


def main() -> None:
    for fn in (fig_e0_occlusion, fig_e1a_reward_scaling, fig_e2_alpha, fig_e3_density,
               fig_e4_shield, fig_e5_attention, fig_paired_ci, fig_rq1_reward,
               fig_rule_baseline, fig_speedaware_retrain_full):
        fn()
    print(json.dumps({"output": str(OUT), "figures": GENERATED}, ensure_ascii=False))


if __name__ == "__main__":
    main()
