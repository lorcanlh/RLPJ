"""比较 Double DQN 的两种奖励函数，并汇总各组 IQN 的无效换道指令占比。"""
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

if __package__:
    from .report_plot_style import ACCENT, GOLD, MUTED, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, GOLD, MUTED, save_report_figure, use_report_fonts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
TABLES = ROOT / "report" / "tables"

T1 = "T1_norm__Nominal__alpha1p0__no"
T2 = "T2_base__Nominal__alpha1p0__no"
SWEEP = [
    ("T2_sweep_crash1__Nominal__alpha1p0__no", "c_crash=1"),
    ("T2_base__Nominal__alpha1p0__no", "c_crash=3"),
    ("T2_sweep_crash5__Nominal__alpha1p0__no", "c_crash=5"),
    ("T2_sweep_clc0__Nominal__alpha1p0__no", "c_crash=3, c_lc=0"),
]
INVALID_IDS = [
    ("无掩码 · IQN，标准车流", "T3_iqn__Nominal__alpha1p0__no", "no"),
    ("无掩码 · IQN，拥挤车流", "T3_iqn__Dense__alpha1p0__no", "no"),
    ("无掩码 · 混合密度训练，拥挤车流", "T5_dr__Dense__alpha1p0__no", "no"),
    ("无掩码 · 注意力编码，拥挤车流", "T7_attn__Dense__alpha1p0__no", "no"),
    ("仅测试时使用掩码 · IQN，拥挤车流", "T3_iqn__Dense__alpha1p0__test_only", "test_only"),
    ("训练和测试均使用掩码 · IQN，拥挤车流", "T6_shield__Dense__alpha1p0__train_test", "train_test"),
]


def tex_escape(s):
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def main():
    s = pd.read_csv(RESULTS / "eval_summary.csv").set_index("eval_id")
    ep = pd.read_csv(RESULTS / "eval_episodes.csv")

    def row(eid):
        r = s.loc[eid]
        return {
            "crash": round(float(r.crash_rate_pct_mean), 2),
            "speed": round(float(r.mean_speed_ms_mean), 2),
            "survival": round(float(r.full_survival_pct_mean), 2),
            "length": round(float(r.episode_length_mean), 2),
            "return": round(float(r.cumulative_return_mean), 2),
            "invalid_lc": round(float(r.invalid_lc_pct_mean), 2),
        }

    t1, t2 = row(T1), row(T2)
    sweep = [{"label": label, **row(eid)} for eid, label in SWEEP]
    # 两个百分比分别取整后再相减，末位可能相差 0.01 个百分点。
    first, second = (ep.loc[ep.eval_id == key] for key in (T1, T2))
    crash_gap = 100 * (second.crashed.mean() - first.crashed.mean())
    speed_gap = second.mean_speed_ms.mean() - first.mean_speed_ms.mean()
    rq1 = {
        "t1_norm": t1, "t2_base": t2, "sweep": sweep,
        "crash_gap_pp": round(float(crash_gap), 2),
        "speed_gap_ms": round(float(speed_gap), 2),
        "sweep_crash_range": [min(x["crash"] for x in sweep), max(x["crash"] for x in sweep)],
        "notes": [
            "T1-norm 采用环境自带的奖励归一化，碰撞奖励为 −3。T2-base 将车速、目标车道、碰撞和换道分别计入奖励，碰撞惩罚为 3.0，换道代价为 0.05。",
            "两组均使用 Double DQN，训练种子为 0、1 和 2。每次训练与环境交互 30,000 步，随后用相同的 100 个测试种子进行评估。",
            "两组同时改变了奖励的组成与取值范围，无法将碰撞率的差异单独归因于归一化。表中的累计奖励未作折扣，数值不宜跨组直接比较。",
        ],
    }
    (RESULTS / "analysis/rq1_reward_comparison.json").write_text(
        json.dumps(rq1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 两种奖励函数下 Double DQN 的测试结果（RQ1）", "",
             f"在标准车流中，与默认归一化奖励组相比，分项奖励组的平均车速高 {rq1['speed_gap_ms']} m/s，"
             f"碰撞率高 {rq1['crash_gap_pp']} 个百分点。"
             f"归一化奖励组和分项奖励组的碰撞回合数分别为 {int(first.crashed.sum())}/{len(first)} 和 "
             f"{int(second.crashed.sum())}/{len(second)}。两项差值均按逐回合记录计算，结果保留两位小数。", "",
             "| 训练组 | 碰撞率（%） | 平均车速（m/s） | 无碰撞完成率（%） | 平均回合长度（步） | 平均累计奖励 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for label, data in [("T1-norm（默认归一化）", t1), ("T2-base（分项奖励）", t2)]:
        lines.append(f"| {label} | {data['crash']} | {data['speed']} | {data['survival']} | {data['length']} | {data['return']} |")
    lines += ["", "## 分项奖励中碰撞惩罚与换道代价的取值", "",
              "表中 c_crash 表示碰撞惩罚，c_lc 表示改变目标车道的代价。前三组的换道代价均为 0.05。"
              "无效换道指令是指发出后未改变目标车道编号的换道指令。", "",
              "| 参数设置 | 碰撞率（%） | 平均车速（m/s） | 无效换道指令占比（%） |", "| --- | --- | --- | --- |"]
    for x in sweep:
        lines.append(f"| {x['label']} | {x['crash']} | {x['speed']} | {x['invalid_lc']} |")
    lines += ["", "## 实验设置与结果解释", ""] + ["- " + n for n in rq1["notes"]]
    (RESULTS / "analysis/rq1_reward_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/analyze_rq1_behavior.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{Double DQN 在相同训练步数和不同奖励函数下的测试结果。"
           r"回合累计奖励未作折扣。两种奖励函数的取值范围不同，累计奖励不宜直接比较。}",
           r"\begin{tabular}{lccccc}\toprule",
           r"训练组 & 碰撞率 (\%) & 平均车速 (m/s) & 完成率 (\%) & 回合长度（步） & 累计奖励 \\\midrule"]
    for label, d in [("T1-norm（默认归一化）", t1), ("T2-base（分项奖励）", t2)]:
        tex.append(f"{label} & {d['crash']} & {d['speed']} & {d['survival']} & {d['length']} & {d['return']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "rq1_reward_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 无效换道
    invalid = [{"label": label, "mode": mode, **{k: row(eid)[k] for k in ("crash", "invalid_lc", "speed", "length")}}
               for label, eid, mode in INVALID_IDS]
    manifest = pd.read_csv(RESULTS / "eval_manifest.csv")
    all_rows = s.reset_index()[["eval_id", "invalid_lc_pct_mean"]].merge(
        manifest[["eval_id", "shield_mode"]], on="eval_id", how="left")
    plain = all_rows[all_rows.shield_mode == "no"].invalid_lc_pct_mean
    masked = all_rows[all_rows.shield_mode != "no"].invalid_lc_pct_mean
    no_shield = [round(float(plain.min()), 2), round(float(plain.max()), 2)]
    with_shield = [round(float(masked.min()), 2), round(float(masked.max()), 2)]
    lc = {
        "rows": invalid,
        "no_shield_range": no_shield,
        "shield_range": with_shield,
        "notes": [
            "若换道指令没有改变目标车道编号，就将其记为无效指令。分项奖励仅在目标车道发生变化时计入换道代价。",
            "先在每个回合中计算无效指令数占全部换道指令数的比例，再对各回合求平均。若某回合没有发出换道指令，该回合的比例记为零。",
            "动作掩码会直接排除越界指令。因此，仅凭无效换道指令占比下降，无法判断模型选择换道时机的能力是否有所改善。",
        ],
    }
    (RESULTS / "analysis/invalid_lc_analysis.json").write_text(
        json.dumps(lc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    masked_range = (f"{with_shield[0]}%" if with_shield[0] == with_shield[1]
                    else f"{with_shield[0]}% 至 {with_shield[1]}%")
    ilines = ["# 动作掩码与无效换道指令占比", "",
              f"主实验中，未使用动作掩码的各组无效换道指令占比为 {no_shield[0]}% 至 {no_shield[1]}%，"
              f"使用动作掩码的各组为 {masked_range}。下表列出其中六组 IQN 的测试结果。", "",
              "| 测试车流与策略 | 无效换道指令占比（%） | 碰撞率（%） | 平均车速（m/s） | 平均回合长度（步） |",
              "| --- | --- | --- | --- | --- |"]

    ltex = ["% 由 scripts/analyze_rq1_behavior.py 生成，勿手工编辑。",
            r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{各测试组的无效换道指令占比。目标车道编号未改变的换道指令记为无效指令。}",
            r"\begin{tabular}{lcccc}\toprule",
            r"测试车流与策略 & 无效指令占比 (\%) & 碰撞率 (\%) & 平均车速 (m/s) & 回合长度（步） \\\midrule"]
    labels = {
        "T3_iqn__Nominal__alpha1p0__no": "标准，IQN 无掩码",
        "T3_iqn__Dense__alpha1p0__no": "拥挤，IQN 无掩码",
        "T5_dr__Dense__alpha1p0__no": "拥挤，混合密度训练，无掩码",
        "T7_attn__Dense__alpha1p0__no": "拥挤，注意力编码，无掩码",
        "T3_iqn__Dense__alpha1p0__test_only": "拥挤，仅测试时使用掩码",
        "T6_shield__Dense__alpha1p0__train_test": "拥挤，训练和测试均使用掩码",
    }
    for x, (_, eval_id, _) in zip(invalid, INVALID_IDS, strict=True):
        ilines.append(f"| {labels[eval_id]} | {x['invalid_lc']} | {x['crash']} | {x['speed']} | {x['length']} |")
        ltex.append(f"{tex_escape(labels[eval_id])} & {x['invalid_lc']} & {x['crash']} & {x['speed']} & {x['length']} " + r"\\")
    ilines += ["", "## 指标定义与结果解释", ""] + ["- " + n for n in lc["notes"]]
    (RESULTS / "analysis/invalid_lc_analysis.md").write_text("\n".join(ilines) + "\n", encoding="utf-8")
    ltex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "invalid_lc_table.tex").write_text("\n".join(ltex) + "\n", encoding="utf-8")

    # RQ1 的两个对照组在左图中直接标注，右图每列对应一组 IQN。
    use_report_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.55), width_ratios=(1, 1.35),
                             layout="constrained")
    ax = axes[0]
    ax.grid(axis="y")
    ax.set_title("Double DQN 的奖励函数与测试结果")
    ax.set_xlabel("平均车速（m/s）")
    ax.set_ylabel("碰撞率（%）")
    ax.set(xlim=(19, 30), ylim=(0, 106), xticks=[20, 22, 24, 26, 28, 30])
    # T2-base 同时是参数对照中的一组，只画一次。
    other = [item for item, (eid, _) in zip(sweep, SWEEP, strict=True) if eid != T2]
    ax.scatter([item["speed"] for item in other], [item["crash"] for item in other],
               s=40, facecolors="none", edgecolors=GOLD, linewidths=1.4,
               label="分项奖励的其他参数设置")
    for row, title, offset, color in (
        (t1, "T1-norm（归一化奖励）", (10, 12), MUTED),
        (t2, "T2-base（分项奖励）", (-129, -43), ACCENT),
    ):
        xy = (row["speed"], row["crash"])
        ax.scatter(*xy, s=60, color=color, edgecolors="white", linewidths=0.8, zorder=3)
        ax.annotate(f"{title}\n{row['speed']:.2f} m/s，{row['crash']:.2f}%", xy,
                    xytext=offset, textcoords="offset points", fontsize=9.5,
                    color=color, linespacing=1.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9},
                    arrowprops={"arrowstyle": "-", "lw": 0.9, "color": color,
                                "shrinkA": 2, "shrinkB": 5})
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.2)

    # 分项奖励各组的平均车速相差不到 1 m/s，局部放大以区分相邻点。
    zoom = ax.inset_axes([0.60, 0.14, 0.35, 0.32])
    zoom.set_title("分项奖励（局部放大）", fontsize=9, fontweight="normal", pad=4)
    zoom.scatter([item["speed"] for item in other], [item["crash"] for item in other],
                 s=32, facecolors="none", edgecolors=GOLD, linewidths=1.3)
    zoom.scatter(t2["speed"], t2["crash"], s=38, color=ACCENT)
    zoom.set(xlim=(27.8, 28.8), ylim=(93, 97), xticks=[28, 28.3, 28.6], yticks=[94, 96])
    zoom.tick_params(labelsize=8, pad=2)

    ax = axes[1]
    ax.set_title("IQN 各测试组的无效换道指令占比")
    ax.set_ylabel("无效换道指令占比（%）")
    ax.grid(axis="y")
    ax.set_ylim(0, 100)
    xpos = np.arange(len(invalid))
    colors = [MUTED if item["mode"] == "no" else ACCENT for item in invalid]
    bars = ax.bar(xpos, [item["invalid_lc"] for item in invalid], 0.6, color=colors)
    for label, color in zip(ax.bar_label(bars, fmt="%g", padding=3), colors, strict=True):
        label.set_color(color)
    ax.set_xticks(xpos, ["标准\nIQN", "拥挤\nIQN", "拥挤\n混合训练", "拥挤\n注意力编码",
                        "拥挤\n仅测试时", "拥挤\n训练和测试"])
    ax.legend([bars[0], bars[-1]], ["不使用动作掩码", "使用动作掩码"],
              loc="upper center", ncols=2, handlelength=1.3, borderaxespad=0.2)
    save_report_figure(fig, "fig_rq1_reward", FIGS)
    plt.close(fig)
    print(json.dumps({"crash_gap_pp": rq1["crash_gap_pp"],
                      "speed_gap_ms": rq1["speed_gap_ms"],
                      "sweep_range": rq1["sweep_crash_range"],
                      "invalid_no_shield": lc["no_shield_range"],
                      "invalid_shield": lc["shield_range"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
