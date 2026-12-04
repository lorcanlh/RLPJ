"""RQ1 的缺失对照（T1-norm vs T2-base）与无效换道行为病理。

全部数字从 results/eval_summary.csv / eval_episodes.csv 计算，不手写。
输出报告表格、图与 Markdown 供正文/幻灯片/notebook 引用。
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
    ("无护栏 · IQN Nominal", "T3_iqn__Nominal__alpha1p0__no", "no"),
    ("无护栏 · IQN Dense", "T3_iqn__Dense__alpha1p0__no", "no"),
    ("无护栏 · DR Dense", "T5_dr__Dense__alpha1p0__no", "no"),
    ("无护栏 · Attention Dense", "T7_attn__Dense__alpha1p0__no", "no"),
    ("Test-Only · IQN Dense", "T3_iqn__Dense__alpha1p0__test_only", "test_only"),
    ("Train+Test · Shield Dense", "T6_shield__Dense__alpha1p0__train_test", "train_test"),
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
    rq1 = {
        "t1_norm": t1, "t2_base": t2, "sweep": sweep,
        "crash_gap_pp": round(t2["crash"] - t1["crash"], 2),
        "speed_gap_ms": round(t2["speed"] - t1["speed"], 2),
        "sweep_crash_range": [min(x["crash"] for x in sweep), max(x["crash"] for x in sweep)],
        "notes": [
            "T1-norm 使用源码归一化奖励（normalize_reward=True, collision_reward=-3）；T2-base 使用解耦四项显式奖励（normalize_reward=False, c_crash=3.0, c_lc=0.05）。",
            "两组均为 Double DQN、30,000 环境步、训练种子 0/1/2、同一批 100 个固定测试回合；差异是奖励模式与尺度的组合，不是单一变量的因果分解。",
            "解耦奖励的价值在于尺度可控与可复现，不在于自动降低碰撞率。",
        ],
    }
    (RESULTS / "rq1_reward_comparison.json").write_text(
        json.dumps(rq1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# RQ1：解耦奖励到底改变了什么", "",
             f"- T1-norm（源码归一化）碰撞率 {t1['crash']}%、速度 {t1['speed']} m/s、无碰撞完成 {t1['survival']}%、回合长度 {t1['length']} 步。",
             f"- T2-base（解耦奖励）碰撞率 {t2['crash']}%、速度 {t2['speed']} m/s、无碰撞完成 {t2['survival']}%、回合长度 {t2['length']} 步。",
             f"- 同一 DDQN / 同一预算下，碰撞率相差 {rq1['crash_gap_pp']} 个百分点、速度相差 {rq1['speed_gap_ms']} m/s。",
             "", "| 配置 | 碰撞率 % | 速度 m/s | 无碰撞完成 % | 回合长度 | 累计回报 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for label, data in [("T1-norm 源码归一化", t1), ("T2-base 解耦奖励", t2)]:
        lines.append(f"| {label} | {data['crash']} | {data['speed']} | {data['survival']} | {data['length']} | {data['return']} |")
    lines += ["", "## 惩罚系数扫描（同为解耦奖励）", "",
              "| 配置 | 碰撞率 % | 速度 m/s | 无效换道 % |", "| --- | --- | --- | --- |"]
    for x in sweep:
        lines.append(f"| {x['label']} | {x['crash']} | {x['speed']} | {x['invalid_lc']} |")
    lines += ["", "## 边界", ""] + ["- " + n for n in rq1["notes"]]
    (RESULTS / "rq1_reward_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/analyze_rq1_behavior.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize",
           r"\caption{RQ1：源码归一化奖励与解耦奖励在相同 Double DQN 预算下的对照。}",
           r"\begin{tabular}{lccccc}\toprule",
           r"配置 & 碰撞率 \% & 速度 m/s & 无碰撞完成 \% & 回合长度 & 累计回报 \\\midrule"]
    for label, d in [("T1-norm (source normalized)", t1), ("T2-base (decoupled)", t2)]:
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
            "highway-env 的换道指令只在越界或目标车道 is_reachable_from 失败时被丢弃；换道代价只对实际改变目标车道收取，重复发无效指令不产生代价。",
            "可用性修复方向：用 action_type.get_available_actions() 在动作选择阶段屏蔽越界动作，使无效指令不再免费。",
            "护栏开启后无效换道指令显著减少，但这既可能是行为病理被修正，也可能只是掩码直接屏蔽了换道动作，不能单独归因 Shield 收益。",
        ],
    }
    (RESULTS / "invalid_lc_analysis.json").write_text(
        json.dumps(lc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ilines = ["# 无效换道指令：行为病理", "",
              f"- 无护栏组无效换道占比 {lc['no_shield_range'][0]}–{lc['no_shield_range'][1]}%；开启护栏后 {lc['shield_range'][0]}–{lc['shield_range'][1]}%。",
              "", "| 配置 | 无效换道 % | 碰撞率 % | 速度 m/s | 回合长度 |",
              "| --- | --- | --- | --- | --- |"]
    for x in invalid:
        ilines.append(f"| {x['label']} | {x['invalid_lc']} | {x['crash']} | {x['speed']} | {x['length']} |")
    ilines += ["", "## 口径与边界", ""] + ["- " + n for n in lc["notes"]]
    (RESULTS / "invalid_lc_analysis.md").write_text("\n".join(ilines) + "\n", encoding="utf-8")

    ltex = ["% 由 scripts/analyze_rq1_behavior.py 生成，勿手工编辑。",
            r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{无效换道指令占比与护栏模式。}",
            r"\begin{tabular}{lcccc}\toprule",
            r"配置 & 无效换道 \% & 碰撞率 \% & 速度 m/s & 回合长度 \\\midrule"]
    for x in invalid:
        ltex.append(f"{tex_escape(x['label'])} & {x['invalid_lc']} & {x['crash']} & {x['speed']} & {x['length']} " + r"\\")
    ltex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "invalid_lc_table.tex").write_text("\n".join(ltex) + "\n", encoding="utf-8")

    # 图：效率-安全散点 + 无效换道条形
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    axes[0].scatter([t1["speed"]], [t1["crash"]], s=120, color="#526579", label="T1-norm (source)")
    axes[0].scatter([t2["speed"]], [t2["crash"]], s=120, color="#d35a50", label="T2-base (decoupled)")
    for x in sweep:
        axes[0].scatter([x["speed"]], [x["crash"]], s=45, color="#f2a94b", alpha=.8)
    axes[0].annotate("T1-norm", (t1["speed"], t1["crash"]), xytext=(6, 8), textcoords="offset points", fontsize=9)
    axes[0].annotate("T2-base", (t2["speed"], t2["crash"]), xytext=(-52, 8), textcoords="offset points", fontsize=9)
    axes[0].set_xlabel("mean speed (m/s)", fontsize=10)
    axes[0].set_ylabel("crash rate (%)", fontsize=10)
    axes[0].set_title("RQ1: same DDQN, different reward", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8)
    xpos = np.arange(len(invalid))
    colors = ["#526579" if x["mode"] == "no" else "#178f85" for x in invalid]
    axes[1].bar(xpos, [x["invalid_lc"] for x in invalid], .58, color=colors)
    axes[1].set_xticks(xpos)
    axes[1].set_xticklabels([str(i + 1) for i in xpos], fontsize=9)
    axes[1].set_ylabel("invalid lane-change (%)", fontsize=10)
    axes[1].set_title("Invalid lane-change commands", fontsize=11)
    for ax in axes:
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_rq1_reward.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "fig_rq1_reward.pdf", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"crash_gap_pp": rq1["crash_gap_pp"],
                      "speed_gap_ms": rq1["speed_gap_ms"],
                      "sweep_range": rq1["sweep_crash_range"],
                      "invalid_no_shield": lc["no_shield_range"],
                      "invalid_shield": lc["shield_range"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
