"""按训练种子汇总碰撞率，估计配对差值的置信区间，并对多重比较作 Holm 校正。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .report_plot_style import ACCENT, GOLD, INK, MUTED, NEG, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, GOLD, INK, MUTED, NEG, save_report_figure, use_report_fonts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "report/tables"
FIGS = ROOT / "report/figs"
SEED = 20261202
B = 10000

KEY_IDS = {
    "IQN α=1 (Nominal)": "T3_iqn__Nominal__alpha1p0__no",
    "IQN α=0.25 (Nominal)": "T3_iqn__Nominal__alpha0p25__no",
    "DDQN (Nominal)": "T2_base__Nominal__alpha1p0__no",
    "No shield (Dense)": "T3_iqn__Dense__alpha1p0__no",
    "Test-only (Dense)": "T3_iqn__Dense__alpha1p0__test_only",
    "Train+Test (Dense)": "T6_shield__Dense__alpha1p0__train_test",
}

SHORT = {
    "E2_Nominal_alpha0p25_minus_alpha1": "α=0.25 − α=1",
    "E2_Nominal_IQN_minus_DDQN": "IQN − DDQN",
    "E2_Stoch_alpha0p25_minus_alpha1": "急刹流 α=0.25 − α=1",
    "E2_Align_minus_ZeroRetrain": "风险对齐 − 零重训",
    "E4_Dense_TestOnly_minus_No": "Test-Only − 无护栏",
    "E4_Dense_TrainTest_minus_TestOnly": "Train+Test − Test-Only",
    "E3_UltraDense_DR_minus_NominalTrain": "DR − Nominal 训练",
    "E5_Dense_Attention_minus_MLP": "Attention − MLP",
}

# Display text is separate from the labels stored in the analysis files.
COMPARISONS = {
    "E2_Nominal_alpha0p25_minus_alpha1": "标准车流，α=0.25 与 α=1",
    "E2_Nominal_IQN_minus_DDQN": "标准车流，IQN 均值策略与 Double DQN",
    "E2_Stoch_alpha0p25_minus_alpha1": "随机减速车流，α=0.25 与 α=1",
    "E2_Align_minus_ZeroRetrain": "标准车流，训练时 α=0.25 与 α=1（测试时均取 0.25）",
    "E4_Dense_TestOnly_minus_No": "拥挤车流，仅测试时使用掩码与不使用掩码",
    "E4_Dense_TrainTest_minus_TestOnly": "拥挤车流，训练和测试均使用掩码与仅测试时使用掩码",
    "E3_UltraDense_DR_minus_NominalTrain": "超密车流，混合密度训练与标准车流训练",
    "E5_Dense_Attention_minus_MLP": "拥挤车流，注意力编码器与多层感知机",
}

EN_SHORT = {
    "E2_Nominal_alpha0p25_minus_alpha1": "alpha=.25 - 1",
    "E2_Nominal_IQN_minus_DDQN": "IQN - DDQN",
    "E2_Stoch_alpha0p25_minus_alpha1": "braking alpha=.25 - 1",
    "E2_Align_minus_ZeroRetrain": "align - zero-retrain",
    "E4_Dense_TestOnly_minus_No": "test-only - none",
    "E4_Dense_TrainTest_minus_TestOnly": "train+test - test-only",
    "E3_UltraDense_DR_minus_NominalTrain": "DR - nominal",
    "E5_Dense_Attention_minus_MLP": "attention - MLP",
}

def tex_escape(s: str) -> str:
    """把标签里的数学符号/下划线改成 LaTeX 安全形式，避免 main.log 出现 Missing character。"""
    return (s.replace("α", r"$\alpha$").replace("−", r"$-$").replace("_", r"\_")
             .replace("&", r"\&").replace("%", r"\%").replace("<", r"$<$").replace(">", r"$>$"))


SHIELD_COLS = [
    ("crash_rate_pct_mean", "crash"),
    ("mean_speed_ms_mean", "speed"),
    ("shield_trigger_pct_mean", "trigger"),
    ("danger_ttc_pct_mean", "danger_ttc"),
    ("min_front_gap_m_mean", "min_gap"),
    ("full_survival_pct_mean", "survival"),
    ("episode_length_mean", "length"),
]


def delta_panel(ep: pd.DataFrame, left: str, right: str) -> np.ndarray:
    """Crossed design: one cell = one trained model x one shared test seed, A minus B.

    先在同一 (train_seed, episode_seed) 单元格内取两方法差值，再重采样；
    A/B 配对关系、同一测试种子在各训练模型间的共享关系都被保留。
    """
    a = ep[ep.eval_id == left].pivot_table(index="train_seed", columns="episode_seed", values="crash_rate_pct")
    b = ep[ep.eval_id == right].pivot_table(index="train_seed", columns="episode_seed", values="crash_rate_pct")
    if a.shape != (3, 100) or b.shape != (3, 100):
        raise ValueError("unexpected panel shape for " + left)
    if not a.columns.equals(b.columns) or not a.index.equals(b.index):
        raise ValueError("train/test seed panels are not aligned for " + left)
    return a.to_numpy() - b.to_numpy()


def bootstrap_draws(delta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    draws = np.empty(B)
    for k in range(B):
        si = rng.choice(3, 3, replace=True)
        ei = rng.choice(100, 100, replace=True)
        draws[k] = delta[np.ix_(si, ei)].mean()
    return draws


def bootstrap_summary(draws: np.ndarray) -> dict:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # 加一校正：B 次重采样全部同号只能说明 p < 1/B，不能报告 p = 0。
    tail = min(float(np.count_nonzero(draws >= 0) + 1), float(np.count_nonzero(draws <= 0) + 1))
    p = min(1.0, 2.0 * tail / (B + 1))
    return {"ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2), "p": round(p, 6)}


def two_level_bootstrap(ep: pd.DataFrame, left: str, right: str, rng: np.random.Generator) -> dict:
    return bootstrap_summary(bootstrap_draws(delta_panel(ep, left, right), rng))


def shared_index_sensitivity(ep: pd.DataFrame, crash: pd.DataFrame, rng: np.random.Generator) -> dict:
    """所有比较共用同一批重采样索引，检验索引方案对区间的影响。"""
    panels = [delta_panel(ep, row.left_id, row.right_id) for row in crash.itertuples()]
    train_idx = [rng.choice(3, 3, replace=True) for _ in range(B)]
    ep_idx = [rng.choice(100, 100, replace=True) for _ in range(B)]
    rows = []
    for row, panel in zip(crash.itertuples(), panels):
        draws = np.array([panel[np.ix_(train_idx[k], ep_idx[k])].mean() for k in range(B)])
        s = bootstrap_summary(draws)
        rows.append({"comparison": row.comparison,
                     "shared_ci": [s["ci_low"], s["ci_high"]], "shared_p": s["p"]})
    return {"scheme": "shared train/test resampling indices across all comparisons",
            "seed": SEED + 1, "rows": rows}


def main() -> None:
    ep = pd.read_csv(RESULTS / "eval_episodes.csv")
    sm = pd.read_csv(RESULTS / "eval_summary.csv")
    pb = pd.read_csv(RESULTS / "paired_bootstrap.csv")

    per_seed = {}
    for label, eid in KEY_IDS.items():
        d = ep[ep.eval_id == eid].groupby("train_seed").crash_rate_pct.mean()
        vals = [round(float(d.get(s, np.nan)), 2) for s in (0, 1, 2)]
        per_seed[label] = {"seeds": vals, "spread": round(max(vals) - min(vals), 2)}

    rng = np.random.default_rng(SEED)
    crash = pb[pb.metric == "crash_rate_pct"].copy()
    boot = []
    for _, row in crash.iterrows():
        r = two_level_bootstrap(ep, row.left_id, row.right_id, rng)
        boot.append({
            "comparison": row.comparison,
            "label": SHORT.get(row.comparison, row.comparison),
            "conditional_ci": [round(float(row.ci95_low), 2), round(float(row.ci95_high), 2)],
            "two_level_ci": [r["ci_low"], r["ci_high"]],
            "p_two_level": r["p"],
        })

    # 交叉设计敏感性：所有比较共用同一批 (训练种子, 测试种子) 重采样索引
    shared = shared_index_sensitivity(ep, crash, np.random.default_rng(SEED + 1))
    max_shift = 0.0
    for b, s in zip(boot, shared["rows"]):
        assert b["comparison"] == s["comparison"]
        max_shift = max(max_shift,
                        abs(b["two_level_ci"][0] - s["shared_ci"][0]),
                        abs(b["two_level_ci"][1] - s["shared_ci"][1]))
    shared["max_endpoint_shift_pp"] = round(max_shift, 2)

    # Holm：按 p 排序后取累积最大值，保证校正后 p 单调不减
    order = sorted(range(len(boot)), key=lambda i: boot[i]["p_two_level"])
    m = len(boot)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * boot[i]["p_two_level"]))
        boot[i]["holm_p"] = round(running, 6)
        boot[i]["holm_reject_005"] = bool(running < 0.05)
    for b in boot:
        print(f"{COMPARISONS[b['comparison']]}　碰撞率之差的 95% 置信区间为 {b['two_level_ci']} 个百分点，"
              f"经 Holm 校正后 p = {b['holm_p']}。")

    shield = []
    for col, label in SHIELD_COLS:
        row = {"metric": label}
        for name in ("No shield (Dense)", "Test-only (Dense)", "Train+Test (Dense)"):
            v = sm.loc[sm.eval_id == KEY_IDS[name], col]
            row[name] = round(float(v.iloc[0]), 2) if len(v) else None
        shield.append(row)

    out = {
        "seed": SEED,
        "n_bootstrap": B,
        "n_train_seeds": int(ep.train_seed.nunique()),
        "n_paired_episode_seeds": int(ep.episode_seed.nunique()),
        "per_seed_crash_rate_pct": per_seed,
        "bootstrap": boot,
        "holm_reject_count": sum(1 for b in boot if b["holm_reject_005"]),
        "shield_exploratory": shield,
        "shared_index_sensitivity": shared,
        "notes": [
            "条件置信区间固定已训练的模型，仅对测试种子重采样。双向重采样区间同时考虑训练种子和测试种子的变化。",
            "以训练种子为行、测试种子为列，在每个单元格内计算两种设置的配对差值。分别有放回地抽取行和列，同一次抽样中的三个模型共用同一组测试种子。",
            "取重采样所得平均差值的第 2.5 和第 97.5 百分位数作为 95% 置信区间的下限和上限。",
            "双侧 p 值按重采样分布在零点两侧的尾部频率估计，并作加一校正。重采样 B 次时，可报告的最小双侧 p 值为 2/(B+1)。",
            "每组仅有 3 次独立训练，训练种子的变异可能估计不足，置信区间可能偏窄。结果限于本实验的训练步数和交通场景。",
            "主实验的 13 组配对比较中，8 组比较碰撞率，5 组比较平均车速。Holm 校正仅用于这 8 组碰撞率比较。",
            "不同动作掩码设置下的平均车速、危险步占比和回合长度均受策略行为影响。仅凭这些指标的差异无法确定碰撞率变化的原因。",
        ],
    }
    (RESULTS / "analysis/statistical_rigor.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown 报告
    model_names = {
        "IQN α=1 (Nominal)": "标准车流，IQN（α=1）",
        "IQN α=0.25 (Nominal)": "标准车流，IQN（α=0.25）",
        "DDQN (Nominal)": "标准车流，Double DQN",
        "No shield (Dense)": "拥挤车流，不使用动作掩码",
        "Test-only (Dense)": "拥挤车流，仅测试时使用动作掩码",
        "Train+Test (Dense)": "拥挤车流，训练和测试均使用动作掩码",
    }
    metric_names = {
        "crash": "碰撞率（%）", "speed": "平均车速（m/s）", "trigger": "掩码触发率（%）",
        "danger_ttc": "危险步占比（%）", "min_gap": "最小前车净距的平均值（m）",
        "survival": "无碰撞完成率（%）", "length": "平均回合长度（步）",
    }
    lines = [
        "# 碰撞率的配对比较与多重比较校正", "",
        f"主实验采用 {out['n_train_seeds']} 个训练种子，每个模型使用相同的 {out['n_paired_episode_seeds']} 个测试种子。"
        f"双向重采样共进行 {B:,} 次，随机种子为 {SEED}。", "",
        "## 各训练种子下的碰撞率", "",
        "| 评估配置 | 种子 0（%） | 种子 1（%） | 种子 2（%） | 极差（百分点） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k, v in per_seed.items():
        lines.append(f"| {model_names[k]} | {v['seeds'][0]} | {v['seeds'][1]} | {v['seeds'][2]} | {v['spread']} |")
    lines += ["", "## 碰撞率之差的两种置信区间", "",
              "差值为前者的碰撞率减去后者的碰撞率，单位为百分点。两列区间的置信水平均为 95%。"
              "原始 p 值来自双向重采样。", "",
              "| 比较对象 | 条件区间 | 双向重采样区间 | 原始 p 值 | Holm 校正后的 p 值 | 校正后差异是否显著 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for b in boot:
        lines.append(f"| {COMPARISONS[b['comparison']]} | [{b['conditional_ci'][0]}, {b['conditional_ci'][1]}] | "
                     f"[{b['two_level_ci'][0]}, {b['two_level_ci'][1]}] | {b['p_two_level']} | {b['holm_p']} | "
                     f"{'是' if b['holm_reject_005'] else '否'} |")
    lines += ["", f"经 Holm 校正后，{m} 组比较中有 {out['holm_reject_count']} 组在 0.05 水平上差异显著。"
              "混合密度训练与注意力编码器两组的差异未达到显著水平。", "",
              "## 拥挤车流中三种动作掩码设置的比较", "",
              "各组 IQN 在评估时均取 α=1。表中结果均为回合平均值。", "",
              "| 指标 | 不使用掩码 | 仅测试时使用 | 训练和测试均使用 |", "| --- | --- | --- | --- |"]
    for row in shield:
        lines.append(f"| {metric_names[row['metric']]} | {row['No shield (Dense)']} | {row['Test-only (Dense)']} | {row['Train+Test (Dense)']} |")
    lines += ["", "## 重采样方式对区间估计的影响", "",
              f"原分析对每组比较独立抽样。复核时，{m} 组比较在每次重采样中共用相同的训练种子和测试种子，随机种子为 {shared['seed']}。"
              f"两种方法所得置信区间的端点最多相差 {shared['max_endpoint_shift_pp']} 个百分点。",
              "",
              "| 比较对象 | 各组独立抽样 | 各组共用抽样结果 |",
              "| --- | --- | --- |"]
    for b, s in zip(boot, shared["rows"]):
        lines.append(f"| {COMPARISONS[b['comparison']]} | [{b['two_level_ci'][0]}, {b['two_level_ci'][1]}] | "
                     f"[{s['shared_ci'][0]}, {s['shared_ci'][1]}] |")
    lines += ["", "## 估计方法与适用范围", ""] + ["- " + n for n in out["notes"]]
    (RESULTS / "analysis/statistical_rigor.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # LaTeX 表（供报告引用）
    tex = [
        "% 由 scripts/analyze_statistical_rigor.py 生成，勿手工编辑。",
        "\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\caption{碰撞率差（前者减后者，单位为百分点）的两种 95\\% 置信区间及 Holm 校正结果。}",
        "\\begin{tabular}{lccccc}\\toprule",
        "比较对象 & 条件区间 & 双向重采样区间 & 原始 $p$ 值 & 校正 $p$ 值 & 显著 \\\\",
        "\\midrule",
    ]
    labels = {
        "E2_Nominal_alpha0p25_minus_alpha1": r"标准，$\alpha=0.25$ 与 $1$",
        "E2_Nominal_IQN_minus_DDQN": "IQN 与 Double DQN",
        "E2_Stoch_alpha0p25_minus_alpha1": r"随机减速，$\alpha=0.25$ 与 $1$",
        "E2_Align_minus_ZeroRetrain": r"$\alpha_{\rm train}=0.25$ 与 $1$",
        "E4_Dense_TestOnly_minus_No": "掩码（仅测试）与无掩码",
        "E4_Dense_TrainTest_minus_TestOnly": "掩码（训练和测试）与掩码（仅测试）",
        "E3_UltraDense_DR_minus_NominalTrain": "混合密度训练与标准车流训练",
        "E5_Dense_Attention_minus_MLP": "注意力编码器与 MLP",
    }
    for b in boot:
        tex.append(f"{labels[b['comparison']]} & [{b['conditional_ci'][0]}, {b['conditional_ci'][1]}] & "
                   f"[{b['two_level_ci'][0]}, {b['two_level_ci'][1]}] & {b['p_two_level']} & {b['holm_p']} & "
                   f"{'是' if b['holm_reject_005'] else '否'} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "",
            "\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
            "\\caption{拥挤车流下不同阶段使用动作掩码的测试结果。各行均为回合平均值。}",
            "\\begin{tabular}{lccc}\\toprule",
            "指标 & 不使用掩码 & 仅测试时使用 & 训练和测试均使用 \\\\", "\\midrule"]
    metrics = {
        "crash": r"碰撞率 (\%)", "speed": "平均车速 (m/s)", "trigger": r"掩码触发率 (\%)",
        "danger_ttc": r"危险步占比 (\%)", "min_gap": "最小前车净距 (m)",
        "survival": r"无碰撞完成率 (\%)", "length": "回合长度（步）",
    }
    for row in shield:
        tex.append(f"{metrics[row['metric']]} & {row['No shield (Dense)']} & {row['Test-only (Dense)']} & {row['Train+Test (Dense)']} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / "statistical_rigor_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 不同配置为离散类别，同组内并列显示三个训练种子的结果。
    use_report_fonts()
    fig, ax = plt.subplots(figsize=(9.1, 3.85), layout="constrained")
    seed_labels = {
        "IQN α=1 (Nominal)": "标准车流\nIQN（α=1）",
        "IQN α=0.25 (Nominal)": "标准车流\nIQN（α=0.25）",
        "DDQN (Nominal)": "标准车流\nDouble DQN",
        "No shield (Dense)": "拥挤车流\n不使用掩码",
        "Test-only (Dense)": "拥挤车流\n仅测试时使用掩码",
        "Train+Test (Dense)": "拥挤车流\n训练和测试均使用掩码",
    }
    x = np.arange(len(per_seed))
    for j, color in enumerate((MUTED, ACCENT, GOLD)):
        rates = [item["seeds"][j] for item in per_seed.values()]
        bars = ax.bar(x + (j - 1) * 0.255, rates, 0.23, color=color, label=f"训练种子 {j}")
        ax.bar_label(bars, fmt="%g", padding=3, fontsize=9)
    ax.set_xticks(x, [seed_labels[k] for k in per_seed])
    ax.set_ylim(0, 113)
    ax.set_ylabel("碰撞率（%）")
    ax.set_title("六种配置在不同训练种子下的碰撞率")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=3, handlelength=1.4)
    save_report_figure(fig, "fig_seed_variability", FIGS)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.1, 4.5), layout="constrained")
    pair_labels = {
        "E2_Nominal_alpha0p25_minus_alpha1": "标准车流，α=0.25 − α=1",
        "E2_Nominal_IQN_minus_DDQN": "标准车流，IQN − Double DQN",
        "E2_Stoch_alpha0p25_minus_alpha1": "随机减速车流，α=0.25 − α=1",
        "E2_Align_minus_ZeroRetrain": "测试时 α=0.25，训练时 α=0.25 − α=1",
        "E4_Dense_TestOnly_minus_No": "拥挤车流，仅测试时用掩码 − 不使用",
        "E4_Dense_TrainTest_minus_TestOnly": "拥挤车流，训练和测试均用掩码 − 仅测试时用",
        "E3_UltraDense_DR_minus_NominalTrain": "超密车流，混合密度训练 − 标准车流训练",
        "E5_Dense_Attention_minus_MLP": "拥挤车流，Ego-Attention − MLP",
    }
    ys = np.arange(len(boot))
    for offset, key, color, legend in (
        (0.165, "conditional_ci", "#2B6590", "条件置信区间"),
        (-0.165, "two_level_ci", NEG, "双向重采样置信区间"),
    ):
        lower, upper = zip(*(b[key] for b in boot))
        ax.hlines(ys + offset, lower, upper, color=color, linewidth=4.5, label=legend)
    ax.axvline(0, color=INK, ls="--", lw=1.0)
    ax.set_yticks(ys, [pair_labels[b["comparison"]] for b in boot])
    ax.set_xlim(-80, 80)
    ax.set_xlabel("碰撞率之差（前者减后者，百分点）")
    ax.set_title(f"{len(boot)} 组碰撞率差的 95% 置信区间")
    ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_report_figure(fig, "fig_twolevel_ci", FIGS)
    plt.close(fig)

    print("outputs:", "statistical_rigor.json/md", "statistical_rigor_table.tex", "fig_seed_variability.png", "fig_twolevel_ci.png")


if __name__ == "__main__":
    main()
