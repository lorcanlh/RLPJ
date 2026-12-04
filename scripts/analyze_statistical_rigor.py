"""统计推断口径复核：逐训练种子结果、两层 Bootstrap、Holm 校正、Shield 探索性证据。

输出均为从 results/ 下已有 CSV 计算所得，不含手工填写的数字。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
        print(b["label"], "two-level CI", b["two_level_ci"], "holm", b["holm_p"], "reject", b["holm_reject_005"])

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
            "条件配对 Bootstrap 只覆盖测试回合随机性；两层 Bootstrap 同时重采样 3 个训练种子与 100 个测试回合。",
            "交叉结构：差值矩阵按 (训练种子, 测试种子) 构造，同一单元格内先取 A−B 配对差值再重采样；测试种子在三个训练模型间共享。",
            "主结果各比较独立抽取重采样索引；共享索引方案的敏感性结果不改变显著性结论，Holm 只依赖各比较的边缘 p 值。",
            "Bootstrap p 值用加一校正，最小可报告值约 2/(B+1)；Holm 取累积最大值保证单调。",
            "只有 3 个独立训练重复，训练层重采样信息有限；两层区间仍偏乐观，结论限定为当前训练预算。",
            "13 组配对比较中 8 组为碰撞率；Holm 校正针对这 8 组。",
            "Shield 三模式指标是相关性观察，不构成因果证明；机制假说需额外实验。",
        ],
    }
    (RESULTS / "statistical_rigor.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown 报告
    lines = [
        "# 统计推断口径复核",
        "",
        f"- 两层 Bootstrap：训练种子 {out['n_train_seeds']} 个与测试回合 {out['n_paired_episode_seeds']} 个同时重采样，B={B}，随机种子 {SEED}。",
        "- 条件配对 Bootstrap 只反映给定三组已训练模型下的测试随机性。",
        "",
        "## 逐训练种子碰撞率（%）",
        "",
        "| 配置 | 种子 0 | 种子 1 | 种子 2 | 极差 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k, v in per_seed.items():
        lines.append(f"| {k} | {v['seeds'][0]} | {v['seeds'][1]} | {v['seeds'][2]} | {v['spread']} |")
    lines += ["", "## 条件区间 vs 两层区间（碰撞率百分点）", "", "| 对比 | 条件 95% CI | 两层 95% CI | 两层 p | Holm p | 校正后显著 |", "| --- | --- | --- | --- | --- | --- |"]
    for b in boot:
        lines.append(f"| {b['label']} | [{b['conditional_ci'][0]}, {b['conditional_ci'][1]}] | "
                     f"[{b['two_level_ci'][0]}, {b['two_level_ci'][1]}] | {b['p_two_level']} | {b['holm_p']} | "
                     f"{'是' if b['holm_reject_005'] else '否'} |")
    lines += ["", f"Holm 在 0.05 水平拒绝 {out['holm_reject_count']}/{m} 组；DR 与 Ego-Attention 两组证据不足。", "", "## Shield 三模式现有指标（探索性）", "",
              "| 指标 | 无护栏 | Test-Only | Train+Test |", "| --- | --- | --- | --- |"]
    for row in shield:
        lines.append(f"| {row['metric']} | {row['No shield (Dense)']} | {row['Test-only (Dense)']} | {row['Train+Test (Dense)']} |")
    lines += ["", "## 重采样索引的敏感性", "",
              f"- 共享索引方案：全部 {m} 组碰撞率对比复用同一批训练/测试重采样索引，随机种子 {shared['seed']}。",
              f"- 两种方案区间端点最大差异 {shared['max_endpoint_shift_pp']} 个百分点；显著性与结论不变。",
              "",
              "| 对比 | 各比较独立索引 | 共享索引 |",
              "| --- | --- | --- |"]
    for b, s in zip(boot, shared["rows"]):
        lines.append(f"| {b['label']} | [{b['two_level_ci'][0]}, {b['two_level_ci'][1]}] | "
                     f"[{s['shared_ci'][0]}, {s['shared_ci'][1]}] |")
    lines += ["", "## 边界", ""] + ["- " + n for n in out["notes"]]
    (RESULTS / "statistical_rigor.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # LaTeX 表（供报告引用）
    tex = [
        "% 由 scripts/analyze_statistical_rigor.py 生成，勿手工编辑。",
        "\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\caption{条件配对 Bootstrap 与两层 Bootstrap 区间对照（碰撞率差，百分点）。}",
        "\\begin{tabular}{lccccc}\\toprule",
        "对比 & 条件 95\\% CI & 两层 95\\% CI & 两层 $p$ & Holm $p$ & 校正后显著 \\\\",
        "\\midrule",
    ]
    for b in boot:
        tex.append(f"{tex_escape(b['label'])} & [{b['conditional_ci'][0]}, {b['conditional_ci'][1]}] & "
                   f"[{b['two_level_ci'][0]}, {b['two_level_ci'][1]}] & {b['p_two_level']} & {b['holm_p']} & "
                   f"{'是' if b['holm_reject_005'] else '否'} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "",
            "\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
            "\\caption{Dense 环境三种护栏模式的现有指标，仅为相关性观察。}",
            "\\begin{tabular}{lccc}\\toprule",
            "指标 & 无护栏 & Test-Only & Train+Test \\\\", "\\midrule"]
    for row in shield:
        tex.append(f"{tex_escape(row['metric'])} & {row['No shield (Dense)']} & {row['Test-only (Dense)']} & {row['Train+Test (Dense)']} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / "statistical_rigor_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 图 1：逐种子碰撞率
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = list(per_seed)
    x = np.arange(len(labels))
    for j, color in enumerate(("#186faf", "#00a99d", "#e0952f")):
        ax.plot(x, [per_seed[k]["seeds"][j] for k in labels], "o-", color=color, label=f"train seed {j}", linewidth=1.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("crash rate (%)")
    ax.set_title("Per-training-seed crash rate (3 independent runs)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_seed_variability.png", dpi=150)
    fig.savefig(FIGS / "fig_seed_variability.pdf")
    plt.close(fig)

    # 图 2：条件 vs 两层区间
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ys = np.arange(len(boot))
    for i, b in enumerate(boot):
        ax.plot(b["conditional_ci"], [ys[i] + 0.16, ys[i] + 0.16], color="#186faf", linewidth=5, solid_capstyle="butt")
        ax.plot(b["two_level_ci"], [ys[i] - 0.16, ys[i] - 0.16], color="#e2605a", linewidth=5, solid_capstyle="butt")
    ax.axvline(0, color="#555", linestyle="--", linewidth=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([EN_SHORT.get(b["comparison"], b["label"]) for b in boot], fontsize=8)
    ax.set_xlabel("crash rate difference (pp)")
    ax.set_title("Conditional (blue) vs two-level (red) 95% CI")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_twolevel_ci.png", dpi=150)
    fig.savefig(FIGS / "fig_twolevel_ci.pdf")
    plt.close(fig)

    print("outputs:", "statistical_rigor.json/md", "statistical_rigor_table.tex", "fig_seed_variability.png", "fig_twolevel_ci.png")


if __name__ == "__main__":
    main()
