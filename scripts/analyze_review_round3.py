"""风险参数与车流的交互效应、规则策略对照及单位行驶距离的碰撞次数。
运行：PYTHONPATH=. .venv/bin/python scripts/analyze_review_round3.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .report_plot_style import ACCENT, INK, MUTED, NEG, save_report_figure, use_report_fonts
else:
    from report_plot_style import ACCENT, INK, MUTED, NEG, save_report_figure, use_report_fonts

from configs.exp_registry import BASE_ENV_CONFIG

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "report" / "tables"
FIGS = ROOT / "report" / "figs"
SEED = 20261203
B = 10000
FREQ = float(BASE_ENV_CONFIG["policy_frequency"])

NOM = ("T3_iqn__Nominal__alpha0p25__no", "T3_iqn__Nominal__alpha1p0__no")
STOCH = ("T3_stoch_iqn__Nominal_Stoch__alpha0p25__no",
         "T3_stoch_iqn__Nominal_Stoch__alpha1p0__no")

EXPOSURE_IDS = [
    ("DDQN, Nominal", "T2_base__Nominal__alpha1p0__no"),
    ("IQN α=1, Nominal", "T3_iqn__Nominal__alpha1p0__no"),
    ("IQN α=0.25, Nominal", "T3_iqn__Nominal__alpha0p25__no"),
    ("IQN α=1, 急刹流", "T3_stoch_iqn__Nominal_Stoch__alpha1p0__no"),
    ("IQN α=0.25, 急刹流", "T3_stoch_iqn__Nominal_Stoch__alpha0p25__no"),
    ("IQN α=1, Dense", "T3_iqn__Dense__alpha1p0__no"),
    ("Test-Only Shield, Dense", "T3_iqn__Dense__alpha1p0__test_only"),
    ("Train+Test Shield, Dense", "T6_shield__Dense__alpha1p0__train_test"),
]

LEARNED_BY_DENSITY = {
    "Sparse": "T3_iqn__Sparse__alpha1p0__no",
    "Nominal": "T3_iqn__Nominal__alpha1p0__no",
    "Dense": "T3_iqn__Dense__alpha1p0__no",
    "Ultra-Dense": "T3_iqn__Ultra_Dense__alpha1p0__no",
}


def panel(ep: pd.DataFrame, eval_id: str) -> pd.DataFrame:
    return ep[ep.eval_id == eval_id].pivot_table(
        index="train_seed", columns="episode_seed", values="crash_rate_pct")


def effect(ep: pd.DataFrame, pair: tuple[str, str]) -> tuple[np.ndarray, pd.DataFrame]:
    a, b = panel(ep, pair[0]), panel(ep, pair[1])
    if a.shape != (3, 100) or b.shape != (3, 100) or not a.columns.equals(b.columns):
        raise ValueError("panel misaligned for " + pair[0])
    return a.to_numpy() - b.to_numpy(), a


def tex_escape(s: str) -> str:
    return (s.replace("α", r"$\alpha$").replace("−", r"$-$")
             .replace("_", r"\_").replace("&", r"\&").replace("%", r"\%"))


def main() -> None:
    ep = pd.read_csv(RESULTS / "eval_episodes.csv")
    e0 = pd.read_csv(RESULTS / "e0_summary.csv")
    rng = np.random.default_rng(SEED)

    # ---- H2：交互效应 θ = Δ_Stoch − Δ_Nominal ----
    d_nom, ref = effect(ep, NOM)
    d_stoch, _ = effect(ep, STOCH)
    theta = d_stoch - d_nom
    train_idx = [rng.choice(3, 3, replace=True) for _ in range(B)]
    ep_idx = [rng.choice(100, 100, replace=True) for _ in range(B)]
    draws = np.array([theta[np.ix_(train_idx[k], ep_idx[k])].mean() for k in range(B)])
    lo, hi = (round(float(v), 2) for v in np.percentile(draws, [2.5, 97.5]))
    tail = min(int(np.count_nonzero(draws >= 0) + 1), int(np.count_nonzero(draws <= 0) + 1))
    p = round(min(1.0, 2.0 * tail / (B + 1)), 6)

    def crash_mean(eval_id: str) -> float:
        return round(float(ep[ep.eval_id == eval_id].crash_rate_pct.mean()), 2)

    base_nom = crash_mean(NOM[1])
    base_stoch = crash_mean(STOCH[1])
    interaction = {
        "definition": "theta = (p_stoch,a0.25 - p_stoch,a1) - (p_nom,a0.25 - p_nom,a1)",
        "n_train_seeds": 3, "n_episode_seeds": 100, "n_bootstrap": B, "seed": SEED,
        "point_estimate_pp": round(float(theta.mean()), 2),
        "ci95": [lo, hi], "p_two_sided": p, "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "nominal_effect_pp": round(float(d_nom.mean()), 2),
        "stoch_effect_pp": round(float(d_stoch.mean()), 2),
        "nominal_baseline_crash_pct": base_nom,
        "stoch_baseline_crash_pct": base_stoch,
        "nominal_relative_reduction_pct": round(100.0 * float(d_nom.mean()) / base_nom, 1),
        "stoch_relative_reduction_pct": round(100.0 * float(d_stoch.mean()) / base_stoch, 1),
        "per_train_seed_theta_pp": [round(float(v), 2) for v in theta.mean(axis=1)],
    }

    # ---- 风险暴露量 ----
    exposure = []
    for label, eval_id in EXPOSURE_IDS:
        part = ep[ep.eval_id == eval_id]
        distance = part.mean_speed_ms * part.episode_length / FREQ
        mean_dist = float(distance.mean())
        exposure.append({
            "label": label, "eval_id": eval_id,
            "distance_m": round(mean_dist, 1),
            "crash_rate_pct": round(float(part.crash_rate_pct.mean()), 2),
            "crashes_per_100m": round(100.0 * float(part.crashed.mean()) / mean_dist, 3),
            "full_survival_pct": round(float(part.full_survival_pct.mean()), 2),
            "mean_speed_ms": round(float(part.mean_speed_ms.mean()), 2),
            "episode_length": round(float(part.episode_length.mean()), 2),
        })

    # ---- 非学习规则基线 ----
    baseline = []
    for density, eval_id in LEARNED_BY_DENSITY.items():
        rule = e0[e0.density == density].iloc[0]
        learned = ep[ep.eval_id == eval_id]
        baseline.append({
            "density": density,
            "rule_crash_pct": round(float(rule.crash_rate_pct_mean), 2),
            "rule_speed_ms": round(float(rule.mean_speed_ms_mean), 2),
            "learned_crash_pct": round(float(learned.crash_rate_pct.mean()), 2),
            "learned_speed_ms": round(float(learned.mean_speed_ms.mean()), 2),
        })

    out = {
        "interaction": interaction,
        "exposure": exposure,
        "rule_baseline": baseline,
        "caveats": [
            "先按相同的训练种子和测试种子配对，计算两种车流下碰撞率变化的差值，再分别对训练种子和测试种子重采样，估计交互效应的置信区间。",
            "两种车流各自使用在相应场景中训练的模型。交互效应包含训练条件的差异，无法单独归因于测试时的随机减速。固定模型后更换测试车流的结果见 results/controls/fixed_model_interaction.csv。",
            "E0 实验中的规则策略采用 K=10，共测试 400 个回合。IQN 采用 K=8。两者均采用 K=8 时的结果见 results/controls/matched_rule_summary.csv。",
            "每回合的行驶距离由平均纵向车速乘以回合时长估算。回合时长等于决策步数除以决策频率。",
            "碰撞会使回合提前结束。按回合计算的碰撞率和按行驶距离折算的碰撞次数采用不同的分母，需分别解释。",
        ],
    }
    (RESULTS / "analysis/review_round3.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- Markdown ----
    lines = [
        "# 风险偏好、车流条件与碰撞率的补充分析", "",
        "## 风险参数与车流条件的交互效应（H2）", "",
        "在标准车流和随机减速车流中分别训练并测试 IQN。对每种车流，记 α=0.25 时的碰撞率减去 α=1 时的碰撞率为 Δ。"
        "相对变化率为 Δ 除以该车流中 α=1 时的碰撞率。", "",
        "| 训练与测试车流 | α=1 时的碰撞率 | Δ（百分点） | 碰撞率的相对变化率 |",
        "| --- | --- | --- | --- |",
        f"| 标准 | {base_nom}% | {interaction['nominal_effect_pp']} | {interaction['nominal_relative_reduction_pct']}% |",
        f"| 随机减速 | {base_stoch}% | {interaction['stoch_effect_pp']} | {interaction['stoch_relative_reduction_pct']}% |", "",
        "交互效应 θ 定义为随机减速车流的 Δ 减去标准车流的 Δ。"
        f"估计值为 {interaction['point_estimate_pp']} 个百分点，95% 置信区间为 [{lo}, {hi}] 个百分点，双侧 p 值为 {p}。"
        f"按训练种子 0、1、2 分别估计，θ 的取值依次为 {'、'.join(map(str, interaction['per_train_seed_theta_pp']))} 个百分点。",
        "", "## 规则策略与 IQN 均值策略的比较（E0）", "",
        "规则策略和 IQN 分别采用 K=10 和 K=8。IQN 按期望回报选择动作（α=1）。", "",
        "| 测试车流 | 规则策略碰撞率（%） | 规则策略平均车速（m/s） | IQN 碰撞率（%） | IQN 平均车速（m/s） |",
        "| --- | --- | --- | --- | --- |",
    ]

    # ---- LaTeX 表 ----
    tex = ["% 由 scripts/analyze_review_round3.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{分别在标准车流与随机减速车流中训练和测试时，调低 $\alpha$ 所对应的碰撞率变化之差（百分点）。}",
           r"\begin{tabular}{lcccc}\toprule",
           r"参数 & 点估计 & 95\% 置信区间 & 双侧 $p$ 值 & 区间与零的关系 \\\midrule"]
    tex.append(f"$\\theta=\\Delta_{{\\rm Stoch}}-\\Delta_{{\\rm Nominal}}$ & "
               f"{interaction['point_estimate_pp']} & $[{lo},{hi}]$ & {p} & "
               f"{'不包含零' if interaction['ci_excludes_zero'] else '包含零'} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
            r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{E0 实验中规则策略（$K=10$）和 IQN（$K=8$，$\alpha=1$）的测试结果。相同观测条件下的比较见第~\ref{sec:matched}~节。}",
            r"\begin{tabular}{lcccc}\toprule",
            r"车流 & 规则策略碰撞率 (\%) & 规则策略车速 (m/s) & IQN 碰撞率 (\%) & IQN 车速 (m/s) \\\midrule"]
    densities = {"Sparse": "稀疏", "Nominal": "标准", "Dense": "拥挤", "Ultra-Dense": "超密"}
    for r in baseline:
        lines.append(f"| {densities[r['density']]} | {r['rule_crash_pct']} | {r['rule_speed_ms']} | "
                     f"{r['learned_crash_pct']} | {r['learned_speed_ms']} |")
        tex.append(f"{densities[r['density']]} & {r['rule_crash_pct']} & {r['rule_speed_ms']} & "
                   f"{r['learned_crash_pct']} & {r['learned_speed_ms']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
            r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{各策略的平均估计行驶距离与每 100 m 的碰撞次数。完成率为达到规定时限且未发生碰撞的回合所占的比例。}",
            r"\begin{tabular}{lccccc}\toprule",
            r"测试车流与策略 & 距离 (m) & 碰撞率 (\%) & 碰撞次数/100 m & 完成率 (\%) & 车速 (m/s) \\\midrule"]
    labels = {
        "T2_base__Nominal__alpha1p0__no": "标准，Double DQN",
        NOM[1]: "标准，IQN (α=1)",
        NOM[0]: "标准，IQN (α=0.25)",
        STOCH[1]: "随机减速，IQN (α=1)",
        STOCH[0]: "随机减速，IQN (α=0.25)",
        LEARNED_BY_DENSITY["Dense"]: "拥挤，IQN (α=1)",
        "T3_iqn__Dense__alpha1p0__test_only": "拥挤，仅测试时用掩码",
        "T6_shield__Dense__alpha1p0__train_test": "拥挤，训练和测试均用掩码",
    }
    lines += ["", "## 单位行驶距离的碰撞次数", "",
              "每 100 米的碰撞次数等于碰撞回合数除以总行驶距离（米），再乘以 100。"
              "无碰撞完成率为达到规定时限且未发生碰撞的回合所占的比例。", "",
              "| 测试车流与策略 | 每回合平均行驶距离（m） | 碰撞率（%） | 每 100 米碰撞次数 | 无碰撞完成率（%） | 平均车速（m/s） |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in exposure:
        lines.append(f"| {labels[r['eval_id']]} | {r['distance_m']} | {r['crash_rate_pct']} | "
                     f"{r['crashes_per_100m']} | {r['full_survival_pct']} | {r['mean_speed_ms']} |")
        tex.append(f"{tex_escape(labels[r['eval_id']])} & {r['distance_m']} & {r['crash_rate_pct']} & "
                   f"{r['crashes_per_100m']} & {r['full_survival_pct']} & {r['mean_speed_ms']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    lines += ["", "## 估计方法与适用范围", ""] + ["- " + c for c in out["caveats"]]
    (RESULTS / "analysis/review_round3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (TABLES / "review_round3_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 两种车流中的模型分别训练，横轴保留带符号的变化量之差。
    use_report_fonts()
    fig, ax = plt.subplots(figsize=(7.65, 3.55), layout="constrained")
    ax.hist(draws, bins=60, color="#99B5C1", edgecolor="none")
    point = interaction["point_estimate_pp"]
    ax.axvline(point, color=ACCENT, lw=2.1, label=f"点估计 θ = {point:g}".replace("-", "−"))
    ax.axvline(lo, color=NEG, lw=1.6, ls="--",
               label=f"95% 置信区间 [{lo:g}, {hi:g}]".replace("-", "−"))
    ax.axvline(hi, color=NEG, lw=1.6, ls="--")
    ax.axvline(0, color=INK, lw=1.2, ls=":", label="θ = 0")
    ax.set_xlabel("碰撞率变化量之差 θ（随机减速车流的 Δ 减去标准车流的 Δ，百分点）")
    ax.set_ylabel("重采样次数")
    ax.set_title("分别训练时交互效应 θ 的重采样分布（H2）")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=3)
    save_report_figure(fig, "fig_interaction", FIGS)
    plt.close(fig)

    # E0 的两种策略使用不同的观测容量。
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained")
    x = np.arange(len(baseline))
    for ax, metric, title, unit, ymax in (
        (axes[0], "crash_pct", "不同车流下的碰撞率", "碰撞率（%）", 100),
        (axes[1], "speed_ms", "不同车流下的平均车速", "平均车速（m/s）", 34),
    ):
        for offset, key, color, label in (
            (-0.205, "rule", MUTED, "规则策略（K=10）"),
            (0.205, "learned", ACCENT, "IQN（K=8，α=1）"),
        ):
            values = [r[f"{key}_{metric}"] for r in baseline]
            bars = ax.bar(x + offset, values, 0.38, label=label, color=color)
            ax.bar_label(bars, fmt="%g", padding=3, fontsize=9)
        ax.set_xticks(x, [densities[r["density"]] for r in baseline])
        ax.set_ylim(0, ymax)
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.grid(axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="outside lower center",
               handlelength=1.4)
    save_report_figure(fig, "fig_rule_baseline", FIGS)
    plt.close(fig)

    print("interaction theta", interaction["point_estimate_pp"], "CI", [lo, hi], "p", p)
    print("rule baseline Nominal crash / learned crash", baseline[1]["rule_crash_pct"],
          baseline[1]["learned_crash_pct"])
    print("exposure rows", len(exposure), "outputs: review_round3.json/md, review_round3_table.tex, fig_interaction, fig_rule_baseline")


if __name__ == "__main__":
    main()
