"""第三轮外审意见的补充分析：H2 交互效应、TTC 规则基线、风险暴露量。

所有数字都由 results/ 下已有 CSV 计算，不新增训练、不手写实验数值。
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
            "交互效应在同一 (train_seed, episode_seed) 单元格上取两个环境效应之差，两层 Bootstrap 同时重采样训练与测试维度。",
            "分别显著不等于交互显著；本检验直接估计 θ 并给出区间，同时报告相对风险变化以缓解基线碰撞率不同的影响。",
            "规则基线来自 E0 校准（K=10 观测、400 回合），学习策略为 K=8 观测、固定测试种子；观测容量不同，比较仅作量级参照。",
            "风险暴露量按 distance = mean_speed × episode_length / policy_frequency 估算，policy_frequency 取自锁定的环境配置。",
            "危险 TTC 帧占比受回合提前终止影响，分母与访问状态分布随策略变化，只能支持机制假说。",
        ],
    }
    (RESULTS / "review_round3.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- Markdown ----
    lines = [
        "# 第三轮外审补充分析", "",
        "## H2：交互效应检验", "",
        f"- θ = Δ_Stoch − Δ_Nominal = {interaction['point_estimate_pp']} 个百分点，"
        f"两层 Bootstrap 95% CI [{lo}, {hi}]，双侧 p = {p}。",
        f"- 两个环境的效应分别为 Nominal {interaction['nominal_effect_pp']} pp、"
        f"急刹流 {interaction['stoch_effect_pp']} pp；基线碰撞率 {base_nom}% vs {base_stoch}%。",
        f"- 相对风险变化：Nominal {interaction['nominal_relative_reduction_pct']}%、"
        f"急刹流 {interaction['stoch_relative_reduction_pct']}%（分母为各自 α=1 基线）。",
        f"- 逐训练种子 θ：{interaction['per_train_seed_theta_pp']}。",
        "", "## 非学习规则基线（E0 / TTC-rule）", "",
        "| 密度 | 规则碰撞率 % | 规则速度 m/s | IQN α=1 碰撞率 % | IQN 速度 m/s |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in baseline:
        lines.append(f"| {r['density']} | {r['rule_crash_pct']} | {r['rule_speed_ms']} | "
                     f"{r['learned_crash_pct']} | {r['learned_speed_ms']} |")
    lines += ["", "## 风险暴露量", "",
              "| 配置 | 每回合行驶距离 m | 碰撞率 % | 每 100 m 碰撞次数 | 无碰撞完成率 % | 平均速度 m/s |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in exposure:
        lines.append(f"| {r['label']} | {r['distance_m']} | {r['crash_rate_pct']} | "
                     f"{r['crashes_per_100m']} | {r['full_survival_pct']} | {r['mean_speed_ms']} |")
    lines += ["", "## 口径与边界", ""] + ["- " + c for c in out["caveats"]]
    (RESULTS / "review_round3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- LaTeX 表 ----
    tex = ["% 由 scripts/analyze_review_round3.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{H2 交互效应：两个环境的风险调控效应之差（碰撞率百分点）。}",
           r"\begin{tabular}{lcccc}\toprule",
           r"量 & 点估计 & 两层 95\% CI & 双侧 $p$ & 结论 \\\midrule"]
    tex.append(f"$\\theta=\\Delta_{{\\rm Stoch}}-\\Delta_{{\\rm Nominal}}$ & "
               f"{interaction['point_estimate_pp']} & $[{lo},{hi}]$ & {p} & "
               f"{'区间不跨零' if interaction['ci_excludes_zero'] else '区间跨零'} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
            r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{TTC 启发式规则基线与 IQN（$\alpha=1$）在四个密度下的对照。}",
            r"\begin{tabular}{lcccc}\toprule",
            r"密度 & 规则碰撞率 \% & 规则速度 m/s & IQN 碰撞率 \% & IQN 速度 m/s \\\midrule"]
    for r in baseline:
        tex.append(f"{tex_escape(r['density'])} & {r['rule_crash_pct']} & {r['rule_speed_ms']} & "
                   f"{r['learned_crash_pct']} & {r['learned_speed_ms']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
            r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{风险暴露量：每回合行驶距离与每 100 m 碰撞次数。}",
            r"\begin{tabular}{lccccc}\toprule",
            r"配置 & 距离 m & 碰撞率 \% & 每 100 m 碰撞 & 无碰撞完成 \% & 速度 m/s \\\midrule"]
    for r in exposure:
        tex.append(f"{tex_escape(r['label'])} & {r['distance_m']} & {r['crash_rate_pct']} & "
                   f"{r['crashes_per_100m']} & {r['full_survival_pct']} & {r['mean_speed_ms']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "review_round3_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ---- 图 1：交互效应 Bootstrap 分布 ----
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.hist(draws, bins=60, color="#9fb8cb", edgecolor="none")
    ax.axvline(interaction["point_estimate_pp"], color="#178f85", lw=2.2,
               label=f"point estimate {interaction['point_estimate_pp']} pp")
    ax.axvline(lo, color="#d35a50", lw=1.6, ls="--", label=f"95% CI [{lo}, {hi}]")
    ax.axvline(hi, color="#d35a50", lw=1.6, ls="--")
    ax.axvline(0, color="#13263d", lw=1.2, ls=":")
    ax.set_xlabel("theta = Delta_Stoch - Delta_Nominal (crash-rate pp)", fontsize=11)
    ax.set_ylabel("bootstrap draws", fontsize=11)
    ax.set_title("H2 interaction effect (two-level bootstrap)", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_interaction.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "fig_interaction.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- 图 2：规则基线对照 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    x = np.arange(len(baseline))
    w = 0.36
    axes[0].bar(x - w / 2, [r["rule_crash_pct"] for r in baseline], w,
                label="TTC rule", color="#526579")
    axes[0].bar(x + w / 2, [r["learned_crash_pct"] for r in baseline], w,
                label="IQN alpha=1", color="#178f85")
    axes[1].bar(x - w / 2, [r["rule_speed_ms"] for r in baseline], w, label="TTC rule", color="#526579")
    axes[1].bar(x + w / 2, [r["learned_speed_ms"] for r in baseline], w,
                label="IQN alpha=1", color="#178f85")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([r["density"] for r in baseline], fontsize=9)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("crash rate (%)", fontsize=11)
    axes[1].set_ylabel("mean speed (m/s)", fontsize=11)
    axes[0].set_title("Safety: rule vs learned", fontsize=12)
    axes[1].set_title("Efficiency: rule vs learned", fontsize=12)
    axes[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_rule_baseline.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "fig_rule_baseline.pdf", bbox_inches="tight")
    plt.close(fig)

    print("interaction theta", interaction["point_estimate_pp"], "CI", [lo, hi], "p", p)
    print("rule baseline Nominal crash / learned crash", baseline[1]["rule_crash_pct"],
          baseline[1]["learned_crash_pct"])
    print("exposure rows", len(exposure), "outputs: review_round3.json/md, review_round3_table.tex, fig_interaction, fig_rule_baseline")


if __name__ == "__main__":
    main()
