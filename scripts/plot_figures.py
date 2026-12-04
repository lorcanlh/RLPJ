"""Generate all publication figures directly from result CSV/JSON artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
GENERATED = []


def save(fig, stem: str):
    pdf = FIGS / f"{stem}.pdf"
    png = FIGS / f"{stem}.png"
    fig.tight_layout()
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    GENERATED.append({"stem": stem, "pdf": str(pdf), "png": str(png)})


def read_csv(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def evaluation_table():
    summary = read_csv("eval_summary.csv")
    manifest = read_csv("eval_manifest.csv")
    if summary is None or manifest is None:
        return None
    return summary.merge(manifest, on="eval_id", how="left")


def plot_throughput():
    df = read_csv("benchmark_speed.csv")
    if df is None:
        return
    grid = df[df["phase"] == "worker_grid"].sort_values("workers")
    if grid.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(grid["workers"], grid["steps_per_second"], "o-", color="#1f77b4", lw=1.8)
    ax.set_xlabel("Parallel environments")
    ax.set_ylabel("Environment steps / s")
    ax.set_title("10-minute highway-v0 throughput benchmark")
    save(fig, "fig_throughput")


def plot_e0_occlusion():
    df = read_csv("e0_occlusion.csv")
    if df is None:
        return
    densities = ["Sparse", "Nominal", "Dense", "Ultra-Dense"]
    ks = [5, 8, 10]
    width = 0.24
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for j, k in enumerate(ks):
        values, errors = [], []
        for density in densities:
            row = df[(df["density"] == density) & (df["prefix_k"] == k)]
            values.append(float(row["mean_front_occlusion_pct"].iloc[0]) if len(row) else np.nan)
            n = int(row["audited_episodes"].iloc[0]) if len(row) else 0
            std = float(row["std_front_occlusion_pct"].iloc[0]) if len(row) else np.nan
            errors.append(std / np.sqrt(n) if n > 0 and np.isfinite(std) else 0.0)
        x = np.arange(len(densities)) + (j - 1) * width
        ax.bar(x, values, width, yerr=errors, capsize=2, label=f"K={k}")
    ax.set_xticks(np.arange(len(densities)))
    ax.set_xticklabels(densities)
    ax.set_ylabel("Nearest front vehicle occlusion (%)")
    ax.set_title("E0: sorted-prefix observability diagnosis")
    ax.legend(frameon=False)
    save(fig, "fig_e0_occlusion")


def plot_e1a_scaling():
    df = read_csv("e1a_reward_scaling.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(df["collision_reward"], df["speed_plus_lane_dynamic_range"], "o-", color="#d62728", label="normalized source reward")
    ax.axhline(float(df["decoupled_dynamic_range"].iloc[0]), ls="--", color="#2ca02c", label="decoupled reward")
    ax.set_xlabel("collision_reward")
    ax.set_ylabel("Speed + lane dynamic range")
    ax.set_title("E1a: normalization scale coupling")
    ax.legend(frameon=False)
    save(fig, "fig_e1a_reward_scaling")


def plot_e1b_pareto():
    df = evaluation_table()
    if df is None:
        return
    subset = df[(df["group_id"].astype(str).str.startswith("T2")) & (df["eval_env"] == "Nominal") & (df["shield_mode"] == "no")]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for _, row in subset.iterrows():
        ax.scatter(row["mean_speed_ms_mean"], row["crash_rate_pct_mean"], s=55)
        ax.annotate(str(row["group_id"]), (row["mean_speed_ms_mean"], row["crash_rate_pct_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Mean longitudinal speed (m/s)")
    ax.set_ylabel("Crash rate (%)")
    ax.set_title("E1b: soft-penalty efficiency / safety frontier")
    save(fig, "fig_e1b_pareto")


def plot_e2_alpha():
    df = evaluation_table()
    if df is None:
        return
    series = [
        ("T3-iqn", "Nominal", "Nominal IQN", "o", "#1f77b4"),
        ("T3-stoch-iqn", "Nominal-Stoch", "Stochastic-brake IQN", "s", "#d62728"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharex=True)
    for group, env, label, marker, color in series:
        part = df[(df["group_id"] == group) & (df["eval_env"] == env) & (df["shield_mode"] == "no")].sort_values("alpha_eval", ascending=False)
        if part.empty:
            continue
        axes[0].plot(part["alpha_eval"], part["crash_rate_pct_mean"], marker + "-", color=color, label=label)
        axes[1].plot(part["alpha_eval"], part["mean_speed_ms_mean"], marker + "-", color=color, label=label)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xticks([0.1, 0.25, 0.5, 1.0])
    axes[0].set_xticklabels(["0.1", "0.25", "0.5", "1.0"])
    axes[0].set_xlabel("CVaR alpha (eval)")
    axes[0].set_ylabel("Crash rate (%)")
    axes[1].set_xlabel("CVaR alpha (eval)")
    axes[1].set_ylabel("Mean speed (m/s)")
    axes[0].set_title("Safety")
    axes[1].set_title("Efficiency")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("E2: zero-retraining risk control", y=1.02)
    save(fig, "fig_e2_alpha")


FRIENDLY = {
    "E2_Nominal_alpha0p25_minus_alpha1": "alpha 0.25 vs 1 (nominal)",
    "E2_Nominal_IQN_minus_DDQN": "IQN vs DDQN (nominal)",
    "E2_Stoch_alpha0p25_minus_alpha1": "alpha 0.25 vs 1 (sudden braking)",
    "E2_Align_minus_ZeroRetrain": "risk-aligned training vs no retrain",
    "E4_Dense_TestOnly_minus_No": "test-only shield vs none (dense)",
    "E4_Dense_TrainTest_minus_TestOnly": "train+test vs test-only shield (dense)",
    "E3_UltraDense_DR_minus_NominalTrain": "domain randomization vs nominal (ultra-dense)",
    "E5_Dense_Attention_minus_MLP": "attention vs MLP (dense)",
}


def plot_paired_ci():
    """Separate units: crash-rate pp and mean speed m/s never share one axis."""
    df = read_csv("paired_bootstrap.csv")
    if df is None or df.empty:
        return
    boot = {}
    rigor_path = RESULTS / "statistical_rigor.json"
    if rigor_path.exists():
        boot = {b["comparison"]: b for b in
                json.loads(rigor_path.read_text(encoding="utf-8"))["bootstrap"]}

    def label(comparison):
        return FRIENDLY.get(comparison, comparison.replace("_", " "))

    crash = df[df.metric == "crash_rate_pct"].copy()
    speed = df[df.metric == "mean_speed_ms"].copy()
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.4),
                             gridspec_kw={"height_ratios": [2.4, 1.5]})

    ax = axes[0]
    for y, row in enumerate(crash.itertuples()):
        r = boot.get(row.comparison)
        significant = bool(r["holm_reject_005"]) if r else bool(row.ci_excludes_zero)
        color = ("#178f85" if row.mean_diff_left_minus_right < 0 else "#d35a50") if significant else "#7f8c9a"
        ax.plot([row.ci95_low, row.ci95_high], [y + 0.17, y + 0.17],
                color="#a9bacb", lw=2.2, solid_capstyle="butt")
        if r:
            ax.plot(r["two_level_ci"], [y - 0.17, y - 0.17], color=color, lw=3.6,
                    solid_capstyle="butt")
        ax.scatter([row.mean_diff_left_minus_right], [y], color=color, s=30, zorder=3)
    ax.axvline(0, color="#13263d", lw=1.1, ls="--")
    ax.set_yticks(np.arange(len(crash)))
    ax.set_yticklabels([label(r.comparison) for r in crash.itertuples()], fontsize=10)
    ax.set_xlabel("Crash-rate difference, left minus right (percentage points)", fontsize=11)
    ax.set_title("Crash rate: 8 comparisons; thin = conditional CI, thick = two-level CI", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, axis="x")

    ax = axes[1]
    for y, row in enumerate(speed.itertuples()):
        color = ("#178f85" if row.mean_diff_left_minus_right < 0 else "#d35a50") \
            if bool(row.ci_excludes_zero) else "#7f8c9a"
        ax.plot([row.ci95_low, row.ci95_high], [y, y], color=color, lw=2.8,
                solid_capstyle="butt")
        ax.scatter([row.mean_diff_left_minus_right], [y], color=color, s=28, zorder=3)
    ax.axvline(0, color="#13263d", lw=1.1, ls="--")
    ax.set_yticks(np.arange(len(speed)))
    ax.set_yticklabels([label(r.comparison) for r in speed.itertuples()], fontsize=9)
    ax.set_xlabel("Mean speed difference, left minus right (m/s)", fontsize=11)
    ax.set_title("Mean speed: 5 comparisons (conditional 95% CI)", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, axis="x")
    save(fig, "fig_paired_ci")


def plot_e3_density():
    df = evaluation_table()
    if df is None:
        return
    densities = ["Sparse", "Nominal", "Dense", "Ultra-Dense"]
    part = df[(df["group_id"].isin(["T3-iqn", "T5-dr"])) & (df["eval_env"].isin(densities)) & (df["alpha_eval"] == 1.0) & (df["shield_mode"] == "no")]
    if part.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    for group, color in (("T3-iqn", "#1f77b4"), ("T5-dr", "#ff7f0e")):
        rows = []
        for density in densities:
            match = part[(part["group_id"] == group) & (part["eval_env"] == density)]
            rows.append(match.iloc[0] if len(match) else None)
        x = np.arange(len(densities))
        axes[0].plot(x, [np.nan if r is None else r["crash_rate_pct_mean"] for r in rows], "o-", color=color, label=group)
        axes[1].plot(x, [np.nan if r is None else r["mean_speed_ms_mean"] for r in rows], "o-", color=color, label=group)
    for ax in axes:
        ax.set_xticks(np.arange(len(densities)))
        ax.set_xticklabels(densities, rotation=15, fontsize=9)
    axes[0].set_ylabel("Crash rate (%)")
    axes[1].set_ylabel("Mean speed (m/s)")
    axes[0].set_title("Cross-density safety")
    axes[1].set_title("Cross-density efficiency")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("E3: density shift and OOD ultra-dense traffic", y=1.02)
    save(fig, "fig_e3_density")


def plot_e4_shield():
    df = evaluation_table()
    if df is None:
        return
    keys = [
        ("No shield", "T3-iqn", "no"),
        ("Test-only", "T3-iqn", "test_only"),
        ("Train+Test", "T6-shield", "train_test"),
        ("Trained, no test mask", "T6-shield", "no"),
    ]
    rows, labels = [], []
    for label, group, mode in keys:
        match = df[(df["group_id"] == group) & (df["eval_env"] == "Dense") & (df["shield_mode"] == mode) & (df["alpha_eval"] == 1.0)]
        if len(match):
            rows.append(match.iloc[0])
            labels.append(label)
    if not rows:
        return
    crash = [r["crash_rate_pct_mean"] for r in rows]
    speed = [r["mean_speed_ms_mean"] for r in rows]
    trigger = [r["shield_trigger_pct_mean"] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1))
    axes[0].bar(x, crash, color="#d62728")
    axes[1].bar(x, speed, color="#1f77b4")
    axes[2].bar(x, trigger, color="#9467bd")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("Crash rate (%)")
    axes[1].set_ylabel("Mean speed (m/s)")
    axes[2].set_ylabel("Shield trigger (%)")
    fig.suptitle("E4: train/test action-mask coupling in dense traffic", y=1.02)
    save(fig, "fig_e4_shield")


def plot_training_curves():
    logdir = RESULTS / "training_logs"
    files = sorted(logdir.glob("*_seed*.jsonl"))
    if not files:
        return
    records = []
    for path in files:
        group = path.stem.split("_seed")[0]
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            records.append({"group": group, "step": int(item["step"]), "return": float(item["validation_mean_return"])})
    df = pd.DataFrame(records)
    mean = df.groupby(["group", "step"])["return"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for group, part in mean.groupby("group"):
        ax.plot(part["step"], part["return"], "o-", ms=2.5, lw=1.2, label=group)
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel("Validation mean return")
    ax.set_title("Checkpoint-selection curves")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    save(fig, "fig_training_curves")


def plot_attention():
    path = RESULTS / "attention_demo.npz"
    if not path.exists():
        return
    data = np.load(path)
    weights = data["attention"]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    image = ax.imshow(weights, aspect="auto", cmap="viridis")
    ax.set_xlabel("Observation row (ego + sorted neighbors)")
    ax.set_ylabel("Attention head")
    ax.set_title("E5: Ego-Attention weights on a fixed decision frame")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig_e5_attention")


def main():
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
    (RESULTS / "figure_manifest.json").write_text(json.dumps({"figures": GENERATED, "count": len(GENERATED)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"figures": len(GENERATED), "manifest": str(RESULTS / "figure_manifest.json")}))


if __name__ == "__main__":
    main()
