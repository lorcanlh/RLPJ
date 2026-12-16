"""Audit reset seeds and quantify paired IQN risk controls.

Run from pj with PYTHONPATH=.  Original and replication episodes are never
pooled. Each column is a reset seed common to all three independently trained
agents. On every bootstrap draw we resample rows AND columns with replacement.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from configs.exp_registry import (
    K_OBS, SEEDS_HOLDOUT, SEEDS_TEST, SEEDS_TRAIN, SEEDS_VAL, training_reset_seed,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "report" / "tables"
SCENES = ("Sparse", "Nominal", "Dense", "Ultra-Dense", "Nominal-Stoch")
NAMES = dict(zip(SCENES, ("稀疏", "标准", "拥挤", "超密", "随机减速")))
B = 10000
SEED = 20261203  # same resampling draws as analyze_review_round3.py


def seed_audit(manifest):
    records = []
    for run in manifest:
        if run["group_id"] != "T3-iqn":
            continue
        n, seed = run["num_envs"], run["seed"]
        first = run.get("initial_reset_seed", training_reset_seed(seed, n, legacy=True))
        batch = set(range(first, first+n))
        records.append(dict(train_seed=seed, start=first, end=first+n-1,
                            validation_overlap=sorted(batch.intersection(SEEDS_VAL)),
                            test_overlap=sorted(batch.intersection(SEEDS_TEST)),
                            holdout_overlap=sorted(batch.intersection(SEEDS_HOLDOUT))))
    if sorted(row["train_seed"] for row in records) != SEEDS_TRAIN:
        raise ValueError("Missing or repeated T3-iqn training run")
    if any(row["holdout_overlap"] for row in records):
        raise ValueError("Holdout overlaps an initial training reset")
    return records


@lru_cache(maxsize=8)
def indices(m, n, interaction):
    if interaction:
        rng = np.random.default_rng(SEED)
        return rng.integers(m, size=(B, m)), rng.integers(n, size=(B, n))
    # Match analyze_statistical_rigor.py, whose first comparison is the main
    # IQN pair. Share the same sampling indices for each supplementary contrast.
    rng = np.random.default_rng(20261202)
    rows = np.empty((B, m), dtype=int)
    cols = np.empty((B, n), dtype=int)
    for i in range(B):
        rows[i] = rng.choice(m, m)
        cols[i] = rng.choice(n, n)
    return rows, cols


def interval(matrix, *, interaction=False):
    """Percentile interval using paired crossed row and column draws."""
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Need a complete matrix")
    m, n = matrix.shape
    rows, cols = indices(m, n, interaction)
    draws = matrix[rows[:, :, None], cols[:, None, :]].mean(axis=(1, 2))
    return np.quantile(draws, [0.025, 0.975])


def panel(data, seeds, env="Nominal", alpha=1.0, mode="no", group="T3-iqn"):
    chosen = data[(data.eval_env == env) & (data.alpha_eval == alpha) &
                  (data.shield_mode == mode) & (data.group_id == group)]
    idx = pd.MultiIndex.from_product([SEEDS_TRAIN, seeds], names=["train_seed", "episode_seed"])
    chosen = chosen.set_index(["train_seed", "episode_seed"]).sort_index()
    if not chosen.index.equals(idx) or not chosen.crashed.isin([0, 1]).all():
        raise ValueError(f"Missing, duplicated or invalid paired data: {env}, {alpha}, {mode}, {group}")
    if not np.isfinite(chosen[["mean_speed_ms", "episode_length"]].values).all():
        raise ValueError("Invalid speed or duration")
    return chosen


def matrix(data, name="crashed"):
    return data[name].unstack("episode_seed").to_numpy(float)


def ensure_same_model(*frames):
    ref = frames[0]
    for frame in frames:
        if not frame.index.equals(ref.index):
            raise ValueError("Unpaired tests")
        for field in ("group_id", "checkpoint_step", "train_env", "alpha_train"):
            if not frame[field].equals(ref[field]):
                raise ValueError("Different model metadata: " + field)


def interaction(data):
    out = []
    for group in ("T3-iqn", "T3-stoch-iqn"):
        frames = [panel(data, SEEDS_TEST, env, a, group=group)
                  for env in ("Nominal", "Nominal-Stoch") for a in (1.0, 0.25)]
        ensure_same_model(*frames)
        normal, ntail, brake, btail = map(matrix, frames)
        dn, db = 100 * (ntail - normal), 100 * (btail - brake)
        low, high = interval(db - dn, interaction=True)
        out.append(dict(group_id=group, nominal_mean_crashes=int(normal.sum()),
                        nominal_tail_crashes=int(ntail.sum()), brake_mean_crashes=int(brake.sum()),
                        brake_tail_crashes=int(btail.sum()), nominal_delta_pp=dn.mean(),
                        brake_delta_pp=db.mean(), interaction_pp=(db - dn).mean(),
                        ci_low_pp=low, ci_high_pp=high))
    return pd.DataFrame(out)


def compare(label, left, right):
    """Right minus left. Same training weight and initial traffic throughout."""
    ensure_same_model(left, right)
    delta = matrix(right) - matrix(left)
    lo, hi = interval(delta * 100)
    return dict(comparison=label, n=len(left), left_crashes=int(left.crashed.sum()),
                right_crashes=int(right.crashed.sum()), prevented=int((delta == -1).sum()),
                added=int((delta == 1).sum()), delta_pp=100*delta.mean(),
                ci_low_pp=lo, ci_high_pp=hi, left_speed_ms=left.mean_speed_ms.mean(),
                right_speed_ms=right.mean_speed_ms.mean(),
                speed_delta_ms=(right.mean_speed_ms-left.mean_speed_ms).mean(),
                left_distance_m=(left.mean_speed_ms * left.episode_length).mean(),
                right_distance_m=(right.mean_speed_ms * right.episode_length).mean())


def rule_frame(data, scene, seeds, k=K_OBS):
    sub = data[data.scenario == scene].sort_values("episode_seed")
    if (sub.episode_seed.tolist() != list(seeds) or not (sub.k == k).all()
            or not sub.crashed.isin((0, 1)).all() or not np.isfinite(sub.mean_speed_ms).all()):
        raise ValueError("Rule must occur once per reset with the expected observation budget")
    return sub


def baseline_table(rules, e0, data):
    out = []
    for scene in SCENES:
        rule = rule_frame(rules, scene, SEEDS_TEST)
        mean = panel(data, SEEDS_TEST, scene)
        info = dict(scenario=scene, rule_n=len(rule), rule_crashes=int(rule.crashed.sum()),
                    rule_ms=rule.mean_speed_ms.mean(), iqn_n=len(mean),
                    iqn_mean_crashes=int(mean.crashed.sum()), iqn_mean_ms=mean.mean_speed_ms.mean())
        if scene != "Nominal-Stoch":
            old = rule_frame(e0, scene, SEEDS_TEST, k=10)
            info.update(e0_k10_crashes=int(old.crashed.sum()), e0_k10_ms=old.mean_speed_ms.mean(),
                        e0_changed_outcomes=int((old.crashed.values != rule.crashed.values).sum()))
        out.append(info)
    return pd.DataFrame(out)


def run_base():
    ep = pd.read_csv(RESULTS / "eval_episodes.csv")
    e0 = pd.read_csv(RESULTS / "e0_calibration.csv").rename(
        columns={"density": "scenario", "observation_k": "k"})
    rules = pd.read_csv(RESULTS / "controls/matched_rule_episodes.csv")
    if len(rules) != len(SCENES)*len(SEEDS_TEST):
        raise ValueError("Invalid number of rule episodes")
    audit = seed_audit(json.loads((RESULTS / "checkpoint_manifest.json").read_text()))
    excluded = {seed for row in audit for seed in row["test_overlap"]}
    (RESULTS / "controls/reset_seed_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    baselines = baseline_table(rules, e0, ep)
    baselines.to_csv(RESULTS / "controls/matched_rule_summary.csv", index=False, float_format="%.6f")
    cross = interaction(ep)
    cross.to_csv(RESULTS / "controls/fixed_model_interaction.csv", index=False, float_format="%.6f")
    print(cross.round(3).to_string(index=False))
    print(baselines.round(3).to_string(index=False))
    clean = ep[~ep.episode_seed.isin(excluded)]
    keep = sorted(set(SEEDS_TEST) - excluded)
    checks = [compare(label, panel(d, seeds), panel(d, seeds, alpha=0.25)) for label,d,seeds in
              (("original", ep, SEEDS_TEST), ("without_overlaps", clean, keep))]
    print(pd.DataFrame(checks).round(3).to_string(index=False))
    return ep, baselines, checks


def signed_times(frame):
    """按训练种子、测试种子排列各回合的秒数，负号表示发生碰撞。"""
    if len(frame) != 300 or not frame.episode_length.between(1, 40).all():
        raise ValueError("Expected 3 x 100 episodes, each lasting 1 to 40 seconds")
    sign = np.where(frame.crashed.to_numpy(), -1, 1)
    return (frame.episode_length.to_numpy(int) * sign).tolist()


def point_set(first, second):
    """Generate the two 300-point panels for slide 17 from signed episode times."""
    ensure_same_model(first, second)
    seeds = first.index.get_level_values("episode_seed").unique()
    if len(seeds) != 100 or not (np.diff(seeds) == 1).all():
        raise ValueError("The presentation requires 100 consecutive resets")
    points = [signed_times(frame) for frame in (first, second)]
    return dict(start=int(seeds[0]), times=points,
                stats=compare("risk", first, second))


def write_tex(name, caption, columns, top, body):
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\setlength{\tabcolsep}{4pt}", r"\caption{" + caption + "}",
             r"\begin{tabular}{" + columns + "}", r"\toprule",
             top + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in body)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def decision_rows(rows, mean, tail):
    """Join the first differing commands in the same order as the slide's dots."""
    rows = rows.set_index(["train_seed", "episode_seed"]).sort_index()
    if not rows.index.equals(mean.index) or not rows.checkpoint_step.equals(mean.checkpoint_step):
        raise ValueError("The decision records do not match the selected IQN episodes")
    step, a, b = rows.step, rows.mean_action, rows.tail_action
    last = np.minimum(mean.episode_length, tail.episode_length)
    same = ((step == 0) & (a == -1) & (b == -1)
            & (mean.episode_length == tail.episode_length) & (mean.crashed == tail.crashed))
    changed = step.between(1, last) & a.isin(range(5)) & b.isin(range(5)) & (a != b)
    if not (same | changed).all() or not step.isin(range(41)).all():
        raise ValueError("Invalid first differing action or step")
    return rows[["step", "mean_action", "tail_action"]].to_numpy(int).tolist()


def holdout(ep, checks):
    new = pd.read_csv(RESULTS / "controls/holdout_episodes.csv")
    rule = rule_frame(pd.read_csv(RESULTS / "controls/holdout_rule.csv"), "Nominal", SEEDS_HOLDOUT)
    if len(new) != 2*len(SEEDS_TRAIN)*len(SEEDS_HOLDOUT):
        raise ValueError("Unexpected replication size")
    decisions = pd.read_csv(RESULTS / "controls/first_decisions.csv")
    if len(decisions) != len(SEEDS_TRAIN)*(len(SEEDS_TEST)+len(SEEDS_HOLDOUT)):
        raise ValueError("Missing or repeated decision pairs")
    panels = []
    for data, seeds in ((ep, SEEDS_TEST), (new, SEEDS_HOLDOUT)):
        mean = panel(data, seeds)
        tail = panel(data, seeds, alpha=0.25)
        rows = decisions[decisions.episode_seed.isin(seeds)]
        panels.append(dict(point_set(mean, tail), first=decision_rows(rows, mean, tail)))
    for alpha in (1.0, 0.25):
        for field in ("checkpoint_step", "train_env", "alpha_train"):
            original = panel(ep, SEEDS_TEST, alpha=alpha)[field]
            replica = panel(new, SEEDS_HOLDOUT, alpha=alpha)[field]
            if not np.array_equal(original.to_numpy(), replica.to_numpy()):
                raise ValueError(f"Holdout used different models: {field}")
    checks.append(compare("holdout", mean, tail))
    summary = pd.DataFrame(checks)
    summary.to_csv(RESULTS / "controls/risk_replication.csv", index=False, float_format="%.6f")
    print(summary.round(3).to_string(index=False))
    (ROOT / "slides" / "risk_retest.js").write_text(
        "// Generated from paired episode records by scripts/analyze_risk_controls.py\n"
        + "window.riskRetest=" + json.dumps(panels, separators=(",", ":")) + ";\n")
    rows = []
    for title, r in zip(["原测试", "剔除重合种子", "新种子复测"], checks):
        rows.append([title, str(r["n"]), f'{r["left_crashes"]} / {r["right_crashes"]}',
                     f'{r["left_speed_ms"]:.2f} / {r["right_speed_ms"]:.2f}',
                     f'{r["delta_pp"]:.2f}', f'[{r["ci_low_pp"]:.2f}, {r["ci_high_pp"]:.2f}]'])
    write_tex("risk_replication",
              r"标准车流下的配对结果。碰撞回合数和平均车速按 $\alpha=1$、$\alpha=0.25$ 的顺序列出。"
              r"碰撞率差为后者减前者，单位为百分点。各行分别计算。",
              "lrrrrr", r"样本 & 每组回合数 & 碰撞回合数 & 平均车速 (m/s) & 碰撞率差 & 95\% 置信区间", rows)
    r = checks[-1]
    backwards = f"另有 {r['added']} 对由未碰撞转为碰撞。" if r["added"] else "未出现由未碰撞转为碰撞的反向个例。"
    note = (rf"在全新测试种子复测中，$\alpha$ 由 1 降至 0.25 后，共有 {r['prevented']} 对回合由碰撞转为安全完赛，{backwards}"
            f"在相同 100 组新测试路况下，同观测条件（$K=8$）的规则策略发生 {int(rule.crashed.sum())} 次碰撞，"
            f"平均车速为 {rule.mean_speed_ms.mean():.2f} m/s。需说明，复测固定沿用原有三个 IQN 模型，未额外增加独立训练次数。")
    (TABLES / "risk_replication_note.tex").write_text(note + "\n")
    print(note)


def transfer(ep, baselines):
    extra = pd.read_csv(RESULTS / "controls/risk_transfer_episodes.csv")
    if len(extra) != 1500 or set(extra.eval_id) & set(ep.eval_id):
        raise ValueError("The five missing cells must be separate from the original run")
    data = pd.concat([ep, extra], ignore_index=True)
    density_rows, mask_rows, contrasts, interactions = [], [], [], []
    for record in baselines.itertuples():
        scene = record.scenario
        mean = panel(data, SEEDS_TEST, scene)
        tail = panel(data, SEEDS_TEST, scene, 0.25)
        pair = compare(scene + "_tail_vs_mean", mean, tail)
        contrasts.append(pair)
        density_rows.append([NAMES[scene], f"{record.rule_crashes} / {record.rule_ms:.2f}",
                             f"{record.iqn_mean_crashes} / {record.iqn_mean_ms:.2f}",
                             f'{pair["right_crashes"]} / {pair["right_speed_ms"]:.2f}',
                             f'{pair["delta_pp"]:.2f}',
                             f'[{pair["ci_low_pp"]:.2f}, {pair["ci_high_pp"]:.2f}]'])
        if scene not in ("Nominal", "Dense"):
            continue
        differences = []
        for alpha, plain in ((1.0, mean), (0.25, tail)):
            masked = panel(data, SEEDS_TEST, scene, alpha, "test_only")
            effect = compare(f"{scene}_mask_at_{alpha}", plain, masked)
            contrasts.append(effect)
            mask_rows.append([NAMES[scene], str(alpha), f'{effect["left_crashes"]} / {effect["right_crashes"]}',
                              f'{effect["left_speed_ms"]:.2f} / {effect["right_speed_ms"]:.2f}',
                              f'{effect["delta_pp"]:.2f}',
                              f'[{effect["ci_low_pp"]:.2f}, {effect["ci_high_pp"]:.2f}]'])
            differences.append(100*(matrix(masked) - matrix(plain)))
        diff = differences[1] - differences[0]
        lo, hi = interval(diff)
        interactions.append(dict(scenario=scene, mask_delta_mean_pp=differences[0].mean(),
                                 mask_delta_tail_pp=differences[1].mean(),
                                 interaction_pp=diff.mean(), ci_low_pp=lo, ci_high_pp=hi))
    for filename, rows in (("risk_transfer_comparisons", contrasts), ("mask_interaction", interactions)):
        table = pd.DataFrame(rows)
        table.to_csv(RESULTS / "controls" / f"{filename}.csv", index=False, float_format="%.6f")
        print(table.round(3).to_string(index=False))
    dense, ultra = [next(v for v in contrasts if v["comparison"] == key + "_tail_vs_mean")
                    for key in ("Dense", "Ultra-Dense")]
    note = (rf"在固定标准车流所训模型参数的条件下，将 $\alpha$ 由 1 降至 0.25 可使拥挤车流中的碰撞回合数由 {dense['left_crashes']} 降至 {dense['right_crashes']}，"
            f"在训练未曾见过的超密车流中亦由 {ultra['left_crashes']} 降至 {ultra['right_crashes']}（超密场景平均车速变化 {ultra['speed_delta_ms']:+.2f} m/s）。"
            "该对照仅考察了测试阶段调节分位区间的作用，未涉及混合密度训练模型。")
    (TABLES / "risk_transfer_note.tex").write_text(note + "\n")
    descriptions = []
    for r in interactions:
        descriptions.append(f"{NAMES[r['scenario']]}车流下的交互效应估计为 {r['interaction_pp']:.2f} 个百分点"
                            rf"（95\% CI：$[{r['ci_low_pp']:.2f}, {r['ci_high_pp']:.2f}]$）；")
    note = (r"记 $D_\alpha$ 为启用与不启用动作掩码的碰撞率之差，则两因素交互作用可定义为 $D_{0.25}-D_1$："
            + "".join(descriptions) +
            r"两项估计均呈正值，反映出在 $\alpha=0.25$ 时叠加动作掩码的边际降碰撞幅度更小——原因在于下尾均值决策本身已将基线碰撞率压至极低水平，留给护栏继续改善的空间自然有限。")
    (TABLES / "risk_mask_note.tex").write_text(note + "\n")
    write_tex("risk_transfer",
              r"相同观测条件（$K=8$）下的碰撞回合数与平均车速（m/s），二者以斜线分隔。"
              r"每种车流中，规则策略测试 100 个回合，IQN 在每个 $\alpha$ 下测试 300 个回合。"
              r"差值为 IQN 在 $\alpha=0.25$ 与 $\alpha=1$ 时的碰撞率之差（百分点）。",
              "lrrrrr", r"测试车流 & 规则策略 & IQN ($\alpha=1$) & IQN ($\alpha=0.25$) & 差值 & 95\% 置信区间", density_rows)
    write_tex("risk_mask",
              r"固定 IQN 参数时，测试阶段使用动作掩码前后的比较。每组 300 个回合。"
              r"每对数值先列未使用掩码的结果，再列使用掩码的结果。碰撞率差为后者减前者，单位为百分点。",
              "lrrrrr", r"车流 & $\alpha$ & 碰撞回合数 & 平均车速 (m/s) & 碰撞率差 & 95\% 置信区间", mask_rows)


def mask_comparison(ep):
    """A second pass on fresh scenes checks a post-hoc zero-collision result."""
    old = pd.concat([ep, pd.read_csv(RESULTS / "controls/risk_transfer_episodes.csv")], ignore_index=True)
    extra = pd.read_csv(RESULTS / "controls/holdout_mask_episodes.csv")
    if len(extra) != 600 or set(extra.shield_mode) != {"test_only"}:
        raise ValueError("Incomplete test-mask replication")
    fresh = pd.concat([pd.read_csv(RESULTS / "controls/holdout_episodes.csv"), extra], ignore_index=True)
    rule = pd.read_csv(RESULTS / "controls/matched_rule_episodes.csv")
    new_rule = pd.read_csv(RESULTS / "controls/holdout_rule.csv")
    output, comparisons, pairs = [], [], []
    for name, scene, data, fixed, seeds in (
        ("拥挤车流", "Dense", old, rule, SEEDS_TEST),
        ("标准车流", "Nominal", old, rule, SEEDS_TEST),
        ("标准复测", "Nominal", fresh, new_rule, SEEDS_HOLDOUT)
    ):
        cells = [panel(data, seeds, scene, a, mode) for a in (1.0, 0.25)
                 for mode in ("no", "test_only")]
        ensure_same_model(*cells)
        ref = rule_frame(fixed, scene, seeds)
        masked = cells[3]
        # Rule is deterministic. It contributes one value per reset column,
        # shared by all replicates; it does not supply additional training runs.
        diff = 100*(matrix(masked) - ref.crashed.to_numpy(float)[None, :])
        lower, upper = interval(diff)
        comparisons.append(dict(scenario=name, start=seeds[0], rule_n=len(ref),
                                rule_crashes=int(ref.crashed.sum()), rule_ms=ref.mean_speed_ms.mean(),
                                combined_n=len(masked), combined_crashes=int(masked.crashed.sum()),
                                combined_ms=masked.mean_speed_ms.mean(), delta_pp=diff.mean(),
                                ci_low_pp=lower, ci_high_pp=upper,
                                delta_ms=masked.mean_speed_ms.mean()-ref.mean_speed_ms.mean()))
        pair = compare(name, cells[2], cells[3])
        if seeds == SEEDS_HOLDOUT:
            pairs.extend([compare("mask_at_1.0", cells[0], cells[1]),
                          compare("mask_at_0.25", cells[2], cells[3])])
        output.append(dict(name=name, start=seeds[0],
                           counts=[int(c.crashed.sum()) for c in cells],
                           maskedTimes=signed_times(masked),
                           speeds=[round(c.mean_speed_ms.mean(), 2) for c in cells],
                           ruleCount=int(ref.crashed.sum()), ruleSpeed=round(ref.mean_speed_ms.mean(), 2),
                           low=round(pair["ci_low_pp"], 2), high=round(pair["ci_high_pp"], 2)))
    compared = pd.DataFrame(comparisons)
    compared.to_csv(RESULTS / "controls/rule_vs_combined.csv", index=False, float_format="%.6f")
    pd.DataFrame(pairs).to_csv(RESULTS / "controls/holdout_mask_comparisons.csv", index=False, float_format="%.6f")
    (ROOT / "slides" / "risk_mask.js").write_text(
        "// Recomputed by scripts/analyze_risk_controls.py from signed episode outcomes.\n"
        + "window.riskComparison=" + json.dumps(output, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("Test-only mask", json.dumps(output, ensure_ascii=False))
    print(compared.round(3).to_string(index=False))
    fresh_mean, fresh_tail = pairs
    r = comparisons[0]
    text = (
        r"\paragraph{拥挤车流下与规则策略的对比。}"
        f"在拥挤车流中，规则策略（100 回合）发生 {r['rule_crashes']} 次碰撞，平均车速为 {r['rule_ms']:.2f} m/s；"
        rf"而采用 $\alpha=0.25$ 且仅在测试期启用动作掩码的 IQN（300 回合）发生 {r['combined_crashes']} 次碰撞，"
        f"平均车速为 {r['combined_ms']:.2f} m/s。若以规则策略为参照（重采样时三个模型共用对应种子的规则结果），"
        rf"两者的碰撞率差为 {r['delta_pp']:+.2f} 个百分点（探索性 95\% CI：$[{r['ci_low_pp']:.2f},{r['ci_high_pp']:.2f}]$），"
        f"同时 IQN 平均车速偏低 {abs(r['delta_ms']):.2f} m/s。鉴于平均车速存在明显差异，两者体现的是不同的安全—效率权衡取向。\n"
        r"\paragraph{针对零碰撞样本的新种子复测。}"
        r"在标准车流原测试中，$\alpha=0.25$ 叠加测试期动作掩码的 IQN 在 300 个回合中未发生碰撞。"
        r"为检验这一结果，我们在全新测试种子上对 $\alpha\in\{1,0.25\}$ 补全了测试掩码对照（共 600 回合）。"
        rf"结果显示，$\alpha=1$ 时加入掩码使碰撞回合数由 {fresh_mean['left_crashes']} 降至 {fresh_mean['right_crashes']}；"
        rf"而 $\alpha=0.25$ 时，碰撞回合数由 {fresh_tail['left_crashes']} 降至 {fresh_tail['right_crashes']}"
        rf"（差值 {fresh_tail['delta_pp']:+.2f} 个百分点，95\% CI：$[{fresh_tail['ci_low_pp']:.2f},{fresh_tail['ci_high_pp']:.2f}]$）。"
        "这一复测说明，原测试中未观测到碰撞只是有限样本的结果，并不代表碰撞概率为零。\n"
    )
    (TABLES / "risk_check_note.tex").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["base", "holdout", "transfer", "mask"])
    args = parser.parse_args()
    original, rules, checks = run_base()
    if args.only in (None, "holdout"):
        holdout(original, checks)
    if args.only in (None, "transfer"):
        transfer(original, rules)
    if args.only in (None, "mask"):
        mask_comparison(original)
