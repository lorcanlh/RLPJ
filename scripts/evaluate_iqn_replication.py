"""Independent repeat of the speed intervention, using three new training seeds.

Keep this study separate from both original test panels. All three new networks
use the previous IQN protocol. No threshold or evaluation alpha is re-tuned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from configs.exp_registry import SEEDS_VAL, training_reset_seed
from scripts.analyze_risk_controls import interval
from scripts.analyze_tradeoff import (
    CANDIDATES, SPEED, CRASH, arrays, combine, contrast, locked_weights, resampled_weights,
)
from scripts.evaluate_tradeoff import (
    KEYS, RESULTS, SEEDS, GROUP, conditions, check_panel, calibrate, collect, iqn_tasks, name,
)
from scripts.manifest_paths import artifact_path

FOLDER = RESULTS / "replication"
MODELS = [3, 4, 5]
ROADS = {"calibration": list(range(41000, 41100)), "test": list(range(50000, 50100))}
PLAN = list(conditions("calibration"))  # unchanged, three thresholds, alpha=.25


def training_records(verify_weights):
    manifest = json.loads((FOLDER / "checkpoint_manifest.json").read_text())
    if sorted(m["seed"] for m in manifest) != MODELS:
        raise ValueError("The independent comparison requires exactly seeds 3, 4, 5")
    reserved = set(SEEDS_VAL).union(*SEEDS.values())
    for row in manifest:
        seed = row["seed"]
        initial = training_reset_seed(seed, 8)
        if (row["group_id"] != GROUP or row["status"] != "ok" or row["num_envs"] != 8
                or row["initial_reset_seed"] != initial or row["total_timesteps"] != 30000
                or row["gradient_updates"] != 15000 or row["validation_seeds"] != SEEDS_VAL):
            raise ValueError(f"Training protocol differs for {seed}")
        if verify_weights and hashlib.sha256(artifact_path(row["best_checkpoint"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Wrong checkpoint for {seed}")
        reserved.update(range(initial, initial + 8))
    for ids in ROADS.values():
        if reserved.intersection(ids):
            raise ValueError("Reused road seeds")
        reserved.update(ids)
    return manifest


def validate(data, split, manifest):
    check_panel(data, split, plan=PLAN, train_ids=MODELS, road_ids=ROADS[split])
    if not data.checkpoint_step.eq(data.train_seed.map({r["seed"]: r["best_step"] for r in manifest})).all():
        raise ValueError("The replication must use the validation winners")


def simulate(manifest, workers, resume):
    if os.getenv("PJ_SPEED_AWARE_MASK") == "1":
        raise ValueError("Unset PJ_SPEED_AWARE_MASK for the fixed IQN study")
    if resume:
        resume.mkdir(parents=True, exist_ok=True)
    for split, ids in ROADS.items():
        jobs = iqn_tasks(split, manifest, MODELS, ids, PLAN)
        data = pd.DataFrame(collect(split, jobs, workers, resume)).sort_values(KEYS)
        validate(data, split, manifest)
        data.to_csv(FOLDER / f"{split}_episodes.csv", index=False)
        if split == "calibration":
            fit = calibrate(data)
            (FOLDER / "calibration.json").write_text(json.dumps(fit, indent=2) + "\n")
            print("Calibration locked", json.dumps(fit), flush=True)


def analyze(manifest):
    cal, test = [pd.read_csv(FOLDER / f"{s}_episodes.csv", float_precision="round_trip") for s in ROADS]
    validate(cal, "calibration", manifest)
    validate(test, "test", manifest)
    fit = json.loads((FOLDER / "calibration.json").read_text())
    if fit != calibrate(cal):
        raise ValueError("The calibration weights differ from the speed-only fit")

    def records(key):
        return arrays(test[test.condition == key], ROADS["test"], train_ids=MODELS)

    target = records("target")
    branches = {c: records(c) for c in CANDIDATES}
    usual = branches[name(None)]
    control = combine(branches, locked_weights(fit))
    comparison = contrast("independent", target, control, np.ones(len(ROADS["test"]), dtype=bool),
                          branches, resampled_weights(cal))
    delta = 100 * (target[CRASH] - usual[CRASH])
    by_seed = []
    for i, s in enumerate(MODELS):
        by_seed.append(dict(train_seed=s, in_range=fit["fits"][str(s)]["in_range"],
                            unmodified_crashes=int(usual[CRASH][i].sum()),
                            target_crashes=int(target[CRASH][i].sum()),
                            matched_crash_pct=100*control[CRASH][i].mean(),
                            unmodified_speed_ms=usual[SPEED][i].mean(), target_speed_ms=target[SPEED][i].mean(),
                            matched_speed_ms=control[SPEED][i].mean()))
    summary = dict(comparison=comparison, by_seed=by_seed, unmodified_crashes=int(usual[CRASH].sum()),
                   target_crashes=int(target[CRASH].sum()), unmodified_speed_ms=usual[SPEED].mean(),
                   alpha_change_pp=delta.mean(), alpha_change_ci_pp=interval(delta).tolist())
    (FOLDER / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def write_table(summary):
    """Show each validation winner separately, with a weighted rate for the control."""
    fits = json.loads((FOLDER / "calibration.json").read_text())["fits"]
    lines = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{新训练的三个 IQN 各测试 100 组初始车流。"
        r"$p$ 为选择均速较高的候选策略的概率。最后一列为均速对照的加权估计。}"
        r"\label{tab:independent-iqn}",
        r"\setlength{\tabcolsep}{5pt}\begin{tabular}{crrrrrrr}\toprule",
        r"训练种子 & $p$ & \multicolumn{3}{c}{平均车速（m/s）} & \multicolumn{3}{c}{碰撞率（\%）} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r" & & $\alpha=1$ & $\alpha=0.25$ & 均速对照 & $\alpha=1$ & $\alpha=0.25$ & 均速对照 \\",
        r"\midrule"]
    for model in summary["by_seed"]:
        seed = model["train_seed"]
        p = fits[str(seed)]["weight_high"]
        values = [model[k + "_speed_ms"] for k in ("unmodified", "target", "matched")]
        values.extend(100 * model[k + "_crashes"] / len(ROADS["test"]) for k in ("unmodified", "target"))
        values.append(model["matched_crash_pct"])
        lines.append(" & ".join([str(seed), f"{p:.4f}", *(f"{x:.2f}" for x in values)]) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    path = RESULTS.parent / "report/tables/iqn_replication.tex"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    manifest = training_records(not args.analyze_only)
    if not args.analyze_only:
        simulate(manifest, args.workers, args.resume_dir)
    summary = analyze(manifest)
    write_table(summary)
    view = RESULTS.parent / "slides" / "iqn_repeat.js"
    view.write_text("window.iqnRepeat=" + json.dumps(
        summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
