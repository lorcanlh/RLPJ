"""Rebuild the Nominal speed/risk curves, paired comparisons and slide data.

All inputs are recorded episodes. Averages over a randomized control are taken
inside each (training seed, road seed) cell before resampling. No test outcome
enters the choice of an intervention or its mixing probability.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from configs.exp_registry import SEEDS_TRAIN
from scripts.analyze_risk_controls import ROOT, B, SEED, indices, interval, panel
from scripts.evaluate_tradeoff import (
    DEST, RESULTS, SEEDS, THRESHOLDS, SPEED_MARGIN, REFERENCE_ALPHA, calibrate, name, check_panel,
)

ALPHAS = (1.0, 0.5, REFERENCE_ALPHA, 0.1)
CANDIDATES = sorted([name(t) for t in THRESHOLDS] + [name(None)])
MEASURES = ("crashed", "mean_speed_ms", "episode_length", "distance_m", "overrides", "speed_sq_ms2")
SPEED, CRASH = "mean_speed_ms", "crashed"


def read(filename):
    return pd.read_csv(RESULTS / filename)


def arrays(frame, seeds, *, rule=False, train_ids=SEEDS_TRAIN):
    """One row per training run, one column per initial road. A rule has one row."""
    f = frame.reset_index(drop=False) if "episode_seed" not in frame else frame.copy()
    if rule:
        f["train_seed"] = 0
    train = [0] if rule else train_ids
    f = f.sort_values(["train_seed", "episode_seed"])
    if list(zip(f.train_seed, f.episode_seed)) != [(s, r) for s in train for r in seeds]:
        raise ValueError("The interventions must share identical road and training IDs")
    if not f.crashed.isin([0., 1.]).all() or not f.episode_length.between(1, 40).all():
        raise ValueError("Invalid outcome or duration")
    # The environment runs at 1 decision/s. Sum endpoint longitudinal velocities
    # before mixing. E[v L] is generally not E[v] E[L].
    f["distance_m"] = f.mean_speed_ms * f.episode_length
    # Retain within-mixture dispersion, not just variation in the conditional means.
    f["speed_sq_ms2"] = f.mean_speed_ms ** 2
    if "overrides" not in f:
        f["overrides"] = 0
    data = {key: f[key].to_numpy(float).reshape(len(train), len(seeds)) for key in MEASURES}
    if any(not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite metric")
    return data


def locked_weights(fit):
    seeds = sorted(fit["fits"], key=int)
    weights = np.zeros((len(seeds), len(CANDIDATES)))
    for i, seed in enumerate(seeds):
        rule = fit["fits"][seed]
        weights[i, CANDIDATES.index(rule["low"])] += 1 - rule["weight_high"]
        weights[i, CANDIDATES.index(rule["high"])] += rule["weight_high"]
    if not np.allclose(weights.sum(axis=1), 1) or np.any(weights < 0):
        raise ValueError("Invalid mixture")
    return weights


def combine(branches, weights):
    """Average over both pre-specified branches *on each road*, never across IDs."""
    return {key: np.einsum("mk,mkn->mn", weights, np.stack([branches[c][key] for c in CANDIDATES], axis=1))
            for key in MEASURES}


def fit_inputs():
    cal = read("tradeoff/calibration_episodes.csv")
    check_panel(cal, "calibration")
    original = json.loads((DEST / "calibration.json").read_text())
    # CSV parsing can introduce a 1-ulp difference, but must never change a branch.
    recomputed = calibrate(cal)
    for seed, row in original["fits"].items():
        ref = recomputed["fits"][seed]
        if any(row[k] != ref[k] for k in ("low", "high", "in_range")) or not np.isclose(
                row["weight_high"], ref["weight_high"], atol=1e-12, rtol=0):
            raise ValueError(f"Calibration weights do not match for training seed {seed}")
    return original, cal


def iqn_for(split, fit, cal):
    fresh = split == "holdout"
    seeds = SEEDS[split]
    a = read("controls/holdout_episodes.csv" if fresh else "eval_episodes.csv")
    b = read("controls/holdout_mask_episodes.csv" if fresh else "controls/risk_transfer_episodes.csv")
    extra = read(f"tradeoff/{split}_episodes.csv")
    check_panel(extra, split)
    historical = pd.concat([a, b], ignore_index=True)
    base = panel(historical, seeds)
    steps = base.groupby(level="train_seed").checkpoint_step.first().to_dict()

    def same_models(f):
        f = f.reset_index() if "train_seed" not in f else f
        if not f.checkpoint_step.eq(f.train_seed.map(steps)).all():
            raise ValueError("The selected IQN checkpoints differ across conditions")

    same_models(cal)
    same_models(extra)
    points = {}
    for series, mode in (("iqn", "no"), ("mask", "test_only")):
        for alpha in ALPHAS:
            source = extra[extra.threshold_ms.isna()] if (fresh or mode == "test_only") and alpha in (.5, .1) else historical
            frame = panel(source, seeds, alpha=alpha, mode=mode)
            same_models(frame)
            points[series, f"{alpha:g}"] = arrays(frame, seeds)
    branches = {name(None): points["iqn", "1"]}
    for t in THRESHOLDS:
        branches[name(t)] = arrays(extra[extra.condition == name(t)], seeds)
        points["governor", f"{t:g}"] = branches[name(t)]
    points["matched", ""] = combine(branches, locked_weights(fit))
    return points, branches


def points_for(split, fit, cal):
    points, branches = iqn_for(split, fit, cal)
    fresh = split == "holdout"
    seeds = SEEDS[split]
    ppo = read("ppo/episodes.csv")
    points["ppo", ""] = arrays(ppo[ppo.split == split], seeds)
    rules = read("controls/holdout_rule.csv" if fresh else "controls/matched_rule_episodes.csv")
    points["rule", ""] = arrays(rules[(rules.scenario == "Nominal") & (rules.k == 8)], seeds, rule=True)
    ddqn = read("tradeoff/ddqn_holdout.csv") if fresh else read("eval_episodes.csv")
    points["ddqn", ""] = arrays(panel(ddqn, seeds, group="T2-base"), seeds)
    return points, branches


def statistics_for_point(split, series, setting, d):
    v, c = d[SPEED], d[CRASH]
    v_low, v_high = interval(v)
    c_low, c_high = interval(100 * c)
    return dict(split=split, series=series, setting=setting, mean_speed_ms=v.mean(),
                crash_rate_pct=100*c.mean(), n=c.size, crashes=None if series == "matched" else int(c.sum()),
                speed_low_ms=v_low, speed_high_ms=v_high, crash_low_pct=c_low, crash_high_pct=c_high,
                mean_duration_s=d["episode_length"].mean(), est_distance_m=d["distance_m"].mean(),
                episode_speed_sd_ms=np.sqrt(max(0.0, d["speed_sq_ms2"].mean() - v.mean()**2)),
                time_weighted_speed_ms=d["distance_m"].sum()/d["episode_length"].sum(),
                intervention_pct=100*d["overrides"].sum()/d["episode_length"].sum())


def resampled_weights(cal):
    """Sensitivity to calibration uncertainty. Refit all candidates on new road draws.

    The 100 calibration IDs are drawn jointly for the three policies, independently
    of evaluation roads. The same training-row draw is then used on both panels.
    """
    n = cal.episode_seed.nunique()
    m = cal.train_seed.nunique()
    road_idx = np.random.default_rng(SEED + 17).integers(n, size=(B, n))

    def means(c):
        table = cal[cal.condition == c].pivot(index="train_seed", columns="episode_seed", values=SPEED)
        return table.to_numpy()[:, road_idx].mean(axis=2).T

    target = means("target")
    candidates = np.stack([means(c) for c in CANDIDATES], axis=2)
    order = candidates.argsort(axis=2, kind="stable")
    ordered = np.take_along_axis(candidates, order, axis=2)
    hi = np.minimum((ordered < target[:, :, None]).sum(axis=2), len(CANDIDATES) - 1)
    lo = np.maximum(hi - 1, 0)
    i, j = np.ogrid[:B, :m]
    v0, v1 = ordered[i, j, lo], ordered[i, j, hi]
    w = np.divide(target - v0, v1 - v0, out=np.zeros_like(v0), where=v1 != v0).clip(0, 1)
    weights = np.zeros_like(candidates)
    weights[i, j, order[i, j, lo]] += 1 - w
    weights[i, j, order[i, j, hi]] += w
    return weights


def refit_interval(target, branches, metric, weights, keep):
    """Resample initial roads and training rows jointly across all interventions."""
    rows, cols = indices(weights.shape[1], int(keep.sum()), False)

    def resampled(d):
        return d[metric][:, keep][:, cols].mean(axis=2).T

    controls = np.stack([resampled(branches[c]) for c in CANDIDATES], axis=-1)
    diff = resampled(target) - (weights * controls).sum(axis=2)
    draws = np.take_along_axis(diff, rows, axis=1).mean(axis=1)
    return np.quantile(draws, [.025, .975])


def contrast(split, target, control, keep, branches, sampled_weights):
    """Difference = unmasked alpha=.25 minus the speed-only mixed control."""
    diff = {k: target[k][:, keep] - control[k][:, keep] for k in MEASURES}
    ds = diff[SPEED].mean()
    record = dict(split=split, n=diff[SPEED].size,
                  target_speed_ms=target[SPEED][:, keep].mean(), matched_speed_ms=control[SPEED][:, keep].mean(),
                  speed_delta_ms=ds, within_tolerance=bool(abs(ds) <= SPEED_MARGIN),
                  target_crash_pct=100*target[CRASH][:, keep].mean(),
                  matched_crash_pct=100*control[CRASH][:, keep].mean(), crash_delta_pp=100*diff[CRASH].mean(),
                  distance_delta_m=diff["distance_m"].mean())
    for key, prefix, unit, scale in [(SPEED, "speed", "ms", 1), (CRASH, "crash", "pp", 100)]:
        for tag, bounds in [("", interval(diff[key])),
                            ("refit_", refit_interval(target, branches, key, sampled_weights, keep))]:
            for side, val in zip(("low", "high"), bounds):
                record[f"{tag}{prefix}_{side}_{unit}"] = scale * val
    return record


def comparison_table(rows):
    labels = {"test": "原测试", "trimmed": "剔除重合种子", "holdout": "复测"}
    lines = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{IQN（$\alpha=0.25$）与均速对照的配对差值。差值为前者减后者。"
        r"方括号内为固定校准权重后双向重采样所得的 95\% 置信区间。}\label{tab:matchedspeed}",
        r"\setlength{\tabcolsep}{4.5pt}\begin{tabular}{lrrrrr}\toprule",
        r"样本 & 配对数 & \multicolumn{2}{c}{平均车速差（m/s）} & \multicolumn{2}{c}{碰撞率差（百分点）} \\",
        r"\midrule"]
    for r in rows:
        lines.append(f"{labels[r['split']]} & {r['n']} & {r['speed_delta_ms']:.2f} & "
                     f"[{r['speed_low_ms']:.2f}, {r['speed_high_ms']:.2f}] & {r['crash_delta_pp']:.2f} & "
                     f"[{r['crash_low_pp']:.2f}, {r['crash_high_pp']:.2f}] " + r"\\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (ROOT / "report/tables/matched_speed.tex").write_text("\n".join(lines) + "\n")


def main():
    fit, cal = fit_inputs()
    sampled_weights = resampled_weights(cal)
    chart, comparisons, by_seed, slides = [], [], [], []
    for split in ("test", "holdout"):
        points, branches = points_for(split, fit, cal)
        data = [statistics_for_point(split, *key, value) for key, value in points.items()]
        chart.extend(data)
        target, control = points["iqn", "0.25"], points["matched", ""]
        for i, seed in enumerate(SEEDS_TRAIN):
            by_seed.append(dict(split=split, train_seed=seed,
                                target_speed_ms=target[SPEED][i].mean(), matched_speed_ms=control[SPEED][i].mean(),
                                target_crash_pct=100*target[CRASH][i].mean(),
                                matched_crash_pct=100*control[CRASH][i].mean()))
        ids = np.array(SEEDS[split])
        result = contrast(split, target, control, ids >= 0, branches, sampled_weights)
        comparisons.append(result)
        if split == "test":
            keep = (ids < 20001) | (ids > 20008)
            comparisons.append(contrast("trimmed", target, control, keep, branches, sampled_weights))
        slides.append(dict(split=split, comparison=result, points=data))

    frame = pd.DataFrame(chart)
    frame["crashes"] = frame["crashes"].astype("Int64")
    frame.to_csv(DEST / "points.csv", index=False)
    pd.DataFrame(comparisons).to_csv(DEST / "matched_speed.csv", index=False)
    pd.DataFrame(by_seed).to_csv(DEST / "matched_by_seed.csv", index=False)
    comparison_table(comparisons)
    (ROOT / "slides/tradeoff.js").write_text("window.speedRisk=" + json.dumps(
        slides, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + ";\n")
    print(frame[["split", "series", "setting", "mean_speed_ms", "crash_rate_pct"]].round(3).to_string(index=False))
    print(pd.DataFrame(comparisons).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
