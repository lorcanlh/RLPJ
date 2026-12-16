"""用标准库从逐回合记录复核 PPO 选模、车速校准和风险效率图。"""
from __future__ import annotations

import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, pstdev

TRAIN = range(3)
VALID = range(10000, 10020)
TESTS = {"test": range(20000, 20100), "holdout": range(30000, 30100)}
CALIBRATION = range(40000, 40100)
STEPS = range(3000, 30001, 3000)
GOVERNORS = {f"brake_{v}": ("governor", v) for v in (17.5, 22.5, 27.5)}
OPTIONS = {**GOVERNORS, "unmodified": ("iqn", 1.0)}
COUNTS = tuple(f"action_{a}_count" for a in range(5))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual, expected, tol=1e-10):
    return isclose(float(actual), expected, rel_tol=0, abs_tol=tol)


def panels(named_rows, expected, rule=False, train_ids=TRAIN):
    """每种条件须覆盖指定的全部种子组合。规则策略每个测试种子只有一个回合。"""
    groups = {k: {} for k in expected}
    seeds = (0,) if rule else train_ids
    for name, row in named_rows:
        s = 0 if rule else int(row["train_seed"])
        e = int(row["episode_seed"])
        msg = f"{name}，训练种子 {s}，回合种子 {e}"
        require(name in groups and s in seeds and e in expected[name], f"条件或种子有误，{msg}")
        require((s, e) not in groups[name], f"回合重复，{msg}")
        speed, crash, length = float(row["mean_speed_ms"]), float(row["crashed"]), int(row["episode_length"])
        require(0 <= speed <= 40 and crash in (0, 1) and 1 <= length <= 40
                and (crash or length == 40), f"车速、碰撞标记或回合长度有误，{msg}")
        if not rule:
            require(float(row["terminated"]) == crash and float(row["truncated"]) == (length == 40)
                    and float(row["crash_rate_pct"]) == 100 * crash and isfinite(float(row["cumulative_return"]))
                    and (row["shield_mode"] != "no" or float(row["shield_trigger_pct"]) == 0),
                    f"回合结束条件、奖励或掩码记录有误，{msg}")
        groups[name][s, e] = row
    for name, group in groups.items():
        require(len(group) == len(seeds) * len(expected[name]), f"{name} 的回合记录不全")
    return groups


def check_training(item, logs, validation, group="PPO"):
    seed = item["seed"]
    msg = f"{group} 训练种子 {seed}"
    start = 1_000_001 + seed * 10000
    cfg = item["config"]
    env = item["env_kwargs"]
    reward = ("source", True, -3.0) if group == "PPO-norm" else ("decoupled", False, -1.0)
    require(item["group_id"] == group and env["k"] == 8 and env["p_brake_override"] is None
            and (env["reward_mode"], env["normalize_reward"], env["collision_reward"]) == reward
            and (env["crash_penalty"], env["lc_penalty"]) == (3.0, 0.05), f"{msg} 的奖励或环境设置有误")
    require(item["status"] == "ok" and item["algorithm"] == "ppo" and not item["train_shield"]
            and item["train_env"] == item["val_env"] == "Nominal"
            and (cfg["k"], cfg["actions"], cfg["epochs"], cfg["minibatch"]) == (8, 5, 10, 100)
            and (item["num_envs"], item["rollout_length"], item["total_timesteps"],
                 item["gradient_updates"], item["checkpoint_every"]) == (5, 100, 30000, 3000, 3000)
            and item["validation_seeds"] == list(VALID)
            and item["initial_reset_seeds"] == list(range(start, start + 5)), f"{msg} 的训练设置有误")
    require([r["step"] for r in logs] == list(range(500, 30001, 500)), f"{msg} 的训练步数不连续")
    best, score = None, -float("inf")
    for r in logs:
        step, counts = r["step"], r["action_counts"]
        require(r["train_seed"] == seed and r["rollout_steps"] == sum(counts) == 500
                and len(counts) == 5 and all(type(n) is int and n >= 0 for n in counts)
                and r["updates"] == step // 10 and ("validation_mean_return" in r) == (step in STEPS),
                f"{msg} 在第 {step} 步的训练记录有误")
        if step not in STEPS:
            continue
        part = [validation[step][seed, e] for e in VALID]
        returns = [float(v["cumulative_return"]) for v in part]
        mean = fmean(returns)
        require(close(r["validation_mean_return"], mean) and close(r["validation_std_return"], pstdev(returns))
                and close(r["validation_crash_rate_pct"], fmean(float(v["crash_rate_pct"]) for v in part)),
                f"{msg} 在第 {step} 步的验证结果与逐回合记录不符")
        if mean > score:  # 同分时保留较早的模型。
            best, score = step, mean
        require(r["selected_at_step"] is (best == step), f"{msg} 在第 {step} 步的选模标记有误")
    require(item["best_step"] == best and close(item["best_validation_return"], score),
            f"{msg} 的模型与验证集最高平均回报不符")
    return best


def check_ppo(path, group):
    def episodes(filename, policy=None):
        for row in rows(path / filename):
            step, seed = int(row["checkpoint_step"]), int(row["train_seed"])
            require(row["algorithm"] == "ppo" and row["train_env"] == row["eval_env"] == "Nominal"
                    and row["shield_mode"] == "no", f"PPO 的 {filename} 中实验条件有误")
            if policy is None:
                require(row["split"] == "validation", "PPO 验证集中混入其他回合")
                yield step, row
                continue
            e = int(row["episode_seed"])
            sampler = str(2_000_000 + 100_000 * seed + e) if policy == "sample" else ""
            actions = row["action_sequence"].split()
            require(chosen.get(seed) == step and row["policy"] == policy and row["sampling_seed"] == sampler
                    and len(actions) == int(row["episode_length"]) and set(actions) <= set("01234")
                    and all(actions.count(str(a)) == int(row[key]) for a, key in enumerate(COUNTS)),
                    f"PPO 的 {filename} 中模型、策略或动作记录有误，训练种子 {seed}，测试种子 {e}")
            yield row["split"], row

    validation = panels(episodes("validation.csv"), {step: VALID for step in STEPS})
    manifest = load(path / "checkpoint_manifest.json")
    require(sorted(m["seed"] for m in manifest) == list(TRAIN), f"{group} 模型清单的训练种子有误")
    chosen = {}
    for item in manifest:
        s = item["seed"]
        with (path / f"training_seed{s}.jsonl").open(encoding="utf-8") as stream:
            chosen[s] = check_training(item, [json.loads(line) for line in stream], validation, group)

    def evaluate(policy, prefix):
        tests = panels(episodes(prefix + "episodes.csv", policy), TESTS)
        summary = load(path / (prefix + "summary.json"))
        require(summary["group_id"] == group and summary["reward_mode"] == manifest[0]["env_kwargs"]["reward_mode"],
                "PPO 训练与评估的奖励设置不符")
        for split, part in tests.items():
            for key in ("mean_max_action_probability", "mean_accelerate_probability"):
                values = [float(r[key]) for r in part.values()]
                require(all(0 <= v <= 1 for v in values) and close(summary["splits"][split][key], fmean(values)),
                        f"PPO 的 {key} 与逐步概率记录不符")
        check_summary(tests, summary, chosen, policy)
        return tests

    if group == "PPO":
        evaluate("sample", "sampled_")
    return evaluate("mode", "")  # 主图只采用确定性策略。


def check_summary(tests, summary, chosen, policy):
    require(summary["algorithm"] == "ppo" and summary["policy"] == policy
            and summary["eval_env"] == "Nominal" and summary["splits"].keys() == TESTS.keys(),
            "PPO 汇总中的评估设置有误")
    for split, group in tests.items():
        overall = summary["splits"][split]
        require(sorted(p["train_seed"] for p in overall["per_seed"]) == list(TRAIN),
                f"PPO 的 {split} 汇总缺少训练种子或有重复")
        for record in [overall, *overall["per_seed"]]:
            s = record.get("train_seed")
            part = list(group.values()) if record is overall else [group[s, e] for e in TESTS[split]]
            crashes = sum(float(r["crashed"]) for r in part)
            require((record is overall or record["checkpoint_step"] == chosen[s])
                    and record["episodes"] == len(part) and record["crashes"] == crashes
                    and close(record["crash_rate_pct"], 100 * crashes / len(part))
                    and close(record["mean_speed_ms"], fmean(float(r["mean_speed_ms"]) for r in part))
                    and all(record[k] == sum(int(r[k]) for r in part) for k in COUNTS),
                    f"PPO 的 {split} 汇总与逐回合记录不符（{policy}）")


def new_conditions(path, split, steps):
    expected = {c: (1.0, "no", v) for c, (_, v) in GOVERNORS.items()}
    if split == "calibration":
        expected.update(target=(0.25, "no", None), unmodified=(1.0, "no", None))
    else:
        modes = ("test_only",) if split == "test" else ("test_only", "no")
        for mode in modes:
            for a in (0.1, 0.5):
                expected[f"iqn_{mode}_{a}"] = (a, mode, None)

    def read():
        for r in rows(path / f"{split}_episodes.csv"):
            name = r["condition"]
            limit = float(r["threshold_ms"]) if r["threshold_ms"] else None
            require(r["split"] == split and r["group_id"] == "T3-iqn" and r["eval_env"] == "Nominal"
                    and int(r["checkpoint_step"]) == steps.get(("T3-iqn", int(r["train_seed"])))
                    and expected.get(name) == (float(r["alpha_eval"]), r["shield_mode"], limit)
                    and 0 <= int(r["overrides"]) <= (int(r["episode_length"]) if limit else 0),
                    f"{split} 中 {name} 的模型、风险参数、掩码或调速记录有误")
            yield name, r

    return panels(read(), dict.fromkeys(expected, TESTS.get(split, CALIBRATION)))


def speed_fit(speeds, target):
    """在校准均速上寻找相邻的两个候选值，超出范围时采用最近端点。"""
    curve = sorted((v, key) for key, v in speeds.items())
    lower, low = max(((v, k) for v, k in curve if v <= target), default=curve[0], key=lambda x: x[0])
    upper, high = min(((v, k) for v, k in curve if v >= target), default=curve[-1])
    weight = (target - lower) / (upper - lower) if upper > lower else 0.0
    return low, high, weight, lower <= target <= upper


def check_calibration(data, saved, train_ids=TRAIN, roads=CALIBRATION):
    require(saved["target_alpha"] == 0.25 and saved["tolerance_ms"] == 0.5
            and saved["calibration_ids"] == [roads[0], roads[-1]] and saved["fits"].keys() == set(map(str, train_ids)),
            "车速校准的目标、容差或种子有误")
    fits = {}
    for s in train_ids:
        speeds = {key: fmean(float(block[s, e]["mean_speed_ms"]) for e in roads)
                  for key, block in data.items()}
        target = speeds.pop("target")
        lo, hi, w, covered = speed_fit(speeds, target)
        item = saved["fits"][str(s)]
        require(item["candidates_ms"].keys() == speeds.keys()
                and all(close(item["candidates_ms"][k], v) for k, v in speeds.items())
                and close(item["target_ms"], target) and item["in_range"] is covered
                and (item["low"], item["high"]) == (lo, hi) and close(item["weight_high"], w),
                f"训练种子 {s} 的混合权重与校准集均速不符")
        fits[s] = OPTIONS[lo], OPTIONS[hi], w
    return fits


def reference_rows(results, split, steps):
    files = (["eval_episodes", "controls/risk_transfer_episodes"] if split == "test" else
             ["controls/holdout_episodes", "controls/holdout_mask_episodes", "tradeoff/ddqn_holdout"])
    for file in files:
        ddqn_file = file == "tradeoff/ddqn_holdout"
        for r in rows(results / f"{file}.csv"):
            group, mode = r["group_id"], r["shield_mode"]
            if not ddqn_file and (r["eval_env"] != "Nominal" or group not in ("T3-iqn", "T2-base")):
                continue
            a, s = float(r["alpha_eval"]), int(r["train_seed"])
            label = group.replace("-", "_") + "__Nominal__alpha" + str(a).replace(".", "p") + "__" + mode
            ddqn = group == "T2-base"
            require(r["eval_id"] == label and r["train_env"] == r["eval_env"] == "Nominal"
                    and steps.get((group, s)) == int(r["checkpoint_step"]) and float(r["alpha_train"]) == 1
                    and mode in ("no", "test_only") and r["algorithm"] == ("ddqn" if ddqn else "iqn")
                    and (not ddqn or (a == 1 and mode == "no")) and (split == "test" or ddqn == ddqn_file),
                    f"{file} 中模型或测试条件不符")
            yield ("ddqn", None) if ddqn else ("iqn" if mode == "no" else "mask", a), r


def check_points(rows_in, points):
    seen = set()
    for row in rows_in:
        key = row["split"], row["series"], float(row["setting"]) if row["setting"] else None
        require(key in points and key not in seen, f"风险效率图的配置错误或重复，{key}")
        seen.add(key)
        part = points[key]
        n = len(part)
        crashes = sum(float(v["crashed"]) for v in part)
        speed = fmean(float(v["mean_speed_ms"]) for v in part)
        count_ok = row["crashes"] == "" if key[1] == "matched" else float(row["crashes"]) == crashes
        require(int(row["n"]) == n and count_ok and close(row["mean_speed_ms"], speed, 1e-6)
                and close(row["crash_rate_pct"], 100 * crashes / n, 1e-6),
                f"风险效率图中的分母、碰撞或平均车速与逐回合记录不符，{key}")
        if "episode_speed_sd_ms" in row:
            check_moments(row, part)
    require(seen == points.keys(), f"风险效率图缺少配置 {points.keys() - seen}")


def measured(row):
    v, length = float(row["mean_speed_ms"]), float(row["episode_length"])
    return dict(mean_speed_ms=v, crashed=float(row["crashed"]), speed_squared=v*v,
                distance_m=v*length, duration_s=length, overrides=float(row.get("overrides", 0)))


def mixed_episode(left, right, probability):
    """先计算距离和速度的二阶矩，再按阈值的选择概率取期望。"""
    a, b = measured(left), measured(right)
    return {k: (1 - probability)*value + probability*b[k] for k, value in a.items()}


def check_moments(row, part):
    def avg(key):
        return fmean(r[key] for r in part)
    sd = max(0., avg("speed_squared") - avg("mean_speed_ms")**2)**.5
    require(close(row["episode_speed_sd_ms"], sd, 1e-7)
            and close(row["mean_duration_s"], avg("duration_s"))
            and close(row["est_distance_m"], avg("distance_m"))
            and close(row["time_weighted_speed_ms"], avg("distance_m")/avg("duration_s"))
            and close(row["intervention_pct"], 100*avg("overrides")/avg("duration_s")),
            f"{row['split']}，{row['series']} 的速度分布、干预比例、时长或行驶距离有误")


def check_matched_results(path, records):
    """分别检查原样本、去重样本、复测和分模型结果。"""
    def verify(row, target, mixed, idx, by_seed=False):
        def average(part, field):
            return fmean(part[key][field] for key in idx)
        for field, name, multiplier in (("mean_speed_ms", "speed_ms", 1), ("crashed", "crash_pct", 100)):
            a, b = (average(group, field)*multiplier for group in (target, mixed))
            require(close(row["target_"+name], a) and close(row["matched_"+name], b),
                    f"{row['split']} 的均速对照与逐回合记录不符，{name}")
            if not by_seed:
                metric = "speed_delta_ms" if multiplier == 1 else "crash_delta_pp"
                require(close(row[metric], a-b), f"配对差值不符，{metric}")
        if not by_seed:
            require(int(row["n"]) == len(idx) and
                    row["within_tolerance"] == str(abs(float(row["speed_delta_ms"])) <= .5)
                    and close(row["distance_delta_m"], average(target, "distance_m")-average(mixed, "distance_m")),
                    f"{row['split']} 的样本数、均速容差或距离差有误")

    all_results = list(rows(path / "matched_speed.csv"))
    require([r["split"] for r in all_results] == ["test", "trimmed", "holdout"], "均速对照缺少样本")
    for row in all_results:
        trimmed = row["split"] == "trimmed"
        a, b = records["test" if trimmed else row["split"]]
        idx = [key for key in a if not trimmed or key[1] not in range(20001, 20009)]
        verify(row, a, b, idx)
    per_seed = list(rows(path / "matched_by_seed.csv"))
    require([(r["split"], int(r["train_seed"])) for r in per_seed]
            == [(split, s) for split in TESTS for s in TRAIN], "均速对照分模型表的训练种子不全")
    for row in per_seed:
        a, b = records[row["split"]]
        verify(row, a, b, [key for key in a if key[0] == int(row["train_seed"])], by_seed=True)


def check_replication(folder):
    """只用新模型、独立校准集和独立测试集核对复核结果。"""
    models = range(3, 6)
    calibration, test = range(41000, 41100), range(50000, 50100)
    manifest = load(folder / "checkpoint_manifest.json")
    require(sorted(row["seed"] for row in manifest) == list(models), "独立训练的三个种子有误")
    chosen = {}
    for item in manifest:
        s = item["seed"]
        path = folder / f"training_logs/T3-iqn_seed{s}.jsonl"
        logs = [json.loads(line) for line in path.read_text().splitlines()]
        require([row["step"] for row in logs] == list(STEPS)
                and all(r["updates"] * 2 == r["step"] for r in logs)
                and item["initial_reset_seed"] == 1000001 + 10000*s
                and item["validation_seeds"] == list(VALID)
                and item["total_timesteps"] == 30000 and item["num_envs"] == 8
                and item["group_id"] == "T3-iqn", "独立训练的记录不完整")
        best = max(logs, key=lambda r: r["validation_mean_return"])
        require(item["best_step"] == best["step"] and close(item["best_validation_return"],
                best["validation_mean_return"]), f"训练种子 {s} 的选模记录有误")
        chosen[s] = best["step"]

    def cases(split):
        for row in rows(folder / f"{split}_episodes.csv"):
            key = row["condition"]
            theta = float(row["threshold_ms"]) if row["threshold_ms"] else None
            expected = float(key.split("_")[-1]) if key in GOVERNORS else None
            require(row["split"] == split and row["group_id"] == "T3-iqn" and row["eval_env"] == "Nominal"
                    and row["shield_mode"] == "no" and float(row["alpha_eval"]) == (0.25 if key == "target" else 1.)
                    and theta == expected and int(row["checkpoint_step"]) == chosen[int(row["train_seed"])],
                    "独立复核中的实验条件或模型有误")
            yield key, row

    keys = [*OPTIONS, "target"]
    cal = panels(cases("calibration"), dict.fromkeys(keys, calibration), train_ids=models)
    fits = check_calibration(cal, load(folder / "calibration.json"), models, calibration)
    data = panels(cases("test"), dict.fromkeys(keys, test), train_ids=models)
    summary = load(folder / "summary.json")
    actual = summary["comparison"]
    for key, name in (("target", "target"), ("unmodified", "unmodified")):
        require(summary[name + "_crashes"] == sum(float(r["crashed"]) for r in data[key].values()),
                "新模型复核的碰撞总数有误")
    require(close(summary["unmodified_speed_ms"], fmean(float(r["mean_speed_ms"])
                  for r in data["unmodified"].values())) and close(summary["alpha_change_pp"],
                  (summary["target_crashes"] - summary["unmodified_crashes"]) / 3)
            and actual["within_tolerance"] == (abs(actual["speed_delta_ms"]) <= .5),
            "新模型复核的原策略车速、碰撞率差或均速容差有误")
    require([r["train_seed"] for r in summary["by_seed"]] == list(models)
            and actual["n"] == 300, "复核的样本数量有误")
    labels = {value: key for key, value in OPTIONS.items()}
    for field, metric, scale in [("crashed", "crash_pct", 100), ("mean_speed_ms", "speed_ms", 1)]:
        def mean(k, s):
            return fmean(float(data[k][s, e][field]) for e in test) * scale
        values = []
        for s, row in zip(models, summary["by_seed"]):
            lo, hi, w = fits[s]
            mixed = (1 - w) * mean(labels[lo], s) + w * mean(labels[hi], s)
            target = mean("target", s)
            key = "crashes" if field == "crashed" else metric  # 100 个回合时，计数等于百分数
            require(close(row["matched_" + metric], mixed) and close(row["target_" + key], target)
                    and close(row["unmodified_" + key], mean("unmodified", s)),
                    f"训练种子 {s} 的复核指标与逐回合记录不符")
            values.append((target, mixed))
        lhs, rhs = map(fmean, zip(*values))
        diff_key = "crash_delta_pp" if field == "crashed" else "speed_delta_ms"
        require(close(actual["target_" + metric], lhs) and close(actual["matched_" + metric], rhs)
                and close(actual[diff_key], lhs - rhs), f"独立复核的 {metric} 差值有误")


def check_new_experiments(root: Path):
    results = root / "results"
    path = results / "tradeoff"
    manifest = load(results / "checkpoint_manifest.json")
    steps = {}
    for m in manifest:
        start = m.get("initial_reset_seed", 10000 * m["seed"] + 1)
        require(set(CALIBRATION).isdisjoint(range(start, start + m["num_envs"])), "校准种子与训练起点重合")
        if m["group_id"] in ("T3-iqn", "T2-base"):
            key = m["group_id"], m["seed"]
            require(m["status"] == "ok" and key not in steps, f"模型清单无效，{key}")
            steps[key] = m["best_step"]
    ppo = check_ppo(results / "ppo", "PPO")
    check_ppo(results / "ppo_norm", "PPO-norm")  # 归一化奖励对照单独报告。
    fits = check_calibration(new_conditions(path, "calibration", steps), load(path / "calibration.json"))
    points, matched_records = {}, {}
    for split, seeds in TESTS.items():
        existing = [("ddqn", None), ("iqn", 1.0), ("iqn", 0.25), ("mask", 1.0), ("mask", 0.25)]
        if split == "test":
            existing.extend([("iqn", 0.1), ("iqn", 0.5)])
        data = panels(reference_rows(results, split, steps), dict.fromkeys(existing, seeds))
        for name, part in new_conditions(path, split, steps).items():
            if name in GOVERNORS:
                key = GOVERNORS[name]
            else:
                key = ("mask" if "test_only" in name else "iqn", float(name.split("_")[-1]))
            data[key] = part
        rule = "matched_rule_episodes" if split == "test" else "holdout_rule"
        baseline = ((r["k"], r) for r in rows(results / "controls" / f"{rule}.csv") if r["scenario"] == "Nominal")
        data["rule", None] = panels(baseline, {"8": seeds}, rule=True)["8"]
        data["ppo", None] = ppo[split]
        for key, part in data.items():
            points[split, *key] = [measured(r) for r in part.values()]
        # 两个阈值的回合共同对应一个配对单元。
        mixed = {(s, e): mixed_episode(data[low][s, e], data[high][s, e], w)
                 for s, (low, high, w) in fits.items() for e in seeds}
        points[split, "matched", None] = list(mixed.values())
        matched_records[split] = ({idx: measured(r) for idx, r in data["iqn", .25].items()}, mixed)
    check_points(rows(path / "points.csv"), points)
    check_matched_results(path, matched_records)
    check_replication(results / "replication")
    print("✓ 已核对两种奖励下的 PPO 训练与验证选模、独立车速校准、两批测试回合、风险曲线的 30 个数据点及独立复核的三个模型。")


if __name__ == "__main__":
    try:
        check_new_experiments(Path(__file__).resolve().parents[1])
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
        raise SystemExit(f"检查失败，{exc}") from None
