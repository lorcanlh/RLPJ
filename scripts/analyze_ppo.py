"""Compare reward settings within PPO and Double DQN, keeping action sampling separate."""
from __future__ import annotations

import json

import pandas as pd

from configs.exp_registry import SEEDS_TEST, SEEDS_HOLDOUT, SEEDS_TRAIN
from scripts.analyze_risk_controls import ROOT, RESULTS, interval, panel, matrix

OUT = RESULTS / "ppo"
DDQN = {"source": "T1-norm", "decoupled": "T2-base"}
PPO = {"source": "ppo_norm", "decoupled": "ppo"}


def datasets(split, original):
    seeds = SEEDS_TEST if split == "test" else SEEDS_HOLDOUT
    for reward in ("source", "decoupled"):
        filename = "ddqn_norm_holdout.csv" if reward == "source" else "ddqn_holdout.csv"
        group = original if split == "test" else pd.read_csv(RESULTS / "tradeoff" / filename)
        yield "ddqn", reward, "greedy", panel(group, seeds, group=DDQN[reward])
        for policy in (["mode", "sample"] if reward == "decoupled" else ["mode"]):
            path = RESULTS / PPO[reward] / ("sampled_episodes.csv" if policy == "sample" else "episodes.csv")
            records = pd.read_csv(path)
            part = records[records.split == split].set_index(["train_seed", "episode_seed"]).sort_index()
            if (not part.index.equals(pd.MultiIndex.from_product([SEEDS_TRAIN, seeds]))
                    or not part.policy.eq(policy).all() or not part.eval_env.eq("Nominal").all()):
                raise ValueError(f"Unexpected PPO panel in {path}")
            yield "ppo", reward, policy, part


def describe(split, algorithm, reward, policy, frame):
    count = int(frame.crashed.sum())
    is_ppo = algorithm == "ppo"
    choices = frame.action_3_count.sum() if is_ppo else None
    return dict(split=split, algorithm=algorithm, reward=reward, policy=policy,
                n=len(frame), crashes=count, crash_rate_pct=100 * count / len(frame),
                mean_speed_ms=frame.mean_speed_ms.mean(), mean_duration_s=frame.episode_length.mean(),
                acceleration_pct=100 * choices / frame.episode_length.sum() if is_ppo else None,
                mean_accelerate_probability=frame.mean_accelerate_probability.mean() if is_ppo else None,
                mean_max_action_probability=frame.mean_max_action_probability.mean() if is_ppo else None)


def compare(split, comparison, a, b):
    """Outcome under b minus outcome under a. Retain the crossed road/seed design."""
    if not a.index.equals(b.index):
        raise ValueError("Unpaired evaluation IDs")
    item = dict(split=split, comparison=comparison, n=len(a))
    for field, label, scale in [("crashed", "crash_pp", 100), ("mean_speed_ms", "speed_ms", 1)]:
        delta = scale * (matrix(b, field) - matrix(a, field))
        low, high = interval(delta)
        item.update({label: delta.mean(), label + "_low": low, label + "_high": high})
    return item


def table(results):
    lines = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{标准车流中两种奖励下的决策结果。每组 300 个回合。车速单位为 m/s。"
        r"PPO 的最后一行沿用上一行的权重，仅改变测试时的动作选择方法。}\label{tab:ppo}",
        r"\setlength{\tabcolsep}{5pt}\begin{tabular}{lllrrrr}\toprule",
        r" & & & \multicolumn{2}{c}{原测试} & \multicolumn{2}{c}{复测}\\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"算法 & 奖励 & 动作选择依据 & 碰撞回合数 & 均速 & 碰撞回合数 & 均速\\\midrule",
    ]
    for algo, label in [("ddqn", "Double DQN"), ("ppo", "PPO")]:
        for reward, chinese in [("source", "归一化"), ("decoupled", "分项")]:
            for policy in (["greedy"] if algo == "ddqn" else (["mode"] if reward == "source" else ["mode", "sample"])):
                basis = {"greedy": "最大动作价值", "mode": "最大动作概率", "sample": "按概率采样"}[policy]
                line = f"{label} & {chinese} & {basis}"
                for split in ("test", "holdout"):
                    d = results[split][algo, reward, policy]
                    line += f" & {d['crashes']} & {d['mean_speed_ms']:.2f}"
                lines.append(line + r" \\")
        if algo == "ddqn":
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (ROOT / "report/tables/ppo_comparison.tex").write_text("\n".join(lines) + "\n")


def main():
    original = pd.read_csv(RESULTS / "eval_episodes.csv")
    rows, effects, results = [], [], {}
    for split in ("test", "holdout"):
        results[split] = {}
        inputs = {}
        for algo, reward, policy, frame in datasets(split, original):
            result = describe(split, algo, reward, policy, frame)
            rows.append(result)
            results[split][algo, reward, policy] = result
            inputs[algo, reward, policy] = frame
        for algo, policy in [("ddqn", "greedy"), ("ppo", "mode")]:
            effects.append(compare(split, algo + "_decoupled_minus_source",
                                   inputs[algo, "source", policy], inputs[algo, "decoupled", policy]))
        effects.append(compare(split, "ppo_sample_minus_mode",
                               inputs["ppo", "decoupled", "mode"], inputs["ppo", "decoupled", "sample"]))
    pd.DataFrame(rows).to_csv(OUT / "reward_comparison.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "reward_effects.csv", index=False)
    (ROOT / "slides/ppo_reward.js").write_text("window.ppoReward=" + json.dumps(
        rows, separators=(",", ":"), allow_nan=False) + ";\n")
    example = json.loads((OUT / "action_example.json").read_text())
    (ROOT / "slides/ppo_example.js").write_text(
        "window.ppoExample=" + json.dumps(example, ensure_ascii=False, separators=(",", ":")) + ";\n")
    table(results)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(effects).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
