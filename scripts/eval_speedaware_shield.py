"""Train+Test 专门的阈值对照：同一已训练权重，推理期切换安全距离阈值。

这不是重训实验。它回答一个更窄但可判定的问题：把 T6-shield 的
固定 12 m 阈值换成速度/接近速度相关阈值后，同一套权重在 Dense 上
是否仍出现近乎全碰撞的反常。若反常仍在，说明阈值本身不是充分解释；
若消失，则提示阈值可能是主因，但仍需重新训练才能确认。
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.exp_registry import SEEDS_TEST
from envs.kinematics import compute_safe_mask, feature_ranges_from_env
from envs.make_env import make_env
from scripts.analyze_shield_mechanism import compute_mask as speed_mask
from scripts.render_demo import make_agent

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
TABLES = ROOT / "report" / "tables"
N_EPISODES = 40
GROUP = "T6-shield"
SEED = 0


def load_agent():
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    entry = next(e for e in manifest
                 if e.get("group_id") == GROUP and int(e.get("seed")) == SEED
                 and e.get("status") == "ok")
    return make_agent(GROUP, SEED, entry["best_checkpoint"], float(entry["alpha_train"]))


def run(speed_aware: bool) -> pd.DataFrame:
    agent = load_agent()
    env = make_env("Dense", k=8, crash_penalty=3.0, lc_penalty=0.05,
                   reward_mode="decoupled", normalize_reward=False,
                   collision_reward=-1.0, p_brake_override=None,
                   record_metrics=True)
    ranges = feature_ranges_from_env(env)
    rows = []
    for episode_seed in SEEDS_TEST[:N_EPISODES]:
        obs, info = env.reset(seed=int(episode_seed))
        for _ in range(40):
            mask = (speed_mask(obs, ranges, True) if speed_aware
                    else compute_safe_mask(obs, ranges))
            actions, _, q_values = agent.select_actions(
                obs[None], mask[None], epsilon=0.0, alpha_eval=1.0)
            executed = int(actions[0])
            raw = int(np.argmax(q_values[0]))
            env.set_shield_trigger(executed != raw)
            obs, _, terminated, truncated, info = env.step(executed)
            if terminated or truncated:
                break
        metrics = dict(info.get("episode_metrics") or env.get_episode_metrics())
        rows.append({"rule": "speed-aware" if speed_aware else "fixed",
                     "episode_seed": int(episode_seed), **metrics})
    env.close()
    print("done", "speed-aware" if speed_aware else "fixed", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        parts = list(pool.map(run, (False, True)))
    both = pd.concat(parts, ignore_index=True)
    both.to_csv(RESULTS / "shield_inference_threshold.csv", index=False)
    summary = (both.groupby("rule")
               .agg(crash_pct=("crash_rate_pct", "mean"),
                    speed_ms=("mean_speed_ms", "mean"),
                    danger_pct=("danger_ttc_pct", "mean"),
                    trigger_pct=("shield_trigger_pct", "mean"),
                    length=("episode_length", "mean"))
               .reset_index().round(2))
    fixed = float(summary.loc[summary.rule == "fixed", "crash_pct"].iloc[0])
    aware = float(summary.loc[summary.rule == "speed-aware", "crash_pct"].iloc[0])
    out = {
        "group": GROUP, "train_seed": SEED, "eval_env": "Dense",
        "episodes_per_rule": N_EPISODES,
        "summary": summary.to_dict("records"),
        "fixed_crash_pct": fixed, "speed_aware_crash_pct": aware,
        "difference_pp": round(aware - fixed, 2),
        "caveats": [
            "实验只替换推理期安全掩码阈值，权重完全来自已训练的 T6-shield（train_test），没有重新训练。",
            "因此不能判定『用速度相关阈值重新训练后 Train+Test 反常是否消失』；重新训练该组 1 个种子约需 46 分钟，3 种子不在本项目剩余预算内。",
            "若两种阈值下反常仍在，说明固定阈值本身不是充分解释；若消失，也只提示阈值可能是主因，仍需重训确认。",
            "单种子、40 个固定测试回合，属探索性对照，不纳入正式的配对 Bootstrap 结论。",
        ],
    }
    (RESULTS / "shield_inference_threshold.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Train+Test 权重上的推理期阈值对照", "",
             f"- 权重：{GROUP} seed {SEED} 的验证集最优 checkpoint；评估环境 Dense；每规则 {N_EPISODES} 个固定测试回合。",
             f"- 固定阈值碰撞率 {fixed}%，速度相关阈值 {aware}%，差值 {out['difference_pp']} 个百分点。", "",
             "| 阈值 | 碰撞率 % | 平均速度 m/s | 危险 TTC % | 触发率 % | 回合长度 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in summary.to_dict("records"):
        lines.append(f"| {r['rule']} | {r['crash_pct']} | {r['speed_ms']} | "
                     f"{r['danger_pct']} | {r['trigger_pct']} | {r['length']} |")
    lines += ["", "## 边界", ""] + ["- " + c for c in out["caveats"]]
    (RESULTS / "shield_inference_threshold.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = ["% 由 scripts/eval_speedaware_shield.py 生成，勿手工编辑。",
           r"\begin{table}[htbp]\centering\footnotesize",
           r"\caption{T6-shield 同一权重在推理期切换安全距离阈值的探索性对照。}",
           r"\begin{tabular}{lccccc}\toprule",
           r"阈值 & 碰撞率 \% & 速度 m/s & 危险 TTC \% & 触发率 \% & 回合长度 \\\midrule"]
    for r in summary.to_dict("records"):
        tex.append(f"{r['rule']} & {r['crash_pct']} & {r['speed_ms']} & {r['danger_pct']} & "
                   f"{r['trigger_pct']} & {r['length']} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABLES / "shield_inference_threshold_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    colors = ["#526579", "#178f85"]
    ax.bar(np.arange(len(summary)), summary.crash_pct, 0.55, color=colors)
    ax.set_xticks(np.arange(len(summary)))
    ax.set_xticklabels(summary.rule, fontsize=10)
    ax.set_ylabel("crash rate (%)", fontsize=11)
    ax.set_title("T6-shield: fixed vs speed-aware mask (inference only)", fontsize=11)
    for i, v in enumerate(summary.crash_pct):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=10)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_shield_inference_threshold.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "fig_shield_inference_threshold.pdf", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"fixed": fixed, "speed_aware": aware, "difference": out["difference_pp"]}))


if __name__ == "__main__":
    main()
