"""Build the readable, pre-executed results notebook from results/ artifacts.

All numbers in markdown and all saved cell outputs are derived from the CSV/JSON
files under results/; figures are embedded as PNG attachments from report/figs/.
Run from the project root: .venv/bin/python scripts/build_results_notebook.py
"""
from __future__ import annotations

import base64
import contextlib
import gzip
import io
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figs"
OUT = ROOT / "project_results.ipynb"

episodes = pd.read_csv(RESULTS / "eval_episodes.csv")
summary = pd.read_csv(RESULTS / "eval_summary.csv")
manifest = pd.read_csv(RESULTS / "eval_manifest.csv")
paired = pd.read_csv(RESULTS / "paired_bootstrap.csv")
rigor = json.loads((RESULTS / "analysis/statistical_rigor.json").read_text(encoding="utf-8"))
verification = json.loads((RESULTS / "final_verification.json").read_text(encoding="utf-8"))
review = json.loads((RESULTS / "analysis/review_round3.json").read_text(encoding="utf-8"))
sm = summary.set_index("eval_id")


def value(eval_id: str, column: str) -> float:
    return float(sm.loc[eval_id, column])


def ci(comparison: str, metric: str = "crash_rate_pct"):
    row = paired[(paired.comparison == comparison) & (paired.metric == metric)].iloc[0]
    return float(row.mean_diff_left_minus_right), float(row.ci95_low), float(row.ci95_high)


alpha_diff, alpha_low, alpha_high = ci("E2_Nominal_alpha0p25_minus_alpha1")
iqn_diff, iqn_low, iqn_high = ci("E2_Nominal_IQN_minus_DDQN")
align_diff, align_low, align_high = ci("E2_Align_minus_ZeroRetrain")
rigor_by_cmp = {item["comparison"]: item for item in rigor["bootstrap"]}
alpha_ci2 = rigor_by_cmp["E2_Nominal_alpha0p25_minus_alpha1"]["two_level_ci"]
inter = review["interaction"]
exp_a025 = next(r for r in review["exposure"] if r["label"].startswith("IQN α=0.25, Nominal"))
exp_a1 = next(r for r in review["exposure"] if r["label"].startswith("IQN α=1, Nominal"))
dr_low2, dr_high2 = rigor_by_cmp["E3_UltraDense_DR_minus_NominalTrain"]["two_level_ci"]
dr_cond_low, dr_cond_high = rigor_by_cmp["E3_UltraDense_DR_minus_NominalTrain"]["conditional_ci"]
e0 = pd.read_csv(RESULTS / "e0_occlusion.csv")
e1a = pd.read_csv(RESULTS / "e1a_reward_scaling.csv").set_index("collision_reward")
holdout = pd.read_csv(RESULTS / "controls/holdout_episodes.csv")
holdout_counts = holdout.groupby("alpha_eval").crashed.sum()
holdout_rule = pd.read_csv(RESULTS / "controls/holdout_rule.csv")
fixed = pd.read_csv(RESULTS / "controls/fixed_model_interaction.csv")
fixed_inconclusive = (fixed.ci_low_pp.le(0) & fixed.ci_high_pp.ge(0)).all()


def occlusion(density: str, k: int) -> str:
    row = e0[(e0.density == density) & (e0.prefix_k == k)]
    return f"{float(row.mean_front_occlusion_pct.iloc[0]):.2f}"

FACTS = {
    "N_EPISODES": f"{len(episodes):,}",
    "HOLDOUT_MEAN": f"{holdout_counts.loc[1.0]:.0f}",
    "HOLDOUT_TAIL": f"{holdout_counts.loc[0.25]:.0f}",
    "HOLDOUT_RULE": f"{holdout_rule.crashed.sum():.0f}",
    "DEFAULT_AT_1": f"{e1a.loc[-1, 'normalized_absolute_range']:.3f}",
    "DEFAULT_AT_5": f"{e1a.loc[-5, 'normalized_absolute_range']:.3f}",
    "FRACTION_AT_5": f"{e1a.loc[-5, 'speed_plus_lane_dynamic_range']:.0%}",
    "REWARD_RANGE": f"{e1a.loc[-1, 'decoupled_dynamic_range']:.1f}",
    "FIXED_EFFECT": ("两组模型交互效应的 95% 置信区间均包含零" if fixed_inconclusive
                     else "至少有一组模型交互效应的 95% 置信区间不包含零"),
    "N_SPECS": str(len(manifest)),
    "N_RUNS": str(episodes.groupby(["group_id", "train_seed"]).ngroups),
    "N_GROUPS": str(episodes.group_id.nunique()),
    "N_SEEDS": str(episodes.episode_seed.nunique()),
    "N_COMPARISONS": str(paired.comparison.nunique()),
    "IQN_A1": f"{value('T3_iqn__Nominal__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "IQN_A025": f"{value('T3_iqn__Nominal__alpha0p25__no', 'crash_rate_pct_mean'):.2f}",
    "IQN_SPEED": f"{value('T3_iqn__Nominal__alpha1p0__no', 'mean_speed_ms_mean'):.2f}",
    "IQN_A025_SPEED": f"{value('T3_iqn__Nominal__alpha0p25__no', 'mean_speed_ms_mean'):.2f}",
    "DDQN": f"{value('T2_base__Nominal__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "DDQN_SPEED": f"{value('T2_base__Nominal__alpha1p0__no', 'mean_speed_ms_mean'):.2f}",
    "ALPHA_DIFF": f"{alpha_diff:.2f}",
    "ALPHA_CI": f"[{alpha_low:.2f}, {alpha_high:.2f}]",
    "ALPHA_CI2": f"[{alpha_ci2[0]:.2f}, {alpha_ci2[1]:.2f}]",
    "IQN_DIFF": f"{iqn_diff:.2f}",
    "IQN_CI": f"[{iqn_low:.2f}, {iqn_high:.2f}]",
    "STOCH_DIFF": f"{ci('E2_Stoch_alpha0p25_minus_alpha1')[0]:.2f}",
    "HOLM": str(rigor["holm_reject_count"]),
    "DR_DIFF": f"{ci('E3_UltraDense_DR_minus_NominalTrain')[0]:.2f}",
    "DR_CI2": f"[{dr_low2:.2f}, {dr_high2:.2f}]",
    "DR_ULTRA": f"{value('T5_dr__Ultra_Dense__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "NOMINAL_ULTRA": f"{value('T3_iqn__Ultra_Dense__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "ATTN": f"{value('T7_attn__Dense__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "MLP": f"{value('T3_iqn__Dense__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "SHIELD_NO": f"{value('T3_iqn__Dense__alpha1p0__no', 'crash_rate_pct_mean'):.2f}",
    "SHIELD_TEST": f"{value('T3_iqn__Dense__alpha1p0__test_only', 'crash_rate_pct_mean'):.2f}",
    "SHIELD_TRAINTEST": f"{value('T6_shield__Dense__alpha1p0__train_test', 'crash_rate_pct_mean'):.2f}",
    "K5_OCCLUSION": occlusion("Ultra-Dense", 5),
    "K8_OCCLUSION": occlusion("Ultra-Dense", 8),
    "ALIGN_DIFF": f"{align_diff:.2f}",
    "ALIGN_CI": f"[{align_low:.2f}, {align_high:.2f}]",
    "DR_COND_CI": f"[{dr_cond_low:.2f}, {dr_cond_high:.2f}]",
    "MAX_SPREAD": f"{max(item['spread'] for item in rigor['per_seed_crash_rate_pct'].values()):.0f}",
    "ATTN_HOLM_P": f"{rigor_by_cmp['E5_Dense_Attention_minus_MLP']['holm_p']:.2f}",
    "CHECKS": str(len(verification["checks"])),
    "THETA": f"{inter['point_estimate_pp']:.2f}",
    "THETA_CI": f"[{inter['ci95'][0]:.2f}, {inter['ci95'][1]:.2f}]",
    "THETA_P": f"{inter['p_two_sided']:.4f}",
    "REL_NOM": f"{inter['nominal_relative_reduction_pct']:.1f}",
    "REL_STOCH": f"{inter['stoch_relative_reduction_pct']:.1f}",
    "BASE_NOM": f"{inter['nominal_baseline_crash_pct']:.2f}",
    "BASE_STOCH": f"{inter['stoch_baseline_crash_pct']:.2f}",
    "RULE_NOM": f"{next(r for r in review['rule_baseline'] if r['density'] == 'Nominal')['rule_crash_pct']:.2f}",
    "MAX_SHIFT": f"{rigor['shared_index_sensitivity']['max_endpoint_shift_pp']:.2f}",
    "SHARED_SEED": str(rigor["shared_index_sensitivity"]["seed"]),
    "DIST_A025_M": f"{exp_a025['distance_m']:.1f}",
    "DIST_A025_C": f"{exp_a025['crashes_per_100m']:.3f}",
    "DIST_A1_M": f"{exp_a1['distance_m']:.1f}",
    "DIST_A1_C": f"{exp_a1['crashes_per_100m']:.3f}",
}

_rq1 = json.loads((RESULTS / "analysis/rq1_reward_comparison.json").read_text(encoding="utf-8"))
_lc = json.loads((RESULTS / "analysis/invalid_lc_analysis.json").read_text(encoding="utf-8"))
_full = json.loads((RESULTS / "speedaware_retrain_full.json").read_text(encoding="utf-8"))
FACTS.update({
    "RQ1_T1_CRASH": f"{_rq1['t1_norm']['crash']:.2f}",
    "RQ1_T1_SPEED": f"{_rq1['t1_norm']['speed']:.2f}",
    "RQ1_T1_SURVIVAL": f"{_rq1['t1_norm']['survival']:.2f}",
    "RQ1_T1_LENGTH": f"{_rq1['t1_norm']['length']:.2f}",
    "RQ1_T2_CRASH": f"{_rq1['t2_base']['crash']:.2f}",
    "RQ1_T2_SPEED": f"{_rq1['t2_base']['speed']:.2f}",
    "RQ1_T2_SURVIVAL": f"{_rq1['t2_base']['survival']:.2f}",
    "RQ1_T2_LENGTH": f"{_rq1['t2_base']['length']:.2f}",
    "RQ1_CRASH_GAP": f"{_rq1['crash_gap_pp']:.2f}",
    "RQ1_SPEED_GAP": f"{_rq1['speed_gap_ms']:.2f}",
    "RQ1_SWEEP_LO": f"{_rq1['sweep_crash_range'][0]:.2f}",
    "RQ1_SWEEP_HI": f"{_rq1['sweep_crash_range'][1]:.2f}",
    "LC_NO_LO": f"{_lc['no_shield_range'][0]:.2f}",
    "LC_NO_HI": f"{_lc['no_shield_range'][1]:.2f}",
    "FULL_DIFF": f"{_full['point_estimate_pp']:.2f}",
    "FULL_CI": f"[{_full['ci95'][0]:.2f}, {_full['ci95'][1]:.2f}]",
    "FULL_P": f"{_full['p_two_sided']:.4f}",
})


def subst(text: str) -> str:
    for key, val in FACTS.items():
        text = text.replace("@@" + key + "@@", val)
    assert "@@" not in text, "unresolved placeholder in notebook markdown"
    return text


cells = []


def md(text: str, images: tuple[str, ...] = ()) -> None:
    attachments = {
        name: {"image/png": base64.b64encode((FIGS / name).read_bytes()).decode("ascii")}
        for name in images
    }
    cell = {
        "cell_type": "markdown",
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "source": subst(text).strip().splitlines(keepends=True),
    }
    if attachments:
        cell["attachments"] = attachments
    cells.append(cell)


def code(src: str) -> None:
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "outputs": [],
        "source": src.strip().splitlines(keepends=True),
    })


EMBED_FILES = (
    "e0_occlusion.csv", "e1a_reward_scaling.csv", "eval_episodes.csv",
    "eval_manifest.csv", "eval_summary.csv", "final_verification.json",
    "paired_bootstrap.csv", "analysis/review_round3.json", "analysis/rq1_reward_comparison.json",
    "analysis/invalid_lc_analysis.json", "speedaware_retrain_full.json", "analysis/shield_inference_threshold.json",
    "analysis/shield_mechanism.json", "speedaware_retrain.json", "analysis/statistical_rigor.json",
    "controls/matched_rule_episodes.csv", "controls/risk_transfer_episodes.csv", "controls/fixed_model_interaction.csv",
    "controls/holdout_episodes.csv", "controls/holdout_rule.csv", "controls/holdout_mask_episodes.csv",
    "controls/first_decisions.csv", "controls/iqn_demo_check.json",
    "tradeoff/calibration_episodes.csv", "tradeoff/calibration.json", "tradeoff/test_episodes.csv",
    "tradeoff/holdout_episodes.csv", "tradeoff/ddqn_holdout.csv", "tradeoff/ddqn_norm_holdout.csv",
    "tradeoff/matched_speed.csv", "tradeoff/points.csv", "ppo/validation.csv", "ppo_norm/validation.csv",
    "ppo/episodes.csv", "ppo_norm/episodes.csv", "ppo/sampled_episodes.csv",
    "ppo/checkpoint_manifest.json", "ppo_norm/checkpoint_manifest.json", "ppo/reward_comparison.csv",
    "ppo/reward_effects.csv", "ppo/action_example.json", "replication/calibration.json",
    "replication/calibration_episodes.csv", "replication/test_episodes.csv", "replication/summary.json",
)
EMBED_DATA = {
    "results/" + name: base64.b64encode(
        gzip.compress((RESULTS / name).read_bytes(), 6, mtime=0)
    ).decode("ascii")
    for name in EMBED_FILES
}
FACTS["N_EMBED"] = str(len(EMBED_FILES))
EMBED_SRC = '''# 以下为内嵌的实验数据。更新 results/ 后，请重新运行 scripts/build_results_notebook.py。
import base64
import gzip
import io
import json
import pandas as pd

PJ_DATA = ''' + repr(EMBED_DATA) + '''

def pj_text(name):
    return gzip.decompress(base64.b64decode(PJ_DATA["results/" + name])).decode("utf-8")

def pj_csv(name):
    return pd.read_csv(io.StringIO(pj_text(name)))

def pj_json(name):
    return json.loads(pj_text(name))

print(f"已载入 {len(PJ_DATA)} 个内嵌数据文件。")
'''


md(r"""
# 高速公路换道决策的实验结果

在 `highway-v0` 的四车道高速公路环境中，策略每秒根据本车及邻车的运动状态选择一次动作。我们用碰撞率和平均车速衡量策略的表现，同时记录危险跟车的频率。一次仿真称为一个回合，碰撞率为碰撞回合数占测试回合总数的比例。

主实验比较 Double DQN 和隐式分位数网络（IQN）。补充实验用近端策略优化（PPO）直接学习动作概率。IQN 估计各个动作的回报分布。风险参数 α 表示参与求均值的最低回报比例。固定模型权重后，改变 α 即可比较不同风险偏好下的决策。我们还考察了动作掩码、域随机化训练（DR）和具有排列不变性的 Ego-Attention 编码器。

本 Notebook 内嵌 @@N_EMBED@@ 个 CSV 或 JSON 文件及文中的图表，保留了各代码单元的输出。安装 pandas 和 NumPy 后可在本地离线执行全部代码。主实验共有 @@N_EPISODES@@ 条逐回合记录，第 6 节单独统计补充实验。

### 主要结果

1. 在标准车流的原测试中，固定 IQN 权重，将 α 从 1 降至 0.25，碰撞率由 @@IQN_A1@@% 降至 @@IQN_A025@@%，平均车速由 @@IQN_SPEED@@ 降至 @@IQN_A025_SPEED@@ m/s。碰撞率之差为 @@ALPHA_DIFF@@ 个百分点，条件 95% 置信区间为 @@ALPHA_CI@@。部分测试种子与训练初期的环境种子重合，剔除重合种子后的分析及复测见第 6.2 节。
2. 在相同的训练预算下，按平均回报选择动作的 IQN 和 Double DQN 的碰撞率分别为 @@IQN_A1@@% 和 @@DDQN@@%。前者减去后者的差值为 @@IQN_DIFF@@ 个百分点，条件 95% 置信区间为 @@IQN_CI@@。与规则策略在相同观测条件下的比较见第 6.1 节。
3. 对 3 个训练种子和 100 个测试种子分别重采样，并对 8 组碰撞率比较进行 Holm 校正后，有 @@HOLM@@ 组差异仍具有统计显著性。现有结果不足以说明域随机化或 Ego-Attention 能降低碰撞率。
4. 在标准车流和随机减速车流中分别训练、分别测试时，降低 α 后的碰撞率变化量依次为 @@ALPHA_DIFF@@ 和 @@STOCH_DIFF@@ 个百分点。固定权重、仅改变测试车流时，@@FIXED_EFFECT@@。两种比较的条件见第 5.2 节。

### 目录

1. 任务与实验设计
2. 观测范围与奖励设置（E0、E1）
3. 不同风险偏好下的碰撞率与平均车速（E2）
4. 配对 Bootstrap 与条件置信区间
5. 双向重采样与多重比较校正（交叉设计、交互效应、行驶距离与车距阈值）
6. 车流密度、动作掩码与注意力机制（E3–E5），以及 PPO、均速对照与风险曲线
7. 决策回放与单步推理核验
8. 复现实验与文件索引
""")

md(r"""
## 1. 任务与实验设计

| 项目 | 实验设置 |
|---|---|
| 仿真环境 | `highway-v0` 的标准车流包含 4 条车道、50 辆背景车。仿真频率为 15 Hz，决策频率为 1 Hz，每回合最多 40 步。 |
| 观测 | 观测矩阵的大小为 $K\times5$。主实验取 $K=8$，包括本车和最多 7 辆邻车。每行依次记录车辆是否存在、纵向和横向位置、纵向和横向速度。`see_behind=True` 允许观测后方车辆。 |
| 动作 | 5 个离散动作依次为向左换道、保持、向右换道、加速、减速。目标速度为 `[15, 20, 25, 30]` m/s。 |
| 奖励 | 四项奖励按车速和靠右行驶加分，按碰撞和目标车道变化扣分，设置 `normalize_reward=False`。归一化奖励组另作对照。 |
| 学习算法 | Double DQN 使用多层感知机（MLP）。IQN 使用 32 个分位点，将 64 维余弦特征映射到 256 维，根据成对的时序差分（TD）误差计算分位数 Huber 损失，$\kappa=1$。 |
| 风险偏好 | 固定权重，将区间 $[0,\alpha]$ 内各分位点的回报估计值取平均，近似计算下尾条件风险价值（CVaR）。α 越小，参与计算的分位点范围越窄。 |
| 动作掩码 | 根据道路边界、车辆净距和碰撞时间（TTC）限制可选动作。训练时若启用掩码，经验回放保存实际执行的动作和下一状态的掩码，计算 TD 目标时据此限制候选动作。 |
| 危险跟车 | 本车道前车的 TTC 小于 1.5 秒时记为危险帧。此项单独统计。 |
| 注意力编码器 | Ego-Attention 使用两个注意力头，每个头为 64 维。改变邻车的输入顺序不影响汇总后的表示。 |
| 主实验训练 | @@N_GROUPS@@ 个训练组各使用 3 个训练种子，共训练 @@N_RUNS@@ 次。每次训练 30,000 个环境步，更新参数 15,000 次。每批 64 条样本，折扣因子 $\gamma=0.90$，目标网络更新系数 $\rho=0.005$。 |
| PPO 补充实验 | 两种奖励各训练 3 个模型，每次 30,000 步。策略网络与价值网络各有两个 64 维隐藏层。 |
| 测试 | 主实验使用测试种子 20000–20099，共 @@N_SPECS@@ 种评估配置、@@N_EPISODES@@ 个回合。复测使用种子 30000–30099。 |
| 统计 | 按相同测试种子配对，进行 10,000 次 Bootstrap 重采样，计算 95% 置信区间。主实验共设 @@N_COMPARISONS@@ 组配对比较。 |

有限的观测范围可能导致策略漏检本车道的前车。默认奖励的归一化方式还会使速度和靠右奖励的取值范围随碰撞系数变化。因此，我们先检查观测和奖励设置，再比较不同风险偏好下的碰撞率与平均车速。

补充实验考察了随机减速车流中的碰撞率变化（H2），并比较了不同车流密度、混合车流训练以及训练和测试阶段启用动作掩码的影响。
""")

code(EMBED_SRC)

code(r"""
episodes = pj_csv("eval_episodes.csv")
summary = pj_csv("eval_summary.csv")
manifest = pj_csv("eval_manifest.csv")
paired = pj_csv("paired_bootstrap.csv")
rigor = pj_json("analysis/statistical_rigor.json")
verification = pj_json("final_verification.json")

overview = pd.DataFrame([
    ["测试回合数", len(episodes), "results/eval_episodes.csv"],
    ["评估配置数", len(manifest), "results/eval_manifest.csv"],
    ["独立训练次数", episodes.groupby(['group_id', 'train_seed']).ngroups, "12 组 × 3 个训练种子"],
    ["测试种子数", episodes.episode_seed.nunique(), "20000–20099"],
    ["配对比较组数", paired.comparison.nunique(), "results/paired_bootstrap.csv"],
    ["双向重采样次数", rigor['n_bootstrap'], f"随机种子 {rigor['seed']}"],
], columns=["项目", "数值", "来源"])
print("下表汇总主实验的数据。补充实验另见第 6 节。")
display(overview)

# 下列名称只用于显示，原表仍按实验标识和字段名索引。
scene_names = {"Sparse": "稀疏", "Nominal": "标准", "Dense": "拥挤",
               "Ultra-Dense": "超密", "Nominal-Stoch": "随机减速", "DR": "混合训练"}
comparison_names = {
    "E2_Nominal_alpha0p25_minus_alpha1": "标准车流，α=0.25 − α=1",
    "E2_Nominal_IQN_minus_DDQN": "标准车流，IQN − Double DQN",
    "E2_Stoch_alpha0p25_minus_alpha1": "随机减速车流，α=0.25 − α=1",
    "E2_Align_minus_ZeroRetrain": "训练与测试均降低 α − 仅测试时降低 α",
    "E4_Dense_TestOnly_minus_No": "仅测试时启用动作掩码 − 未启用",
    "E4_Dense_TrainTest_minus_TestOnly": "训练和测试均启用动作掩码 − 仅测试时启用",
    "E3_UltraDense_DR_minus_NominalTrain": "混合车流训练 − 标准车流训练",
    "E5_Dense_Attention_minus_MLP": "Ego-Attention − MLP",
}

def show_metrics(frame):
    names = {
        "eval_id": "评估配置", "crash_rate_pct_mean": "碰撞率（%）",
        "mean_speed_ms_mean": "平均车速（m/s）", "cumulative_return_mean": "平均累计回报",
        "full_survival_pct_mean": "无碰撞完成率（%）", "danger_ttc_pct_mean": "危险帧占比（%）",
        "shield_trigger_pct_mean": "动作掩码触发率（%）", "episode_length_mean": "平均回合长度（步）",
        "crash": "碰撞率（%）", "speed": "平均车速（m/s）", "invalid_lc": "无效换道指令占比（%）",
    }
    display(frame.rename(columns=names).round(2))
""")

code(r"""
groups = (episodes.groupby("group_id")
          .agg(算法=("algorithm", "first"), 编码器=("encoder", "first"),
               训练环境=("train_env", "first"), 训练种子数=("train_seed", "nunique"),
               评估配置数=("eval_id", "nunique"), 测试回合数=("episode_seed", "size"))
          .reset_index())
print(f"主实验共 {len(groups)} 个训练组，独立训练 {groups.训练种子数.sum()} 次，测试 {len(episodes):,} 个回合。")
display(groups.rename(columns={"group_id": "训练组"}).replace({"训练环境": scene_names}))
""")

md(r"""
上表按训练组汇总评估配置和测试回合数。评估标识 `eval_id` 包含训练组、测试车流、风险参数 `alpha_eval` 和动作掩码设置。例如，`T3_iqn__Dense__alpha1p0__test_only` 表示在拥挤车流中以 α = 1 评估 T3-iqn，仅在测试时启用动作掩码。全部 @@N_SPECS@@ 种配置见 `results/eval_manifest.csv`。
""")

md(r"""
## 2. 观测范围与奖励设置（E0、E1）

校准实验用 $K=10$ 的规则策略生成轨迹，再检查每次观测的前 $K$ 行是否包含本车道最近的前车。仅在同车道前方 60 米内有车时统计漏检率。先计算各回合的漏检帧占比，再对回合取平均。仿真器提供的真实车辆位置只用于核验。

![E0 不同观测容量下的前车漏检率](attachment:fig_e0_occlusion.png)

横轴表示车流密度，柱高表示平均漏检率，误差线表示标准误。在超密车流（Ultra-Dense）中，$K$ 从 5 增至 8 后，漏检率由 @@K5_OCCLUSION@@% 降至 @@K8_OCCLUSION@@%。考虑到漏检率和观测维度，主实验取 $K=8$。[E0 原图](report/figs/fig_e0_occlusion.png)
""", ("fig_e0_occlusion.png",))

md(r"""
![E1a 碰撞系数与速度、靠右奖励的取值范围](attachment:fig_e1a_reward_scaling.png)

图中两条曲线分别以本方案在碰撞系数为 −1 时的分差为 1。这里的分差指车辆在道路上行驶且未发生碰撞时，速度与靠右两项奖励之和的最大值与最小值之差。将碰撞系数由 −1 改为 −5 后，默认归一化奖励的绝对分差由 @@DEFAULT_AT_1@@ 减至 @@DEFAULT_AT_5@@，约为原来的 @@FRACTION_AT_5@@。四项奖励分别计分时，这一绝对分差保持为 @@REWARD_RANGE@@，相对值保持为 1。[E1a 原图](report/figs/fig_e1a_reward_scaling.png)
""", ("fig_e1a_reward_scaling.png",))

md(r"""
![E1b 四组惩罚系数下的碰撞率和平均车速](attachment:fig_e1b_pareto.png)

每个点对应一组碰撞与换道惩罚系数 `(c_crash, c_lc)`。横轴为平均车速，纵轴为碰撞率。比较系数时需同时考虑两项指标。[E1b 原图](report/figs/fig_e1b_pareto.png)
""", ("fig_e1b_pareto.png",))

code(r"""
e0 = pj_csv("e0_occlusion.csv")
e1a = pj_csv("e1a_reward_scaling.csv")
print("E0　前车漏检率（%）。各行表示车流密度，各列表示观测容量 K。")
rates = e0.pivot(index="density", columns="prefix_k", values="mean_front_occlusion_pct")
display(rates.rename(index=scene_names, columns=lambda k: f"K={k}")
        .rename_axis(index="车流密度", columns=None).round(2).reset_index())
print("E1a　不同碰撞系数下速度与靠右奖励的分差")
display(e1a.rename(columns={
    "collision_reward": "碰撞系数", "positive_max": "正奖励上限",
    "normalized_zero_speed_baseline": "两项均为零时的归一化奖励", "normalized_full_speed_baseline": "两项取满分时的归一化奖励",
    "normalized_absolute_range": "归一化分差", "speed_plus_lane_dynamic_range": "归一化分差保留比例",
    "compression_vs_crash_minus1": "分差压缩倍数", "decoupled_dynamic_range": "四项奖励分差",
    "decoupled_relative_range": "四项奖励分差保留比例",
}).round(4))

sweep_ids = ["T2_sweep_clc0__Nominal__alpha1p0__no", "T2_base__Nominal__alpha1p0__no",
             "T2_sweep_crash1__Nominal__alpha1p0__no", "T2_sweep_crash5__Nominal__alpha1p0__no"]
cols = ["eval_id", "crash_rate_pct_mean", "mean_speed_ms_mean", "cumulative_return_mean"]
print("E1b　四组碰撞与换道惩罚系数下的测试结果")
show_metrics(summary[summary.eval_id.isin(sweep_ids)][cols])
""")

md(r"""
### 2.1 奖励设置与驾驶行为（RQ1）

T1-norm 和 T2-base 均采用 Double DQN。每组用 3 个训练种子分别训练 30,000 步，再用相同的 100 个测试种子评估每个模型。T1-norm 使用 HighwayEnv 的归一化奖励，T2-base 对四项奖励分别计分。

| 配置 | 碰撞率 | 平均车速 | 无碰撞完成率 | 平均回合长度 |
|---|---|---|---|---|
| T1-norm（归一化奖励，collision_reward = −3） | @@RQ1_T1_CRASH@@% | @@RQ1_T1_SPEED@@ m/s | @@RQ1_T1_SURVIVAL@@% | @@RQ1_T1_LENGTH@@ 步 |
| T2-base（四项奖励，c_crash = 3.0） | @@RQ1_T2_CRASH@@% | @@RQ1_T2_SPEED@@ m/s | @@RQ1_T2_SURVIVAL@@% | @@RQ1_T2_LENGTH@@ 步 |

T1-norm 和 T2-base 各测试了 300 个回合，分别有 32 个和 283 个回合发生碰撞。按逐回合记录计算，T2-base 的碰撞率比 T1-norm 高 @@RQ1_CRASH_GAP@@ 个百分点，平均车速高 @@RQ1_SPEED_GAP@@ m/s。碰撞会使回合提前结束，因此归一化引入的常数项在不同回合中的累计值可能不同。两组的奖励权重和换道代价也有差异，现有结果无法单独识别归一化的影响。

在四组碰撞惩罚和换道代价的设置下，碰撞率为 @@RQ1_SWEEP_LO@@%–@@RQ1_SWEEP_HI@@%。在本次训练预算和参数范围内，即使提高碰撞惩罚，碰撞率仍然很高。

![RQ1 两种奖励设置下的表现及无效换道指令占比](attachment:fig_rq1_reward.png)

未启用动作掩码时，各配置的无效换道指令占比为 @@LC_NO_LO@@%–@@LC_NO_HI@@%。例如，本车已位于最右侧车道时，向右换道的指令不会改变目标车道，因而不产生换道代价。启用动作掩码后，该占比降至零。由于掩码直接排除了部分无效指令，这一结果不足以说明模型已学会判断换道时机。
""", ("fig_rq1_reward.png",))

code(r"""
rq1 = pj_json("analysis/rq1_reward_comparison.json")
lc = pj_json("analysis/invalid_lc_analysis.json")
print("RQ1　相同训练步数下 Double DQN 的两种奖励设置")
display(pd.DataFrame([
    ["T1-norm 归一化奖励", rq1["t1_norm"]["crash"], rq1["t1_norm"]["speed"], rq1["t1_norm"]["survival"], rq1["t1_norm"]["length"]],
    ["T2-base 四项奖励", rq1["t2_base"]["crash"], rq1["t2_base"]["speed"], rq1["t2_base"]["survival"], rq1["t2_base"]["length"]],
], columns=["配置", "碰撞率（%）", "平均车速（m/s）", "无碰撞完成率（%）", "平均回合长度（步）"]))
print("四项奖励中惩罚系数的取值及测试结果")
show_metrics(pd.DataFrame(rq1["sweep"])[["label", "crash", "speed", "invalid_lc"]].rename(columns={"label": "惩罚系数"}))
print("无效换道指令占比")
modes = {"no": "未启用", "test_only": "仅测试时启用", "train_test": "训练与测试均启用"}
behavior = pd.DataFrame(lc["rows"])
behavior["动作掩码"] = behavior["mode"].map(modes)
behavior["模型与车流"] = behavior.label.str.split(" · ").str[-1]
show_metrics(behavior[["动作掩码", "模型与车流", "invalid_lc", "crash", "speed"]])
""")

md(r"""
## 3. 不同风险偏好下的碰撞率与平均车速（E2）

设 $Z_\tau(s,a)$ 为 IQN 估计的状态 $s$、动作 $a$ 下回报分布的 $\tau$ 分位数。评估时将 $[0,\alpha]$ 等分为 32 段，取各段中点为分位点，对对应的回报估计值取平均。

$$\tau_k = \alpha\frac{k-0.5}{32},\qquad
\widehat Q_\alpha(s,a)=\frac{1}{32}\sum_{k=1}^{32} Z_{\tau_k}(s,a).$$

α = 1 时，$\widehat Q_\alpha$ 近似整个回报分布的均值。α = 0.25 时，它近似最低四分之一回报的均值。改变测试时的 α 无需重新训练。作为对照，T4-align 在训练阶段构造 TD 目标时，已按 α = 0.25 选择下一动作。

随机减速车流（Nominal-Stoch）中，仿真器每秒以 8% 的概率尝试将前方近车的目标速度下调 5 m/s，持续 1 秒。候选车辆位于本车前方，纵向距离小于 40 米，横向距离小于 8 米，可以位于其他车道。仿真器选取纵向距离最近的候选车辆。若没有候选车辆，则不作调整。目标速度的下限为零，实际车速由仿真器逐步更新。

![E2 风险参数与碰撞率、平均车速的关系](attachment:fig_e2_alpha.png)

图中两组模型分别在标准车流和随机减速车流中训练，并在各自的训练场景中测试。横轴为 α，左图显示碰撞率，右图显示平均车速。在本次测试的四个 α 取值上，随着 α 减小，两组模型的碰撞率和平均车速均逐次降低。[E2 原图](report/figs/fig_e2_alpha.png)
""", ("fig_e2_alpha.png",))

md(r"""
![训练曲线与模型选择](attachment:fig_training_curves.png)

每训练 3,000 步，在固定的 20 个验证种子上评估模型，保留平均累计回报最高的权重。部分训练曲线在训练结束时仍有波动。Double DQN 的碰撞率较高可能与训练步数有限有关，不能仅归因于算法差异。[训练曲线原图](report/figs/fig_training_curves.png)
""", ("fig_training_curves.png",))

code(r"""
cols = ["eval_id", "crash_rate_pct_mean", "mean_speed_ms_mean", "full_survival_pct_mean", "danger_ttc_pct_mean"]
alpha_ids = summary[summary.eval_id.str.startswith(("T3_iqn__Nominal", "T3_stoch_iqn__Nominal_Stoch"))
                    & summary.eval_id.str.endswith("__no")]["eval_id"]
scan = (summary[summary.eval_id.isin(alpha_ids)][cols]
        .merge(manifest[["eval_id", "group_id", "eval_env"]], on="eval_id", how="left")
        .assign(
                α=lambda d: d.eval_id.str.extract(r"alpha(\d+p\d+)__")[0].str.replace("p", "."))
        [["group_id", "eval_env", "α", "crash_rate_pct_mean", "mean_speed_ms_mean",
          "full_survival_pct_mean", "danger_ttc_pct_mean"]]
        .rename(columns={"group_id": "训练组", "eval_env": "测试车流"})
        .sort_values(["训练组", "测试车流", "α"]))
print("各训练组在不同 α 下的测试结果。所有配置均未启用动作掩码。")
show_metrics(scan.replace({"测试车流": scene_names}))

base_ids = ["T2_base__Nominal__alpha1p0__no", "T3_iqn__Nominal__alpha1p0__no",
            "T4_align__Nominal__alpha0p25__no", "T3_iqn__Nominal__alpha0p25__no"]
print("Double DQN、IQN 及不同阶段降低 α 的对照结果")
show_metrics(summary[summary.eval_id.isin(base_ids)][cols])
""")

md(r"""
两组模型在测试时均取 α = 0.25。T4-align 从训练阶段开始使用这一取值，T3-iqn 训练时使用 α = 1。前者的碰撞率比后者高 @@ALIGN_DIFF@@ 个百分点，配对差值的条件 95% 置信区间为 @@ALIGN_CI@@。改变训练阶段的动作选择还会改变探索所得的状态分布，因而两种设置的差异不能仅用测试时的风险偏好解释。
""")

md(r"""
## 4. 配对 Bootstrap 与条件置信区间

每组比较使用相同的 100 个测试种子。对每个测试种子，先在 3 个训练种子上取平均，再计算两种方法的差值。对这 100 个差值有放回地重采样 10,000 次，取重采样均值的第 2.5 和第 97.5 百分位数作为 95% 置信区间（CI）的端点。该区间以已经训练好的模型为条件。

![@@N_COMPARISONS@@ 组配对比较的 95% 置信区间](attachment:fig_paired_ci.png)

图中差值按左组减右组计算。若碰撞率之差为负，说明左组的样本碰撞率较低。若置信区间包含零，现有数据不足以确定差异方向。[配对比较原图](report/figs/fig_paired_ci.png)
""", ("fig_paired_ci.png",))

code(r"""
out = paired.copy()
out["区间包含零"] = out.ci_excludes_zero.map({True: "否", False: "是"})
out = out[["comparison", "metric", "mean_diff_left_minus_right", "ci95_low", "ci95_high",
           "区间包含零", "n_paired_episode_seeds", "n_bootstrap"]].round(2)
print(f"共 {paired.comparison.nunique()} 组比较，包含 {len(out)} 项指标差值。碰撞率之差以百分点计，平均车速之差以 m/s 计。")
display(out.replace({"comparison": comparison_names, "metric": {"crash_rate_pct": "碰撞率", "mean_speed_ms": "平均车速"}})
        .rename(columns={"comparison": "比较组", "metric": "指标", "mean_diff_left_minus_right": "均值差",
                         "ci95_low": "95% 区间下限", "ci95_high": "95% 区间上限",
                         "n_paired_episode_seeds": "配对测试种子数", "n_bootstrap": "重采样次数"}))
""")

md(r"""
## 5. 双向重采样与多重比较校正

第 4 节固定训练种子，只考虑测试种子的抽样波动。为同时考察训练和测试的变异，`scripts/analyze_statistical_rigor.py` 分别对训练种子和测试种子重采样。共重采样 10,000 次，随机种子为 20261202。对 8 组碰撞率比较的 $p$ 值使用 Holm 方法校正。

![不同训练种子对应的碰撞率](attachment:fig_seed_variability.png)

在图中列出的配置中，同一配置下不同训练种子的碰撞率极差最大为 @@MAX_SPREAD@@ 个百分点。条件置信区间未计入这一变异来源。[训练种子对照图](report/figs/fig_seed_variability.png)
""", ("fig_seed_variability.png",))

md(r"""
![条件置信区间与双向重采样置信区间](attachment:fig_twolevel_ci.png)

计入训练种子的变异后，多数组别的置信区间变宽。域随机化实验（E3）的双向重采样置信区间包含零。注意力机制实验（E5）的差异经 Holm 校正后未达到显著性水平。[两种区间的对照图](report/figs/fig_twolevel_ci.png)
""", ("fig_twolevel_ci.png",))

code(r"""
bs = pd.DataFrame(rigor["bootstrap"])
bs["条件 CI"] = bs.conditional_ci.apply(lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]")
bs["双向重采样 CI"] = bs.two_level_ci.apply(lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]")
bs["碰撞率比较"] = bs.comparison.map(comparison_names)
bs["校正后显著"] = bs.holm_reject_005.map({True: "是", False: "否"})
bs = bs.rename(columns={"holm_p": "校正后 p 值"})
print(f"在 0.05 的显著性水平下，{len(bs)} 组比较中有 {rigor['holm_reject_count']} 组经 Holm 校正后仍显著。")
display(bs[["碰撞率比较", "条件 CI", "双向重采样 CI", "校正后 p 值", "校正后显著"]])

seed_rows = []
for name, item in rigor["per_seed_crash_rate_pct"].items():
    seed_rows.append([name, *item["seeds"], item["spread"]])
print("按训练种子列出的碰撞率（%）及极差（百分点）")
display(pd.DataFrame(seed_rows, columns=["配置", "训练种子 0", "训练种子 1", "训练种子 2", "极差"]))
""")

md(r"""
### 统计结果的解释

- **风险偏好。** 在标准车流中，α = 0.25 与 α = 1 的碰撞率差值的双向重采样 95% 置信区间为 @@ALPHA_CI2@@ 个百分点。该比较及 IQN 与 Double DQN 的比较在 Holm 校正后均达到显著性水平。
- **域随机化（E3）。** 在超密车流中，混合车流训练组与标准车流训练组的碰撞率差值的条件置信区间为 @@DR_COND_CI@@，双向重采样置信区间为 @@DR_CI2@@，单位均为百分点。后一区间包含零，尚不能确定域随机化能否改善泛化表现。
- **动作掩码（E4）。** 在拥挤车流中，训练和测试均启用动作掩码的碰撞率为 @@SHIELD_TRAINTEST@@%，仅测试时启用的碰撞率为 @@SHIELD_TEST@@%，未启用的碰撞率为 @@SHIELD_NO@@%。车速、危险帧占比、掩码触发率与回合长度的差异只能说明相关性。第 5.4 节进一步考察车距阈值。
- **注意力机制（E5）。** 在拥挤车流中，Ego-Attention 和 MLP 的碰撞率分别为 @@ATTN@@% 和 @@MLP@@%。Holm 校正后 $p=@@ATTN_HOLM_P@@$。改变邻车输入顺序时，得分差异约为 $10^{-6}$。排列不变性的数值检验不能证明注意力机制提高了驾驶性能。

由于碰撞会提前终止回合，对每步奖励作仿射变换时，常数项可能产生与回合长度有关的额外奖励。逐步按 CVaR 选择动作也不等价于求解嵌套风险度量的 Bellman 方程。每组仅有 3 个独立训练种子，双向重采样置信区间仍可能偏窄。相关讨论见项目报告第 6 章“统计推断与补充实验”。
""")

md(r"""
### 5.1 交叉设计、双侧检验与 Holm 校正

训练种子和测试种子构成交叉设计。设 $D_{ij}$ 为训练种子 $i$、测试种子 $j$ 下两种方法的指标差值。每组比较得到一个 $3\times100$ 的矩阵。对行与列分别有放回地抽样，各行共用同一组抽取的列，以保留模型之间的测试种子配对关系。

设 $B$ 为重采样次数，$n_{\ge 0}$ 和 $n_{\le 0}$ 分别为重采样均值非负和非正的次数。双侧 $p$ 值采用加一校正，并限制在 1 以内。

$$p=\min\left\{1,\frac{2\left(\min\{n_{\ge 0},n_{\le 0}\}+1\right)}{B+1}\right\}.$$

Holm 校正将原始 $p$ 值从小到大排列，依次乘以剩余假设的个数，再取截至各项的累积最大值。主分析为各组比较独立抽取索引。敏感性分析改为所有比较共用一组索引，随机种子为 @@SHARED_SEED@@。两种方案的区间端点最大相差 @@MAX_SHIFT@@ 个百分点，结论一致。
""")

code(r"""
sens = rigor["shared_index_sensitivity"]
rows = []
for b, s in zip(rigor["bootstrap"], sens["rows"]):
    rows.append([comparison_names[b["comparison"]], f"[{b['two_level_ci'][0]}, {b['two_level_ci'][1]}]",
                 f"[{s['shared_ci'][0]}, {s['shared_ci'][1]}]", b["holm_p"]])
print(f"共享索引的随机种子为 {sens['seed']}。两种方案的置信区间端点最大相差 {sens['max_endpoint_shift_pp']} 个百分点。")
display(pd.DataFrame(rows, columns=["比较组", "独立索引的双向重采样 CI", "共享索引的双向重采样 CI", "原分析校正后的 p 值"]))
""")

md(r"""
### 5.2 风险参数与随机减速车流的交互效应（H2）

设 $p_\alpha$ 为给定 α 时的碰撞率，$\Delta=p_{0.25}-p_1$ 为降低 α 后的碰撞率变化量。用两种车流中变化量的差值衡量交互效应。

$$\theta=\Delta_{\rm Stoch}-\Delta_{\rm Nominal}.$$

**分别训练的比较。** 在两种车流中分别训练模型，再在各自的训练场景中测试。随机减速组和标准组在 α = 1 时的碰撞率分别为 @@BASE_STOCH@@% 和 @@BASE_NOM@@%。α 降至 0.25 后，两组碰撞率的相对变化分别为 @@REL_STOCH@@% 和 @@REL_NOM@@%。交互效应的估计值为 @@THETA@@ 个百分点，双向重采样的 95% 置信区间为 @@THETA_CI@@，双侧 $p=@@THETA_P@@$。

![分别训练时两种车流中碰撞率变化量之差的 Bootstrap 分布](attachment:fig_interaction.png)

**固定权重的比较。** 下方第二张表的每一行固定一个训练组，在两种车流中分别按两种 α 测试，每种组合测试 300 个回合。@@FIXED_EFFECT@@。第一项比较同时改变了训练车流、模型权重和测试车流，仅凭分别训练的结果，无法判断在随机减速车流中降低 α 能否使碰撞率下降得更多。
""", ("fig_interaction.png",))

code(r"""
review = pj_json("analysis/review_round3.json")
i = review["interaction"]
tab = pd.DataFrame([
    ["标准车流", i["nominal_effect_pp"], i["nominal_baseline_crash_pct"], i["nominal_relative_reduction_pct"]],
    ["随机减速车流", i["stoch_effect_pp"], i["stoch_baseline_crash_pct"], i["stoch_relative_reduction_pct"]],
], columns=["训练和测试车流", "Δ（百分点）", "α=1 时的碰撞率（%）", "相对变化（%）"])
print(f"分别训练时，交互效应为 {i['point_estimate_pp']} 个百分点，95% 置信区间为 {i['ci95']}，双侧 p = {i['p_two_sided']}。")
display(tab)

fixed = pj_csv("controls/fixed_model_interaction.csv").set_index("group_id")
assert fixed.index.is_unique and set(fixed.index) == {"T3-iqn", "T3-stoch-iqn"}
rows = []
for model, r in fixed.iterrows():
    data = episodes[(episodes.group_id == model) & (episodes.shield_mode == "no")]
    counts = data.groupby(["eval_env", "alpha_eval"]).crashed.sum()
    a, b, c, d = [int(counts[env, alpha]) for env in ("Nominal", "Nominal-Stoch") for alpha in (1, 0.25)]
    assert (a, b, c, d) == (r.nominal_mean_crashes, r.nominal_tail_crashes, r.brake_mean_crashes, r.brake_tail_crashes)
    assert abs((b - a) / 3 - r.nominal_delta_pp) < 0.01
    assert abs((d - c) / 3 - r.brake_delta_pp) < 0.01
    assert abs((d - c - b + a) / 3 - r.interaction_pp) < 0.01
    assert r.ci_low_pp <= r.interaction_pp <= r.ci_high_pp
    rows.append([model, f"{a} → {b}", r.nominal_delta_pp, f"{c} → {d}", r.brake_delta_pp,
                 r.interaction_pp, f"[{r.ci_low_pp:.2f}, {r.ci_high_pp:.2f}]"])
print("固定权重后，箭头两侧依次列出 α=1 和 α=0.25 时的碰撞回合数。变化量以百分点计。")
display(pd.DataFrame(rows, columns=["训练组", "标准车流碰撞回合数", "标准 Δ", "随机减速车流碰撞回合数", "随机减速 Δ", "交互效应 θ", "θ 的 95% 置信区间"]).round(2))
""")

md(r"""
### 5.3 规则策略与行驶距离

E0 校准使用基于碰撞时间（TTC）的规则策略。其观测包含本车和最多 9 辆邻车（K=10），在标准车流中的碰撞率为 @@RULE_NOM@@%。IQN 观测本车和最多 7 辆邻车（K=8），在 α = 1 时的碰撞率为 @@IQN_A1@@%。由于两者的观测范围不同，下图仅供参考。两种策略均使用 K=8 的结果见第 6.1 节。

设 $\bar v$ 为一个回合内的平均车速，$T$ 为该回合的决策步数，$f_{\rm policy}$ 为决策频率。该回合的行驶距离估计为 $d=\bar v\,T/f_{\rm policy}$。将碰撞回合数除以估计的总行驶距离再乘以 100，可得每 100 米的碰撞次数。

在标准车流中，α 从 1 降至 0.25 后，IQN 的平均车速有所降低，但因碰撞而提前结束的回合也有所减少。平均每回合行驶距离由 @@DIST_A1_M@@ 米增至 @@DIST_A025_M@@ 米，每 100 米的碰撞次数由 @@DIST_A1_C@@ 降至 @@DIST_A025_C@@。

![E0 四种车流密度下的规则策略与 IQN，观测容量分别为 K=10 和 K=8](attachment:fig_rule_baseline.png)
""", ("fig_rule_baseline.png",))

code(r"""
print("E0 校准仅供参考。规则策略使用 K=10，IQN 使用 K=8 且 α=1。")
display(pd.DataFrame(review["rule_baseline"]).replace({"density": scene_names}).rename(columns={
    "density": "车流密度", "rule_crash_pct": "规则策略碰撞率（%）", "rule_speed_ms": "规则策略平均车速（m/s）",
    "learned_crash_pct": "IQN 碰撞率（%）", "learned_speed_ms": "IQN 平均车速（m/s）"}))
print("平均行驶距离与每 100 米的碰撞次数。行驶距离按决策频率估算。")
exposure = pd.DataFrame(review["exposure"])
exposure["测试车流"] = exposure.eval_id.str.split("__").str[1].str.replace("_", "-").map(scene_names)
exposure["策略"] = exposure.label.str.split(",").str[0]
display(exposure[["策略", "测试车流", "distance_m", "crash_rate_pct", "crashes_per_100m",
                  "full_survival_pct", "mean_speed_ms"]].rename(columns={
    "distance_m": "平均行驶距离（米）", "crash_rate_pct": "碰撞率（%）", "crashes_per_100m": "每 100 米碰撞次数",
    "full_survival_pct": "无碰撞完成率（%）", "mean_speed_ms": "平均车速（m/s）"}))
""")

SHIELD_JSON = RESULTS / "analysis/shield_mechanism.json"
SHIELD_FIG = FIGS / "fig_shield_mechanism.png"
if SHIELD_JSON.exists() and SHIELD_FIG.exists():
    md(r"""
### 5.4 动作掩码的车距阈值与碰撞率

**按平均车速分组。** 在拥挤车流（Dense）中，分别考察未启用动作掩码、仅在测试时启用、训练和测试均启用这三种设置。按回合平均车速分组后，比较各组的碰撞率和平均回合长度。危险帧占比以每回合实际经历的决策步数为分母。为考察回合长度的影响，另用组内平均危险帧占比与平均回合长度的乘积近似估计每回合的危险帧数。

![按平均车速分组的结果与车距阈值实验](attachment:fig_shield_mechanism.png)

在平均车速超过 24 m/s 的组别中，三种设置的碰撞率均接近 100%。训练和测试均启用动作掩码时，大多数回合落在这一速度范围内。平均车速取决于策略及其运行结果，不能由这一分组比较推断车速对碰撞的因果效应。

**规则策略的阈值对照。** 对四种车流密度各取 30 个测试种子，比较固定阈值与随车速变化的阈值。前者要求换道时目标车道的前车净距大于 12 米，后者根据本车车速和接近前车的速度提高阈值。每种车流下，两种阈值对应的规则策略碰撞率相同。

**固定模型的阈值对照。** 固定训练种子 0 对应的 T6-shield 权重，仅在测试时将固定阈值改为随车速变化的阈值。在拥挤车流中，每种设置使用相同的 40 个测试种子。碰撞率由 97.5% 降至 70.0%，下降 27.5 个百分点。平均回合长度由 10.55 步增至 19.3 步，动作掩码触发率由 52.26% 升至 62.37%。该实验只涉及一个模型，未纳入主实验的配对 Bootstrap 分析。

**重新训练的对照。** 在训练探索、TD 目标计算和测试三个阶段均采用随车速变化的阈值。两组实验各用 3 个训练种子重新训练，每个模型在拥挤车流中使用相同的 100 个测试种子，与固定阈值组配对。表中差值为重新训练组的碰撞率减去固定阈值组的碰撞率，区间按双向重采样计算。

| 每次训练的环境步数 | 训练种子 0、1、2 的碰撞率 | 差值（百分点） | 95% 置信区间（百分点） | 双侧 $p$ 值 |
|---|---|---|---|---|
| 30,000（固定阈值） | 99%、100%、100% | — | — | — |
| 6,000（随车速变化） | 68%、70%、73% | −29.33 | [−38.33, −20.67] | 0.0002 |
| 30,000（随车速变化） | 72%、69%、68% | @@FULL_DIFF@@ | @@FULL_CI@@ | @@FULL_P@@ |

6,000 步实验的训练预算小于固定阈值组，仅作探索性比较。两组均训练 30,000 步、更新参数 15,000 次时，平均车速由约 27.2 降至 25.3 m/s，碰撞率差值与 6,000 步实验相近。

![训练 30,000 步后的车距阈值对照](attachment:fig_speedaware_retrain_full.png)

采用随车速变化的阈值后，三个训练种子的碰撞率仍为 68%–72%，均高于仅在测试时启用动作掩码的 @@SHIELD_TEST@@%。车距阈值只能解释部分差异。两项重新训练的比较均未作多重比较校正，结果限于拥挤车流及相应的训练预算。
""", ("fig_shield_mechanism.png", "fig_speedaware_retrain_full.png"))

    code(r"""
shield = pj_json("analysis/shield_mechanism.json")
print("拥挤车流中不同动作掩码设置下的结果，按回合平均车速分组。")
by_speed = pd.DataFrame(shield["stratified"])
by_speed["mode"] = by_speed["mode"].map({"Test-Only": "仅测试时启用", "Train+Test": "训练与测试均启用"}).fillna("未启用")
by_speed["speed_bin"] = by_speed.speed_bin.map({"<20": "≤20", "20-24": "(20, 24]", "24-28": "(24, 28]", ">=28": ">28"})
headers = {
    "mode": "动作掩码", "speed_bin": "平均车速区间（m/s）", "n": "回合数", "crash_pct": "碰撞率（%）",
    "length": "平均回合长度（步）", "danger_pct": "危险帧占比（%）", "danger_frames_abs": "估计危险帧数",
    "trigger_pct": "触发率（%）", "density": "车流密度", "rule": "车距阈值", "speed_ms": "平均车速（m/s）",
}
display(by_speed.rename(columns=headers))
thresholds = {"fixed": "固定", "speed_aware": "随车速变化", "speed-aware": "随车速变化"}
print("规则策略在两种车距阈值下的表现（探索性实验）")
display(pd.DataFrame(shield["rule_experiment"]).replace({"density": scene_names, "rule": thresholds}).rename(columns=headers))
infer = pj_json("analysis/shield_inference_threshold.json")
print("固定 T6-shield 权重，仅改变测试时的车距阈值。")
display(pd.DataFrame(infer["summary"]).replace({"rule": thresholds}).rename(columns=headers))

def show_retraining(result):
    print(f"使用随车速变化的阈值重新训练，每个训练种子对应 {result['total_timesteps_per_run']:,} 个环境步。")
    display(pd.DataFrame(result["per_seed"]).rename(columns={
        "train_seed": "训练种子", "fixed_crash_pct": "固定阈值碰撞率（%）",
        "speed_aware_crash_pct": "重新训练后碰撞率（%）", "fixed_speed_ms": "固定阈值平均车速（m/s）",
        "speed_aware_speed_ms": "重新训练后平均车速（m/s）"}))
    print(f"碰撞率之差为 {result['point_estimate_pp']} 个百分点，双向重采样的 95% 置信区间为 {result['ci95']}，双侧 p = {result['p_two_sided']}。")

retrain = pj_json("speedaware_retrain.json")
show_retraining(retrain)
full = pj_json("speedaware_retrain_full.json")
show_retraining(full)
print("按平均车速分组只能反映相关性。危险帧数根据组内平均危险帧占比和平均回合长度估算。")
""")

md(r"""
## 6. 车流密度、动作掩码与注意力机制（E3–E5）及补充实验

![E3 不同车流密度下的碰撞率](attachment:fig_e3_density.png)

对于在标准车流（Nominal）中训练的策略，稀疏车流（Sparse）中的碰撞率低于标准车流，拥挤车流（Dense）和超密车流（Ultra-Dense）中的碰撞率均较高。在超密车流中，标准车流训练组和域随机化训练组的碰撞率分别为 @@NOMINAL_ULTRA@@% 和 @@DR_ULTRA@@%。第 5 节的双向重采样置信区间包含零，尚不能确定这一差异的方向。[E3 原图](report/figs/fig_e3_density.png)
""", ("fig_e3_density.png",))

md(r"""
![E4 四种动作掩码设置下的碰撞率、平均车速和掩码触发率](attachment:fig_e4_shield.png)

前两组的 IQN 在训练时均未使用动作掩码，测试时分别关闭和启用掩码。后两组在训练时均使用掩码，测试时分别启用和关闭掩码。在拥挤车流的 300 个测试回合中，后两组分别有 299 个和 300 个回合发生碰撞。相关的车速与阈值实验见第 5.4 节。[E4 原图](report/figs/fig_e4_shield.png)
""", ("fig_e4_shield.png",))

md(r"""
![E5 同一决策时刻两个注意力头的权重分布](attachment:fig_e5_attention.png)

图中两行分别表示两个注意力头，八列依次对应本车和按距离排列的七辆邻车。将邻车重新排序后，动作得分的最大绝对变化约为 $10^{-6}$。下表另列了模型间的比较。在拥挤车流中，注意力模型的碰撞率低于多层感知机（MLP），经 Holm 校正后差异未达到显著性水平。[E5 原图](report/figs/fig_e5_attention.png)
""", ("fig_e5_attention.png",))

code(r"""
cols = ["eval_id", "crash_rate_pct_mean", "mean_speed_ms_mean", "danger_ttc_pct_mean",
        "shield_trigger_pct_mean", "episode_length_mean"]
e3 = ["T3_iqn__Ultra_Dense__alpha1p0__no", "T5_dr__Ultra_Dense__alpha1p0__no",
      "T7_attn__Ultra_Dense__alpha1p0__no"]
e4 = ["T3_iqn__Dense__alpha1p0__no", "T3_iqn__Dense__alpha1p0__test_only",
      "T6_shield__Dense__alpha1p0__train_test", "T6_shield__Dense__alpha1p0__no"]
e5 = ["T3_iqn__Dense__alpha1p0__no", "T7_attn__Dense__alpha1p0__no"]
for title, ids in [("E3　超密车流中三种训练配置的表现", e3),
                   ("E4　拥挤车流中四种动作掩码设置的比较", e4),
                   ("E5　拥挤车流中 MLP 与 Ego-Attention 的比较", e5)]:
    print(title)
    show_metrics(summary.set_index("eval_id").loc[ids].reset_index()[cols])
""")

md(r"""
### 6.1 相同观测条件下的规则策略与 IQN

规则策略和 IQN 的观测均包含本车及最多 7 辆邻车（K=8）。规则策略无需训练，对每种车流的 100 个测试种子各运行一次。IQN 使用标准车流中训练的 3 个 T3-iqn 模型，每种测试配置共 300 个回合。随机减速车流的测试也沿用这组模型，因而可与第 5.2 节分别训练的结果区分。

补充实验沿用测试种子 20000–20099。规则策略增加 500 个回合，IQN 增加 5 种评估配置，共 1,500 个回合。主实验的 @@N_EPISODES@@ 条记录保持不变。以下各表中碰撞率的单位为 %，平均车速的单位为 m/s。补充实验未纳入主实验的 Holm 校正。
""")

code(r"""
rules = pj_csv("controls/matched_rule_episodes.csv")
transfer = pj_csv("controls/risk_transfer_episodes.csv")
main_iqn = episodes[episodes.group_id == "T3-iqn"]
models = (main_iqn[["train_seed", "checkpoint_step"]].drop_duplicates()
          .set_index("train_seed").checkpoint_step)
assert models.index.is_unique and set(models.index) == {0, 1, 2}
old_seeds = range(20000, 20100)
scenes = {key: scene_names[key] for key in ("Sparse", "Nominal", "Dense", "Ultra-Dense", "Nominal-Stoch")}

def check_runs(df, seeds, scenarios, learned):
    # 检查每种训练种子与测试种子的组合是否恰好出现一次。
    assert df.crashed.isin([0, 1]).all() and df.mean_speed_ms.notna().all()
    assert len(df) == len(scenarios) * len(seeds) * (3 if learned else 1)
    if learned:
        assert df.group_id.eq("T3-iqn").all() and df.train_env.eq("Nominal").all()
        assert df.alpha_train.eq(1).all()
        assert df.checkpoint_step.eq(df.train_seed.map(models)).all()
        indices = ["eval_env", "alpha_eval", "shield_mode"]
        expected = [(t, e) for t in range(3) for e in seeds]
        assert set(df[indices].itertuples(index=False, name=None)) == set(scenarios)
        for _, group in df.groupby(indices):
            assert sorted(zip(group.train_seed, group.episode_seed)) == expected
    else:
        assert df.k.eq(8).all() and set(df.scenario) == set(scenarios)
        for _, group in df.groupby("scenario"):
            assert sorted(group.episode_seed) == list(seeds)

check_runs(rules, old_seeds, scenes, False)
check_runs(transfer, old_seeds, [(e, 0.25, "no") for e in ("Sparse", "Dense", "Ultra-Dense")]
           + [(e, 0.25, "test_only") for e in ("Nominal", "Dense")], True)
iqn = pd.concat([main_iqn[main_iqn.alpha_eval.isin([1, 0.25])], transfer], ignore_index=True)
check_runs(iqn, old_seeds, [(e, a, mode) for e in scenes for a in (1, 0.25)
           for mode in (("no", "test_only") if e in ("Nominal", "Dense") else ("no",))], True)

def stats(df):
    return [100 * df.crashed.mean(), df.mean_speed_ms.mean()]

policies = {key: stats(df) for key, df in iqn.groupby(["eval_env", "alpha_eval", "shield_mode"])}
rows = []
for env, name in scenes.items():
    rule = stats(rules[rules.scenario == env])
    mean, tail = [policies[env, a, "no"] for a in (1, 0.25)]
    rows.append([name, *rule, *mean, *tail, tail[0] - mean[0]])
print("IQN 未启用动作掩码。最后一列为 α=0.25 时的碰撞率减去 α=1 时的碰撞率。")
display(pd.DataFrame(rows, columns=["测试车流", "规则策略碰撞率", "规则策略平均车速", "α=1 碰撞率", "α=1 平均车速",
                                  "α=0.25 碰撞率", "α=0.25 平均车速", "差值（百分点）"]).round(2))
""")

code(r"""
print("每行固定模型权重和 α。差值为测试时启用动作掩码的指标值减去未启用时的指标值。")
rows = []
for env in ("Nominal", "Dense"):
    for alpha in (1, 0.25):
        raw, masked = [policies[env, alpha, mode] for mode in ("no", "test_only")]
        rows.append([scenes[env], alpha, *raw, *masked, masked[0] - raw[0], masked[1] - raw[1]])
display(pd.DataFrame(rows, columns=["测试车流", "α", "未启用时碰撞率", "未启用时平均车速", "启用后碰撞率", "启用后平均车速",
                                  "碰撞率差（百分点）", "平均车速差（m/s）"]).round(2))
""")

md(r"""
### 6.2 初始种子重合与复测

原实验中，每个模型的 8 个并行环境首次重置时使用连续的环境种子。训练种子 2 对应的初始环境种子 20001–20008 与原测试种子重合，训练种子 1 对应的初始环境种子 10001–10008 与原验证种子重合。在相同配置下，种子相同可能产生相同的初始路况，后续的动作和轨迹仍可不同。

下表仅列出标准车流的结果。为避免重复计数，三组样本分别统计。

1. **原测试。** 使用全部 100 个原测试种子。
2. **剔除重合种子。** 从各策略的原记录中统一剔除 20001–20008，保留 92 个测试种子。这是原样本的敏感性分析。
3. **新种子复测。** 固定原先选定的模型权重，使用测试种子 30000–30099。IQN 共测试 600 个回合，规则策略测试 100 个回合。新种子与首批训练环境种子、原验证种子和原测试种子均不重合。

**复测无法消除原验证种子重合对模型选择的潜在影响。** 在新种子上，IQN 在 α = 1 和 α = 0.25 时的碰撞回合数分别为 @@HOLDOUT_MEAN@@/300 和 @@HOLDOUT_TAIL@@/300。K=8 的规则策略为 @@HOLDOUT_RULE@@/100。
""")

code(r"""
fresh = pj_csv("controls/holdout_episodes.csv")
fresh_rule = pj_csv("controls/holdout_rule.csv")
new_seeds = range(30000, 30100)
check_runs(fresh, new_seeds, [("Nominal", a, "no") for a in (1, 0.25)], True)
check_runs(fresh_rule, new_seeds, ["Nominal"], False)

original = main_iqn[(main_iqn.eval_env == "Nominal") & (main_iqn.shield_mode == "no")
                    & main_iqn.alpha_eval.isin([1, 0.25])]
original_rule = rules[rules.scenario == "Nominal"]
def exclude_overlap(df):
    return df[~df.episode_seed.between(20001, 20008)]

rows, pairs = [], []
for label, data, rule in [
    ("原测试", original, original_rule),
    ("剔除重合种子", exclude_overlap(original), exclude_overlap(original_rule)),
    ("新种子复测", fresh, fresh_rule),
]:
    for name, sample in [("TTC 规则策略", rule), ("IQN α=1", data[data.alpha_eval == 1]),
                         ("IQN α=0.25", data[data.alpha_eval == 0.25])]:
        rows.append([label, name, len(sample), int(sample.crashed.sum()), *stats(sample)])
    outcomes = data.pivot(index=["train_seed", "episode_seed"], columns="alpha_eval", values="crashed")
    change = outcomes[0.25] - outcomes[1.0]
    pairs.append([label, len(change), int((change < 0).sum()), int((change > 0).sum()), 100 * change.mean()])
display(pd.DataFrame(rows, columns=["样本", "策略", "回合数", "碰撞回合数", "碰撞率（%）", "平均车速（m/s）"]).round(2))
print("按训练种子和测试种子配对。箭头表示 α 从 1 降至 0.25 后的结果变化，最后一列为调整后的碰撞率减去原碰撞率。")
display(pd.DataFrame(pairs, columns=["样本", "配对数", "碰撞 → 无碰撞", "无碰撞 → 碰撞", "碰撞率差（百分点）"]).round(2))
""")

md(r"""
### 6.3 风险偏好与动作掩码组合实验的复测

在标准车流的原测试中，α = 0.25 且测试时启用动作掩码的策略没有发生碰撞。为复核这一结果，我们沿用第 6.2 节的 100 个新测试种子，分别在 α = 1 和 α = 0.25 下启用动作掩码，各增加 300 个测试回合。四种设置均使用同一组模型。

原测试中该组合的碰撞回合数为 0/300，复测中为 2/300。有限样本中没有观测到碰撞，不能据此推断碰撞概率为零。
""")

code(r"""
fresh_mask = pj_csv("controls/holdout_mask_episodes.csv")
check_runs(fresh_mask, new_seeds, [("Nominal", a, "test_only") for a in (1, 0.25)], True)
repeated = pd.concat([fresh, fresh_mask], ignore_index=True)
matrix_rows = []
for name, frame in [("拥挤", iqn[iqn.eval_env == "Dense"]),
                    ("标准", iqn[iqn.eval_env == "Nominal"]), ("标准复测", repeated)]:
    for alpha in (1, 0.25):
        group = frame[frame.alpha_eval == alpha]
        hits = group.pivot(index=["train_seed", "episode_seed"], columns="shield_mode", values="crashed")
        assert hits.shape == (300, 2) and not hits.isna().any().any()
        speeds = group.groupby("shield_mode").mean_speed_ms.mean()
        change = hits["test_only"] - hits["no"]
        matrix_rows.append([name, alpha, int(hits["no"].sum()), int(hits["test_only"].sum()),
                            int((change < 0).sum()), int((change > 0).sum()),
                            100 * change.mean(), speeds["no"], speeds["test_only"]])
print("每种配置测试 300 个回合。差值为测试时启用动作掩码的碰撞率减去未启用时的碰撞率。")
print("箭头表示启用动作掩码前后的结果变化。平均车速的单位为 m/s。")
display(pd.DataFrame(matrix_rows, columns=["测试车流", "α", "未启用时碰撞回合数", "启用后碰撞回合数", "碰撞 → 无碰撞",
                                          "无碰撞 → 碰撞", "差值（百分点）", "未启用时平均车速", "启用后平均车速"]).round(2))
""")

md(r"""
### 6.4 配对回合中首次选择不同动作的时刻

课堂演示第 17 页“不同风险偏好下的碰撞率”中，左右两图位置相同的点使用同一份模型权重和同一个测试种子。我们重新仿真原测试和复测的各 300 对回合，核对碰撞结果、回合长度、平均车速和累计回报。这一过程只补充原有记录的决策细节，未增加样本数。

下表列出两种设置首次选择不同动作的步数及回合结果。对于训练种子 0、测试种子 20002，降低 α 后未再发生碰撞。对于训练种子 1、测试种子 20016，原回合没有碰撞，降低 α 后在第 9 秒发生碰撞。第三行列出测试种子 30003 的复测结果。可修改 `examples` 查询其他配对回合。

从首次选择不同动作起，车辆的位置和速度可能发生变化，后续观测也随之改变。因此，不能仅根据首次不同的指令解释最终的碰撞结果。
""")

code(r"""
keys = ["train_seed", "episode_seed", "checkpoint_step"]
first = pj_csv("controls/first_decisions.csv").set_index(keys).sort_index()
assert len(first) == 600 and first.index.is_unique
both_runs = pd.concat([original, fresh], ignore_index=True)
for alpha, suffix in ((1., "mean"), (0.25, "tail")):
    same_alpha = both_runs[both_runs.alpha_eval == alpha].set_index(keys).sort_index()
    assert first.index.equals(same_alpha.index)
    assert (first.step <= same_alpha.episode_length).all()
    first["result_" + suffix] = [
        f"第 {int(t)} 秒发生碰撞" if c else f"{int(t)} 秒内未发生碰撞"
        for t, c in zip(same_alpha.episode_length, same_alpha.crashed)
    ]

name = {-1:"全程相同", 0:"向左换道", 1:"保持", 2:"向右换道", 3:"加速", 4:"减速"}
first = first.reset_index().set_index(["train_seed", "episode_seed"])
examples = [(0, 20002), (1, 20016), (0, 30003)]
view = first.loc[examples].reset_index()
display(pd.DataFrame({
    "训练种子": view.train_seed, "测试种子": view.episode_seed, "首次选择不同动作的步数": view.step,
    "α=1 的指令": view.mean_action.map(name), "α=1 的结果": view.result_mean,
    "α=0.25 的指令": view.tail_action.map(name), "α=0.25 的结果": view.result_tail,
}))
for label, lower in (("原测试", 20000), ("新种子复测", 30000)):
    steps = first.step[first.index.get_level_values("episode_seed").isin(range(lower, lower + 100))]
    assert len(steps) == 300
    print(f"{label}的 {len(steps)} 对回合中，有 {int((steps == 1).sum())} 对在第 1 步选择了不同的动作。")
""")

md(r"""
### 6.5 直接学习动作概率的 PPO

PPO 的策略网络给出五个动作的概率，价值网络估计当前状态的期望回报。每次训练采集 30,000 个环境步，与 Double DQN 和 IQN 相同。PPO 每批采集 500 步，分为 5 个小批量，重复更新 10 轮，每个模型共做 3,000 次梯度更新。

在分项奖励组训练初期，三个模型在验证时经常连续加速。为考察这种行为与奖励函数的关系，我们另用仿真器的归一化奖励训练了三次。两种奖励的数值尺度不同，每个模型只在本组内比较验证回报。每隔 3,000 步按最大动作概率验证一次，用 20 个验证回合的平均累计奖励选模。相同得分取较早的一次。下表直接从验证回合复算。
""")

code(r"""
selection_rows = []
selected_ppo = {}
for path, label in [("ppo", "分项奖励"), ("ppo_norm", "归一化奖励")]:
    val = pj_csv(path + "/validation.csv")
    assert len(val) == 600 and set(val.split) == {"validation"}
    assert not val.duplicated(["train_seed","checkpoint_step","episode_seed"]).any()
    manifest_ppo = {r["seed"]: r for r in pj_json(path + "/checkpoint_manifest.json")}
    for seed in range(3):
        block = val[val.train_seed == seed].groupby("checkpoint_step")
        assert all(sorted(g.episode_seed) == list(range(10000, 10020)) for _, g in block)
        rewards = block.cumulative_return.mean()
        assert list(rewards.index) == list(range(3000, 30001, 3000))
        step = int(rewards.idxmax())
        assert step == manifest_ppo[seed]["best_step"]
        selected_ppo[path, seed] = step
        selection_rows.append([label, seed, step, rewards.loc[step], rewards.loc[30000]])
display(pd.DataFrame(selection_rows, columns=["奖励", "训练种子", "选定步数", "选定时的平均回报", "第 30000 步的平均回报"]).round(3))
""")

md(r"""
每种奖励下都选择概率最大的动作。分项奖励组另用同一组权重，按策略给出的概率采样动作。下面的每一项都用 300 个测试回合计算。改变动作选择方式后，后续观测也会变化，因此不能将测试时的动作频率直接当作同一观测下的策略概率。
""")

code(r"""
reward_points, ppo_data = [], {}
reward_table = pj_csv("ppo/reward_comparison.csv")
for split, batch in [("test", "原测试"), ("holdout", "复测")]:
    for path, reward, policy in [("ppo_norm","归一化奖励","mode"), ("ppo","分项奖励","mode"), ("ppo","分项奖励","sample")]:
        filename = "/sampled_episodes.csv" if policy == "sample" else "/episodes.csv"
        all_rows = pj_csv(path + filename)
        group = all_rows[all_rows.split == split]
        ppo_data[path, split, policy] = group
        assert len(group) == 300 and group.policy.eq(policy).all()
        assert group.checkpoint_step.eq(group.train_seed.map({s:selected_ppo[path,s] for s in range(3)})).all()
        assert group[[f"action_{i}_count" for i in range(5)]].sum(axis=1).eq(group.episode_length).all()
        match = reward_table[(reward_table.split == split) & (reward_table.algorithm == "ppo") &
                             (reward_table.policy == policy) &
                             (reward_table.reward == ("source" if path == "ppo_norm" else "decoupled"))].iloc[0]
        assert group.crashed.sum() == match.crashes
        assert abs(group.mean_speed_ms.mean() - match.mean_speed_ms) < 1e-9
        reward_points.append([batch, reward, "按概率采样" if policy=="sample" else "最大概率",
                              int(group.crashed.sum()), group.crashed.mean()*100, group.mean_speed_ms.mean(),
                              group.episode_length.mean()])
display(pd.DataFrame(reward_points, columns=["样本","奖励","动作选择","碰撞回合数","碰撞率（%）","均速（m/s）","时长（s）"]).round(2))
examples = pj_json("ppo/action_example.json")
first_actions = []
for split, batch, seed in [("test","原测试",20000), ("holdout","复测",30000)]:
    example = examples[split]
    probs = example["probabilities"]
    assert example["train_seed"] == 1 and example["episode_seed"] == seed
    assert probs.index(max(probs)) == example["mode_actions"][0] == 3 and max(probs) < .5
    for method in ("mode","sample"):
        group = ppo_data["ppo",split,method]
        row = group[(group.train_seed==1) & (group.episode_seed==seed)].iloc[0]
        assert [int(x) for x in row.action_sequence.split()] == example[method+"_actions"]
    first_actions.append([batch,seed,*[100*p for p in probs]])
print("分项奖励，训练种子 1。两批测试的首个回合在第一步的动作概率（%）。")
display(pd.DataFrame(first_actions,columns=["样本","测试种子",*example["action_names"]]).round(2))
print("两个回合中，加速的概率都小于一半，仍高于其余四个动作各自的概率。")
action_frequencies = []
for (folder, split, method), part in ppo_data.items():
    counts = part[[f"action_{i}_count" for i in range(5)]].sum().astype(int)
    assert counts.sum() == part.episode_length.sum()
    assert counts.iloc[0] + counts.iloc[2] == part.lc_commands.sum()
    action_frequencies.append(["复测" if split=="holdout" else "原测试",
        "归一化" if folder=="ppo_norm" else "分项","采样" if method=="sample" else "最大概率",
        *counts.tolist(), int(part.actual_lc.sum())])
print("换道指令可能没有改变目标车道。各动作的计数单位是次，最后一列按目标车道编号是否改变统计。")
display(pd.DataFrame(action_frequencies,columns=["样本","奖励","选动作",*example["action_names"],"目标车道变化"]))

effects = pj_csv("ppo/reward_effects.csv")
print("以下各行均为后一种设置减去前一种设置，差值和区间均以百分点计。")
labels = {"ddqn_decoupled_minus_source":"Double DQN，归一化改为分项奖励",
          "ppo_decoupled_minus_source":"PPO，归一化改为分项奖励",
          "ppo_sample_minus_mode":"PPO 选最大概率改为按概率采样"}
display(pd.DataFrame({"样本":effects.split.map({"test":"原测试","holdout":"复测"}),
                      "设置变化":effects.comparison.map(labels),
                      "碰撞率差":effects.crash_pp,"95% 下限":effects.crash_pp_low,
                      "95% 上限":effects.crash_pp_high}).round(2))
""")

md(r"""
按最大概率选动作时，分项奖励组只发出加速、减速两种指令。归一化奖励组在原测试中发出了 6,560 次向右换道指令，目标车道实际改变了 474 次。两组奖励权重、换道代价和归一化方式都有变化，不能把碰撞率差异单独归因于归一化。分项奖励组改用动作采样后，原测试和复测的碰撞率差均为正，两个区间都包含零。

### 6.6 只根据本车速度减速的对照

在 IQN 按全部回报均值决策时，加一条规则。当前纵向速度高于阈值，且模型打算保持或加速时，改为减速。换道和原有的减速动作照常执行。独立的校准集使用 40000–40099 这 100 个初始种子，校准不使用碰撞结果。

每个模型都以 $\alpha=0.25$ 时的均速 $v_*$ 为目标。候选设置包括不干预和三个阈值。三个模型的目标都落在 17.5 m/s 与 22.5 m/s 两个阈值对应的均速 $v_L,v_H$ 之间。每个回合开始时，以概率 $p=(v_*-v_L)/(v_H-v_L)$ 选择较高的阈值，选定后整场不变。
""")

code(r"""
calibration = pj_csv("tradeoff/calibration_episodes.csv")
saved_fits = pj_json("tradeoff/calibration.json")
assert len(calibration) == 1500 and set(calibration.episode_seed) == set(range(40000,40100))
speeds = calibration.pivot_table(index="train_seed",columns="condition",values="mean_speed_ms")
p_high = (speeds.target-speeds["brake_17.5"])/(speeds["brake_22.5"]-speeds["brake_17.5"])
for seed, p in p_high.items():
    row = saved_fits["fits"][str(seed)]
    assert (row["low"], row["high"]) == ("brake_17.5","brake_22.5")
    assert 0 <= p <= 1 and abs(p-row["weight_high"]) < 1e-10
display(speeds[["target","brake_17.5","brake_22.5","brake_27.5","unmodified"]].rename(
    columns={"target":"目标均速","unmodified":"不干预","brake_17.5":"阈值 17.5",
             "brake_22.5":"阈值 22.5","brake_27.5":"阈值 27.5"}
).assign(选高阈值的概率=p_high).rename_axis("训练种子").reset_index().round(4))
""")

md(r"""
对每个模型和初始车流都实际运行两个阈值，再按 $(1-p)Y_L+pY_H$ 计算均速或碰撞指示量的加权期望。均速对照没有整数形式的碰撞回合数。下表的差值取 $\alpha=0.25$ 的结果减去均速对照，并按相同的训练种子和初始车流配对。区间以已经选出的阈值和概率为条件。另列重新抽取校准种子并估计概率时的区间。

均速相近指两组的样本均速相差不超过 0.5 m/s。在这个条件下，车辆仍可能在不同的时刻减速或换道。发生碰撞还会缩短回合。由此得到的差异只适用于这里定义的对照。
""")

code(r"""
import numpy as np
new_iqn, mixed, match_rows = {}, {}, []
pair_keys = ["train_seed","episode_seed"]
matched_stats = pj_csv("tradeoff/matched_speed.csv").set_index("split")
def per_pair(df):
    block = df.set_index(pair_keys)[["crashed","mean_speed_ms"]].sort_index()
    assert block.index.is_unique and len(block) == 300
    return block

def paired_interval(delta):
    # 每次对训练种子和初始车流分别抽样，两项策略共用相同的索引。
    arr = delta.unstack().to_numpy()
    m, n = arr.shape
    assert (m, n) in {(3, 100), (3, 92)} and np.isfinite(arr).all()
    rng = np.random.default_rng(20261202)
    draws = [arr[np.ix_(rng.choice(m,m),rng.choice(n,n))].mean() for _ in range(10000)]
    return np.quantile(draws,[.025,.975])

for split, sample in [("test", original), ("holdout",fresh)]:
    table = new_iqn[split] = pj_csv("tradeoff/"+split+"_episodes.csv")
    lhs = per_pair(sample[sample.alpha_eval == .25])
    low,high = [per_pair(table[table.threshold_ms == t]) for t in (17.5,22.5)]
    assert low.index.equals(high.index) and lhs.index.equals(low.index)
    mixed[split] = low + (high-low).mul(p_high, axis="index", level="train_seed")
    for key in (["test","trimmed"] if split == "test" else ["holdout"]):
        keep = ~lhs.index.get_level_values("episode_seed").isin(range(20001,20009)) if key == "trimmed" else slice(None)
        x, y = lhs.loc[keep], mixed[split].loc[keep]
        saved = matched_stats.loc[key]
        diff = (x-y).mean()
        assert len(x)==saved.n and abs(100*diff.crashed-saved.crash_delta_pp) < 1e-8
        assert abs(diff.mean_speed_ms-saved.speed_delta_ms) < 1e-8
        ci = paired_interval(100*(x.crashed-y.crashed))
        assert np.allclose(ci,[saved.crash_low_pp,saved.crash_high_pp])
        match_rows.append([{"test":"原测试","trimmed":"剔除重合种子","holdout":"复测"}[key],
            len(x), x.mean_speed_ms.mean(), y.mean_speed_ms.mean(), 100*diff.crashed,
            f"[{ci[0]:.2f}, {ci[1]:.2f}]", f"[{saved.refit_crash_low_pp:.2f}, {saved.refit_crash_high_pp:.2f}]"])
display(pd.DataFrame(match_rows,columns=["样本","配对数","IQN 均速","对照均速","碰撞率差","固定权重区间","重新校准区间"]).round(2))
""")

md(r"""
### 6.7 车速与碰撞率的关系

每个点的横坐标是先在回合内、再对回合等权计算的平均纵向速度。纵坐标是碰撞率。只在同一策略的不同参数取值之间连线。规则策略每组 100 个回合，其余实测点每组 300 个回合。均速对照为 300 个配对单元的加权结果。

![标准车流下的平均车速、碰撞率与均速对照](attachment:tradeoff.png)

以下代码从逐回合数据重算原测试和复测的 30 个点。区间与逐点比较可在[离线交互图](docs/tradeoff.html)中查阅。
""", images=("tradeoff.png",))

code(r"""
persistent_points = pj_csv("tradeoff/points.csv")
point_rows = []
for split, sample, ruleset in [("test",pd.concat([main_iqn,transfer]),original_rule),
                               ("holdout",pd.concat([fresh,fresh_mask]),fresh_rule)]:
    rows = new_iqn[split]
    all_iqn = pd.concat([sample[sample.eval_env=="Nominal"], rows[rows.threshold_ms.isna()]],ignore_index=True)
    decoded = {}
    for (shield,a),g in all_iqn.groupby(["shield_mode","alpha_eval"]):
        decoded[("mask" if shield=="test_only" else "iqn",a)] = per_pair(g)
    for threshold,g in rows.dropna(subset=["threshold_ms"]).groupby("threshold_ms"):
        decoded["governor",threshold] = per_pair(g)
    base_ddqn = episodes if split=="test" else pj_csv("tradeoff/ddqn_holdout.csv")
    decoded["ddqn",None] = per_pair(base_ddqn[(base_ddqn.group_id=="T2-base") &
        (base_ddqn.eval_env=="Nominal") & (base_ddqn.shield_mode=="no") & (base_ddqn.alpha_eval==1.)])
    decoded["matched",None] = mixed[split]
    decoded["rule",None] = ruleset
    decoded["ppo",None] = ppo_data["ppo",split,"mode"]
    plotted = persistent_points[persistent_points.split == split]
    assert len(decoded)==len(plotted)==15
    for r in plotted.itertuples():
        g = decoded[r.series,None if pd.isna(r.setting) else r.setting]
        assert len(g)==r.n and abs(g.mean_speed_ms.mean()-r.mean_speed_ms) < 1e-8
        assert abs(100*g.crashed.mean()-r.crash_rate_pct) < 1e-8
    for a in (1.,.5,.25,.1):
        u,v = decoded["iqn",a],decoded["mask",a]
        point_rows.append(["原测试" if split=="test" else "复测",a,
                           u.mean_speed_ms.mean(),100*u.crashed.mean(),v.mean_speed_ms.mean(),100*v.crashed.mean()])
display(pd.DataFrame(point_rows, columns=["样本","α","不用掩码的均速","碰撞率（%）","测试时加掩码的均速","加掩码后的碰撞率（%）"]).round(2))
print("两批测试的 30 个图点均与逐回合记录一致。")
""")

md(r"""
### 6.8 用三个新模型独立复核

原测试中，α = 0.25 的七次碰撞集中在一个模型上。为观察换一批模型后的结果，我们在查看原测试后增加了一次独立复核，训练种子为 3、4、5。训练参数、步数、每次验证的 20 个初始种子和选模标准均与 T3-iqn 相同。训练环境的首次重置种子与验证、校准和测试分开。用 41000–41099 校准，另用 50000–50099 测试。新模型的结果单独报告。

下表各行分别用同一个模型和 100 组初始车流比较三种方法。均速对照使用各模型校准时选出的两个候选策略，权重只取决于校准均速。若目标速度不在候选范围内，对照采用最接近目标的策略。
""")

code(r"""
rep = pj_json("replication/summary.json")
rep_fit = pj_json("replication/calibration.json")["fits"]
rep_cal = pj_csv("replication/calibration_episodes.csv")
rep_test = pj_csv("replication/test_episodes.csv")
assert len(rep_cal) == len(rep_test) == 1500
assert set(rep_cal.episode_seed) == set(range(41000,41100))
assert set(rep_test.episode_seed) == set(range(50000,50100))
assert set(rep_test.train_seed) == set(rep_cal.train_seed) == {3,4,5}
for data in [rep_cal, rep_test]:
    assert not data.duplicated(["train_seed","episode_seed","condition"]).any()
    assert set(data.condition) == {"unmodified", "target", "brake_17.5", "brake_22.5", "brake_27.5"}
assert sorted(m["train_seed"] for m in rep["by_seed"]) == [3,4,5]
rep_rows, rep_control = [], []
for model in rep["by_seed"]:
    s = model["train_seed"]
    fit = rep_fit[str(s)]
    lo,hi,p = fit["low"],fit["high"],fit["weight_high"]
    speeds_cal = rep_cal[rep_cal.train_seed==s].groupby("condition").mean_speed_ms.mean()
    assert 0 <= p <= 1
    if fit["in_range"]:
        assert abs(speeds_cal[lo]*(1-p)+speeds_cal[hi]*p-speeds_cal.target)<1e-8
    else:
        assert lo == hi and abs(speeds_cal[lo]-speeds_cal.target) == (speeds_cal-speeds_cal.target).drop("target").abs().min()
    block = rep_test[rep_test.train_seed==s].set_index(["condition",*pair_keys])[["mean_speed_ms","crashed"]].sort_index()
    sample = block.groupby(level="condition").mean()
    weighted = (1-p)*sample.loc[lo]+p*sample.loc[hi]
    rep_control.append((1-p)*block.loc[lo]+p*block.loc[hi])
    assert np.isclose(100*sample.loc["unmodified","crashed"],model["unmodified_crashes"])
    assert np.isclose(100*sample.loc["target","crashed"],model["target_crashes"])
    assert abs(weighted.crashed*100-model["matched_crash_pct"])<1e-8
    assert abs(weighted.mean_speed_ms-model["matched_speed_ms"])<1e-8
    rep_rows.append([s, sample.loc["unmodified","crashed"]*100, sample.loc["target","crashed"]*100,
                     weighted.crashed*100, sample.loc["target","mean_speed_ms"],weighted.mean_speed_ms])
display(pd.DataFrame(rep_rows, columns=["训练种子","α=1 碰撞率（%）","α=0.25 碰撞率（%）",
                                      "对照碰撞率（%）","α=0.25 均速","对照均速"]).round(2))
r = rep["comparison"]
target = per_pair(rep_test[rep_test.condition=="target"])
usual = per_pair(rep_test[rep_test.condition=="unmodified"])
control = pd.concat(rep_control).sort_index()
assert target.index.equals(control.index) and target.index.equals(usual.index)
assert int(usual.crashed.sum()) == rep["unmodified_crashes"]
assert int(target.crashed.sum()) == rep["target_crashes"]
change = 100*(target.crashed-usual.crashed)
assert np.isclose(change.mean(),rep["alpha_change_pp"])
assert np.allclose(paired_interval(change),rep["alpha_change_ci_pp"])
for metric,key,unit,scale in [("crashed","crash","pp",100),("mean_speed_ms","speed","ms",1)]:
    delta = scale*(target[metric]-control[metric])
    assert np.isclose(delta.mean(),r[f"{key}_delta_{unit}"])
    assert np.allclose(paired_interval(delta),[r[f"{key}_low_{unit}"],r[f"{key}_high_{unit}"]])
a,b = rep["alpha_change_ci_pp"]
print(f"α 从 1 改为 0.25 后，发生碰撞的回合数分别为 {int(usual.crashed.sum())} 和 {int(target.crashed.sum())}，各测 300 个回合。")
print(f"碰撞率差为 {change.mean():.2f} 个百分点，95% 区间为 [{a:.2f}, {b:.2f}] 个百分点。")
print(f"α=0.25 减去均速对照，平均车速差为 {r['speed_delta_ms']:.2f} m/s。")
print(f"碰撞率差为 {r['crash_delta_pp']:.2f} 个百分点，固定权重的 95% 区间为 [{r['crash_low_pp']:.2f}, {r['crash_high_pp']:.2f}] 个百分点。")
""")

md(r"""
## 7. 决策回放与单步推理核验

以下三段视频记录了仿真回合中的决策过程。原始 MP4 文件保存在 `results/videos/`。离线放映文件支持暂停、逐步回放和查看动作得分。

- [演示一](results/videos/demo_ddqn_iqn.mp4) 在相同测试种子下比较 Double DQN 与 α = 1 的 IQN。
- [演示二](results/videos/demo_alpha_control.mp4) 使用同一个在随机减速车流中训练的 IQN，分别取 α = 1 和 α = 0.10。第 17 页标准车流实验比较的是 α = 1 和 α = 0.25。
- [演示三](results/videos/demo_shield.mp4) 比较未启用动作掩码、仅测试时启用、训练和测试时均启用这三种设置。为使三栏都能完整回放，第三栏选用了该组唯一未发生碰撞的回合。该回合仅用于说明动作选择过程。

以下三幅图均取自第 21 步。视频、网页和讲稿从第 1 步开始计数，原始记录和图片文件名中的索引从 0 开始，因此文件名中的 `frame_20` 对应第 21 步。

![Double DQN 与 IQN 的决策，第 21 步](attachment:demo_ddqn_iqn_frame_20.png)

![α = 1 和 α = 0.10 时的决策，第 21 步](attachment:demo_alpha_control_frame_20.png)

![三种动作掩码设置下的决策，第 21 步](attachment:demo_shield_frame_20.png)
""", ("demo_ddqn_iqn_frame_20.png", "demo_alpha_control_frame_20.png", "demo_shield_frame_20.png"))

md(r"""
### 7.1 网页推理与 PyTorch 计算结果的核对

演示二固定左栏轨迹中某一步的观测，使用导出的 IQN 权重重新计算 5 个动作的得分。滑块只改变当前决策所用的 α，后续车流仍取自原回放。

`scripts/check_iqn_demo.py` 逐项核对 JavaScript 与 PyTorch 的计算结果。对每组观测，α 从 0.10 取至 1.00，间隔为 0.01。40 组观测和 91 个 α 值共对应 3,640 次决策。下表列出得分差异、所选动作的一致性，以及改变 α 后所选动作发生变化的观测数。
""")

code(r"""
demo = pj_json("controls/iqn_demo_check.json")
changes = demo["action_changes_per_state"]
assert demo["decisions"] == 91 * len(changes) and len(changes) == 40
assert demo["argmax_mismatches"] == 0 and 0 <= demo["max_absolute_score_error"] <= 1e-5
assert demo["states_with_action_change"] == sum(n > 0 for n in changes)
assert demo["states_with_multiple_changes"] == sum(n > 1 for n in changes)
display(pd.DataFrame([{
    "核对的决策数": demo["decisions"], "动作不一致数": demo["argmax_mismatches"],
    "动作得分的最大绝对误差": f'{demo["max_absolute_score_error"]:.3e}',
    "所选动作至少变化一次的观测数": demo["states_with_action_change"],
    "所选动作多次变化的观测数": demo["states_with_multiple_changes"],
}]))
""")

md(r"""
## 8. 复现实验与文件索引

在项目根目录设置 `PYTHONPATH=.`，按[运行与复现](docs/REPRODUCE.md)中的步骤执行。`scripts/train.py` 按 P0、P1、P2 三组任务训练模型，`scripts/evaluate.py` 生成评估记录，`scripts/plot_figures.py` 和 `scripts/generate_report_tables.py` 生成插图、表格和数值宏。`scripts/final_verification.py` 检查训练与测试结果、图表、视频、网页回放、TeX 编译结果及报告中的数值宏。

下列 IQN 补充评估沿用选定的模型权重。`scripts/evaluate_matched_rule.py` 和 `scripts/evaluate_risk_transfer.py` 分别评估五种车流中的规则策略和 IQN。后者的 `--holdout` 和 `--holdout-mask` 选项分别用于第 6.2、6.3 节的复测。演示数据由 `scripts/export_iqn_demo.py` 导出，由 `scripts/check_iqn_demo.py` 核验。

备齐主实验、补充实验和演示核验文件后，在项目根目录运行 `.venv/bin/python scripts/build_results_notebook.py`。程序读取 CSV 和 JSON 文件，执行代码单元并生成 `project_results.ipynb`。在 JupyterLab 或 VS Code 中，也可打开该文件并选择“全部运行”。

| 文件 | 内容 |
|---|---|
| `report/main.pdf` | 项目报告，含统计推断、补充实验与失败分析 |
| `docs/tradeoff.html` · `docs/TRADEOFF.md` | 车速和碰撞率交互图、独立校准与配对方法 |
| `results/ppo/` · `results/ppo_norm/` · `docs/PPO.md` | 两种奖励下 PPO 的训练、验证、测试与动作记录 |
| `results/tradeoff/` | 校准集、补充评测、配对区间和 30 个图点 |
| `results/replication/` | 另用三个训练种子的独立复核，校准和测试各 1,500 个回合 |
| `slides/standalone.html` | 离线课堂演示，含回放和 IQN 单步推理 |
| `slides/index.html` | 幻灯片源文件 |
| `slides/classroom_slides.pdf` | 从课堂展示网页导出的 27 页 PDF |
| `slides/speaker_notes.html`、`slides/speaker_notes.pdf` | 逐页双人讲稿与答辩问题 |
| `results/eval_episodes.csv` | 主实验的 @@N_EPISODES@@ 条逐回合记录 |
| `results/controls/fixed_model_interaction.csv` | 固定权重后，标准车流和随机减速车流中风险参数的交互效应与置信区间 |
| `results/controls/matched_rule_episodes.csv`、`results/controls/risk_transfer_episodes.csv` | 相同观测条件下规则策略和 IQN 的补充评估 |
| `results/controls/holdout_episodes.csv`、`results/controls/holdout_rule.csv` | 新测试种子下 IQN 和规则策略的复测 |
| `results/controls/holdout_mask_episodes.csv` | 复测中启用动作掩码的 600 个回合 |
| `results/controls/first_decisions.csv` | 第 17 页共 600 对回合中首次选择不同动作的步数与动作编号 |
| `results/controls/iqn_demo_check.json` | JavaScript 和 PyTorch 的动作与得分核验结果 |
| `results/analysis/statistical_rigor.md`、`.json` | 双向重采样、Holm 校正与共享索引的敏感性分析 |
| `results/analysis/review_round3.md`、`.json` | H2 交互效应、TTC 规则策略和行驶距离估计 |
| `scripts/analyze_review_round3.py` | H2 交互效应、规则策略与行驶距离的分析程序 |
| `results/tuning_notes.md` | 失败分析与调试记录 |
| `results/final_verification.json` | 逐项核验记录 |

下表给出生成本文件时保存的核验结果。离线执行本 Notebook 时，程序使用内嵌数据重新计算各表，不会重新训练模型或检查外部文件。
""")

code(r"""
checks = pd.DataFrame([
    [name, "通过" if item["pass"] else "未通过", str(item.get("detail") or "")]
    for name, item in verification["checks"].items()
], columns=["核验项目", "结果", "记录"])
print(f"共核验 {len(checks)} 项，其中 {int((checks['结果'] == '通过').sum())} 项通过。")
display(checks)
""")


class Capture(io.StringIO):
    def __init__(self, outputs: list[dict]):
        super().__init__()
        self.outputs = outputs
        self.pending = ""

    def write(self, text: str) -> int:
        self.pending += text
        return len(text)

    def flush_stream(self) -> None:
        if self.pending:
            self.outputs.append({"output_type": "stream", "name": "stdout", "text": self.pending})
            self.pending = ""


# 数据快照单元默认折叠，避免编辑器里显示超长 base64 字面量
for _cell in cells:
    if _cell["cell_type"] == "code":
        _cell["metadata"]["jupyter"] = {"source_hidden": True}
        break

namespace: dict = {"__name__": "__main__"}
execution_count = 0
for cell in cells:
    if cell["cell_type"] != "code":
        continue
    execution_count += 1
    outputs: list[dict] = []
    capture = Capture(outputs)

    def display(obj, _capture=capture, _outputs=outputs):
        _capture.flush_stream()
        if isinstance(obj, pd.DataFrame):
            html = obj._repr_html_()
            plain = obj.to_string(index=False)
        elif isinstance(obj, pd.Series):
            html = obj.to_frame()._repr_html_()
            plain = obj.to_string()
        else:
            html = None
            plain = str(obj)
        data = {"text/plain": plain}
        if html:
            data["text/html"] = html
        _outputs.append({"output_type": "display_data", "data": data, "metadata": {}})

    namespace["display"] = display
    source = "".join(cell["source"])
    with contextlib.redirect_stdout(capture):
        exec(compile(source, f"<notebook cell {execution_count}>", "exec"), namespace)
    capture.flush_stream()
    cell["outputs"] = outputs
    cell["execution_count"] = execution_count

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "name": "python",
            "version": "3.11.6",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"已生成 {OUT.relative_to(ROOT)}。共 {len(cells)} 个单元，已执行其中的 {execution_count} 个代码单元。")
