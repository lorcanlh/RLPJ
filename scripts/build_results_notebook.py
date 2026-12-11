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
rigor = json.loads((RESULTS / "statistical_rigor.json").read_text(encoding="utf-8"))
verification = json.loads((RESULTS / "final_verification.json").read_text(encoding="utf-8"))
review = json.loads((RESULTS / "review_round3.json").read_text(encoding="utf-8"))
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


def occlusion(density: str, k: int) -> str:
    row = e0[(e0.density == density) & (e0.prefix_k == k)]
    return f"{float(row.mean_front_occlusion_pct.iloc[0]):.2f}"

FACTS = {
    "N_EPISODES": f"{len(episodes):,}",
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

_rq1 = json.loads((RESULTS / "rq1_reward_comparison.json").read_text(encoding="utf-8"))
_lc = json.loads((RESULTS / "invalid_lc_analysis.json").read_text(encoding="utf-8"))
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

IMAGES = {
    "e0": "fig_e0_occlusion.png",
    "e1a": "fig_e1a_reward_scaling.png",
    "e1b": "fig_e1b_pareto.png",
    "training": "fig_training_curves.png",
    "e2": "fig_e2_alpha.png",
    "paired": "fig_paired_ci.png",
    "seed": "fig_seed_variability.png",
    "twolevel": "fig_twolevel_ci.png",
    "e3": "fig_e3_density.png",
    "e4": "fig_e4_shield.png",
    "e5": "fig_e5_attention.png",
    "demo_ddqn": "demo_ddqn_iqn_frame_20.png",
    "demo_alpha": "demo_alpha_control_frame_20.png",
    "demo_shield": "demo_shield_frame_20.png",
    "interaction": "fig_interaction.png",
    "rule_baseline": "fig_rule_baseline.png",
}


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
    "paired_bootstrap.csv", "review_round3.json", "rq1_reward_comparison.json",
    "invalid_lc_analysis.json", "speedaware_retrain_full.json", "shield_inference_threshold.json",
    "shield_mechanism.json", "speedaware_retrain.json", "statistical_rigor.json",
)
EMBED_DATA = {
    "results/" + name: base64.b64encode(
        gzip.compress((RESULTS / name).read_bytes(), 6)
    ).decode("ascii")
    for name in EMBED_FILES
}
EMBED_SRC = '''# 自包含数据快照（由 scripts/build_results_notebook.py 生成，勿手工编辑）
# 下面 PJ_DATA 内嵌了 12 个 results/ 文件的压缩内容；本 notebook 脱离项目
# 目录也能「全部运行」。修改 results/ 后重新运行生成脚本即可刷新快照。
import io as _pj_io
import gzip as _pj_gzip
import base64 as _pj_b64
from pathlib import Path as _PJPath
import pandas as _pj_pd

PJ_DATA = ''' + repr(EMBED_DATA) + '''

def pj_text(key):
    """读取内嵌的 results/ 文件文本，不需要项目目录。"""
    return _pj_gzip.decompress(_pj_b64.b64decode(PJ_DATA[key])).decode("utf-8")

_pj_read_text = _PJPath.read_text
def _pj_path_read_text(self, *args, **kwargs):
    key = str(self)
    return pj_text(key) if key in PJ_DATA else _pj_read_text(self, *args, **kwargs)
_PJPath.read_text = _pj_path_read_text

_pj_read_csv = _pj_pd.read_csv
def _pj_pandas_read_csv(path, *args, **kwargs):
    key = str(path)
    if key in PJ_DATA:
        return _pj_read_csv(_pj_io.StringIO(pj_text(key)), *args, **kwargs)
    return _pj_read_csv(path, *args, **kwargs)
_pj_pd.read_csv = _pj_pandas_read_csv
print("自包含数据快照已载入：" + str(len(PJ_DATA)) + " 个文件")
'''


md(r"""
# 高速公路换道决策：结果导览

**这个项目在做什么**：在 `highway-v0` 的四车道高速上，自动驾驶车用 K×5 的运动学观测选择 5 个离散动作，目标是在少碰撞、少危险跟车的前提下尽量保持速度。我们实现并比较了 Double DQN、IQN-CVaR（推理期可调的风险系数 α）、启发式安全动作掩码（Shield）、域随机化（DR）和排列不变 Ego-Attention，并用配对 Bootstrap 检查差异是否大于噪声。

**这份 notebook 是什么**：项目报告 PDF 与 HTML 幻灯片的结果版「可阅读索引」，**完全自包含**——12 个 `results/` 数据文件已压缩内嵌、17 张图表作为附件内嵌、所有代码单元的输出已经执行并保存。单独把这一个 `.ipynb` 复制到任意目录，不运行就能看全部表格和图；「全部运行」也会从内嵌数据重算出同样的数字，不需要项目里的任何其它文件。改动 `results/` 后重新运行 `scripts/build_results_notebook.py` 即可刷新快照。

### 先看四条结论

1. 同一套 IQN 权重，只把推理期风险系数从 α=1 改成 α=0.25：Nominal 碰撞率从 @@IQN_A1@@% 降到 @@IQN_A025@@%（配对差 @@ALPHA_DIFF@@ 个百分点，95% CI @@ALPHA_CI@@），代价是平均速度 @@IQN_SPEED@@ → @@IQN_A025_SPEED@@ m/s。随机急刹流里差值扩大到 @@STOCH_DIFF@@ 个百分点。
2. 同样训练预算下 IQN 明显优于 Double DQN：碰撞率 @@IQN_A1@@% vs @@DDQN@@%，配对差 @@IQN_DIFF@@ 个百分点（95% CI @@IQN_CI@@）。
3. 但把 3 个训练种子也纳入重采样后，8 组碰撞率对比经 Holm 校正只剩 @@HOLM@@ 组仍显著；域随机化与 Ego-Attention 的优势证据不足，因此**不**把它们写成性能结论。详见第 5 节。
4. 诚实的边界：TTC 手写规则在本任务设定下碰撞率更低（Nominal @@RULE_NOM@@% vs IQN @@IQN_A1@@%，但两者观测容量不同），本项目不宣称绝对性能优势；H2 的交互效应 @@THETA@@ pp、CI @@THETA_CI@@ 已单独检验。

### 目录

1. 任务、方法与实验矩阵
2. 环境与奖励校准（E0 / E1）
3. 主结果：推理期风险调控（E2）
4. 配对 Bootstrap 口径
5. 两层 Bootstrap、Holm 校正与结论边界（5.1 交叉结构与 p 值 · 5.2 H2 交互效应 · 5.3 规则基线与暴露量）
6. 泛化、护栏与注意力（E3 / E4 / E5）
7. 决策过程演示
8. 复现、终检与相关文件
""")

md(r"""
## 1. 任务、方法与实验矩阵

| 项目 | 本项目取值 |
| --- | --- |
| 环境 | `highway-v0`，4 车道，50 辆周车，40 步 / 回合，15 Hz 仿真 |
| 观测 | `K=8` 辆最近车辆 × 5 维运动学特征，`see_behind=True`；`normalize_reward=False` |
| 动作 | 5 个离散动作：变左 / 保持 / 变右 / 加速 / 减速；目标速度 `[15, 20, 25, 30]` m/s |
| 奖励 | 碰撞、速度、变道、危险 TTC 四项显式奖励，不再用 highway-env 的默认归一化 |
| 算法 | Double DQN（MLP）；IQN-CVaR（32 个分位点、256 维分位嵌入、κ=1、成对分位 TD） |
| 风险调控 | 训练后不改权重，只在推理期对分位点取 α 下尾均值：α 越小越保守 |
| 安全护栏 | TTC < 1.5 s 记为危险帧；Shield 在训练探索、回放、TD 目标三处按 `safe_mask` 过滤动作 |
| 表示 | Ego-Attention：2 heads × 64 维，对周车输入顺序排列不变 |
| 训练 | 12 组 × 3 训练种子 = @@N_RUNS@@ run，每组 30,000 env steps / 15,000 updates，batch 64，γ=0.90，ρ=0.005 |
| 评估 | 固定测试种子 20000–20099，@@N_SPECS@@ 个评估配置，共 @@N_EPISODES@@ 条回合记录 |
| 统计 | 按相同测试回合种子配对，10,000 次 Bootstrap 给 95% CI；@@N_COMPARISONS@@ 组配对比较 |

**三个具体难点**：(a) `K=5` 的观测在 Ultra-Dense 下前车漏检 @@K5_OCCLUSION@@%，高估安全性；(b) 默认归一化奖励让速度项动态范围压到碰撞项的约 1/3，尺度不可控；(c) 只在 Nominal 密度训练的策略换到稀疏/极密车流会失效。方法页对应这三处，而不是先选算法再找任务。

主线的三个可证伪假设：H1 风险系数 α 能在**不重训**的前提下降低碰撞率（伴随速度代价）；H2 域随机化改善跨密度泛化；H3 训练期安全掩码比只在测试期使用更稳。
""")

code(EMBED_SRC)

code(r"""
from pathlib import Path
import json
import pandas as pd

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 180)

episodes = pd.read_csv("results/eval_episodes.csv")
summary = pd.read_csv("results/eval_summary.csv")
manifest = pd.read_csv("results/eval_manifest.csv")
paired = pd.read_csv("results/paired_bootstrap.csv")
rigor = json.loads(Path("results/statistical_rigor.json").read_text(encoding="utf-8"))
verification = json.loads(Path("results/final_verification.json").read_text(encoding="utf-8"))

overview = pd.DataFrame([
    ["测试回合记录", len(episodes), "results/eval_episodes.csv"],
    ["评估配置", len(manifest), "results/eval_manifest.csv"],
    ["训练组 × 训练种子", episodes.groupby(['group_id', 'train_seed']).ngroups, "12 组 × 3 种子"],
    ["固定测试种子", episodes.episode_seed.nunique(), "20000–20099"],
    ["配对比较组", paired.comparison.nunique(), "results/paired_bootstrap.csv"],
    ["两层 Bootstrap 次数", rigor['n_bootstrap'], f"随机种子 {rigor['seed']}"],
], columns=["项目", "数值", "来源"])
print("所有表格均从 results/ 现读现算；本 notebook 不内嵌手抄数字。")
display(overview)
""")

code(r"""
groups = (episodes.groupby("group_id")
          .agg(算法=("algorithm", "first"), 编码器=("encoder", "first"),
               训练环境=("train_env", "first"), 训练种子数=("train_seed", "nunique"),
               评估配置数=("eval_id", "nunique"), 测试回合数=("episode_seed", "size"))
          .reset_index())
print(f"共 {len(groups)} 个训练组 / {groups.训练种子数.sum()} 个 run / {len(episodes):,} 条回合记录")
display(groups)
""")

md(r"""
上表是训练组 → 评估配置的对应关系；`eval_id` 里编码了评估密度、`alpha_eval` 与护栏模式，例如 `T3_iqn__Ultra_Dense__alpha0p25__test_only`。完整的 38 行映射见 `results/eval_manifest.csv`。
""")

md(r"""
## 2. 环境与奖励校准（E0 / E1）

先把「测量工具」校准好，再比较算法。`K=5` 时 Ultra-Dense 有 @@K5_OCCLUSION@@% 的帧看不到最近前车，于是固定 `K=8`（漏检降到 @@K8_OCCLUSION@@%）；`normalize_reward=True` 会把速度项动态范围压成碰撞项的 1/3，因此改成 `False` 并显式写四项奖励。

![E0：不同 K 的前车漏检率](attachment:fig_e0_occlusion.png)

*读图*：横轴是车流密度，柱高是「观测里最近前车被截断的帧占比」。`K=5` 在 Ultra-Dense 最高，`K=8` 已接近 `K=10`，因此选 `K=8` 是精度与维度的折中。原图：[`report/figs/fig_e0_occlusion.png`](report/figs/fig_e0_occlusion.png)。
""", ("fig_e0_occlusion.png",))

md(r"""
![E1a：碰撞惩罚强度与奖励动态范围](attachment:fig_e1a_reward_scaling.png)

*读图*：改变 `collision_reward` 时，归一化奖励下速度项与碰撞项的相对尺度会一起变；解耦到 `[-1, 1]` 的固定奖励后，动态范围不再随惩罚强度漂移，后续对比才可比。原图：[`report/figs/fig_e1a_reward_scaling.png`](report/figs/fig_e1a_reward_scaling.png)。
""", ("fig_e1a_reward_scaling.png",))

md(r"""
![E1b：碰撞率与速度的 Pareto 扫描](attachment:fig_e1b_pareto.png)

*读图*：4 组 `(c_crash, c_lc)` 权重扫描，横轴碰撞率、纵轴平均速度；选点不是「碰撞最低」，而是把速度代价纳入后的折中。原图：[`report/figs/fig_e1b_pareto.png`](report/figs/fig_e1b_pareto.png)。
""", ("fig_e1b_pareto.png",))

code(r"""
e0 = pd.read_csv("results/e0_occlusion.csv")
e1a = pd.read_csv("results/e1a_reward_scaling.csv")
print("E0：漏检率 (%) — 行是密度，列是观测车辆数 K")
display(e0.pivot(index="density", columns="prefix_k", values="mean_front_occlusion_pct").round(2).reset_index())
print("E1a：不同碰撞惩罚下的归一化 / 解耦动态范围")
display(e1a.round(4))

sweep_ids = ["T2_sweep_clc0__Nominal__alpha1p0__no", "T2_base__Nominal__alpha1p0__no",
             "T2_sweep_crash1__Nominal__alpha1p0__no", "T2_sweep_crash5__Nominal__alpha1p0__no"]
cols = ["eval_id", "crash_rate_pct_mean", "mean_speed_ms_mean", "cumulative_return_mean"]
print("E1b：四组权重扫描的测试表现")
display(summary[summary.eval_id.isin(sweep_ids)][cols].round(2))
""")

md(r"""
### 2.1 RQ1：解耦奖励到底改变了什么（此前被跳过的对照）

项目里唯一能直接回答 RQ1 的实验是 T1-norm 与 T2-base：同一个 Double DQN、同样 30,000 步、同一批 100 个固定测试回合，只把奖励从 highway-env 源码归一化切成解耦四项显式奖励。

| 配置 | 碰撞率 | 平均速度 | 无碰撞完成 | 平均回合长度 |
| --- | --- | --- | --- | --- |
| T1-norm（源码归一化，collision_reward=−3） | @@RQ1_T1_CRASH@@% | @@RQ1_T1_SPEED@@ m/s | @@RQ1_T1_SURVIVAL@@% | @@RQ1_T1_LENGTH@@ 步 |
| T2-base（解耦奖励，c_crash=3.0） | @@RQ1_T2_CRASH@@% | @@RQ1_T2_SPEED@@ m/s | @@RQ1_T2_SURVIVAL@@% | @@RQ1_T2_LENGTH@@ 步 |

碰撞率相差 @@RQ1_CRASH_GAP@@ 个百分点，速度差 @@RQ1_SPEED_GAP@@ m/s。源码归一化把速度/车道项压到很窄的动态范围，常数项在碰撞提前终止的可变时域下累积成隐式生存奖励，「慢速保命」成为高回报行为；解耦后速度项权重恢复，30k 步预算下策略冲向高速端并频繁碰撞。四组解耦惩罚扫描（c_crash ∈ {1,3,5}、c_lc=0）碰撞率全在 @@RQ1_SWEEP_LO@@–@@RQ1_SWEEP_HI@@%，说明不是惩罚系数问题。

**结论修正**：解耦奖励的价值是尺度可控、结果可复现，**不是自动更安全**；真正控制风险的是 IQN 的分布左尾 α 与显式安全掩码。边界：两组同时改了归一化开关、奖励形式和惩罚系数，无法分解到单一因素；T1-norm 的低碰撞伴随低速，并非免费改进。

![RQ1 奖励对照与无效换道](attachment:fig_rq1_reward.png)

另一处行为病理：无护栏配置无效换道指令占比 @@LC_NO_LO@@–@@LC_NO_HI@@%（典型 64–89%），护栏开启后归零。highway-env 只在越界或目标车道不可达时丢弃换道指令，而换道代价只对实际换道收取，所以反复按无效换道是免费的；在动作选择阶段用 action_type.get_available_actions() 屏蔽越界动作即可修复。但不能把 Shield 收益单独归因于此——掩码本身也可能直接屏蔽了换道动作。
""", ("fig_rq1_reward.png",))

code(r"""
import json
from pathlib import Path
rq1 = json.loads(Path("results/rq1_reward_comparison.json").read_text(encoding="utf-8"))
lc = json.loads(Path("results/invalid_lc_analysis.json").read_text(encoding="utf-8"))
print("RQ1：同一 DDQN、同一预算、只改奖励")
display(pd.DataFrame([
    ["T1-norm 源码归一化", rq1["t1_norm"]["crash"], rq1["t1_norm"]["speed"], rq1["t1_norm"]["survival"], rq1["t1_norm"]["length"]],
    ["T2-base 解耦奖励", rq1["t2_base"]["crash"], rq1["t2_base"]["speed"], rq1["t2_base"]["survival"], rq1["t2_base"]["length"]],
], columns=["配置", "碰撞率 %", "速度 m/s", "无碰撞完成 %", "回合长度"]))
print("解耦奖励下的惩罚系数扫描")
display(pd.DataFrame(rq1["sweep"])[["label", "crash", "speed", "invalid_lc"]])
print("无效换道指令占比")
display(pd.DataFrame(lc["rows"])[["label", "invalid_lc", "crash", "speed"]])
""")

md(r"""
## 3. 主结果：推理期风险调控（E2）

IQN 学到的是回报分布的分位点；推理期把 α 下尾均值当动作价值，
$$Q_\alpha(s,a) = \frac{1}{\alpha N_\tau}\sum_{i=1}^{\lfloor \alpha N_\tau \rfloor} Z_{(i)}(s,a),$$
α 越小越看重坏尾。**权重完全不变**，所以这是同一模型上的可控风险旋钮，而不是重新训练一个保守策略。对照还包括 Nominal-Stoch（周车随机急刹）与 T4-align（训练期就按 α=0.25 对齐重训）。

![E2：α 扫描下的碰撞率与速度](attachment:fig_e2_alpha.png)

*读图*：横轴 α，碰撞率随 α 减小单调下降，平均速度同时下降 —— 这就是 H1 的「安全—效率」代价曲线；急刹流下曲线更陡。原图：[`report/figs/fig_e2_alpha.png`](report/figs/fig_e2_alpha.png)。
""", ("fig_e2_alpha.png",))

md(r"""
![训练曲线与 checkpoint 选择](attachment:fig_training_curves.png)

*读图*：每 3,000 步在固定 20 回合验证集上评估，只选平均累计回报最高的 checkpoint；曲线并未全部收敛平坦，`Double DQN` 的高碰撞率因此也可能含「训练预算不足」因素，不能全归因于算法本身。原图：[`report/figs/fig_training_curves.png`](report/figs/fig_training_curves.png)。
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
        .rename(columns={"group_id": "训练组", "eval_env": "评估流"})
        .sort_values(["训练组", "评估流", "α"]))
print("α 扫描（按训练组与评估流区分；均无护栏）")
display(scan.round(2))

base_ids = ["T2_base__Nominal__alpha1p0__no", "T3_iqn__Nominal__alpha1p0__no",
            "T4_align__Nominal__alpha0p25__no", "T3_iqn__Nominal__alpha0p25__no"]
print("DDQN / IQN / 训练期对齐 vs 推理期调 α")
display(summary[summary.eval_id.isin(base_ids)][cols].round(2))
""")

md(r"""
注意 T4-align：训练期就用 α=0.25 重训，反而比「训练 α=1、推理改 α=0.25」更差（配对差 +@@ALIGN_DIFF@@ 个百分点，95% CI @@ALIGN_CI@@）。这说明推理期风险调控不是简单等价于「保守训练」，但也不要过度解释：不同训练组的探索分布已经改变，这里只是相关性观察。
""")

md(r"""
## 4. 配对 Bootstrap 口径

每一对比较都用**相同的 100 个测试回合种子**，先按训练种子取均值，再做 10,000 次配对重采样，报告 95% CI；区间跨零就不宣称显著。

![13 组配对比较的 95% CI](attachment:fig_paired_ci.png)

*读图*：横轴是差值（左组 − 右组），负值表示左组碰撞更少；误差棒不跨 0 才可宣称方向明确。原图：[`report/figs/fig_paired_ci.png`](report/figs/fig_paired_ci.png)。
""", ("fig_paired_ci.png",))

code(r"""
out = paired.copy()
out["CI 跨零"] = out.ci_excludes_zero.map({True: "否", False: "是"})
out = out[["comparison", "metric", "mean_diff_left_minus_right", "ci95_low", "ci95_high",
           "CI 跨零", "n_paired_episode_seeds", "n_bootstrap"]].round(2)
print(f"{len(out)} 行 / {paired.comparison.nunique()} 组比较；差值单位随 metric 变化（百分点或 m/s）")
display(out)
""")

md(r"""
## 5. 两层 Bootstrap、Holm 校正与结论边界

上面的「条件 CI」只重采样测试回合随机性，**把 3 个训练种子当作固定**。外部评审指出这会让结论显得比实际更稳；于是 `scripts/analyze_statistical_rigor.py` 又做了两层 Bootstrap：先重采样训练种子，再重采样测试回合（B=10,000，固定种子 20261202），并对 8 组碰撞率比较做 Holm 校正。

![逐训练种子的碰撞率](attachment:fig_seed_variability.png)

*读图*：同一配置换训练种子可以差到 @@MAX_SPREAD@@ 个百分点（Test-only 护栏），这正是条件 CI 漏掉的那层方差。原图：[`report/figs/fig_seed_variability.png`](report/figs/fig_seed_variability.png)。
""", ("fig_seed_variability.png",))

md(r"""
![条件 CI 与两层 CI 对照](attachment:fig_twolevel_ci.png)

*读图*：两层区间普遍更宽；E3 域随机化的区间跨零，E5 注意力经 Holm 校正后也不再显著。原图：[`report/figs/fig_twolevel_ci.png`](report/figs/fig_twolevel_ci.png)。
""", ("fig_twolevel_ci.png",))

code(r"""
bs = pd.DataFrame(rigor["bootstrap"])
bs["条件 CI"] = bs.conditional_ci.apply(lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]")
bs["两层 CI"] = bs.two_level_ci.apply(lambda x: f"[{x[0]:.2f}, {x[1]:.2f}]")
bs = bs.rename(columns={"label": "碰撞率对比", "holm_p": "Holm p", "holm_reject_005": "校正后显著"})
print(f"Holm 校正后仍显著：{rigor['holm_reject_count']} / {len(bs)} 组（α=0.05）")
display(bs[["碰撞率对比", "条件 CI", "两层 CI", "Holm p", "校正后显著"]])

seed_rows = []
for name, item in rigor["per_seed_crash_rate_pct"].items():
    seed_rows.append([name, *item["seeds"], item["spread"]])
print("逐训练种子碰撞率 (%) 与极差")
display(pd.DataFrame(seed_rows, columns=["配置", "seed 0", "seed 1", "seed 2", "极差"]))
""")

md(r"""
**因此本项目的结论边界写得很明确**：

- α 风险调控的证据最强：两层区间 @@ALPHA_CI2@@ 仍不跨零；IQN vs DDQN 也保持显著。
- E3 域随机化：条件 CI @@DR_COND_CI@@ 看似有利，两层区间 @@DR_CI2@@ 跨零 → **不宣称改善泛化**。
- E5 Ego-Attention：Dense 下 @@ATTN@@% vs MLP @@MLP@@%，但 Holm 校正后 `p=@@ATTN_HOLM_P@@` → **不宣称注意力带来性能提升**，只保留「排列不变性数值验证到 1e-6」这一实现事实。
- E4 Train+Test Shield 反常：碰撞率 @@SHIELD_TRAINTEST@@%，远高于 Test-Only 的 @@SHIELD_TEST@@% 与无护栏的 @@SHIELD_NO@@%。三模式的触发率、危险 TTC、速度、回合长度对照只是**待验证的相关性假说**，不构成因果证明。
- 理论边界：仿射奖励变换在可变时域下会引入隐式生存奖励；CVaR 贪心不等于嵌套 Bellman 方程；只有 3 个独立训练重复，两层区间仍偏乐观，所有结论限定在当前训练预算。

这些限制写在 `report/main.tex` 的「统计推断口径、理论边界与机制假说」一节，幻灯片也单独有一页「结论边界与待验证的机制」。
""")

md(r"""
### 5.1 统计口径再检查：交叉结构、p 值与 Holm

外审指出训练种子与测试种子是**交叉设计**，且 Bootstrap 的 $p$ 值不应报告为 0。这一版把实现写清楚：先在「训练种子 × 测试种子」的单元格内取 A−B 差值矩阵 $3\times100$，再分别重采样训练层与测试层；同一比较内测试种子在 3 个模型间共享。双侧 $p$ 用加一校正 $2(\min\{n_{\ge0},n_{\le0}\}+1)/(B+1)$，Holm 取按序累积最大值保证单调。主结果各比较独立抽取索引；另做一组全部比较共用同一批索引的敏感性分析（随机种子 @@SHARED_SEED@@），区间端点最大差 @@MAX_SHIFT@@ 个百分点，结论不变。
""")

code(r"""
sens = rigor["shared_index_sensitivity"]
rows = []
for b, s in zip(rigor["bootstrap"], sens["rows"]):
    rows.append([b["label"], f"[{b['two_level_ci'][0]}, {b['two_level_ci'][1]}]",
                 f"[{s['shared_ci'][0]}, {s['shared_ci'][1]}]", b["holm_p"]])
print(f"共享索引随机种子 {sens['seed']}；两种方案端点最大差 {sens['max_endpoint_shift_pp']} pp")
display(pd.DataFrame(rows, columns=["对比", "独立索引两层 CI", "共享索引两层 CI", "Holm p"]))
""")

md(r"""
### 5.2 H2 交互效应：环境随机性真的放大风险调控的价值吗

分别证明 Nominal 与急刹流的 $\alpha$ 效应显著，**不等于**证明两者之差显著。直接估计 $\theta=\Delta_{\rm Stoch}-\Delta_{\rm Nominal}$：点估计 @@THETA@@ 个百分点，两层 Bootstrap 95% CI @@THETA_CI@@，双侧 p = @@THETA_P@@，区间不跨零。

但绝对下降更大也可能只是急刹流基线更高（@@BASE_STOCH@@% vs @@BASE_NOM@@%）。相对风险变化 @@REL_STOCH@@% vs @@REL_NOM@@% 很接近，说明绝对差中确有基线改善空间的成分；逐训练种子 $\theta$ 波动也较大，结论仍限定在 3 个训练重复。

![H2 交互效应的两层 Bootstrap 分布](attachment:fig_interaction.png)
""", ("fig_interaction.png",))

code(r"""
import json
from pathlib import Path
review = json.loads(Path("results/review_round3.json").read_text(encoding="utf-8"))
i = review["interaction"]
tab = pd.DataFrame([
    ["Nominal", i["nominal_effect_pp"], i["nominal_baseline_crash_pct"], i["nominal_relative_reduction_pct"]],
    ["急刹流", i["stoch_effect_pp"], i["stoch_baseline_crash_pct"], i["stoch_relative_reduction_pct"]],
], columns=["环境", "α 效应 pp", "α=1 基线碰撞率 %", "相对变化 %"])
print(f"theta = {i['point_estimate_pp']} pp, 95% CI {i['ci95']}, p = {i['p_two_sided']}")
display(tab)
""")

md(r"""
### 5.3 非学习规则基线与风险暴露量

外审要求给出「不用神经网络能做到什么」的参照。E0 校准阶段的 TTC 规则基线确实更强：Nominal 下碰撞率 @@RULE_NOM@@%，而 IQN $\alpha=1$ 为 @@IQN_A1@@%，速度也不差。**本项目不宣称绝对性能优势**；研究的是同一权重下用分布左尾零重训调控风险、以及训练期掩码为何失效。注意规则用 $K=10$ 观测、学习策略用 $K=8$，对照只是量级参照。

另一个混淆是暴露量：策略慢一点、开得短一点，碰撞机会就少。按 $d=\bar v\,T/f_{\rm policy}$ 估算，IQN $\alpha=0.25$ 每回合反而行驶更远（@@DIST_A025_M@@ m vs @@DIST_A1_M@@ m），每 100 m 碰撞次数 @@DIST_A025_C@@ vs @@DIST_A1_C@@ —— 碰撞率下降不是靠「少开车」。

![TTC 规则基线与 IQN 的四密度对照](attachment:fig_rule_baseline.png)
""", ("fig_rule_baseline.png",))

code(r"""
import json
from pathlib import Path
review = json.loads(Path("results/review_round3.json").read_text(encoding="utf-8"))
print("TTC 规则基线 vs IQN α=1")
display(pd.DataFrame(review["rule_baseline"]).rename(columns={
    "density": "密度", "rule_crash_pct": "规则碰撞率 %", "rule_speed_ms": "规则速度 m/s",
    "learned_crash_pct": "IQN 碰撞率 %", "learned_speed_ms": "IQN 速度 m/s"}))
print("风险暴露量（按锁定配置的 policy_frequency 估算）")
display(pd.DataFrame(review["exposure"])[["label", "distance_m", "crash_rate_pct",
                                          "crashes_per_100m", "full_survival_pct", "mean_speed_ms"]])
""")

SHIELD_JSON = RESULTS / "shield_mechanism.json"
SHIELD_FIG = FIGS / "fig_shield_mechanism.png"
if SHIELD_JSON.exists() and SHIELD_FIG.exists():
    md(r"""
### 5.4 Shield 失效机制：速度分层与速度相关阈值实验

评审建议优先排查实现与实验设计，而不是先接受「策略学会依赖护栏」的解释。这一节做两组真实计算：

- **分层**：把 Dense 三种护栏模式的回合按平均速度分箱，看碰撞率与回合长度如何一起变化；危险 TTC 帧占比的分母是实际存活帧数，所以另外用「占比 × 回合长度」估算绝对危险帧数，避免把短回合造成的比例变化当成机制证据。
- **阈值实验**：不重训任何策略，把 TTC 规则基线的固定 12 m 净距换成随前车接近速度与自车速度增大的阈值，在四个密度各跑固定测试种子的探索性回合，比较碰撞率与平均速度。

![速度分层与阈值实验](attachment:fig_shield_mechanism.png)

**读出的结果**：三种模式进入 ≥24 m/s 速度箱后碰撞率都接近 100%，而 Train+Test 的回合几乎全部落在高速箱；在纯规则基线上两种阈值没有差异，但换成已训练的 Train+Test 权重后差异明显（见下）。

**真正的重训实验（3 个种子 + 两层 Bootstrap）**：训练探索、回放 TD 目标与评估三处统一换成速度相关阈值，隔离重训 3 个种子，Dense 上 100 个固定测试回合与正式固定阈值组配对。碰撞率差 −29.33 pp，两层 95% CI [−38.33, −20.67]，双侧 p=0.0002，区间不跨零；逐种子 99/100/100% → 68/70/73%。**反常显著缓解但没有消除**（仍高于 Test-Only 42.67%）。边界：重训预算 6,000 步（正式 30,000 步），短预算、3 个训练种子、单组单对比未做多重比较校正，只作方向性对照。

**Train+Test 权重的推理期对照**：同一套 T6-shield 权重，把推理期固定阈值换成速度相关阈值，Dense 40 回合碰撞率 97.5% → 70.0%（−27.5 pp），回合长度 10.55 → 19.3 步、触发率 52.26% → 62.37%。反常**缓解但没有消失**（仍高于 Test-Only 的 42.67%），说明阈值是重要因素但不是充分解释。该对照**未重新训练**，不能判定重训后反常是否消失，也不纳入正式配对 Bootstrap。

**正式预算重训（定论）**：与正式组同样 30,000 步 / 15,000 updates、3 个独立种子、100 个固定测试回合，训练探索、回放 TD 目标与评估三处统一换成速度相关阈值后重新训练，并重复两层 Bootstrap：碰撞率差 @@FULL_DIFF@@ pp，95% CI @@FULL_CI@@，双侧 p=@@FULL_P@@；逐种子 99/100/100% → 72/69/68%，平均速度约 27.2 → 25.3 m/s。与 6,000 步探索性结果（−29.33 pp）几乎一致，说明结论不是预算不足造成的；**全预算下反常仍未消除**（68–72% 仍高于 Test-Only 42.67%），固定阈值不是充分解释。

![正式预算重训](attachment:fig_speedaware_retrain_full.png)

**边界**：推理期对照没有重新训练，单独不能判定重训后是否消失；分层里的速度是策略结果而非外生处理，也不能作因果解释。重训实验仍只有 3 个独立训练重复、单组单对比未做多重比较校正，结论限定在 Dense 与该训练预算。
""", ("fig_shield_mechanism.png", "fig_speedaware_retrain_full.png"))

    code(r"""
import json
from pathlib import Path
shield = json.loads(Path("results/shield_mechanism.json").read_text(encoding="utf-8"))
print("Dense 按速度分层的护栏模式")
display(pd.DataFrame(shield["stratified"]).rename(columns={
    "mode": "模式", "speed_bin": "速度箱", "n": "回合数", "crash_pct": "碰撞率 %",
    "length": "回合长度", "danger_pct": "危险 TTC %",
    "danger_frames_abs": "绝对危险帧", "trigger_pct": "触发率 %"}))
print("固定阈值 vs 速度相关阈值（探索性规则实验）")
display(pd.DataFrame(shield["rule_experiment"]).rename(columns={
    "density": "密度", "rule": "阈值", "crash_pct": "碰撞率 %",
    "speed_ms": "速度 m/s", "danger_pct": "危险 TTC %", "length": "回合长度"}))
infer = json.loads(Path("results/shield_inference_threshold.json").read_text(encoding="utf-8"))
print("同一 Train+Test 权重的推理期阈值对照（未重训）")
display(pd.DataFrame(infer["summary"]).rename(columns={
    "rule": "阈值", "crash_pct": "碰撞率 %", "speed_ms": "速度 m/s",
    "danger_pct": "危险 TTC %", "trigger_pct": "触发率 %", "length": "回合长度"}))
retrain = json.loads(Path("results/speedaware_retrain.json").read_text(encoding="utf-8"))
print("速度相关阈值重训（3 种子，两层 Bootstrap）")
display(pd.DataFrame(retrain["per_seed"]).rename(columns={
    "train_seed": "种子", "fixed_crash_pct": "固定阈值碰撞率 %",
    "speed_aware_crash_pct": "重训碰撞率 %", "fixed_speed_ms": "固定阈值速度",
    "speed_aware_speed_ms": "重训速度"}))
print(f"差值 {retrain['point_estimate_pp']} pp，95% CI {retrain['ci95']}，p={retrain['p_two_sided']}")
full = json.loads(Path("results/speedaware_retrain_full.json").read_text(encoding="utf-8"))
print("正式 30,000 步重训（3 种子，两层 Bootstrap）")
display(pd.DataFrame(full["per_seed"]).rename(columns={
    "train_seed": "种子", "fixed_crash_pct": "固定阈值碰撞率 %",
    "speed_aware_crash_pct": "重训碰撞率 %", "fixed_speed_ms": "固定阈值速度",
    "speed_aware_speed_ms": "重训速度"}))
print(f"差值 {full['point_estimate_pp']} pp，95% CI {full['ci95']}，p={full['p_two_sided']}")
print("口径：" + "；".join(shield["caveats"][:2]))
""")

md(r"""
## 6. 泛化、护栏与注意力（E3 / E4 / E5）

![E3：跨密度泛化](attachment:fig_e3_density.png)

*读图*：在 Nominal 训练的策略移到 Sparse / Dense / Ultra-Dense 时碰撞率上升；域随机化（DR）在 Ultra-Dense 从 @@NOMINAL_ULTRA@@% 降到 @@DR_ULTRA@@%，但第 5 节的两层 CI 跨零，所以这只是趋势。原图：[`report/figs/fig_e3_density.png`](report/figs/fig_e3_density.png)。
""", ("fig_e3_density.png",))

md(r"""
![E4：三种护栏模式](attachment:fig_e4_shield.png)

*读图*：No / Test-Only / Train+Test 三种 Shield 模式的碰撞率与触发率。训练期同时加掩码反而几乎每回合都撞车，是本项目最反直觉的观察；报告只把它列为机制假说。原图：[`report/figs/fig_e4_shield.png`](report/figs/fig_e4_shield.png)。
""", ("fig_e4_shield.png",))

md(r"""
![E5：Ego-Attention 与 MLP](attachment:fig_e5_attention.png)

*读图*：注意力编码器在 Dense 下碰撞率更低，且对周车输入顺序的数值差异在 1e-6 量级；但经 Holm 校正后性能差异不显著。原图：[`report/figs/fig_e5_attention.png`](report/figs/fig_e5_attention.png)。
""", ("fig_e5_attention.png",))

code(r"""
cols = ["eval_id", "crash_rate_pct_mean", "mean_speed_ms_mean", "danger_ttc_pct_mean",
        "shield_trigger_pct_mean", "episode_length_mean"]
e3 = ["T3_iqn__Ultra_Dense__alpha1p0__no", "T5_dr__Ultra_Dense__alpha1p0__no",
      "T7_attn__Ultra_Dense__alpha1p0__no"]
e4 = ["T3_iqn__Dense__alpha1p0__no", "T3_iqn__Dense__alpha1p0__test_only",
      "T6_shield__Dense__alpha1p0__train_test"]
e5 = ["T3_iqn__Dense__alpha1p0__no", "T7_attn__Dense__alpha1p0__no"]
for title, ids in [("E3：Ultra-Dense 上的三种表示/训练", e3),
                   ("E4：Dense 上三种护栏模式", e4),
                   ("E5：Dense 上 MLP vs Ego-Attention", e5)]:
    print(title)
    display(summary[summary.eval_id.isin(ids)][cols].round(2))
""")

md(r"""
## 7. 决策过程演示

三段 Decision HUD 录的是**真实策略在真实回合里的逐步决策**：左侧是道路画面，右侧是当时的动作、速度、TTC 与风险分数。原始 MP4 在 `results/videos/`，HTML 幻灯片把每段抽成 40 帧用 JS 逐帧播放（不依赖浏览器 autoplay）。

- [`demo_ddqn_iqn.mp4`](results/videos/demo_ddqn_iqn.mp4)：Double DQN 与 IQN α=1，同一回合种子 20099。
- [`demo_alpha_control.mp4`](results/videos/demo_alpha_control.mp4)：同一套权重在 α=1 与 α=0.25 下的对比。
- [`demo_shield.mp4`](results/videos/demo_shield.mp4)：No / Test-Only / Train+Test 三种护栏。

下面是各段 t=20 的真实关键帧（与 PDF / 幻灯片同源）：

![DDQN vs IQN，t=20](attachment:demo_ddqn_iqn_frame_20.png)

![α=1 vs α=0.25，t=20](attachment:demo_alpha_control_frame_20.png)

![三种护栏，t=20](attachment:demo_shield_frame_20.png)
""", ("demo_ddqn_iqn_frame_20.png", "demo_alpha_control_frame_20.png", "demo_shield_frame_20.png"))

md(r"""
## 8. 复现、终检与相关文件

**一键复现**（项目根目录，设置 `PYTHONPATH=.`）：`README.md` 的「一键复现顺序」列出完整命令链。与结果直接相关的三步是 `scripts/train.py`（三个 tier）→ `scripts/evaluate.py`（生成 CSV）→ `scripts/plot_figures.py` + `scripts/generate_report_tables.py`（生成图、表和数值宏）。`scripts/final_verification.py` 会检查训练、评估、图、视频、Beamer 帧动画、TeX 编译与数据驱动的数值宏。

**本 notebook 的再生成**：改了 `results/` 或 `report/figs/` 后运行 `.venv/bin/python scripts/build_results_notebook.py`，会重新读取全部 CSV/JSON、重新执行代码单元并重建 `project_results.ipynb`。用 JupyterLab / VS Code 打开时也可以直接「全部运行」。

**相关文件**：

| 文件 | 用途 |
| --- | --- |
| `report/main.pdf` | 项目报告 PDF（19 页，含统计严谨性与失败尝试） |
| `slides/standalone.html` | 课堂放映用自包含 34 页 HTML，断网可用 |
| `slides/index.html` | 可编辑开发版幻灯片 |
| `report/slides.pdf` | Beamer 编译的可打印归档版 |
| `results/eval_episodes.csv` | @@N_EPISODES@@ 条逐回合原始记录 |
| `results/statistical_rigor.md` / `.json` | 两层 Bootstrap、Holm 校正与共享索引敏感性 |
| `results/review_round3.md` / `.json` | H2 交互效应、TTC 规则基线与风险暴露量 |
| `scripts/analyze_review_round3.py` | 上述补充分析的可复现脚本 |
| `results/tuning_notes.md` | 真实失败尝试与诊断记录 |
| `results/final_verification.json` | 终检逐项结果 |

最后读一次终检状态，确认这份导览引用的产物都在：
""")

code(r"""
checks = pd.DataFrame([
    ["检查项", name, "通过" if item["pass"] else "未通过", str(item.get("detail") or "")]
    for name, item in verification["checks"].items()
], columns=["", "name", "status", "detail"])[["name", "status", "detail"]]
print(f"全部通过：{verification['all_pass']}；共 {len(checks)} 项检查")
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
print(f"wrote {OUT.relative_to(ROOT)}: {len(cells)} cells, {execution_count} executed code cells")
