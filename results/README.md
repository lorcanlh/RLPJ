# 实验结果索引

[实验结果 Notebook](../project_results.ipynb) 内嵌了计算所需的数据，单独复制后仍可重新计算各表。一次仿真称为一个回合。碰撞率为发生碰撞的回合数占全部测试回合数的比例。平均车速先在每个回合内求平均，再对各回合等权平均。

在同一种车流和同一种策略设置下，规则策略对每个测试种子运行一次。学习策略使用 3 个训练种子得到的模型，每个模型分别在同一组 100 个测试种子下运行。因此，规则策略共测试 100 个回合，学习策略的每种配置共测试 300 个回合。

## 主实验与补充实验

| 数据 | 样本与结果 |
|---|---|
| [主实验逐回合记录](eval_episodes.csv) | 12 个训练组，共训练 36 次。38 种评估配置共得到 11,400 条记录。测试种子为 20000–20099。 |
| [初始种子核验](controls/reset_seed_audit.json) · [配对复核](controls/risk_replication.csv) | 训练种子 2 对应的首批环境种子与原测试种子重合 8 个。在标准车流中，统一剔除 20001–20008 后，α 从 1 降至 0.25 时，碰撞回合数由 90/276 降至 6/276。训练种子 1 对应的首批环境种子也有 8 个与验证种子重合，可能影响模型选择。 |
| [新种子复测](controls/holdout_episodes.csv) · [规则策略](controls/holdout_rule.csv) | 保留原模型权重，使用测试种子 30000–30099。在标准车流中，IQN 共测试 600 个回合，规则策略测试 100 个回合。降低 α 后，98 对回合由碰撞变为无碰撞，反向变化为 0 对。复测无法消除原验证种子重合的影响。 |
| [首次选择不同动作的记录](controls/first_decisions.csv) | 第 17 页的原测试和复测各有 300 对回合，均已重新仿真并逐项核对。步数从 1 开始。动作编号 0–4 依次表示向左换道、保持、向右换道、加速和减速。两条轨迹的指令始终相同时，步数记为 0，两个动作编号均记为 −1。此表不增加测试回合数。 |
| [相同观测条件下的规则策略](controls/matched_rule_summary.csv) | 两种策略都使用 K=8 的观测，包括本车和最多 7 辆邻车。规则策略在五种车流中各测试 100 个回合。 |
| [固定权重的车流对照](controls/fixed_model_interaction.csv) | 在标准车流和随机减速车流中分别训练、分别测试时，降低 α 后的碰撞率降幅相差 20 个百分点。固定标准车流中训练的模型后，降幅相差约 4.3 个百分点，差值的 95% 置信区间包含零。 |
| [风险参数与车流密度](controls/risk_transfer_comparisons.csv) · [动作掩码的交互效应](controls/mask_interaction.csv) | 补充评估 1,500 个回合后，可在四种车流密度下比较两种风险偏好，并在标准和拥挤车流中比较风险参数与测试阶段动作掩码的四种组合。 |
| [组合策略复测](controls/holdout_mask_comparisons.csv) · [规则策略与组合策略](controls/rule_vs_combined.csv) | 复测增加 600 个启用动作掩码的回合。在标准车流中，α = 0.25 且测试时启用动作掩码的 IQN 在原测试和复测中的碰撞回合数分别为 0/300 和 2/300。在拥挤车流中，该策略的碰撞回合数为 8/300，平均车速比规则策略低约 3.23 m/s。 |
| [网页单步推理核验](controls/iqn_demo_check.json) | 演示二使用随机减速车流中一个回合的 40 组观测，对每组观测分别取 91 个 α 值。3,640 次计算中，网页和 PyTorch 选出的动作完全一致。网页只重新计算当前动作的得分，后续车流仍取自原回放。 |

## 车速与碰撞率的补充实验

| 数据 | 样本与用途 |
|---|---|
| [校准回合](tradeoff/calibration_episodes.csv) · [校准权重](tradeoff/calibration.json) | 使用独立的 100 个初始种子，只按平均车速选择阈值和概率。 |
| [IQN 原测试](tradeoff/test_episodes.csv) · [复测](tradeoff/holdout_episodes.csv) | 补齐 3 档车速阈值和 4 个 α 在不同掩码设置下的测试。两批共新增 3,600 个回合。 |
| [分项奖励复测](tradeoff/ddqn_holdout.csv) · [归一化奖励复测](tradeoff/ddqn_norm_holdout.csv) | 沿用 Double DQN 已选出的两组模型，每组复测 300 个回合。 |
| [分项奖励 PPO](ppo/) · [归一化奖励 PPO](ppo_norm/) | 两种奖励各训练 3 个模型。两批测试每种设置各 300 个回合。另用分项奖励模型进行动作采样。 |
| [奖励与动作选择](ppo/reward_comparison.csv) · [配对差值](ppo/reward_effects.csv) | 分别列出两种奖励下的 Double DQN 和 PPO。只在同一算法内部比较奖励设置。 |
| [图中各点](tradeoff/points.csv) · [离线交互图](../docs/tradeoff.html) | 每批 15 个点，保留每组测试的分母和区间。均速对照的碰撞率按选档概率加权，碰撞次数留空。 |
| [PPO 的单步算例](ppo/action_example.json) | 使用训练种子 1 对应的模型，分别给出原测试种子 20000 和复测种子 30000 的首步动作概率。各回合都列出按最大概率和按分布采样的动作序列。 |
| [独立复核](replication/summary.json) · [校准](replication/calibration.json) · [测试回合](replication/test_episodes.csv) | 另用训练种子 3、4、5 训练 IQN。校准和测试分别使用 41000–41099 和 50000–50099。 |
| [均速对照](tradeoff/matched_speed.csv) · [分模型结果](tradeoff/matched_by_seed.csv) | 比较 IQN（α = 0.25）与均速对照，另列剔除重合种子和重新校准后的区间。详见[估计方法](../docs/TRADEOFF.md)。 |

新模型复核的三个 IQN 在 α = 1 时各有 23、30、50 个回合发生碰撞，α = 0.25 时分别为 1、5、3 个。每组每个模型各测试 100 个回合。三组均速对照的结果见[实验说明](../docs/TRADEOFF.md)。

## 第 17 页 不同风险偏好下的碰撞率

原测试使用同一组 IQN 权重，未启用动作掩码。α 表示参与求均值的最低回报比例。α 从 1 降至 0.25 后，碰撞回合数由 97/300 降至 7/300。下表列出的两个例子均可在放映时按 `K` 查看。

| 训练种子 | 测试种子 | α = 1 | α = 0.25 |
|---|---|---|---|
| 0 | 20002 | 首步加速，第 6 秒发生碰撞。 | 首步减速，40 秒内未发生碰撞。 |
| 1 | 20016 | 首步向右换道，40 秒内未发生碰撞。 | 首步向左换道，第 9 秒发生碰撞。 |

原测试、剔除重合种子后的子集和新种子复测分别报告。第二项是原样本的敏感性分析，三项结果不能作为独立样本合并。

## 数据与核验记录

| 主题 | 文件 |
|---|---|
| 环境与奖励 | [环境源码核验](source_audit.md) · [前车漏检率](e0_occlusion.csv) · [规则策略校准](e0_calibration.csv) · [奖励分差](e1a_reward_scaling.csv) |
| 主实验 | [训练清单](checkpoint_manifest.csv) · [评估配置](eval_manifest.csv) · [结果汇总](eval_summary.csv) · [配对置信区间](paired_bootstrap.csv) |
| 统计与行为分析 | [双向重采样](analysis/statistical_rigor.md) · [奖励与行为](analysis/rq1_reward_comparison.md) · [无效换道](analysis/invalid_lc_analysis.md) · [动作掩码](analysis/shield_mechanism.md) |
| 补充实验 | [不同车流下的逐回合记录](controls/risk_transfer_episodes.csv) · [规则策略的逐回合记录](controls/matched_rule_episodes.csv) · [启用动作掩码的复测](controls/holdout_mask_episodes.csv) |
| 随车速变化的车距阈值 | [6,000 步探索性实验](speedaware_retrain.md) · [30,000 步复核](speedaware_retrain_full.md) |
| 课堂演示 | [备用视频](videos/) · [逐步动作与得分](hud_data.json) · [推理核验参考值](controls/iqn_demo_reference.npz) |
| 过程记录 | [调试与失败分析](tuning_notes.md) · [编译检查](visual_check.md) · [自动检查](final_verification.md) |

`analysis/` 保留各专题的原始分析。E0 校准中的规则策略使用 K=10 的观测。原随机减速实验的交互效应比较同时改变了训练和测试车流。比较相同观测条件或固定权重下的结果时，请使用 `controls/` 中的复核数据。

[运行与复现](../docs/REPRODUCE.md) · [脚本索引](../scripts/README.md)
