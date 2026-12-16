# 脚本索引

[复现实验](../docs/REPRODUCE.md) · [课堂放映](../docs/CLASSROOM.md) · [实验结果索引](../results/README.md)

[实验结果 Notebook](../project_results.ipynb) 保存了各项计算的输出。实验组及种子在[实验配置](../configs/exp_registry.py)中定义。算法实现见 [Double DQN 与 IQN](../agents/iqn_agent.py)，观测处理和动作掩码见[车辆运动学](../envs/kinematics.py)。本页按用途列出各脚本的输入、输出及主要计算量。

## 仿真、训练与评估

| 脚本 | 功能与输出 | 计算量 |
|---|---|---|
| [audit_sources.py](audit_sources.py) · [run_e0_calibration.py](run_e0_calibration.py) | 前者核对课程说明与本地依赖的源码，生成版本记录和奖励尺度表。后者先调用前者，再用 K=10 的规则策略生成轨迹，分别取观测矩阵的前 5、8、10 行，统计前车漏检率。 | E0 共 400 个回合 |
| [benchmark_speed.py](benchmark_speed.py) | 测量不同并行环境数下的仿真速度，生成吞吐量表和 `benchmark_decision.json`。 | 约 10 分钟 |
| [train.py](train.py) | 按实验组训练模型，根据验证集的平均累计回报选择权重，保存至 `checkpoints/`，并生成训练日志和权重清单。 | 12 组 × 3 个训练种子，每次训练 30,000 步 |
| [evaluate.py](evaluate.py) | 读取选定的权重，生成 `eval_episodes.csv`、评估配置、汇总表和配对置信区间。 | 38 种配置，共 11,400 个回合 |
| [train_ppo.py](train_ppo.py) · [evaluate_ppo.py](evaluate_ppo.py) | 分别训练两种奖励下的 PPO，按验证集选模。分项奖励组另评估按动作概率采样的结果。 | 6 次训练，每次 30,000 步。验证 1,200 回合，测试 1,800 回合。 |
| [evaluate_tradeoff.py](evaluate_tradeoff.py) | 在独立车流中校准减速规则，补齐 IQN 和动作掩码曲线，复测两种奖励下的 Double DQN。 | 1,500 个校准回合，4,200 个测试回合。 |
| [train_iqn_replication.py](train_iqn_replication.py) · [evaluate_iqn_replication.py](evaluate_iqn_replication.py) | 用训练种子 3、4、5 独立复核同一条减速规则。仅在 `results/replication/` 下保存结果。 | 3 次训练，每次 30,000 步。另有 1,500 个校准回合与 1,500 个测试回合。 |
| [replay_pair.py](replay_pair.py) | 复现第 17 页的一组配对回合，核对碰撞结果、回合长度、平均车速和累计回报。`--records-only` 只读取原记录，`--export` 批量导出两种策略首次选择不同动作的步数与指令。 | 默认 2 个回合，批量复核 600 对已有回合 |
| [evaluate_matched_rule.py](evaluate_matched_rule.py) | 在与学习策略相同的观测条件（K=8）下评估规则策略，生成 `matched_rule_episodes.csv`。 | 5 种车流，共 500 个回合 |
| [evaluate_risk_transfer.py](evaluate_risk_transfer.py) | 固定 IQN 权重，补充不同风险参数和测试阶段动作掩码的组合实验。`--holdout` 和 `--holdout-mask` 使用新的测试种子复测。 | 默认模式与两种复测模式依次为 1,500、700、600 个回合 |
| [eval_speedaware_shield.py](eval_speedaware_shield.py) · [train_speedaware_shield.py](train_speedaware_shield.py) | 前者固定 T6 权重，只改变测试时的车距阈值。后者用随车速变化的阈值重新训练，与原 T6 配对比较。结果单独保存在 `speedaware_*` 中。 | 前者测试 2 × 40 个回合。后者每组训练 3 次，每次 6,000 或 30,000 步，每组共测试 300 个回合。 |

主实验单次训练耗时的中位数约为 41 分钟，实际用时取决于硬件和并行环境数。重新运行实验会更新结果目录中的相应文件。[policy_utils.py](policy_utils.py) 实现验证和测试共用的单回合决策过程，[manifest_paths.py](manifest_paths.py) 处理清单中的文件路径。两者均由其他脚本调用。

## 统计与分析

| 脚本 | 分析内容 |
|---|---|
| [analyze_tradeoff.py](analyze_tradeoff.py) · [analyze_ppo.py](analyze_ppo.py) | 按模型和初始车流配对，计算均速对照、置信区间和两种奖励下的结果，生成投影数据与报告表格。 |
| [plot_tradeoff.py](plot_tradeoff.py) | 用车速与碰撞率的 30 个实测或加权结果生成报告插图和[离线交互图](../docs/tradeoff.html)。 |
| [check_tradeoff.py](check_tradeoff.py) | 用标准库从训练、选模和逐回合记录复核两组 PPO、车速校准和风险曲线。 |
| [analyze_rq1_behavior.py](analyze_rq1_behavior.py) | 比较两种奖励设置下的碰撞率、平均车速和无效换道指令占比。 |
| [analyze_statistical_rigor.py](analyze_statistical_rigor.py) | 分别对训练种子和测试种子重采样，计算双向重采样置信区间，对多组比较进行 Holm 校正。 |
| [analyze_review_round3.py](analyze_review_round3.py) | 比较标准车流和随机减速车流中分别训练的两组模型在降低 α 后的碰撞率变化，估算行驶距离，并列出早期 K=10 的规则策略结果供参考。 |
| [analyze_shield_mechanism.py](analyze_shield_mechanism.py) | 按回合平均车速分组统计碰撞率，比较固定与随车速变化的车距阈值。缺少阈值实验缓存时，程序会重新仿真 240 个回合。 |
| [analyze_risk_controls.py](analyze_risk_controls.py) | 根据主实验、补充评估和权重清单核查种子重合情况，比较固定模型在两种车流中的表现及复测结果，生成报告表格与第 17、22 页的数据。 |

上述脚本均无需训练模型。前四项分析保存在 `results/analysis/`。相同观测条件下的比较、不同车流中的风险参数实验、新种子复测及网页推理核验记录保存在 `results/controls/`。

## 课堂展示

| 脚本 | 输入与输出 |
|---|---|
| [render_demo.py](render_demo.py) · [export_hud_data.py](export_hud_data.py) | 使用选定的模型权重与指定的测试种子重新仿真。前者生成三段带仪表的视频、关键帧和注意力机制的检验结果，后者导出道路画面及每步的动作、得分和掩码。 |
| [build_smooth_replays.py](build_smooth_replays.py) | 对道路画面插帧，生成网页回放视频，保留原动作序列。 |
| [export_iqn_demo.py](export_iqn_demo.py) · [check_iqn_demo.py](check_iqn_demo.py) | 前者从随机减速车流中训练的模型导出权重、观测和 PyTorch 参考得分。后者用 Node.js 核对 40 组观测和 91 个 α 值的全部组合。 |
| [build_slide_fonts.py](build_slide_fonts.py) · [plot_slide_figures.py](plot_slide_figures.py) | 前者从外部可变字体提取中文字形子集。后者根据实验表格和已有字体生成 `slides/figs/` 中的配图。 |
| [build_standalone.py](build_standalone.py) · [build_speaker_notes.py](build_speaker_notes.py) | 前者将 `index.html` 与本地资源合成为离线放映文件。后者根据讲稿 Markdown、[网页模板](speaker_notes.template.html)和课堂 PDF 缩略图生成讲稿网页。 |
| [export_classroom.cjs](export_classroom.cjs) | 用 Playwright 和 Chromium 依次调用上述两个网页生成脚本，导出 27 页课堂 PDF 和 16 页讲稿 PDF，检查答疑目录、双屏联动和三段演示，并用放映画面更新项目首页的预览图。 |

## 报告、核验与提交

| 脚本 | 输入与输出 |
|---|---|
| [report_plot_style.py](report_plot_style.py) | 从 `report/fonts/` 载入常规和粗体两种字体，统一报告与 Notebook 插图的排版。 |
| [plot_figures.py](plot_figures.py) · [generate_report_tables.py](generate_report_tables.py) | 读取结果表、日志和清单，在 `report/figs/` 下生成插图，在 `report/tables/` 下生成表格及数值宏。 |
| [apply_human_inputs.py](apply_human_inputs.py) | 读取组员填写的 `human_inputs.json`，更新分工、核验情况和联合排练记录。该脚本会改写 TeX 源文件及排练记录，仅在成员本人更新确认信息后使用。 |
| [compile_report.py](compile_report.py) | 用 XeLaTeX 编译项目报告，生成 PDF、页面预览和排版检查记录。 |
| [build_results_notebook.py](build_results_notebook.py) | 将实验数据、报告插图和核验记录嵌入 `project_results.ipynb`，执行代码单元并保存输出。此过程无需重新训练。 |
| [check_repository.py](check_repository.py) · [final_verification.py](final_verification.py) | 前者使用 Python 标准库检查文件和数据。后者运行测试，核验实验记录、报告及演示材料，将结果写入 `final_verification.*`。 |
| [package_course.py](package_course.py) | 将已有材料打包至 `dist/`。`RL-Classroom.zip` 用于课堂放映，`RL-Submission.zip` 用于课程提交。 |
