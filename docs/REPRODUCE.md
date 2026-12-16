# 运行与复现

以下命令均在项目根目录执行。该目录包含 `README.md` 和 `Makefile`，在完整提交包中名为 `pj/`。查阅结果、放映演示和重新计算统计量均无需训练模型。

| 任务 | 文件或命令 | 所需条件 |
|---|---|---|
| 阅读报告与放映材料 | [报告](../report/main.pdf)、[课堂放映](CLASSROOM.md) | 下载文件后在本地打开。 |
| 检查仓库结构和数据 | `python3 scripts/check_repository.py` 或 `make check` | Python 3.11 标准库 |
| 查阅数据及实现 | [结果索引](../results/README.md)、[脚本索引](../scripts/README.md) | 仓库中的文件 |
| 重新计算表格 | `make analyze` 和 `make notebook` | Python 依赖和已有的逐回合记录 |
| 运行测试与核验程序 | `make test` 和 `make verify` | Python 依赖、已生成的报告及展示材料 |
| 重新生成演示与讲稿 | `make slides` | Playwright、Chromium、Poppler 和 Python 依赖 |
| 重新仿真 | `make demo` 复现一组配对回合。批量评估的命令见下文。 | 验证集选定的模型权重 |
| 制作离线压缩包 | `make classroom` 或 `make package` | 完整提交包还需 51 份选定的模型权重及课程说明 PDF。 |

## 环境与依赖

实验使用 Linux 和 Python 3.11。安装依赖并运行单元测试的命令如下。

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH=.
.venv/bin/python -m pytest -q
~~~

`requirements.txt` 列出了 Python 依赖的版本。源码核验与完整打包需要项目上一级目录中的 `2026Fall_RL_Course_Project.pdf`。编译报告需要 XeLaTeX、中文字体包和 Poppler。核对网页推理结果需要 Node.js，无需第三方 npm 包。自动导出课堂 PDF 还需要 Playwright 与本地 Chromium，也可按[课堂放映说明](CLASSROOM.md)手动打印。

Git 仓库不包含训练权重和部分中间文件。仅凭仓库中的文件即可运行 `make check`，查阅已导出的展示材料，重新计算表格或制作放映包。完整提交包提供经验证集选定的 51 份模型权重，其中主实验 36 份，两组车距阈值实验各 3 份，两种奖励下的 PPO 各 3 份，独立复核的 IQN 3 份。

如需在仓库中复现实验，可从完整提交包的 `pj/results/` 中将以下六个权重目录按原相对路径复制到仓库的 `results/` 下。

`checkpoints/`、`speedaware_checkpoints/`、`speedaware_checkpoints_full/`、`ppo/checkpoints/`、`ppo_norm/checkpoints/` 和 `replication/checkpoints/`。

运行 `python3 scripts/check_repository.py --weights` 检查权重是否齐全。也可按下文重新训练。训练程序会更新同名权重、清单与结果文件，建议在项目副本中运行。

## 第 17 页 不同风险偏好下的碰撞率

点阵中的一对点对应同一个训练种子和同一个测试种子。第一条命令只读取保存的记录。后两条命令分别复现一组配对回合。每组固定 IQN 权重，分别在 α = 1 和 α = 0.25 下仿真，核对碰撞结果、回合长度、平均车速和累计回报。

~~~bash
python3 scripts/replay_pair.py --records-only
.venv/bin/python scripts/replay_pair.py
.venv/bin/python scripts/replay_pair.py --train-seed 1 --episode-seed 20016
~~~

| 训练种子 | 测试种子 | α = 1 | α = 0.25 |
|---|---|---|---|
| 0（默认） | 20002 | 首步加速，第 6 秒发生碰撞。 | 首步减速，40 秒内未发生碰撞。 |
| 1 | 20016 | 首步向右换道，40 秒内未发生碰撞。 | 首步向左换道，第 9 秒发生碰撞。 |

训练种子可取 0、1 或 2。原测试种子为 20000–20099，复测种子为 30000–30099。两条轨迹首次选择不同动作时，决策前的观测必须逐项相同。此后车辆的位置和速度可能不同，因而不能将最终的碰撞结果仅归因于这一步的动作。

## 核对已有结果

~~~bash
.venv/bin/python scripts/analyze_risk_controls.py
.venv/bin/python scripts/check_iqn_demo.py
.venv/bin/python scripts/final_verification.py
~~~

第一条命令根据逐回合记录计算碰撞率差及其置信区间。重采样同时考虑训练种子和测试种子。该命令还生成第 17 页点阵和第 22 页表格所用的数据。

第二条命令用 PyTorch 导出的参考得分核对浏览器中的单步推理结果。如需从选定的模型权重重新生成参考得分，先运行 `.venv/bin/python scripts/export_iqn_demo.py`。第三条命令检查实验记录、报告与演示材料。有关调试过程和源码依据，参见[训练与调试记录](../results/tuning_notes.md)和[源码核验记录](../results/source_audit.md)。

## 补充实验的复现

~~~bash
.venv/bin/python scripts/evaluate_matched_rule.py --workers 8
.venv/bin/python scripts/evaluate_risk_transfer.py --workers 8
.venv/bin/python scripts/evaluate_risk_transfer.py --holdout --workers 8
.venv/bin/python scripts/evaluate_risk_transfer.py --holdout-mask --workers 8
.venv/bin/python scripts/replay_pair.py --export --workers 8
.venv/bin/python scripts/analyze_risk_controls.py
~~~

前四条命令使用以下测试条件。α 表示参与求均值的最低回报比例。IQN 在测试时启用动作掩码后，从允许的动作中选择得分最高者。

| 评估程序或选项 | 测试内容 | 回合数 |
|---|---|---|
| `evaluate_matched_rule.py` | 规则策略与学习策略都使用 `K=8` 的观测。规则策略在五种车流中各测试 100 个回合。 | 500 |
| `evaluate_risk_transfer.py` | 固定在标准车流中训练的 IQN 权重，补充 α = 0.25 时的五种测试配置。 | 1,500 |
| `--holdout` | 使用 100 个新的测试种子，分别评估规则策略和未启用动作掩码的 IQN。 | 700 |
| `--holdout-mask` | 沿用复测种子，分别在两种 α 下启用测试阶段的动作掩码。 | 600 |

前四条命令都支持 `--resume-dir`。为每条命令指定单独的缓存目录。中断后可沿用原目录继续同一次计算。修改代码、环境或权重后，请改用空目录。计算时间主要用于逐步仿真。

第五条命令按原权重重新仿真 600 对已有回合，在 `results/controls/first_decisions.csv` 中记录两种设置首次选择不同动作的步数。这一步不增加样本数，批量导出时也可使用 `--resume-dir`。最后一条命令重新计算图表数据。运行 `make slides` 可将更新后的数据用于放映材料。

## 车速对照、PPO 与交互图

[均速对照说明](TRADEOFF.md)列出概率的计算方法与样本范围。[PPO 实验说明](PPO.md)列出网络、训练、选模与中断恢复方法。以下命令使用已有逐回合记录，重新计算图中数据，无需权重。

~~~bash
make analyze
python3 -ISB scripts/check_tradeoff.py
~~~

如需重新运行仿真，请在完整提交包的副本中执行以下命令。选择同一个缓存目录可从已经完成的 IQN 与 Double DQN 回合继续。

~~~bash
.venv/bin/python -m scripts.evaluate_tradeoff --workers 8 --resume-dir dist/tradeoff-cache
.venv/bin/python -m scripts.evaluate_ppo --workers 8
.venv/bin/python -m scripts.evaluate_ppo --reward source --workers 8
.venv/bin/python -m scripts.evaluate_ppo --action-example
make analyze
~~~

第一行使用验证集选定的 IQN 和 Double DQN，重新生成 1,500 条校准记录、3,600 条 IQN 测试记录和 600 条 Double DQN 复测记录。后两项分别评估两种奖励下的 PPO，共 1,800 条测试记录。统计程序输出风险曲线、配对区间、报告表格和课堂图表数据。若要同步更新所有导出文件，再运行下文的报告、放映、核验和 Notebook 构建命令。

## 用另外三个训练种子复核

前三个模型的均速对照在训练种子间有较大差异。为考察这种差异，另用训练种子 3、4、5 独立训练三个 IQN。训练设置与 T3-iqn 相同，首次重置使用分开的种子。各模型只根据 20 个验证回合选模。校准集改用 41000–41099，测试集改用 50000–50099。这批结果单独报告。以下命令会更新独立复核目录中的结果以及第 18 页所用的数据文件。

~~~bash
.venv/bin/python -m scripts.train_iqn_replication --verify-only
.venv/bin/python -m scripts.evaluate_iqn_replication --workers 8 --resume-dir dist/replication-cache
~~~

第一条命令核对清单中的三个模型及其训练日志、权重。第二条命令复现每批 1,500 个校准或测试回合。若要重新训练，在没有旧训练输出的副本中运行 `.venv/bin/python -m scripts.train_iqn_replication`，也可以用 `--seeds 3` 等选项分开进行。默认在 5 个验证环境中并行推进交通仿真，仍逐个执行单样本策略推理。加 `--serial-validation` 可恢复逐回合串行验证。已训练完毕的种子先核对再复用。原训练检查点只够用于推理，未保存优化器和经验回放。若需要从中断处继续训练，可在新项目副本中指定私有目录。

~~~bash
.venv/bin/python -m scripts.train_iqn_replication --state-dir dist/iqn-state
~~~

程序每 600 个环境步保存训练状态，包括网络、优化器、经验回放、八个环境的内部状态、日志和随机数状态。中断后用原命令继续。只使用本机这次训练自行创建的私有目录，恢复程序会反序列化其中的文件。完成后核对模型与日志，删除对应种子的临时状态。未指定该选项时，中断的种子会从头训练。

这次复核曾遇到训练进程中断。加入中断恢复功能后，我们用第 4,800 步的训练状态核对了继续训练所得的下一步观测、奖励、采样、损失和更新后的网络参数。另将训练种子 3 在第 3,000 步的两份权重逐项比较，结果相同。有关 PPO 的中断恢复方法见 [PPO 训练说明](PPO.md)。

## 复现原训练与全部材料

主实验每次训练使用 8 个并行环境。PPO 补充实验每次使用 5 个环境，采用独立的首次重置种子。以下命令中的 `--legacy-reset-seeds` 恢复原始种子分配。训练种子 2 对应的首批环境种子与原测试种子重合 8 个，训练种子 1 对应的首批环境种子与原验证种子也重合 8 个，详见[种子核验记录](../results/controls/reset_seed_audit.json)。

开展新实验时省略 `--legacy-reset-seeds`。此时首次重置从 1000001 开始，按训练种子分段分配环境种子，与验证和测试所用的种子分开。运行速度测试所得的建议并行环境数可能与原实验不同。

从头训练 PPO 前，请使用没有训练输出的新目录。已有选模清单时，程序会保留原目录。需要重跑并保留已有结果时，按 [PPO 说明](PPO.md)为两组分别指定新的输出路径。下列顺序用于从空的训练目录生成同名交付文件。

~~~bash
export PYTHONPATH=.
.venv/bin/python -m pytest -q
.venv/bin/python scripts/audit_sources.py
.venv/bin/python scripts/benchmark_speed.py
.venv/bin/python scripts/run_e0_calibration.py
.venv/bin/python scripts/train.py --tier P0 --num-envs 8 --legacy-reset-seeds
.venv/bin/python scripts/train.py --tier P1 --num-envs 8 --legacy-reset-seeds
.venv/bin/python scripts/train.py --tier P2 --num-envs 8 --legacy-reset-seeds
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/render_demo.py
.venv/bin/python scripts/plot_figures.py
.venv/bin/python scripts/analyze_statistical_rigor.py
.venv/bin/python scripts/analyze_review_round3.py
.venv/bin/python scripts/analyze_rq1_behavior.py
.venv/bin/python scripts/export_hud_data.py
.venv/bin/python scripts/analyze_shield_mechanism.py
.venv/bin/python scripts/eval_speedaware_shield.py
.venv/bin/python scripts/train_speedaware_shield.py --legacy-reset-seeds
PJ_SA_TIMESTEPS=30000 PJ_SA_SUFFIX=_full .venv/bin/python scripts/train_speedaware_shield.py --legacy-reset-seeds
.venv/bin/python scripts/evaluate_matched_rule.py
.venv/bin/python scripts/evaluate_risk_transfer.py
.venv/bin/python scripts/evaluate_risk_transfer.py --holdout
.venv/bin/python scripts/evaluate_risk_transfer.py --holdout-mask
.venv/bin/python scripts/replay_pair.py --export
.venv/bin/python -m scripts.train_ppo
.venv/bin/python -m scripts.evaluate_ppo
.venv/bin/python -m scripts.train_ppo --reward source
.venv/bin/python -m scripts.evaluate_ppo --reward source
.venv/bin/python -m scripts.evaluate_ppo --action-example
.venv/bin/python -m scripts.evaluate_tradeoff --workers 8
.venv/bin/python -m scripts.train_iqn_replication
.venv/bin/python -m scripts.evaluate_iqn_replication --workers 8
make analyze
.venv/bin/python scripts/generate_report_tables.py
.venv/bin/python scripts/export_iqn_demo.py
.venv/bin/python scripts/check_iqn_demo.py
.venv/bin/python scripts/plot_slide_figures.py
.venv/bin/python scripts/build_smooth_replays.py
.venv/bin/python scripts/compile_report.py
node scripts/export_classroom.cjs
.venv/bin/python scripts/final_verification.py
.venv/bin/python scripts/build_results_notebook.py
~~~

`scripts/compile_report.py` 只编译项目报告 `report/main.pdf`。课程提交的展示材料为 `slides/classroom_slides.pdf`。`scripts/export_classroom.cjs` 先从 HTML 导出课堂 PDF，再根据每页缩略图生成讲稿网页和 A4 讲稿 PDF，最后在离线浏览器中验证双屏联动。重新生成回放视频还需要 FFmpeg。

若已安装 Playwright，可将 `NODE_PATH` 指向相应模块目录。否则可在项目副本中依次运行 `npm install --no-save playwright` 和 `npx playwright install chromium`，或按[课堂放映说明](CLASSROOM.md)手动导出。

## 实现与统计方法

- 主实验使用 `highway-v0`，观测设置为 `K=8`、`see_behind=True`，目标速度为 `target_speeds=[15,20,25,30]`。四项奖励采用 `normalize_reward=False`。归一化奖励对照组 T1-norm 采用 `normalize_reward=True`。
- 向量环境采用 Gymnasium 1.4 的 `AutoresetMode.SAME_STEP`。经验回放中，回合末步的转移使用 `final_obs` 和 `final_info["safe_mask"]`。下一回合使用 `current_obs` 和 `current_safe_mask`。
- 训练时启用动作掩码的模型仅在可选动作中随机探索。计算时序差分（TD）目标时，按 `next_safe_mask` 限制下一状态的候选动作。其他模型在经验回放中的掩码各项均为真。
- 评估 IQN 时，将区间 `[0, alpha_eval]` 等分为 32 段，取各段中点作为分位点。相同 α 下的各次计算使用相同的分位点。
- 主实验按测试种子配对，先对训练种子取平均，再进行 10,000 次配对 Bootstrap。补充分析对训练种子和测试种子分别重采样。两种方法都报告 95% 置信区间。差值区间包含零时，现有数据不足以确定差异的方向。

## 生成提交包与放映包

~~~bash
python3 scripts/package_course.py --classroom-only
python3 scripts/package_course.py
~~~

第一条命令仅生成 `RL-Classroom.zip`，包含 HTML、PDF、讲稿、离线交互图及三段备用视频。第二条命令同时生成放映包和完整提交包 `RL-Submission.zip`。完整提交包还包含报告、源码、运行说明、可执行 Notebook、实验数据和选定的模型权重。

压缩包默认保存到 `dist/`。指定 `--output-dir ..` 可将压缩包保存到项目上一级目录。打包程序只读取已有材料，不会启动训练或上传文件。
