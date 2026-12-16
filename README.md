# 高速公路换道决策

复旦大学《强化学习与智能决策》2026 秋季课程项目 · 刘林昊、郭宇翔

[课堂演示 HTML](slides/standalone.html) · [逐页讲稿](slides/speaker_notes.html) · [展示 PDF](slides/classroom_slides.pdf) · [项目报告](report/main.pdf) · [实验结果 Notebook](project_results.ipynb) · [复现手册](docs/REPRODUCE.md)

前车开得慢，左后方又有车接近。这时应该换道超车，还是先减速跟车？我们在 HighwayEnv 的四车道高速公路上做了仿真实验，比较两种选择动作的方法对碰撞率和平均车速的影响。

在标准车流中，我们用同一组模型和相同的初始车流，每种方法各测了 300 个回合。将动作的评分从全部回报的均值改为最低四分之一回报的均值后，**发生碰撞的回合从 97 个减少到 7 个，平均车速也从 23.19 m/s 降至 20.84 m/s**。

[![课堂演示中的换道场景、配对回合、车速与碰撞率曲线和单步推理](docs/assets/preview.jpg)](docs/CLASSROOM.md)

## 快速开始

用 Chrome 或 Edge 打开本地 HTML 即可离线放映，无需安装 Python。收到压缩包后先完整解压。从 GitHub 单独下载时，请把 [standalone.html](slides/standalone.html) 和 [speaker_notes.html](slides/speaker_notes.html) 放在同一目录。

| 你想做什么 | 先打开 | 操作 |
|---|---|---|
| 查看展示 | `standalone.html` | 点击右下角的“全屏”。从“目录”跳到第 24–26 页，可以看三段仿真回放。 |
| 双屏讲解 | `speaker_notes.html` | 将电脑显示模式设为“扩展”。点击“打开投影”，把新窗口移到投影屏并全屏。在讲稿窗口点击“开始计时”，用“下一页”同步翻页。 |
| 核对实验结果 | [运行手册](docs/REPRODUCE.md) | 在项目根目录运行 `make example` 可以直接查看第 17 页的配对记录，无需训练模型。 |

**第一次排练**可以先试第 25 页。依次点击“第 2 步”“单步推理”“切换到 α = 0.23”，所选动作会从向右换道变为减速。点击“返回回放”继续。讲稿中浅绿色的操作提示和按钮名称不用念。

汇报限时 15 分钟，随后有 5 分钟问答。正文共 27 页，与展示 PDF 一一对应。第 28 页是答疑目录，第 29–40 页分别回答 12 个问题。点击讲稿中的“问答”可以先查阅答案，投影画面保持不变。详见[放映与排练指南](docs/CLASSROOM.md)。

## 交付物

| 用途 | 压缩包 | 解压后从哪里开始 |
|---|---|---|
| 课程提交 | `RL-Submission.zip` | 打开 `00-材料目录与快速运行.txt`。项目报告在 `pj/report/main.pdf`，代码与运行说明见 `pj/README.md`，展示材料为从 HTML 导出的 `pj/slides/classroom_slides.pdf`。 |
| 课堂放映与排练 | `RL-Classroom.zip` | 打开 `00-放映说明.txt`。两个 HTML 都在解压目录的第一层。另附展示和讲稿的 PDF、可编辑讲稿、交互图及 `videos/` 下的三段备用视频。 |

两位组员均须上传提交包，可以使用同一份文件。课堂放映只需 `RL-Classroom.zip`。两个包使用相同的展示和讲稿，提交包里对应的文件在 `pj/slides/` 下。讲稿按两位组员的分工编写，排练时请核对第 1 页的开场白和第 10、22 页的交接词。

## 主要实验结果

### 风险参数对碰撞率和车速的影响

隐式分位数网络（IQN）估计每个动作的回报分布。参数 α 决定计算平均值时取多少比例的低回报。α = 1 时使用全部回报，α = 0.25 时只取最低的四分之一。策略选择平均值最高的动作。

每批测试用 3 个模型和 100 组初始车流组成 300 对回合。每对回合使用同一个模型、同一组初始车流，分别取 α = 1 和 α = 0.25。两组均未使用动作掩码，每回合最长 40 秒。

| 标准车流 | 碰撞回合数（α = 1） | 碰撞回合数（α = 0.25） | 平均车速变化（m/s） |
|---|---:|---:|---:|
| 原测试 | 97 | 7 | 23.19 → 20.84 |
| 沿用原模型，更换初始车流 | 102 | 4 | 23.19 → 20.73 |
| 另训 3 个模型，用新车流复核 | 103 | 9 | 23.46 → 20.46 |

第 17 页可以查看具体回合。点击“样本一”，左边的车一开始就加速了，第 6 秒发生了碰撞。右边先减速，开满了 40 秒。点击“样本二”，这次左边开满了 40 秒，右边在第 9 秒发生了碰撞。原测试中有 92 对只在左边碰撞，另有 2 对只在右边碰撞。

原测试和验证集分别有 8 个初始车流种子与训练时重合。复测更换了测试种子，但沿用了原来选出的模型。独立复核时，训练、验证、校准和测试分别使用不同的种子。详见[配对结果](results/controls/risk_replication.csv)、[独立复核](results/replication/summary.json)和[实验记录](results/README.md)。

### 碰撞减少是否只因为车开得慢了？

我们给 α = 1 的策略加了一条减速规则。车速超过阈值时，把保持和加速改为减速，换道指令照常执行。用另一批车流校准规则，使平均车速接近 α = 0.25 的策略。下表用 IQN（α = 0.25）的碰撞率减去均速对照的碰撞率。

| 测试 | IQN（α = 0.25） | 均速对照（加权估计） | 碰撞率差及 95% 置信区间（百分点） |
|---|---:|---:|---:|
| 原测试 | 2.33% | 8.94% | −6.61 [−13.23, 1.07] |
| 复测 | 1.33% | 10.11% | −8.78 [−14.00, −3.59] |
| 独立复核 | 3.00% | 11.78% | −8.78 [−16.39, −2.97] |

原测试中两组平均车速只差 0.05 m/s，碰撞率差的置信区间包含零。复测和独立复核的区间都低于零。独立复核中，α = 0.25 的策略平均仍慢了 0.23 m/s。即使均速接近，两组的速度分布和减速时机也可能不同，因此结果只适用于这条减速规则。第 18 页可切换三批结果，详见[校准方法](docs/TRADEOFF.md)和[交互图](docs/tradeoff.html)。

<details>
<summary>其他策略的表现与动作掩码实验（第 15、19–22 页）</summary>

下表采用标准车流原测试结果，各组都未使用动作掩码。学习策略使用相同的分项奖励，每个模型训练 30,000 步。

| 策略 | 平均车速（m/s） | 碰撞回合数 | 碰撞率 |
|---|---:|---:|---:|
| 规则策略 | 25.54 | 1 / 100 | 1.00% |
| Double DQN | 28.53 | 283 / 300 | 94.33% |
| PPO，每步选概率最大的动作 | 26.08 | 227 / 300 | 75.67% |
| IQN，α = 1 | 23.19 | 97 / 300 | 32.33% |
| IQN，α = 0.25 | 20.84 | 7 / 300 | 2.33% |

按最大概率选动作时，三个 **PPO 模型**只选过加速和减速。保持权重不变，改为按概率采样后，出现了 267 次换道指令，碰撞回合数增至 264 个。另用归一化奖励重新训练后，按最大概率选动作，原测试有 13 个回合发生碰撞，复测有 7 个。两组的奖励权重和换道代价也有变化，无法单独估计归一化的影响。详见 [PPO 实验](docs/PPO.md)。

**动作掩码**根据车道边界、车距和接近速度排除部分动作。在拥挤车流中，α = 0.25 且仅在测试时使用掩码的 IQN 碰撞率为 2.67%，规则策略为 12%。前者的平均车速低了 3.23 m/s。在标准车流中，同一 IQN 策略在原测试的 300 个回合中未发生碰撞，复测的 300 个回合中有 2 个发生了碰撞。详见[分车流比较](results/controls/rule_vs_combined.csv)。

</details>

## 外部资源与本组工作

| 外部资源或已有方法 | 本组工作 | 实现与记录 |
|---|---|---|
| [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) 模拟道路、周围车辆的运动和碰撞。[Gymnasium](https://gymnasium.farama.org/) 提供交互接口。 | 检查前车漏检率和默认奖励的取值范围，实现四项奖励、随机减速场景和与学习策略使用相同观测的规则策略。 | [环境封装](envs/make_env.py) · [奖励](envs/reward_wrapper.py) · [规则策略](agents/rule_baseline.py) |
| [Double DQN](https://arxiv.org/abs/1509.06461) 和 [IQN](https://proceedings.mlr.press/v80/dabney18a.html) 提供算法基础。[PyTorch](https://pytorch.org/) 提供自动微分。 | 实现两种算法，训练时区分回合终止与时间截断，测试时固定权重并改变分位点的取值区间。 | [网络与策略](agents/iqn_agent.py) · [训练](scripts/train.py) · [评估](scripts/evaluate.py) |
| [PPO](https://arxiv.org/abs/1707.06347) 与[广义优势估计](https://arxiv.org/abs/1506.02438) | 实现离散动作的策略网络和价值网络，固定训练步数、奖励和测试条件，另比较测试时按概率采样和按最大概率选动作的结果。 | [策略与更新](agents/ppo_agent.py) · [训练和验证](docs/PPO.md) · [两种奖励的比较](results/ppo/reward_comparison.csv) |
| 车速阈值与独立校准 | 固定 IQN 模型，仅按本车速度改写部分纵向动作。先用另一组初始车流校准均速，再配对比较碰撞率。 | [仿真](scripts/evaluate_tradeoff.py) · [配对估计](scripts/analyze_tradeoff.py) · [图中数据](results/tradeoff/points.csv) · [新模型复核](scripts/evaluate_iqn_replication.py) |
| 运动学车距、碰撞时间与配对 Bootstrap | 比较固定和随车速变化的前车净距阈值，在相同的测试种子下比较碰撞率和平均车速，再用新种子复测。 | [动作掩码](envs/kinematics.py) · [配对分析](scripts/analyze_risk_controls.py) |
| [KaTeX](https://katex.org/) 用于公式排版，[Noto CJK](https://github.com/notofonts/noto-cjk) 提供中文字体。 | 同步显示回放画面与各步动作得分，用 JavaScript 载入模型权重进行单步推理，制作支持双屏放映的讲稿。 | [网页推理](slides/iqn.js) · [核对记录](results/controls/iqn_demo_check.json) · [放映源文件](slides/index.html) |

离线放映文件包含脚本与字体的许可说明。许可原文见 [KaTeX 0.16.11](slides/vendor/katex/LICENSE)、[Noto Sans SC](report/fonts/OFL.txt) 和 [Noto Serif SC](slides/fonts/OFL-Serif.txt)。

## 项目目录

| 目录 | 内容 |
|---|---|
| [slides/](slides/) | [展示源码](slides/index.html)、[讲稿源文件](slides/speaker_notes.md)、[打印讲稿](slides/speaker_notes.pdf)和离线放映文件 |
| [report/](report/) | [报告源码](report/main.tex)、项目报告、图表和排版文件 |
| [agents/](agents/) · [envs/](envs/) · [configs/](configs/) | 学习算法、规则策略、仿真环境和[实验配置](configs/exp_registry.py) |
| [scripts/](scripts/README.md) · [tests/](tests/) | 训练、评估、统计分析、材料生成和单元测试 |
| [results/](results/README.md) | 逐回合数据、统计结果、[调试与失败记录](results/tuning_notes.md)和演示视频 |
| [docs/](docs/) | [放映指南](docs/CLASSROOM.md)、[复现手册](docs/REPRODUCE.md)和[展示材料修订记录](docs/history/presentation.md) |

## 实验复现

以下命令在含有 `Makefile` 的项目根目录运行。使用完整提交包时，先进入解压后的 `pj/` 目录。

### 核对已有记录

以下两条命令只用到 Python 3.11 标准库。第一条检查项目文件和实验数据，第二条读取第 17 页“样本一”的两个回合，训练种子为 0，测试种子为 20002。

```bash
make check
make example
```

### 重新仿真

完整提交包提供验证集选出的 51 份模型权重。Git 仓库保留了实验记录和网页推理所用的参数。若从仓库开始，请先按[复现手册](docs/REPRODUCE.md)补齐模型权重。以下命令适用于 Linux 和 Python 3.11。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make test
make demo
```

`make demo` 会重新运行“样本一”，并核对碰撞结果、行驶时间、平均车速和累计回报。要复现“样本二”，运行 `.venv/bin/python scripts/replay_pair.py --train-seed 1 --episode-seed 20016`。

### 生成交付包

压缩包由打包脚本生成，默认写入 `dist/`。运行 `make classroom` 即可从仓库生成放映包。要同时生成两份压缩包，请备齐上述权重，将课程说明 `2026Fall_RL_Course_Project.pdf` 放在项目根目录的上一级，再运行 `make package`。其他命令见 `make help`。
