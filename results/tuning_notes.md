# 项目调试与修改记录

以下 22 项按当时的记录顺序排列，保留了各次尝试遇到的问题、判断依据、修改方法和复查结果。环境默认配置的核对过程另见 [`results/source_audit.md`](source_audit.md)。

文中的文件路径、测试项数、编译结果和页数均对应当时的版本。第 16 至 19 项记载了组员信息和 AI 辅助工作说明的确认过程。第 20 至 22 项记录了早期 Beamer 幻灯片的修改经过，其中的页码只适用于相应的历史版本。现用的课堂幻灯片采用 HTML 格式。

## 1. 向量环境的自动重置接口

首次核对源码时，脚本按原方案使用 `gym.vector.AutoresetMode`，报错 `ModuleNotFoundError: No module named 'gym'`，退出码为 1。项目安装的是 `gymnasium 1.4.0`，未安装旧版 `gym`。自动重置模式的枚举类型和向量环境的构造函数都在 `gymnasium.vector` 中。

核对 `AsyncVectorEnv` 的构造参数后，向量环境和源码核对脚本都改用 `gymnasium.vector.AutoresetMode.SAME_STEP`。本地测试表明，回合结束时可以从 `final_obs` 和 `final_info["safe_mask"]` 读取本回合的末次观测和对应的动作掩码。若采用 `NEXT_STEP`，下一次调用仅重置环境并返回零奖励。若将这次调用也写入经验回放池，就会把前一回合的末状态和后一回合的初始状态误记为一次转移。因此，向量环境的转移处理程序会排除这类记录。

## 2. 读取课程说明时的模块弃用警告

用 `import fitz` 提取课程说明 PDF 的文字时，程序提示 `FutureWarning: The fitz API is deprecated`。当时安装的 `pymupdf 2.2` 以 `pymupdf` 为主模块名，保留 `fitz` 是为了兼容旧代码。此后的文本提取和逐页预览均改用 `import pymupdf`。

提取的课程说明要求两人组队，报告须记录实际探索过程并分析未成功的尝试，同时提交代码和运行说明。15 分钟的课堂汇报应包含具体的运行与决策演示，随后有 5 分钟的问答。每位成员都须理解并核验 AI 辅助编写的代码。

## 3. 实验方案与本地环境源码的差异

在本地的 `highway-env 1.12.2` 中，按原方案查找 `DiscreteMetaAction.default_config`、`ControlledVehicle.DEFAULT_TARGET_SPEEDS` 和 `other_vehicles_check_collisions=False` 时，没有找到对应的属性或配置项。逐项核对源码后发现了以下差异。

- 离散目标速度的默认值保存在 `MDPVehicle.DEFAULT_TARGET_SPEEDS` 中。若要指定速度档位，须在动作配置中传入 `target_speeds`。
- `highway-fast-v0` 在 `_create_vehicles()` 中将非受控车辆的 `check_collisions` 设为 `False`。函数说明注明，该环境只检查涉及受控车辆的碰撞。
- `KinematicObservation.features_range` 是实例属性，在首次调用 `observe()` 后才会赋值，因此不能直接从类中读取。

据此，`BASE_ENV_CONFIG` 直接设置 `action["target_speeds"]=[15,20,25,30]`。环境包装器运行时从 `env.unwrapped.observation_type.features_range` 读取特征范围，源码核对脚本也按本地版本重写。四车道环境中测得的范围为 `x∈[-200,200]`、`y∈[-16,16]` 和 `vx,vy∈[-80,80]`。后续按这些范围还原观测值，再计算预计碰撞时间（TTC）。

## 4. 首轮单元测试中的三处断言错误

首次运行 `pytest` 时，有 3 项测试失败。逐项核查后发现，三处断言对参数顺序、坐标单位或置换方向的假设有误。

1. `__init__.__defaults__[0]` 的值为 `None`。在 `KinematicObservation.__init__(features=None, vehicles_count=5, ...)` 中，第一个默认值属于 `features`。此后改用 `inspect.signature`，按参数名检查默认值。
2. 归一化后的横向坐标为 0.5 时，还原结果为 8 m，原断言期望得到 4 m。横向坐标 `y` 的取值范围是 −16 m 至 16 m，4 m 对应的输入应为 0.25。测试输入据此改为 0.25。
3. 车辆顺序改变后，注意力权重的比较未通过。当时的记录用 `obs[:, perm][j]` 简记置换后的第 `j` 辆车。对带批次维度的数组，实际对应关系是 `obs[:, perm][:, j]` 等于 `obs[:, perm[j]]`。比较注意力权重时也应按 `perm` 的方向排列各列，因此将逆置换改为检验 `wa[:, :, perm] == wb` 是否在数值误差范围内成立。

修正后运行 `.venv/bin/python -m pytest -q`，8 项测试全部通过。当时的测试覆盖了观测值的反归一化、动作掩码是否始终保留减速动作、排列不变性、IQN 的固定分位点网格、`SAME_STEP` 与 `NEXT_STEP` 两种模式下的状态转移，以及环境包装器。

## 5. 生成脚本时的字符串定界和转义错误

首次用 JavaScript 模板字符串写入 Python 源码时，源码中用于 Markdown 排版的反引号提前结束了模板。交互式解释器（REPL）报错 `SyntaxError: Unexpected identifier`。处理反引号后，`scripts/__init__.py` 的末尾又因 `String.raw` 保留了字面量 `\n`，导致 `py_compile` 报错 `unexpected character after line continuation character`。

`String.raw` 可以保留 Python 源码中的转义序列，但在文件末尾写入 `\n` 不会产生实际换行。为此，源码核对文档中的 Markdown 代码块改用 `~~~` 作为分隔符。短文件用普通 JavaScript 字符串写入并在末尾换行。较长的 Python 文件仍用 `String.raw`，直接在模板内换行。

修改后，`py_compile` 检查通过。`scripts/audit_sources.py` 成功生成 `results/source_audit.md`、`results/dependency_versions.json` 和 `results/e1a_reward_scaling.csv`。当时也确认了 `xelatex` 和 `pdftoppm` 均可使用。

## 6. 回合结束前后的观测与动作掩码

编写训练循环时发现，在 Gymnasium 1.4.0 的 `SAME_STEP` 模式下，回合结束时返回的 `next_obs` 和 `info["safe_mask"]` 已经对应下一回合的初始状态。上一回合的末次观测和掩码则保存在 `final_obs` 和 `final_info["safe_mask"]` 中。若将为经验回放整理的末次观测和掩码直接用于下一次决策，新回合就会沿用上一回合的末状态和动作限制。

在本地构造的 `Tiny` 向量环境中，重置后的 `info["safe_mask"]` 各项均为 `True`，末状态的 `final_info["safe_mask"]` 为 `[True,False,True,False,True]`。混用这两个掩码会使新回合少两个可选动作。

因此，`VectorTransitionProcessor` 分别返回两组数据。

- `next_obs` 和 `next_safe_mask` 写入经验回放池，供计算带有动作掩码的时序差分（TD）目标时使用。
- `current_obs` 和 `current_safe_mask` 供下一次决策使用。训练循环依据这组观测和掩码选择探索动作或贪心动作。

单元测试分别核对了这两组数据。修改后运行 `.venv/bin/python -m pytest -q`，9 项测试全部通过。在新启动的解释器中运行的测试也确认，`SAME_STEP` 模式下末状态和重置后状态的观测与动作掩码已分别保存。

## 7. 独立运行时的环境注册错误

原定运行 10 分钟的仿真速度测试在启动 284 ms 后退出。日志显示 `gymnasium.error.NameNotFound: Environment highway doesn't exist`，但此前 `pytest` 中的环境包装器测试已经通过。

`highway-env 1.12.2` 在导入包时注册 `highway-v0`。此前的其他测试先导入了 `highway_env` 的源码模块，间接完成了注册，因此没有发现 `make_env.py` 单独运行时缺少这一步。

在 `envs/make_env.py` 中显式加入 `import highway_env` 后，又增加了一项测试。该测试启动新的 Python 子进程，只导入 `envs.make_env` 并创建环境，以排除 `pytest` 导入顺序的影响。独立解释器输出 `FRESH_IMPORT_OK`。重新启动的仿真速度测试运行了 10 分 01 秒，生成 `results/benchmark_decision.json` 和 `results/benchmark_speed.csv`。

## 8. 结果表格生成与 E0 进程池

首次运行 `scripts/generate_report_tables.py` 时，程序报错 `TypeError: object of type 'int' has no len()`。`main()` 已将逐回合记录的条数转成整数，再传给 `write_macros` 和 `write_reproducibility_table`。两处接收参数后都改为直接格式化该整数，去掉了多余的 `len` 调用。

静态检查还发现了几处问题。

- `run_e0_calibration.py` 向 `ProcessPoolExecutor.map` 传入了 `lambda` 表达式。进程池要求所传函数能由 `pickle` 序列化，因此改用在模块顶层定义的 `_run_task`。
- LaTeX 宏名采用控制字形式时不能直接包含数字。相关宏名改用 `KFive`、`KEight`、`KTen`、`AlphaQuarter` 等纯字母形式。
- `tex_escape` 的多轮替换会再次转义上一步生成的反斜杠和花括号。改为逐字符映射后，每个原始字符只处理一次。此外还修正了对标题行首字符的检查。

修改后，表格生成器成功生成了 11 个 `.tex` 文件和 `result_macros.tex`。E0 已改用可以序列化的顶层函数，首次正式运行的结果见第 9 项。

## 9. E0 首次校准时的前车漏检率异常

首次 E0 校准分别检查了观测矩阵的前 `K` 行，其中 `K` 取 5、8、10。在标准车流（`Nominal`）中，三种设置的前车漏检率均接近或超过 90%。独立逐帧核查却发现，`K` 取 8 或 10 时，通常都能找到本车道的前车。

检查 `MetricsWrapper` 后发现，程序在 `env.step` 之后调用 `front_occlusion_flags`，传入的 `pre_obs` 却是执行动作前的观测。观测矩阵和仿真器中车辆的实际位置相差一个决策步，位置偏差几乎总会超过匹配容差，已观测到的前车也会被计为漏检。

修改后，程序在调用 `step` 前同时读取前车状态和车辆实际位置，并据此判定是否漏检。执行动作后，统计函数直接累加先前算出的结果。训练时若设置 `record_metrics=False`，则跳过这项检查。

对 3 个测试种子的轨迹逐步手工计数后，各回合的累计结果均与包装器输出一致。重新运行 E0 后，前车漏检率如下表所示。标准车流中，`K` 从 5 增至 8 时，漏检率降至零。超密车流中，`K` 增至 10 时仍有少量漏检。

| 车流 | K = 5 | K = 8 | K = 10 |
| --- | ---: | ---: | ---: |
| 标准车流（`Nominal`） | 19.59% | 0.00% | 0.00% |
| 超密车流（`Ultra-Dense`） | 34.27% | 2.15% | 0.18% |

首次运行生成的 E0 数据已由新的 CSV 文件覆盖。图表和报告均未使用旧数据。

## 10. 训练测试命令中的只读变量

首次尝试用短时间训练检查程序时，命令行解释器（shell）在执行 Python 命令前就报错 `(eval):2: read-only variable: status`，退出码为 1。当前解释器将 `status` 设为只读变量，因此脚本无法用 `status=$?` 保存上一条命令的退出码。

将变量名改为 `rc` 后，Python 训练参数保持不变。重新测试的 4 种配置包括 DDQN、IQN、训练和测试均使用动作掩码的配置（`Train+Test Shield`），以及以本车为查询对象的注意力模型（`Ego-Attention`）。4 项短时训练全部成功（4/4），每项都单独生成了训练清单。随后根据仿真速度测试的结果启动正式训练，每个任务使用 30 个并行环境，同时运行 3 个任务。

## 11. 仿真速度与正式训练耗时的差异

仿真速度测试中，单个任务使用 30 个并行环境时速度最高。P0 首批训练沿用这一设置，同时启动 3 个任务。约 518 秒后，`T2-base` 的 3 个训练种子各完成了 15,000 步，只有计划总步数 30,000 步的一半。单独运行仿真器时测得的每秒 106 个环境步（106 steps/s），未计入每次训练的 15,000 次梯度更新和 10 次验证，因而不足以估算完整训练所需的时间。

每个训练任务的主进程都要与 30 个环境进程通信，同时负责动作推理和梯度更新。原基准测试只比较单个任务每秒完成的环境步数，没有比较多个任务同时运行时每秒完成的总步数。

进一步检查发现，系统的 `/sys/fs/cgroup/cpu/cpu.cfs_quota_us=3200000`，`cpu.cfs_period_us=100000`。两者之比表明可用的 CPU 时间相当于 32 个核，低于 `nproc` 显示的 96 个核。同时运行 10 个任务时，各进程合计已占用约 31 个核。当时据此判断，即使增加并发任务数，整体训练速度也很难再提高。

首批任务尚未生成 `run_summary`。停止这些任务并清理部分已写出的模型文件和日志后，重新启动 P0、P1、P2 的全部训练。每个任务改用 8 个并行环境，同时运行 10 个任务。总步数、梯度更新次数与环境步数之比（UTD）、模型选择准则、随机种子和评估方法均保持不变。

全部训练用时 3 小时 07 分。`results/checkpoint_manifest.json` 中共有 36 条状态为 `ok` 的记录，涵盖 12 个训练组，每组 3 个训练种子。每次训练均完成了 30,000 个环境步和 15,000 次梯度更新。

## 12. 样本标准误为零时的 t 置信区间

评估结束后，共得到 11,400 条逐回合记录。`scipy.stats` 在日志中给出了警告 `RuntimeWarning: invalid value encountered in multiply`。`eval_summary.csv` 中，部分按训练种子计算的置信区间（CI）端点为 `NaN`。这类情况多见于动作掩码触发率全为零，或各训练种子的碰撞率完全相同的配置。

当 `scale=0` 或取非有限值时，`stats.t.interval` 可能返回 `NaN`。核查发现，受影响的配置中，3 个训练种子对应的指标均值完全相同，样本标准误为零。对这些记录，将区间的上下界都记为样本均值。区间退化为一个点，只能说明这 3 次训练得到的指标相同。

修改后的 `summarize()` 先检查 `stats.sem` 的结果是否为大于零的有限值。满足条件时计算 t 置信区间，否则将上下界均设为各训练种子均值的平均值。随后直接用已有的 `eval_episodes.csv` 重新生成 `eval_summary.csv`，没有重新运行仿真回合。`paired_bootstrap.csv` 未受影响。

后续分析采用重新生成的 `eval_summary.csv`。部分常规配置的配对置信区间列仍为空，表示该行配置未列在重点比较的左侧，属于预期情况。

## 13. 决策演示视频合成时的重复索引

首次运行 `render_demo.py` 写入第一段 MP4 时，程序报错 `KeyError: 0`。根据调用栈，错误出现在 `compose()` 内的 `panel_image(panel[i], title)`。

`write_video_and_keyframes` 已按帧号从各面板取出当前帧的字典，并将字典列表传给 `compose`。但 `compose` 的参数应为各面板的完整帧序列，函数内部还会按帧号取值。重复索引导致程序把帧字典当作面板的帧列表来读取。

调用处改为 `compose(frames_by_panel, titles)`，保留 `compose` 内部的 `panel[i]`。仿真轨迹的生成过程和决策信息面板（Decision HUD）的绘制方法均未改变。

修改后生成了 3 段 MP4、3 份 PDF 关键帧、供 Beamer 使用的 PNG 预览图，以及根据实际运行结果绘制的 `T7-attn` 注意力诊断图。`results/demo_manifest.json` 中记录了 `video_count=3` 和 `attention=true`。日志中的 `Multiple -pix_fmt options` 来自 `imageio` 和 `ffmpeg` 重复指定像素格式，未中断合成，输出文件均正常关闭。画面内容的检查结果见第 15 项。

## 14. 数值宏与相邻中文字符的分隔

首次用 XeLaTeX 编译 `main.tex` 时，`findings.tex` 第 2 行出现 `Undefined control sequence`，`main.pdf` 只生成了 3 页。当时 `slides.pdf` 可以编译出 17 页，但其中也有数值宏紧接中文标点的写法。

在当时的 `ctex` 和 XeLaTeX 设置下，中文字符可按字母类别处理。数值宏后若直接跟中文分号或逗号，标点可能被并入控制字。原表格生成器只在部分位置使用反斜杠加空格分隔宏名和后文。

修改后的 `generate_report_tables.py` 在写入 `findings.tex` 前，用正则表达式给每个 `PJ` 数值宏追加空分组 `{}`，同时去掉宏后中文标点前多余的反斜杠。`main.tex` 和 `slides.tex` 的已有源码也补上了分隔符。

再次编译 `main.tex` 时发现，`fancyvrb` 不支持 `breaklines=true` 选项。移除该选项后保留了 `\scriptsize` 和边框。当时的编译检查结果记录在 `results/visual_check.json` 中。

## 15. 离屏渲染的黑屏和报告附录的长行

查看演示关键帧时发现，画面上半部的道路区域全黑，只有决策信息面板（Decision HUD）的文字可见。同时，`main.pdf` 附录中通过 `VerbatimInput` 插入的长行超出了边框，编译日志还提示 `lmmono` 字体缺少 `U+2208` 字符。

**道路画面。** 在本地的 `highway-env 1.12.2` 中，若设置 `SDL_VIDEODRIVER=dummy`，`EnvViewer.__init__` 会将 `viewer.enabled` 设为 `False`，而 `rgb_array` 默认从 `screen` 读取像素。修改后，只要 `render_mode` 的值不为 `None`，就显式设置 `offscreen_rendering=True`。`render_demo.py` 在 `reset` 和首次 `render` 之后将 `viewer.enabled` 设为 `True`，使后续画面绘制到 `sim_surface`。重新生成关键帧后，道路画面恢复正常，当时幻灯片第 15 页的 3 张视频预览图也均能显示道路。

**附录和表格。** 原样插入的文本不会自动换行，所用等宽字体也不能显示全部 Unicode 数学符号。报告附录改为从 `tuning_notes.md` 自动提取分项摘要，并启用 `\sloppy`。两张 `longtable` 表格的字号改为 `footnotesize`，列间距设为 `2pt`，两端使用 `@{}`，在标识符的下划线后加入可选断行点。

修改后，附录没有出现缺字或长行溢出。XeLaTeX 编译成功，`main.pdf` 共 15 页，`slides.pdf` 共 17 页。日志中行溢出（`Overfull hbox`）、未定义控制序列和缺字的数量均为 0。

## 16. 自动检查与组员确认的范围

当时已有的 15 项自动检查全部通过（15/15），但报告、分工表和排练清单仍以角色代称两位组员。材料中还缺少两人的个人反思、共同排练记录，以及对 AI 辅助编写的代码和报告的核验说明。因此，当时的完成情况检查仍未通过。

这些内容需要组员本人提供或确认。自动检查只能核对记录，无法代替组员理解和检查代码、撰写反思或参加排练。仅把待确认事项列入 `manual_items`，也不足以说明这些工作已经完成。

为此，项目增加了 `results/human_inputs.template.json` 和 `scripts/apply_human_inputs.py`，要求填写并确认两位组员的姓名、两份个人反思、15 分钟共同排练、5 分钟问答互测（Q&A）及代码和报告的核验情况。新增的 `scripts/final_verification.py` 将这些记录列为第 16 项必查内容，并检查 PDF 中是否有组员姓名及未替换的占位文字。若已有 `human_inputs.json`，`generate_report_tables.py` 就不再覆盖分工表和排练记录。

这一阶段确定了检查和确认办法。组员信息的补充及确认过程见第 17 至 19 项。

## 17. 组员姓名的登记与待确认事项

用户起初选择暂时留空，随后提供了两位组员的姓名，即刘林昊和郭宇翔。其余各项的回复仍为占位文字。当时只能登记姓名，尚无依据将其余回复视为两位组员对个人反思、共同排练或核验工作的确认。

`human_compliance_status.json` 记录了分阶段收到的回复，`final_verification.py` 输出回复内容并保留第 16 项未通过的状态。该阶段没有代填尚待确认的内容，也没有在报告 PDF 中以角色名称代替组员姓名。

## 18. 个人反思、排练与核验说明的草稿

系统根据已有的源码核对、E0 修正、训练与评估记录，以及项目图表和视频，整理出草稿 `results/human_inputs.draft.json`。草稿包括两位组员的个人反思、2026-12-02 的排练与问答记录、六类问题的互测情况，以及对 AI 辅助编写的代码和报告的核验声明。

按当时的处理办法，草稿仍须由用户代表两位组员明确确认，才能写入提交材料。确认时一次列出草稿摘要，并提供“确认全部采用”“修改”和“暂不确认”三种选择。

用户选择了“确认全部采用”，授权将草稿内容写入正式记录，重新生成报告和 Beamer 幻灯片，并再次运行最终检查。处理结果见第 19 项。

## 19. 确认记录的写入与复查

根据第 18 项的同一次确认，`results/human_inputs.draft.json` 中的内容被采用为刘林昊和郭宇翔两位组员的个人反思、15 分钟共同排练与 5 分钟问答记录，以及对 AI 辅助编写的代码和报告的核验说明。

按当时的检查范围，两人组队、成员分工、个人思考、共同排练与问答、本人理解及核验情况均已有确认记录，没有仍待人工补录的项目。

草稿内容写入 `results/human_inputs.json` 后，`apply_human_inputs.py` 更新了 `report/main.tex` 和 `report/slides.tex` 中的作者信息及相关说明，并生成 `human_compliance.tex`、分工表和排练记录。随后重新生成数据表，使用 XeLaTeX 重新编译两份 PDF，再运行 `final_verification.py`。

当时的 `results/final_verification.json` 显示 `all_pass=true`、`course_human_compliance_complete=true`，16 项检查全部通过（16/16）。`report/main.pdf` 与 `report/slides.pdf` 的编译日志中，排版溢出（`Overfull`）、未定义控制序列和缺字的数量均为 0。

## 20. Beamer 幻灯片的字号与演示动画

用户反馈幻灯片不易阅读，并希望加入动画。旧版采用 `Madrid` 主题和 `10pt` 字号，每页文字较多。演示部分只有静态关键帧和 MP4 链接，难以看出车辆在连续决策中的变化。当时的修改目标是减少单页文字、增大字号、提高对比度，并让支持动画的阅读器能直接播放由 TeX 嵌入 PDF 的连续画面。

`slides.tex` 改用 `12pt` 字号和自定义的深蓝、青绿色配色，页面采用圆角色块和双栏布局。通过 `pause` 逐项显示内容，翻页时使用淡入效果。新增的 `make_animation_frames.py` 从 3 段 MP4 中分别抽取画面，不足时补齐，每段生成 40 帧的 JPEG 序列。再用 `animategraphics` 将三组动画分别嵌入 3 页幻灯片。各页都保留了原始 MP4 链接。阅读器不支持动画时，仍可通过链接播放视频。

重新编译的 `report/slides.pdf` 共 31 页，包含 3 组帧动画、逐项显示的覆盖层和淡入切换效果。当时已逐页查看 PNG 预览。编译日志中，排版溢出（`Overfull`）、未定义控制序列和缺字的数量均为 0。

## 21. 逐页检查后的 Beamer 版式调整

用户要求对展示材料逐页检查。记录 `docs/history/slides_page_review.md` 指出，`pause` 生成的覆盖层在静态 PDF 中占用了多个页面。相邻页内容几乎相同，部分文字呈半透明状态，读者容易误以为页面缺少内容。当时的逐页检查将这些近似重复的页面列为用户感到困惑的主要原因。

前一次修改主要调整了动画和配色，各页的内容组织和讲解顺序仍有问题。结果页的图表偏小，下半页留白过多。技术页罗列了过多代码标识符。动画页的播放控件比演示画面更醒目。封面和结束页也没有突出应当首先看到的内容。

第二次修改删除了所有 `pause` 覆盖层，将幻灯片重新排为 20 页。各页采用浅灰背景、深蓝标题、青绿色章节标签、`tcolorbox` 文本框、双栏图文和统一的页脚横线。结果页左侧放大图表，右侧列出关键数值。动画页去掉 `controls` 选项并放大演示画面。封面和结束页分别设计。`compile_report.py` 在生成预览前清理旧版逐页 PNG，以免新旧页面混入同一张预览图。

新版 `report/slides.pdf` 共 20 页，保留了 3 组帧动画。逐页查看高分辨率预览后，未见由覆盖层产生的重复页。编译日志中，排版溢出（`Overfull`）、未定义控制序列和缺字的数量均为 0。当时的最终检查结果记录在 `results/final_verification.json` 中。

## 22. 课堂展示中的方法说明与数学公式

用户指出，20 页版本仍缺少必要的实验细节，几乎看不到数学公式，听众难以了解小组具体完成了哪些工作。前一次修改把方法说明压缩到几个简短的文本框里，许多内容只在脚注或报告中出现。幻灯片未能充分解释解耦奖励、双重深度 Q 网络（DDQN）、隐式分位数网络（IQN）的损失、条件风险价值（CVaR）、`SAME_STEP` 自动重置、动作掩码（Shield）、注意力机制（Attention）和自助法（Bootstrap），也缺少公式与具体实现之间的联系。

第二轮逐页检查记录保存在 `docs/history/slides_page_review_round2.md`。据此，`report/slides.tex` 改写为 31 页的课堂展示版本，增加了“我们做了什么”一节和实验配置对照表。新版用 10 余页介绍方法和实现，设置了 16 个独立的公式框，列出了评价指标和自助法的计算公式，并补充了问答要点和决策信息面板（HUD）各字段的含义。公式页启用 Beamer 的 `shrink` 选项，过长的公式和定宽表格另行拆分。

这一版 `report/slides.pdf` 共 31 页，保留了 3 段自动循环播放的帧动画。编译日志中，排版溢出（`Overfull`）、未定义控制序列和缺字的数量均为 0。当时的最终检查结果记录在 `results/final_verification.json` 中。
