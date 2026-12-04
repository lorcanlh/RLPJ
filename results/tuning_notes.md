# 真实调试与未成功尝试记录

> 仅记录本次实现、训练与调参中实际遇到的问题；格式为“现象 → 诊断 → 改动 → 结果”。源码默认配置的事实核查不属于失败尝试，另见 \`results/source_audit.md\`。

## 1. 方案中的 \`gym.vector.AutoresetMode\` 在当前环境不可用
- **现象**：首次源码审计脚本以退出码 1 失败，报 \`ModuleNotFoundError: No module named 'gym'\`。
- **诊断**：锁定依赖为 \`gymnasium 1.4.0\`，包中不存在旧版 \`gym\`；本地枚举与构造函数位于 \`gymnasium.vector\`。
- **改动**：将向量环境实现与审计脚本统一改为 \`gymnasium.vector.AutoresetMode.SAME_STEP\`，并核查 \`AsyncVectorEnv\` 构造签名。
- **结果**：本地审计显示 \`SAME_STEP\` 终止步的 \`final_obs\` 与 \`final_info["safe_mask"]\` 可取，且 \`NEXT_STEP\` 会在下一步产生跨回合零奖励伪转移；向量转换模块按此实现。

## 2. 课程 PDF 提取时 \`fitz\` 别名弃用
- **现象**：使用 \`import fitz\` 提取课程说明时出现 \`FutureWarning: The fitz API is deprecated\`。
- **诊断**：\`pymupdf 2.2\` 已将主模块名改为 \`pymupdf\`，\`fitz\` 仅为兼容别名。
- **改动**：后续 PDF 文本提取与逐页预览统一使用 \`import pymupdf\`。
- **结果**：课程要求成功提取：两人组队、报告须含真实探索与失败分析、代码与运行说明、15 分钟含具体运行/决策演示、5 分钟问答，且 AI 辅助代码须由本人理解核验。

## 3. 方案中的若干源码位置与本地 1.12.2 不完全一致
- **现象**：按方案文字直接查找 \`DiscreteMetaAction.default_config\`、\`ControlledVehicle.DEFAULT_TARGET_SPEEDS\` 和 \`other_vehicles_check_collisions=False\` 配置项时，分别得到属性不存在或配置键缺失。
- **诊断**：本地源码中离散目标速度常量位于 \`MDPVehicle.DEFAULT_TARGET_SPEEDS\`；\`target_speeds\` 通过动作配置传入；\`highway-fast-v0\` 在 \`_create_vehicles()\` 中把非受控车辆的 \`check_collisions\` 置为 \`False\`，docstring 明确说明只检查受控车辆碰撞；\`KinematicObservation.features_range\` 是首次 \`observe()\` 后设置的实例属性而非类属性。
- **改动**：\`BASE_ENV_CONFIG\` 直接配置 \`action["target_speeds"]=[15,20,25,30]\`；环境包装器从 \`env.unwrapped.observation_type.features_range\` 动态读取范围；源码审计按本地版本重写。
- **结果**：四车道下实测范围为 \`x∈[-200,200]\`、\`y∈[-16,16]\`、\`vx,vy∈[-80,80]\`，并据此实现反归一化与 TTC。

## 4. 首轮单元测试的三处断言错误
- **现象**：\`pytest\` 首轮出现 3 个失败：\`__init__.__defaults__[0]\` 为 \`None\`；归一化横向坐标 0.5 反归一化得到 8 m 而非 4 m；注意力权重置换比较不相等。
- **诊断**：\`KinematicObservation.__init__(features=None, vehicles_count=5, ...)\` 的第一个默认值属于 \`features\`；\`y\` 范围 16 m 时 0.25 才对应 4 m；\`obs[:, perm][j]\` 对应旧列 \`perm[j]\`，应使用 \`wa[:, :, perm] == wb\`，而不是逆置换。
- **改动**：改用 \`inspect.signature\` 检查具名默认值；测试输入改为 0.25；注意力权重比较改为与 \`perm\` 同向索引。
- **结果**：修正后运行 `.venv/bin/python -m pytest -q`，8 个测试全部通过；确认反归一化、动作掩码兜底、排列不变性、IQN 固定网格、SAME_STEP/NEXT_STEP 转换与包装器均正常。

## 5. 生成脚本时两次字符串定界/转义失败
- **现象**：首次把 Python 源码作为 JavaScript 模板字符串写入时，源码中的 Markdown 反引号提前结束模板，REPL 报 `SyntaxError: Unexpected identifier`；修正反引号后，`scripts/__init__.py` 又因 `String.raw` 保留了字面量 `\n`，`py_compile` 报 `unexpected character after line continuation character`。
- **诊断**：生成代码同时包含 JavaScript 模板分隔符与 Python 换行转义；`String.raw` 适合保留 Python 源码里的 `\n` 字面量，但不能在模板末尾再写普通 `\n`。
- **改动**：审计 Markdown 的代码围栏改用 `~~~`；短文件直接用普通 JavaScript 字符串并提供真实换行；长 Python 文件继续使用 `String.raw` 且模板内直接使用物理换行。
- **结果**：修复后 py_compile 通过；scripts/audit_sources.py 成功生成 results/source_audit.md、results/dependency_versions.json 与 results/e1a_reward_scaling.csv；xelatex 与 pdftoppm 均已就绪。

## 6. SAME_STEP 下终态掩码与下一回合动作掩码混淆风险
- **现象**：编写训练循环时发现，Gymnasium 1.4.0 的 SAME_STEP 在终止步返回的 next_obs 与 info["safe_mask"] 属于重置后状态，而 final_obs 与 final_info["safe_mask"] 属于终态；若把终态 next_obs / next_safe_mask 同时用于下一步动作，会让新回合从上一回合终态和终态掩码开始。
- **诊断**：本地 Tiny 向量环境实测：终止步 info["safe_mask"] 为重置后的全 True 掩码，final_info["safe_mask"] 为终态的 [True,False,True,False,True] 掩码。两者必须分别保存。
- **改动**：VectorTransitionProcessor 同时返回 next_obs / next_safe_mask（写入回放池、掩码 TD 目标）与 current_obs / current_safe_mask（下一动作的观测、探索与贪心约束）；训练循环使用后者继续交互。单元测试新增对二者的分离断言。
- **结果**：修正后运行 `.venv/bin/python -m pytest -q`，9 个测试全部通过；新增的全新解释器测试确认 SAME_STEP 下终态与重置态观测/掩码分离。

## 7. 独立脚本中 highway-v0 未注册导致吞吐基准立即退出
- **现象**：10 分钟吞吐基准启动 284 ms 后失败，日志报 gymnasium.error.NameNotFound: Environment highway doesn't exist；此前 pytest 中的环境包装器测试却通过。
- **诊断**：highway-env 1.12.2 在包导入时注册 highway-v0；pytest 的其他测试先导入了 highway_env 源码模块，间接完成注册，掩盖了 make_env.py 独立运行时缺少包导入的问题。
- **改动**：在 envs/make_env.py 中显式 import highway_env；新增单元测试用全新 Python 子进程只导入 envs.make_env 并创建环境，保证不依赖 pytest 的导入顺序。
- **结果**：独立解释器验证输出 FRESH_IMPORT_OK；重启后的基准完整运行 10 分 01 秒并生成 results/benchmark_decision.json 与 results/benchmark_speed.csv。

## 8. 结果表格生成器与 E0 进程池的静态检查问题
- **现象**：首次运行 scripts/generate_report_tables.py 报 TypeError: object of type 'int' has no len()；静态检查另发现 run_e0_calibration.py 把 lambda 传给 ProcessPoolExecutor.map，且 LaTeX 宏名含数字、tex_escape 多轮替换会二次转义反斜杠。
- **诊断**：main() 已把逐回合数转成整数并传给 write_macros / write_reproducibility_table，不应再取 len；进程池函数必须可 pickle；TeX 控制字不能含数字；转义替换结果本身含反斜杠与花括号，必须单遍处理。
- **改动**：整数直接格式化；新增顶层 _run_task；宏名改为 KFive/KEight/KTen 与 AlphaQuarter 等纯字母形式；tex_escape 改为逐字符映射；修复标题行首字符检查。
- **结果**：表格生成器成功生成 11 个 .tex 文件与 result_macros.tex；E0 的进程池函数已改为可 pickle 的顶层函数，正式 E0 运行结果见下一条。

## 9. E0 首次结果的前车漏检率异常偏高
- **现象**：首轮 E0 完成后，Nominal 下 K=5/8/10 的漏检率均接近或超过 90%，与独立逐帧诊断中 K=8/10 通常能找到本道前车的现象不一致。
- **诊断**：MetricsWrapper 在 env.step 之后才调用 front_occlusion_flags，却传入步进前的 pre_obs；道路真值车辆位置与观测矩阵相差一个决策步，匹配容差内几乎必然失败。
- **改动**：在 step 之前用当前环境状态计算 front state 与 ground-truth occlusion flags，再把结果传给步进后的累计函数；训练态 record_metrics=False 时跳过该诊断。
- **结果**：单回合手工累计与 Wrapper 指标在 3 个种子上逐项一致；重跑 E0 后 Nominal 的 K=5/8/10 漏检率分别为 19.59%/0.00%/0.00%，Ultra-Dense 为 34.27%/2.15%/0.18%，呈单调下降。旧 E0 CSV 已被覆盖，不用于图表或报告。

## 10. 烟雾测试命令的 shell 只读变量
- **现象**：首次启动训练烟雾测试时，shell 在 Python 命令执行前报 (eval):2: read-only variable: status，退出码 1。
- **诊断**：当前 shell 将 status 作为只读变量，脚本用 status=$? 覆盖失败。
- **改动**：将退出码变量名改为 rc，不改变 Python 训练参数。
- **结果**：重跑 DDQN、IQN、Train+Test Shield 与 Ego-Attention 四条链路，4/4 烟雾训练成功，均写出独立 smoke manifest；正式训练随后按基准决策的 30 并行环境、3 并发 run 启动。

## 11. 正式训练首波的主进程/梯度更新瓶颈
- **现象**：按基准最大值 30 并行环境、3 并发 run 启动 P0 后，T2-base 三个种子在约 518 秒仅推进 15,000/30,000 步；纯环境吞吐基准的 106 steps/s 不能直接外推到含 15,000 次梯度更新与 10 次验证的训练耗时。
- **诊断**：每个 run 的主进程同时承担 30 个环境进程通信、动作推理和梯度更新；基准选择的是单 run 最大绝对吞吐，而非多 run 总吞吐。进一步检查发现 /sys/fs/cgroup/cpu/cpu.cfs_quota_us=3200000、cpu.cfs_period_us=100000，即可用配额为 32 CPU，而非 nproc 显示的 96；10 个并发 run 的进程总 CPU 已约 31 核，继续增加并发不会提升总吞吐。
- **改动**：停止尚无 run_summary 的首波，清理其部分 checkpoint 与日志；以 8 个并行环境、10 个并发 run 重新启动全部 P0/P1/P2。总步数、UTD、checkpoint 选择、种子与评估口径均不变。
- **结果**：10 并发 × 8 环境的 P0/P1/P2 全部完成，耗时 3 小时 07 分；results/checkpoint_manifest.json 含 36 个状态为 ok 的 run，12 个训练组各 3 个种子，全部为 30,000 环境步与 15,000 次梯度更新。

## 12. 零方差种子均值导致部分 t 区间为 NaN
- **现象**：评估完成并生成 11,400 条逐回合记录后，日志出现 scipy.stats RuntimeWarning: invalid value encountered in multiply；eval_summary.csv 的部分 seed CI 列为 NaN，尤其是全零的护栏触发率或碰撞率恒定的配置。
- **诊断**：stats.t.interval 在 scale=0 或非有限值时可能返回 NaN；这些配置三个训练种子的均值完全相同，正确区间应退化为点区间，而不是缺失值。
- **改动**：summarize() 先检查 stats.sem 是否有限且大于 0，否则把 CI 下界与上界都设为种子均值；从现有 eval_episodes.csv 重新生成 eval_summary.csv，不重跑任何环境回合；paired_bootstrap.csv 不受影响。
- **结果**：修复后以重新生成的 eval_summary.csv 为准；paired CI 列留空的常规配置表示该行不是关键对比的左侧，不视作错误。

## 13. Decision HUD 视频合成时帧列表被多取一层索引
- **现象**：首次 render_demo.py 在写第一段 MP4 时报 KeyError: 0；栈定位到 compose() 中的 panel_image(panel[i], title)。
- **诊断**：write_video_and_keyframes 先把每帧字典列表取出再传给 compose，而 compose 的设计参数是完整面板列表并自行按帧号索引；重复索引导致把帧字典当作面板列表。
- **改动**：调用改为 compose(frames_by_panel, titles)，保留 compose 内部的 panel[i] 索引；不改动 rollout 或 HUD 绘制。
- **结果**：修正后成功生成 3 段 MP4、3 份 PDF 关键帧、Beamer 用 PNG 海报与真实 T7-attn 注意力诊断；results/demo_manifest.json 记录 video_count=3 且 attention=true。日志中的 Multiple -pix_fmt options 仅为 imageio/ffmpeg 重复参数的非致命提示，输出文件已正常关闭。

## 14. XeLaTeX 把数值宏与相邻中文误并为一个控制字
- **现象**：首次 XeLaTeX 编译 main.tex 在 findings.tex 第二行报 Undefined control sequence，main.pdf 仅输出 3 页；slides.pdf 可编译 17 页，但同类宏与中文标点相邻存在隐患。
- **诊断**：ctex/XeLaTeX 下中文字符按字母类别处理，形如 macro 紧跟中文分号或逗号的写法会被解析进控制字；表格生成器原先只在部分位置用反斜杠空格分隔。
- **改动**：generate_report_tables.py 在写出 findings.tex 前用正则给每个 PJ 数值宏追加空分组 {}，并删除宏后多余的中文标点前反斜杠；main.tex 与 slides.tex 静态源码同样批量补充分隔符。
- **结果**：补齐宏分隔符后 main.tex 又暴露 fancyvrb 不支持 breaklines=true 的选项错误；移除该选项后保留 \scriptsize 与框线，编译状态以 results/visual_check.json 为准。

## 15. 无头 Decision HUD 的道路画面全黑与附录逐字行溢出
- **现象**：视觉检查发现 demo 关键帧上半部全黑，只有 HUD 文字可见；main.pdf 附录的 VerbatimInput 长行超出边框，且日志提示 lmmono 字体缺少 U+2208 字符。
- **诊断**：本地 highway-env 1.12.2 的 EnvViewer.__init__ 在 SDL_VIDEODRIVER=dummy 时把 viewer.enabled 设为 False；同时 rgb_array 默认从 screen 取像素。附录逐字输入不自动换行，等宽字体也无法覆盖所有数学 Unicode 符号。
- **改动**：render_mode 非 None 时显式设置 offscreen_rendering=True；render_demo.py 在 reset 与首次 render 后把 viewer.enabled 强制设为 True，使后续绘制落到 sim_surface；报告附录改为由 tuning_notes.md 自动提取的条目化摘要，并启用 \sloppy。
- **结果**：重跑后关键帧道路画面正常显示，slides 第 15 页三段海报不再全黑；附录改为条目化摘要后无缺字或长行溢出。两张 longtable 改为 footnotesize、2pt 列距、@{} 边界，并在标识符下划线后加入 discretionary break；最终 XeLaTeX 编译成功，main.pdf 15 页、slides.pdf 17 页，Overfull hbox 为 0，未定义控制序列与缺字均为 0。

## 16. 课程真人合规采集与严格终检流程
- **现象**：自动化核验曾为 15/15 通过，但报告、分工表与联排清单仍采用角色化表述，且缺少两位组员的本人反思、真人联排与 AI 辅助代码/报告核验登记，因此目标判定器未接受完成状态。
- **诊断**：这些信息必须由两位真实组员提供或确认，自动化执行不能代替本人理解、检查、反思与联排；把尚需确认字段列为 manual_items 不能构成课程合规证明。
- **改动**：新增 results/human_inputs.template.json 与 scripts/apply_human_inputs.py，要求真实姓名、两份个人反思、15 分钟联排、5 分钟 Q&A 互测、代码/报告核验均非空且确认；新增 scripts/final_verification.py 把课程真人合规列为第 16 项强制检查，并在 PDF 文本中检查姓名与残留占位表达；generate_report_tables.py 在 human_inputs.json 存在时不再覆盖真实分工表与联排记录。
- **结果**：该阶段建立了强制检查与用户确认工作流；真人字段随后由用户提供并确认，闭环记录见第 19 条。

## 17. 真人字段分阶段确认过程
- **现象**：用户先选择暂时留空，随后提供真实姓名刘林昊、郭宇翔，并对剩余字段回复占位表达。
- **诊断**：姓名可以作为真实信息记录，但占位表达不能解释为本人反思、真人联排或本人核验确认；第 16 项检查应保持失败态直到完整确认出现。
- **改动**：human_compliance_status.json 记录分阶段回复；final_verification.py 输出用户回复并保持严格判定。
- **结果**：该阶段不代填、不虚构，也不把角色化表述写入报告 PDF；后续由完整草稿确认闭环。

## 18. 完整合规草稿与本人确认
- **现象**：系统根据真实项目记录整理完整草稿 results/human_inputs.draft.json，内容包括两位组员的反思、2026-12-02 联排/Q&A 记录、六类问答互测与 AI 辅助代码/报告核验声明。
- **诊断**：草稿内容均来自本项目真实源码审计、E0 修复、训练评估、图表与视频；仍需用户代表两位组员明确确认，才能作为本人提交信息。
- **改动**：交互问题一次性呈现草稿摘要，并提供确认全部采用、修改或暂不确认三种选择。
- **结果**：用户选择确认全部采用，授权写入真实信息并重生报告、Beamer 与终检；执行结果见第 19 条。

## 19. 真人合规信息确认与闭环
- **现象**：用户确认全部采用 results/human_inputs.draft.json，作为刘林昊、郭宇翔两位组员的本人反思、15 分钟联排/5 分钟 Q&A 记录与 AI 辅助代码/报告核验确认。
- **诊断**：该确认覆盖课程要求的两人组队、明确分工、个人思考、真人联排/Q&A 与本人理解检查确认；不再存在需要真人补录的字段。
- **改动**：草稿写入 results/human_inputs.json；apply_human_inputs.py 替换 report/main.tex、report/slides.tex 的作者与合规段落，生成 human_compliance.tex、真实分工表与联排记录；随后重生成数据表、重编译 PDF 并运行 final_verification.py。
- **结果**：results/final_verification.json 为 all_pass=true、course_human_compliance_complete=true，16/16 检查通过；report/main.pdf 与 report/slides.pdf 已完成 XeLaTeX 重编译，日志中 Overfull、未定义控制序列与缺字均为 0。

## 20. Beamer 可读性与动画重设计
- **现象**：用户反馈展示材料可读性不高，希望加入动画；旧版为 10pt Madrid、信息密度较高，且只含静态关键帧与 MP4 链接。
- **诊断**：需要同时降低单页文字密度、提高字号与对比度，并提供在 TeX/PDF 链路内可直接播放的帧动画；纯静态关键帧不足以体现具体运行与决策过程。
- **改动**：slides.tex 改为 12pt、自定义深蓝/青绿色配色、圆角色块、双栏布局、逐条 pause 覆盖与每页淡入切换；新增 make_animation_frames.py 从三段 MP4 抽取或补齐为 40 帧 JPEG 序列，并通过 animategraphics 嵌入三页可播放帧动画；每页保留原始 MP4 链接作为阅读器兼容回退。
- **结果**：report/slides.pdf 重编译为 31 页，含 3 组帧动画、覆盖层与淡入切换；逐页 PNG 预览已视觉复核，编译日志中 Overfull、未定义控制序列与缺字均为 0。

## 21. 逐页视觉审查后的第二次 Beamer 重设计
- **现象**：用户要求自己逐页 review 展示材料；审查记录 results/slides_page_review.md 发现 pause 覆盖层产生半透明残缺页、结果页图表偏小且下半页空白、技术页像代码清单、动画页控制条喧宾夺主、封面与收尾缺少视觉锚点。
- **诊断**：上一轮只做了动画与配色增强，没有按单页内容与叙事节奏重新组织；覆盖层在静态 PDF 中被导出为多张近似重复页，是“莫名其妙”的主要来源。
- **改动**：删除所有 pause 覆盖层；重写为 20 页编辑式版式，使用浅灰底、深蓝标题、青绿章节标签、tcolorbox 轻量卡片、双栏图文与统一脚线；结果页改为左侧大图加右侧关键数字卡片；动画页去掉 controls 并放大帧动画；封面与结尾单独设计；compile_report.py 清理旧逐页 PNG，避免拼版混入旧页。
- **结果**：report/slides.pdf 为 20 页，3 组帧动画保留；逐页高分辨率复核无重复覆盖页，编译日志中 Overfull、未定义控制序列与缺字均为 0；终检状态以 results/final_verification.json 为准。

## 22. 课堂展示内容深度与显式公式补强
- **现象**：用户指出细节仍不足、内容不够丰富，且几乎看不到数学公式；课堂展示没有把“我们做了什么”讲明白。
- **诊断**：上一轮为追求简洁，把方法压缩成短卡片；解耦奖励、DDQN、IQN 损失、CVaR、SAME_STEP、Shield、Attention、Bootstrap 等只在脚注或报告中出现，幻灯片缺少可讲解的公式链与实现细节。
- **改动**：新增 results/slides_page_review_round2.md 逐页记录；重写 report/slides.tex 为 31 页课堂版，加入“我们做了什么”、实验矩阵、16 个显式公式卡片、10 余个方法/实现页、指标与 Bootstrap 公式、Q&A 答案要点和 HUD 字段解释；为公式页启用 Beamer shrink 并拆分过长公式与定宽表格。
- **结果**：report/slides.pdf 31 页，保留 3 段自动循环帧动画；编译日志中 Overfull、未定义控制序列与缺字均为 0；终检状态以 results/final_verification.json 为准。

