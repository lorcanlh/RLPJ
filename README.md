# 高速公路换道决策：风险敏感 IQN、安全动作掩码与跨密度泛化

本项目为《强化学习与智能决策（2026 秋）》课程期末项目实现，方案见 ../项目方案.md。所有环境 Wrapper、奖励、动作掩码、指标、规则基线、Double DQN / IQN-CVaR、Ego-Attention、回放池、训练/评估、统计图表、Decision HUD 与 TeX 文稿均由本项目独立编写；仅使用 highway-env、gymnasium、PyTorch 等外部基础库。

## 结果导览 Notebook

`project_results.ipynb` 是面向读者逐表核对项目与结果的可执行导览，**完全自包含**。三种材料各司其职：`report/main.pdf` 是完整论述，`slides/standalone.html` 用于课堂放映，notebook 用来查每一张结果表和它背后的原始数据。35 个单元中 13 个代码单元的输出已经执行并保存；12 个 `results/` CSV/JSON 以 gzip+base64 快照内嵌、17 张图表作为 PNG 附件内嵌，单独把这一个文件复制到任意目录，不运行就能看全部结果，「全部运行」也能从内嵌数据重算，不需要项目里的其它文件。

- 打开：JupyterLab / VS Code 直接打开 `project_results.ipynb`，不运行也能看到全部表格和图；「全部运行」只依赖文件内嵌的数据快照，脱离项目目录也能重算。首个代码单元是压缩数据快照，默认折叠。
- 重新生成：修改 `results/` 或 `report/figs/` 后运行 `.venv/bin/python scripts/build_results_notebook.py`，脚本会刷新内嵌快照、重新执行代码单元并重建 notebook。
- 自包含复核：把 `project_results.ipynb` 单独复制到一个没有 `results/` 的空目录后重跑，13/13 个代码单元全部成功、11,400 条回合记录与 22 张表格、17 张图均正常。
- 内容顺序：任务与实验矩阵 → E0/E1 校准 → E2 风险调控 → 配对 Bootstrap → 两层 Bootstrap 与结论边界（含 5.1 交叉结构 / 5.2 H2 交互效应 / 5.3 规则基线与暴露量）→ E3/E4/E5 → 决策演示 → 复现与终检。

## 展示材料格式

课堂展示主文件为 **slides/index.html**：34 屏 HTML 幻灯片，用 Chrome/Edge 等浏览器直接放映，1600×900 设计稿按窗口等比缩放。它不依赖 PDF 阅读器的 JavaScript，三段 Decision HUD 演示用 JS 逐帧切换 report/figs/anim/ 下各 40 张真实决策帧（约 5 fps，带暂停/继续、t=XX 与进度条），不依赖浏览器 autoplay；原始 H.264 MP4 仍在 results/videos/，可点开播放；公式由随项目自带的离线 KaTeX 渲染（slides/vendor/katex/），中文用本地思源黑体子集（slides/fonts/），图表引用 report/figs/*.png。支持键盘翻页、章节目录、全屏、进度条，以及「导出 PDF」按钮（Chrome 打印样式可另存为课程要求的 PDF）。三段演示支持交叉淡入、变速播放、单步、可拖动时间轴与关键帧跳转。HTML 是静态文件，不需要编译。第三轮按外审意见提高投影可读性：正文、页脚与图注字号整体上调，卡片内边距收紧后 34 页零外部越界；关闭统计数字的滚动计数；「导出 PDF」按钮上移避免与页码重叠。按 `C` 键可在 22 页核心放映路径与 34 页完整版之间切换，核心模式翻页自动跳过技术附录，目录把附录标灰。

推荐启动方式（避免部分浏览器对 file:// 本地字体的限制）：

~~~bash
cd /data/home/linnhaooliu/RLPJ/pj
python3 -m http.server 8765 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8765/slides/index.html
~~~

键盘：左右方向键或空格翻页，O 目录，F 全屏，P 导出 PDF，? 帮助；网址加 ?slide=12 可直达第 12 页。逐页检查记录见 results/html_slides_review.md。

## 动效与逐页版式

HTML 幻灯片的动效不止翻页淡入：封面车道虚线持续流动、车辆沿车道漂移、深色页网格缓慢呼吸、顶部进度条带流光、卡片顶部彩条有渐变流光、公式按行浮现、图表擦除式揭示、大数字进入时滚动、HUD 标签依次点亮、视频页有 LIVE 脉冲点；翻页按前进/后退方向分别从右/左滑入，卡片分批错峰入场，鼠标移动时封面装饰有轻微视差。系统开启「减少动态效果」时自动关掉持续动画；打印导出 PDF 时动画关闭并恢复数字最终值。

去模板化是逐页做的：原先 29 页同款「本页要点」深色横条换成各页不同的批注（数据来源、手写备注、印章、课堂提示、少量深色结论条）；32 页加了页码水印，按章节轮换草稿/源码/暖色/纯白四种页级配色，三页放深色焦点卡；复盘页改成三条「现象→诊断→改动→结果」时间线，环境审计页放真实源码片段，训练协议页放参数表，合规页放复现命令。文案里的「不是…而是…」「如实报告」「这是前提」「必须」等套话已按页改成具体事实和更口语的表述。

### 第三轮：氛围与章节节奏

每个章节有独立强调色（序章青绿、概览蓝、审计琥珀、方法紫、训练青、结果珊瑚、演示绿、复盘金），进度条、章节点、分隔线、卡片彩条、页码水印、注记标签、大数字随章节换色，整本翻下来有颜色节奏。29 页分别用了网格、同心圆环、竖条、点阵、斜切角、光束、波浪七种背景装饰，逐页不同；结果页的 8 张图各带一个浮动数据胶囊，结尾页加了缓慢旋转的光环。

新增动效：跟随鼠标的径向氛围光、每次翻页的斜向扫光、卡片 3D 微倾斜与 hover 上浮、公式区柔光扫描、视频框扫描线、数字发光呼吸、时间线节点脉冲、目录卡之间的连接线、表格行 hover 高亮。转场改为只滑动不淡出，深色页底层也改为深色，避免动画帧露出浅色底；打印时自动隐藏所有氛围层并关闭动效。

### 第四轮：storyline 主线

32 页按五幕组织，页脚有五节点幕导航（已过的幕点亮、当前幕高亮）与幕名：ACT 1 立问题（03–05）、ACT 2 校准地基（06–09）、ACT 3 造策略（10–17）、ACT 4 用数据回答（18–25）、ACT 5 演示与收口（26–32）。目录页改成五幕流程图并附 RQ→页码索引；每页 eyebrow 右侧的短句改成「承接上一步 → 本页做什么」，逐页写清推进关系。

三个研究问题与结果页、结尾形成闭环：第 4 页标注 RQ1 看 20–21 页、RQ2 看 22–23 页、RQ3 看 24–25 页；结果页批注标签改成 RQ1/RQ2/RQ3 回扣；结尾三张卡直接给出三个问题的答案，并加一行主线收束。目录侧栏分组也带上幕号。入场动画改为从部分可见开始，避免翻页瞬间或截图时内容淡到看不见。

### 演示动画修复

原先演示看似静止有两个真实原因：render_demo.py 的 compose() 把面板索引当成时间步，写出的 40 帧视频每帧都是同一张图；make_animation_frames.py 又把短回合用「Episode ended」静帧补齐到 40 帧。现在 compose() 按时间步取帧，三个演示换成能跑满 40 步的回合种子（20099 / 20099 / 20035），重渲染后 3 段 MP4 与 3 组帧序列都是 40 帧真实画面，39/39 相邻帧存在差异。

HTML 播放层不再依赖浏览器自动播放：改为 JS 定时器每 180 ms 切换一张 JPEG，并预加载 40 帧；这样 Chrome 暂停后台视频或阻止自动播放时画面照样在动。演示页加了暂停/继续按钮、t=XX 帧号、进度条和「原始 MP4」链接，且取消了该页的入场淡入，翻到就立刻看到画面在走。

帧地址带版本号避免浏览器缓存旧静帧。

并排面板原本是各自独立的仿真画面，道路渐变与车道线在拼接处出现断层；compose() 现在在面板之间插入深色分栏带与细青线，网页里再给图片左右加柔和渐隐，接缝变成有意的分栏对比。

### 第六轮：补背景、去空话，写成能给别人讲明白的版本

此前为了「口语化」把文案改成了没有信息量的口号，且开场没有任何任务背景，听众不知道项目在解决什么。这一轮按 ../项目方案.md、results/source_audit.md 与实验 CSV 的真实内容重写：

- 新增 3 页（32 → 34 页，随后删去行政页后为 33 页）：任务背景与课程要求（highway-v0 的 4 车道 / 50 辆周车 / 40 步 / 15 Hz 仿真、三个实际难点、两人组队与 15 分钟汇报约束）；四条工作线（环境校准与指标、算法实现、实验与统计、可复现交付，每条带具体配置与产物）；术语速查（IQN、CVaR、TTC、Action Mask / Shield、DR、配对 Bootstrap 的定义与本项目取值）。
- 五幕导航、目录页码范围、RQ→页码索引、页码水印全部按 34 页重编号；幕名统一为「背景与问题 / 环境校准 / 方法实现 / 实验结果 / 演示与结论」。
- 28 个 kicker 从「承接上一步 → 本页」的口号换成参数与结论标签，例如「M_pos=0.5 时动态范围 0.33 → 0.09」「碰撞 −30.00 个百分点 · 速度 −2.36 m/s」「B = 10,000 次重采样 · 95% 区间」。
- 51 处文案替换：归一化那页给出源码审计的具体数字（零速基线 0.67 → 0.91、动态范围缩小约 3.7 倍），三个 RQ 换成项目方案里的正式表述，注记改为数据来源 / 定义 / 统计口径，观察点改成 HUD 字段含义，结尾三张卡给出带数字的 RQ1/RQ2/RQ3 答案。
- 去掉「手写」「课堂提示」这类对自己说话的标签，改为「检验结果」「实现细节」「推理口径」「读图说明」等面向听众的说明。

### 第七轮：删行政内容、把项目讲明白

用户指出「课程要求」「课程合规」「交付物」这类行政内容不该出现在讲项目的展示里，且背景页仍没说清项目到底在做什么。

- 整页删除「分工、本人核验与复现」（含课程合规、联排、Q&amp;A 互测、AI 辅助核验、交付物清单）；封面、Q&amp;A 页、帮助框里的「15 分钟汇报 / 5 分钟问答 / 联排」等行政字样一并清除。合规与真人核验信息仍完整保留在报告 report/tables/human_compliance.tex、results/human_inputs.json 与归档 PDF 中。
- 背景页重写为「这个项目到底在做什么」：输入是 K×5 观测矩阵（本车加 7 辆最近邻车的相对位置与速度），输出是 5 个离散动作之一，每 1 秒决策一次、单回合最多 40 步；用 Double DQN 学期望回报、IQN-CVaR 学整条回报分布，加入动作掩码 / Shield / Ego-Attention / 域随机化；用 36 个训练 run、38 个评估配置、11,400 条回合记录与 13 组配对 Bootstrap 检验碰撞率、速度与危险 TTC 帧占比。页脚标注三个 RQ 的答案页码。
- 复盘页由三根竖长空卡改成三行横向调试记录表：每行一个真实问题，四列「现象 → 诊断 → 改动 → 结果」用箭头串起，填满整幅宽度；下方一行写结论边界。
- 章节名改为「07 · 复盘与结论」，幕名统一为「项目定义」，页数 34 → 33；第八轮新增结论边界页后为 34，目录页码、RQ 索引、页码水印、幕导航范围、页脚总数全部同步。

### 自包含单文件

slides/standalone.html 是 index.html 的打包版：KaTeX 的 CSS/JS 与 20 个字体、中文子集字体、8 张图表 PNG、3×40 张逐帧 JPEG、3 段 MP4 全部内联为 data URI，约 8 MB，静态外部引用为 0。把它单独复制到任意目录、U 盘或作为附件发出，双击用 Chrome/Edge 打开即可放映；不需要本地服务、不需要项目里的其它文件，断网也能用。课堂放映建议直接用这一份。

改动 slides/index.html 后重新生成：

~~~bash
.venv/bin/python scripts/build_standalone.py
~~~

原 index.html 保留为可编辑开发版，仍可用 python3 -m http.server 8765 --bind 127.0.0.1 预览。

### 第八轮：统计推断口径、理论边界与机制假说

针对外部评审指出的「工程完成度高于结论严谨度」，新增 scripts/analyze_statistical_rigor.py，全部数字从 results/ 下 CSV 计算：

- 两层 Bootstrap 同时重采样 3 个训练种子与 100 个测试回合（B=10,000，固定随机种子 20261202）；逐种子结果、条件 CI 与两层 CI 对照、Holm 校正写入 results/statistical_rigor.md/json 与 report/tables/statistical_rigor_table.tex，并生成 fig_seed_variability / fig_twolevel_ci 两对图表（不并入 figure_manifest.json 的 10 张主图清单）。
- 实测两层区间普遍变宽：α 对比 [−36.33,−24.00] → [−40.33,−20.67]；E3 域随机化 [−19.00,−9.00] → [−29.67,5.00] 跨零；8 组碰撞率对比经 Holm 校正后 6 组显著，DR 与 Ego-Attention 证据不足。
- 报告新增「统计推断口径、理论边界与机制假说」一节：条件区间明确改名、仿射奖励变换在可变时域下的隐式生存奖励、CVaR 贪心不等于嵌套 Bellman 方程、DDQN 94.33% 提示收敛不足、Train+Test Shield 反常结果只作为待验证的相关性假说（附三模式触发率、危险 TTC、速度、回合长度对照）。
- 幻灯片相应收紧措辞，新增一页「结论边界与待验证的机制」（34 页），统计页改为「条件区间 vs 两层区间」并给出逐训练种子碰撞率；幕导航、目录页码、水印同步。

评审建议现场汇报压到 18–22 页，现已落地：`C` 键切换的 22 页核心路径覆盖封面、三个 RQ 的论证闭环、统计边界与三段决策演示；其余 12 页技术推导（SAME_STEP、Quantile Huber Loss 细节、网络参数、调试记录、完整实验矩阵）作为附录保留，目录中标灰，课堂之外仍可完整查阅 34 页。

### 第九轮：按外审意见做减法并补齐证据

第三轮外审的判断是「学术严谨性提升，但汇报的视觉表达与叙事结构仍有较大空间」。据此完成下列改动，全部数字仍由 `results/` 产物生成：

- **P0 统计口径**：`analyze_statistical_rigor.py` 明确交叉设计（先在「训练种子 × 测试种子」单元格取 A−B 差值矩阵 3×100，再分别重采样两个维度）、Bootstrap 双侧 p 值加一校正（不再出现 p=0）、Holm 取按序累积最大值；新增「8 组比较共用同一批重采样索引」的敏感性分析，端点最大差 1.00 pp，显著性与结论不变。
- **P0 森林图**：`fig_paired_ci` 重绘为碰撞率（8 组，百分点）与速度（5 组，m/s）两幅，不再共用横轴；标签改成人话，粗线为两层区间、细线为条件区间，灰色标注 Holm 校正后不显著。图内字号从 6.5–9 提升到 9–12。
- **P0 版式与结论**：正文、页脚、图注、公式字号上调后逐页检查，34 页零外部越界、零内容裁切（仅剩第 21 页 6px 的公式内边距）；关闭数字滚动计数；导出 PDF 按钮上移；最终页明确写出 DR 的 70% vs 84% 两层 CI 跨零、不宣称改善。
- **P1 叙事**：第 2 页改为 RQ1/RQ2/RQ3 的问题驱动闭环，新增 22 页核心放映模式；第 28 页由大段文字改为结论矩阵，「稳健的结论」改为「当前实验中证据较强的结论」。
- **P1 补充检验**：`scripts/analyze_review_round3.py` 新增 H2 交互效应 θ=−20.00 pp、两层 95% CI [−40.00,−2.00]、p=0.0258，并报告相对风险变化（−92.8% / −93.8%）以区分基线碰撞率差异；补充 TTC 非学习规则基线四密度真实结果（Nominal 1% vs IQN 32.33%，注明 K=10 / K=8 口径差异），以及按行驶距离归一化的每 100 m 碰撞次数，说明碰撞率下降不是靠少开车。
- **P1 表述**：训练期左尾目标动作改称「风险目标对齐」而非「检验时间一致性」；CVaR 严格解限定为部分静态累计回报 CVaR 优化问题；碰撞终止的续航价值与隐式生存奖励改为「相关但不等价」；报告新增交叉配对、交互效应、规则基线与 Shield 排查三节，新增三张表和两张图，`report/main.pdf` 由 19 页增至 26 页。
- **P2**：降低装饰透明度、关闭公式扫描光效；演示页回放区域扩到可用高度的主要部分并压缩解释卡片；统一「改善 / 恶化」的青绿—红语义色。结果导览 notebook 扩到 32 单元 / 11 个已执行代码单元 / 16 张内嵌图，新增 5.1–5.3 三个补充分析小节。

`report/slides.pdf`（31 页，Beamer 编译）只作可打印归档与终检对照，**课堂放映请用 `slides/standalone.html`**；原 report/slides.tex 经 XeLaTeX/Beamer 编译的 16:9 PDF 保留为归档材料，不再作为课堂展示主文件；其公式、矢量图、数值宏与三段由 MP4 抽帧生成的 Beamer 帧动画仍由同一套 TeX 源码管理，不另行维护二进制 PowerPoint。Beamer 版逐页视觉审查与重设计记录见 results/slides_page_review.md，三段原始 MP4 保存在 results/videos/。

### 第十轮：可交互 HUD、27px 正文字号与 Shield 机制再分析

复核指出 P2 / 交互 HUD / 字号仍有差距，本轮补齐：

- **HUD 数据从 JPEG 剥离**：新增 `scripts/export_hud_data.py`，复用同一套 checkpoint 与固定种子，导出 3×40 帧逐帧真值（动作、raw action、速度、TTC、前向净距、safe_mask、shield 触发、Q/CVaR、碰撞标志）与纯道路帧 `road_XX.jpg`；`slides/hud_data.js` 由 `build_standalone.py` 内联，独立版断网可用。
- **三张演示页改为「纯道路帧 + HTML 数值层」**：动作大字、5 个动作的 Q 条、40 步速度曲线、mask / SHIELD / 急刹 / CRASH 徽标全部由 JS 用真实数据绘制；新增单步前进/后退、可拖动时间轴、关键帧跳转（护栏首次触发、动作首次被屏蔽、危险 TTC、碰撞前）。演示区占页面约 69.6%，删掉原来的标签行与三张解释卡（做减法）。
- **字号**：全部 44 处卡片正文统一 27px、列表 25px、图注 23px、页脚说明 24px；为在 27px 下不裁切，精简第 4 页一句长文本并收紧三张密集页行高，不再设字号例外。34 页复测零外部溢出、零内容裁切（仅第 21 页公式 6px 内边距）。
- **机制示意图**：第 17 页由公式框改为 HTML 绘制的「观测 → 训练探索 / 回放 / TD 目标三处掩码 → 更新 Q/IQN」闭环。
- **Train+Test 专门的阈值对照**：`scripts/eval_speedaware_shield.py` 直接取已训练的 T6-shield 权重，只在推理期换成速度相关阈值，Dense 40 个固定测试回合碰撞率 97.5% → 70.0%（−27.5 pp），回合长度 10.55 → 19.3 步。反常**缓解但未消失**（仍高于 Test-Only 42.67%），说明固定阈值是重要因素但不是充分解释。该实验只替换推理期阈值、不含重训，单独不能判定重训后是否消失；专门的重训实验见下一条。单种子 40 回合属探索性，不纳入正式配对 Bootstrap。
- **速度相关阈值重训 Train+Test Shield（3 种子 + 两层 Bootstrap）**：`scripts/train_speedaware_shield.py` 用默认关闭的 `PJ_SPEED_AWARE_MASK=1` 开关，把训练探索、回放 TD 目标与评估三处掩码统一换成速度/接近速度相关阈值，隔离重训 3 个独立种子（独立 checkpoint 与 manifest，不污染正式 36 run），Dense 上 100 个固定测试回合与正式固定阈值组配对，两层 Bootstrap 同时重采样训练与测试维度（B=10,000，种子 20261204）。碰撞率差 −29.33 pp，95% CI [−38.33, −20.67]，p=0.0002；逐种子 99/100/100% → 68/70/73%。**反常显著缓解但没有消除**（仍高于 Test-Only 42.67%）。边界：重训预算 6,000 步（正式 30,000 步）、短预算下 ε 探索率偏高、只有 3 个训练种子、单组单对比未做多重比较校正，只作方向性对照。
- **P2 的 Shield 机制**：新增 `scripts/analyze_shield_mechanism.py`，一组按速度分层的回合级分析（含危险 TTC 绝对帧数），一组不重训的阈值实验（固定 12 m 净距 vs 速度/接近速度相关阈值）；结论明确限定为「阈值能力边界」：三种模式进入 ≥24 m/s 高速箱后碰撞率都近 100%，Train+Test 只是几乎全部回合落在高速箱；规则基线上两种阈值的探索性实验未见差异；真正的重训实验（见上一条）显示速度相关阈值显著缓解但未消除反常。

### 第十一轮：演示动画精致化

- 按逐帧真实宽高比给容器定高（两栏 8.11:1 / 三栏 12.21:1），控件条由绝对定位改为独立一行，道路画面铺满且不再被遮挡或被留白挤压；演示区仍占页面约 69.6%。
- 帧切换由硬切改为交叉淡入（ghost 层保留上一帧、主帧 180ms 淡入）；新增 0.5× / 1× / 2× 播放速度切换与 `NaN` 键盘单步。
- 时间轴自定义渲染：渐变进度、发光游标、按语义生成的关键帧刻度（护栏触发或碰撞前标金色、可点击跳转），当前帧落在关键帧时游标变色。
- HUD 不再每帧整体重绘：改为骨架缓存 + 局部更新，Q 条宽度与速度曲线游标带 CSS 过渡；护栏触发时画面边框和对应面板红色高亮；道路画面上方叠加 ①②③ 栏目标签；TTC > 99 s 显示 ∞ 而不是极端读数。

### 第十二轮：RQ1 的缺失对照、无效换道与基线限定

- **RQ1 反噬**：新增 `scripts/analyze_rq1_behavior.py`，从 `eval_summary.csv` 生成 `results/rq1_reward_comparison.md/json`、`report/tables/rq1_reward_table.tex` 与 `report/figs/fig_rq1_reward.*`。同一 Double DQN / 30,000 步 / 100 个固定测试回合下，T1-norm（源码归一化）碰撞 10.67%、速度 20.19 m/s，T2-base（解耦奖励）94.33%、28.53 m/s，相差 83.66 pp；四组惩罚扫描全在 93.33–96.67%。报告把该对照接在仿射变换 / 隐式生存奖励框架之后，明确改为「解耦奖励的价值是尺度可控与可复现，不是自动更安全」；幻灯片第 23 页改为 RQ1 结论页。
- **无效换道病理**：无护栏配置无效换道占比 6.06–89.22%（典型 64–89%），护栏开启后归零；报告新增同名小节与表，给出「用 `action_type.get_available_actions()` 屏蔽越界动作即可修复」的一句话结论，并明确不能把 Shield 收益单独归因于它。
- **IQN vs DDQN 限定**：报告与第 24 页 note 明确 62 pp 差距只在当前 30,000 步预算下成立；四组扫描说明 DDQN 未学到安全策略，差距是退化基线与算法差异的叠加。
- **一致性修正**：第九轮「main.pdf 由 19 页增至 22 页」按实际改为 26 页；`report/slides.pdf`（31 页）为可打印归档，课堂放映使用 `slides/standalone.html`。
- **Train+Test 定论实验**：`scripts/train_speedaware_shield.py` 现支持 `PJ_SA_TIMESTEPS` / `PJ_SA_SUFFIX`，已启动 30,000 步 × 3 种子的速度相关阈值重训（独立产物，不覆盖 6,000 步探索性结果）。

## 环境与依赖

在 pj/ 目录下：

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
~~~

requirements.txt 为完整锁定清单，首行的 PyTorch CPU 额外索引用于安装 torch==2.15.0+cpu。课程 PDF、源码审计与版本事实由 scripts/audit_sources.py 写入 results/source_audit.md 与 results/dependency_versions.json。

## 一键复现顺序

所有命令均在 pj/ 下执行，并设置 PYTHONPATH=.。

~~~bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/audit_sources.py
.venv/bin/python scripts/benchmark_speed.py
.venv/bin/python scripts/run_e0_calibration.py
.venv/bin/python scripts/train.py --tier P0
.venv/bin/python scripts/train.py --tier P1
.venv/bin/python scripts/train.py --tier P2
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/render_demo.py
.venv/bin/python scripts/make_animation_frames.py
.venv/bin/python scripts/plot_figures.py
.venv/bin/python scripts/generate_report_tables.py
.venv/bin/python scripts/analyze_statistical_rigor.py
.venv/bin/python scripts/analyze_review_round3.py
.venv/bin/python scripts/analyze_rq1_behavior.py
.venv/bin/python scripts/export_hud_data.py
.venv/bin/python scripts/analyze_shield_mechanism.py
.venv/bin/python scripts/eval_speedaware_shield.py
.venv/bin/python scripts/train_speedaware_shield.py
.venv/bin/python scripts/apply_human_inputs.py
.venv/bin/python scripts/compile_report.py
.venv/bin/python scripts/build_results_notebook.py
.venv/bin/python scripts/build_standalone.py
.venv/bin/python scripts/final_verification.py
~~~

- benchmark_speed.py 真实运行 10 分钟，结果 results/benchmark_decision.json 决定 train.py 的并行环境数与最大并发 run 数；也可显式传 --num-envs 与 --parallel。
- train.py 每 3,000 步在固定 20 回合验证集上评估，唯一选择平均累计回报最高 checkpoint；P0/P1/P2 全部使用种子 0/1/2。
- evaluate.py 固定测试种子 20000–20099，生成 results/eval_episodes.csv、results/eval_summary.csv 与 results/paired_bootstrap.csv。
- render_demo.py 在 SDL_VIDEODRIVER=dummy、MPLBACKEND=Agg 下生成 3 段 MP4、PDF 关键帧、Beamer 用 PNG 关键帧及注意力排列诊断。
- make_animation_frames.py 把三段 MP4 抽帧或补齐为每组 40 帧 JPEG 序列，供 report/slides.tex 的 animategraphics 播放。
- generate_report_tables.py 只从结果文件生成 report/tables/*.tex 与数值宏；main.tex / slides.tex 不手工填写实验数字。
- analyze_statistical_rigor.py 生成两层 Bootstrap、Holm 校正与共享索引敏感性；analyze_review_round3.py 生成 H2 交互效应、TTC 规则基线与风险暴露量，两者都写 results/*.json/md 与 report/tables/*.tex。
- compile_report.py 调用 XeLaTeX 两次、pdftoppm 渲染逐页 PNG，并输出拼版图与 results/visual_check.md。

## 关键实现约定

- 正式环境：highway-v0，K=8，see_behind=True，normalize_reward=False，target_speeds=[15,20,25,30]。
- 向量环境：Gymnasium 1.4 的 AutoresetMode.SAME_STEP；回放转移用 final_obs / final_info["safe_mask"]，继续交互用 current_obs / current_safe_mask。
- 训练期 Train+Test Shield：随机探索仅在安全动作子集内，TD 目标最优动作同步应用 next_safe_mask；其他组回放中该掩码为全 True。
- IQN 评估：固定 32 点中点网格乘以 alpha_eval，推理无分位点采样随机性。
- 统计：关键对比按相同测试回合种子、跨训练种子平均后做 10,000 次配对 Bootstrap，报告 95% CI；CI 跨零不宣称显著。

## 课程合规与人工核验

课程说明要求两人组队、报告体现真实探索与失败分析、明确分工，且 AI 辅助代码须由本人理解、检查并确认。本仓库由成员 A（刘林昊）与成员 B（郭宇翔）完成真实姓名、个人反思、15 分钟联排、5 分钟 Q&A 互测及 AI 辅助代码/报告核验；详见 report/tables/human_compliance.tex 与 results/rehearsal_checklist.md。
