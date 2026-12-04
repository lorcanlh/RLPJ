# 安装版本源码审计与课程要求核验

- 锁定版本：Python 3.11.6、gymnasium 1.4.0、highway-env 1.12.2、torch 2.15.0+cpu、numpy 2.4.6。
- 正式环境统一为 highway-v0；highway-fast-v0 仅作链路烟雾测试。

## 课程 PDF 核验

课程说明共 4 页。已核验：两人组队；报告须体现问题理解、实验过程、未成功尝试、个人分析与明确分工；提交代码及运行说明与展示材料；15 分钟汇报必须包含具体运行与决策过程演示；报告后 5 分钟问答；AI 辅助代码须由本人理解、检查并确认。

~~~text
强化学习与智能决策（2026 秋）
Course Project：课程大作业
授课老师：吕甲梦
两人组队完成一个强化学习应用项目，提交项目材料并进行课堂展示。
一、项目说明
围绕一个具体问题开展强化学习应用项目。可以参考相关论文及其开源实现进行复现，也可以自行设
计项目。不得直接将现有开源项目打包提交。各组须亲自完成问题与算法理解、方案选择、实验运行
与调试、结果分析和项目展示的完整流程，体现本组的尝试、思考与分析。
后文选题和资料仅供参考。鼓励发挥主观能动性，自主检索、自由探索与发挥，不受已有项目或资料
的限制；凡与课程相关的探索，均予以鼓励。
各组可根据项目需要自行安排实验资源。建议先在小规模环境中测试，确认可行后再按需扩大实验规
模，并准备最终展示。
二、组队与时间安排
• 组队要求：每组两人。暂未找到队友、组队未成功的同学，请联系老师，由老师协助协调。
• 组队与选题截止：2026 年11 月12 日中午12:00（北京时间）。组队与选题问卷每组由一名成
员提交即可，说明组员信息、项目志愿及简要思路。问卷链接另行通知。
• 志愿与分配：每组填写两个项目，分别作为第一志愿和第二志愿。按问卷提交的先后顺序安排，
每个项目最多三个组。第一志愿能够满足的组不再单独通知；需安排到第二志愿的组，老师会私
下联系。提交问卷后即可开始尝试，无须等待问卷截止。
• 自选项目：可自由选择强化学习相关项目，但须提前与老师确认，再填写问卷。
• 最终材料截止：2026 年12 月26 日中午12:00（北京时间）。课堂展示暂定安排在课程最后两
周的课堂时间，具体日期与顺序另行通知；如有调整，将及时通知。
三、提交材料与课堂展示
每位同学均须上传一个压缩包，包含以下三部分；同组成员可以提交同一套项目材料。
1. 项目报告（PDF）：说明项目思路、实验过程与结果，体现探索中的发现、遇到的问题及个人分
析。报告可由小组共同撰写，并注明组员信息与分工。
2. 项目代码及运行说明：提供完成项目所用的代码，说明依赖环境、基本运行方式，以及使用的开
源项目或外部资源。
3. 展示材料（PPT 或PDF）：用于课堂项目汇报。
两名组员均须到场，合理分工并共同完成15 分钟报告，必须包含具体的项目演示，展示项目的运行
与决策过程。汇报至少包括：项目的基本介绍、主要尝试与发现，以及所使用的强化学习算法与相关
探索。
报告后设5 分钟问答，由两名组员共同回答问题。同学、老师和助教均可自由提问，问题可以涉及项
目本身，也可以涉及项目中使用的算法。
四、AI 使用与自主探索
实验代码可以借助AI 辅助完成，但提交前须由本人理解、检查并确认其正确性。项目报告应如实体
现本人的探索过程，包括未成功的尝试，以及个人的思考与分析。鼓励在项目要求之外，进一步探索
相关问题、方法或应用。
可以使用现有环境、算法库和开源代码，请在报告或运行说明中注明来源，并清楚说明本组开展的工
作。后文资料是查阅和实践的起点，各组可自主寻找更多参考。
1
~~~

## 本地源码事实

1. HighwayEnv.default_config()：4 车道、M=50、40 秒、15 Hz 仿真、1 Hz 策略、normalize_reward=True、collision_reward=-1。_reward() 使用 lmap 把原始奖励从 [collision_reward, high_speed_reward + right_lane_reward] 线性映射到 [0,1]。
2. _rewards() 仅返回 collision_reward / right_lane_reward / high_speed_reward / on_road_reward；配置中的 lane_change_reward 不参与求和。速度项使用 speed * cos(heading)，即纵向速度分量，不应再次乘余弦。
3. MDPVehicle.DEFAULT_TARGET_SPEEDS = [20.0, 25.0, 30.0]；方案写作 ControlledVehicle.DEFAULT_TARGET_SPEEDS，本地源码实际位于 MDPVehicle。本项目显式配置 [15,20,25,30]。
4. KinematicObservation.__init__ 默认 vehicles_count=5、order=sorted、see_behind=False；features_range 是首次观测时构造的实例属性，四车道实测 x∈[-200,200], y∈[-16,16], vx,vy∈[-80,80]。
5. Road.close_objects_to() 的 see_behind=False 过滤条件为 -2 * LENGTH < lane_distance_to(v)；sorted 模式按 abs(lane_distance_to(o)) 升序，且 observe() 取前 K-1 辆。因此增大 K 只扩展排序前缀，可用 K=10 观测一次性统计 K=5/8/10 的前车漏检率。
6. HighwayEnvFast 默认 3 车道、20 辆周车、30 秒、5 Hz；docstring 说明只检查受控车辆碰撞，本地实现在 _create_vehicles() 中把非受控车辆 check_collisions 置为 False，而非方案文字中的配置键 other_vehicles_check_collisions=False。
7. Gymnasium 1.4.0 的 AsyncVectorEnv 默认自动重置为 AutoresetMode.NEXT_STEP；项目显式传 gymnasium.vector.AutoresetMode.SAME_STEP。终止步 next_obs 为重置状态，真实终态来自 info['final_obs']，终态动作掩码来自 info['final_info']['safe_mask']。
8. NEXT_STEP 模式会在下一调用返回 reward=0 的跨回合伪转移；VectorTransitionProcessor 对该转移标记 valid=False 并跳过写回放池。

## 归一化尺度耦合解析值

下表由 scripts/audit_sources.py 从 high_speed_reward=0.4 与 right_lane_reward=0.1 计算并写入 results/e1a_reward_scaling.csv，报告图表只读取该表。

|   collision_reward |   positive_max |   normalized_zero_speed_baseline |   normalized_full_speed_baseline |   speed_plus_lane_dynamic_range |   compression_vs_crash_minus1 |   decoupled_dynamic_range |
|-------------------:|---------------:|---------------------------------:|---------------------------------:|--------------------------------:|------------------------------:|--------------------------:|
|                 -1 |            0.5 |                         0.666667 |                          1.66667 |                        1        |                      0.333333 |                       1.1 |
|                 -3 |            0.5 |                         0.857143 |                          1.28571 |                        0.428571 |                      0.777778 |                       1.1 |
|                 -5 |            0.5 |                         0.909091 |                          1.18182 |                        0.272727 |                      1.22222  |                       1.1 |

## 与方案措辞的差异

- 审计脚本不能使用 import gym：当前环境只有 gymnasium。
- fitz 为弃用别名，PDF 提取使用 pymupdf。
- 离散速度常量与 fast 环境碰撞开关的源码位置按 1.12.2 修正；结论与方案的安全性判断一致。
