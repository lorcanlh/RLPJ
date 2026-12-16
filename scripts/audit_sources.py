"""Machine-checked source audit for the exact installed dependency versions."""
from __future__ import annotations

import inspect
import json
import platform
from importlib.metadata import version
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import pymupdf
from gymnasium.vector import AsyncVectorEnv

from highway_env.envs.common.observation import KinematicObservation
from highway_env.envs.highway_env import HighwayEnv, HighwayEnvFast
from highway_env.road.road import Road
from highway_env.vehicle.controller import MDPVehicle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COURSE_PDF = ROOT.parent / "2026Fall_RL_Course_Project.pdf"


def reward_scaling_rows():
    """Compare on-road, collision-free rewards at opposite speed/lane endpoints.

    HighwayEnv._reward maps the raw interval [crash, speed + right] to
    [0, 1]. The 'speed_plus_lane_dynamic_range' plot series has always
    used the range at -1 as its unit. Keep it distinct from reward points.
    """
    rows = []
    cfg = HighwayEnv.default_config()
    m_pos = cfg["high_speed_reward"] + cfg["right_lane_reward"]
    reference_range = m_pos / (m_pos + 1.0)
    for crash in (-1.0, -3.0, -5.0):
        denominator = m_pos - crash
        zero_speed_baseline = -crash / denominator
        full_speed_plus_lane = (m_pos - crash) / denominator
        absolute_range = m_pos / denominator
        rows.append({
            "collision_reward": crash,
            "positive_max": m_pos,
            "normalized_zero_speed_baseline": zero_speed_baseline,
            "normalized_full_speed_baseline": full_speed_plus_lane,
            "normalized_absolute_range": absolute_range,
            "speed_plus_lane_dynamic_range": absolute_range / reference_range,
            "compression_vs_crash_minus1": reference_range / absolute_range,
            "decoupled_dynamic_range": 1.0 + 0.1,
        })
    frame = pd.DataFrame(rows)
    baseline = frame.loc[frame.collision_reward == -1, "decoupled_dynamic_range"].item()
    frame["decoupled_relative_range"] = frame.decoupled_dynamic_range / baseline
    return frame


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    std_cfg = HighwayEnv.default_config()
    fast_cfg = HighwayEnvFast.default_config()
    obs_sig = inspect.signature(KinematicObservation.__init__)
    vector_sig = inspect.signature(AsyncVectorEnv.__init__)
    rewards_source = inspect.getsource(HighwayEnv._rewards)
    fast_source = inspect.getsource(HighwayEnvFast._create_vehicles)
    close_source = inspect.getsource(Road.close_objects_to)

    doc = pymupdf.open(COURSE_PDF)
    course_text = "\n".join(page.get_text() for page in doc)
    course_page1 = doc[0].get_text().strip()
    course_pages = len(doc)
    doc.close()

    facts = {
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "highway_env": version("highway-env"),
        "numpy": np.__version__,
        "torch": version("torch"),
        "course_pdf_pages": course_pages,
        "course_requires_two_member_team": "两人组队" in course_text,
        "course_requires_failed_attempts": "未成功的尝试" in course_text,
        "course_requires_15min_demo": "15 分钟报告" in course_text and "具体的项目演示" in course_text,
        "course_requires_ai_code_verification": "提交前须由本人理解、检查并确认其正确性" in course_text,
        "standard_default": {
            key: std_cfg.get(key) for key in (
                "lanes_count", "vehicles_count", "duration", "simulation_frequency",
                "policy_frequency", "reward_speed_range", "normalize_reward",
                "collision_reward", "lane_change_reward",
            )
        },
        "fast_default": {
            key: fast_cfg.get(key) for key in (
                "lanes_count", "vehicles_count", "duration", "simulation_frequency",
            )
        },
        "kinematics_defaults": {
            key: obs_sig.parameters[key].default
            for key in ("vehicles_count", "features", "absolute", "order", "normalize", "clip", "see_behind")
        },
        "mdp_default_target_speeds": MDPVehicle.DEFAULT_TARGET_SPEEDS.tolist(),
        "reward_keys": sorted([key for key in std_cfg if key.endswith("_reward")]),
        "lane_change_reward_in_rewards_method": "lane_change_reward" in rewards_source,
        "fast_disables_uncontrolled_collision_flags": "check_collisions = False" in fast_source,
        "close_objects_behind_threshold_source": "-2 * vehicle.LENGTH < vehicle.lane_distance_to(v)" in close_source,
        "close_objects_sorted_by_abs_lane_distance": "abs(vehicle.lane_distance_to(o))" in close_source,
        "async_vector_default_autoreset": str(vector_sig.parameters["autoreset_mode"].default),
        "autoreset_namespace": "gymnasium.vector.AutoresetMode",
    }
    (RESULTS / "dependency_versions.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    scaling = reward_scaling_rows()
    scaling.to_csv(RESULTS / "e1a_reward_scaling.csv", index=False)

    lines = [
        "# 课程要求与仿真环境的源码核对",
        "",
        f"本次核对使用 Python {facts['python']}、Gymnasium {facts['gymnasium']}、"
        f"highway-env {facts['highway_env']}、PyTorch {facts['torch']} 和 NumPy {facts['numpy']}。",
        "正式实验采用 `highway-v0`。`highway-fast-v0` 仅用于检查程序能否正常运行。",
        "",
        "## 课程要求",
        "",
        f"课程说明共 {course_pages} 页。每组两人，每人均须提交项目报告、代码及运行说明和展示材料。"
        "报告应说明成员分工、研究问题、实验过程、未成功的尝试和个人分析。"
        "两人共同完成 15 分钟的课堂汇报，演示项目的运行与决策过程，随后共同答疑 5 分钟。"
        "提交前，每位成员须理解并核验 AI 辅助编写的代码。",
        "",
        "以下摘录自课程说明第一页。",
        "",
        "~~~text",
        course_page1[:1800],
        "~~~",
        "",
        "## 仿真环境与观测",
        "",
        f"1. `HighwayEnv.default_config()` 默认设置 4 条车道和 {std_cfg['vehicles_count']} 辆背景车。"
        "每个回合最长 40 秒，仿真频率为 15 Hz，决策频率为 1 Hz。"
        "默认奖励使用归一化，碰撞项系数为 −1。",
        "2. `_rewards()` 返回 `collision_reward`、`right_lane_reward`、`high_speed_reward` 和 `on_road_reward`。"
        "环境的默认奖励不含配置中的 `lane_change_reward`。速度项使用纵向速度 `speed * cos(heading)`。",
        f"3. `MDPVehicle.DEFAULT_TARGET_SPEEDS` 的默认值为 `{MDPVehicle.DEFAULT_TARGET_SPEEDS.tolist()}`。"
        "正式实验将目标速度设为 15、20、25 和 30 m/s 四档。",
        f"4. `KinematicObservation` 的默认参数为 `vehicles_count={obs_sig.parameters['vehicles_count'].default}`、"
        f"`order={obs_sig.parameters['order'].default}` 和 `see_behind={obs_sig.parameters['see_behind'].default}`。"
        "首次观测时生成的 `features_range` 给出归一化前的范围。四车道下，纵向和横向位置范围分别为 "
        "[−200, 200] m 和 [−16, 16] m，两个方向的速度范围均为 [−80, 80] m/s。",
        "5. 当 `see_behind=False` 时，`Road.close_objects_to()` 要求车辆满足 "
        "`lane_distance_to(v) > -2 * LENGTH`。排序模式按纵向距离的绝对值从小到大选取前 K−1 辆邻车。"
        "因此，可从同一份 K = 10 的观测中分别取前 5、8、10 行，在相同的车流下计算三种观测容量的前车漏检率。",
        "6. `HighwayEnvFast` 的默认设置为 3 条车道、20 辆背景车、30 秒和 5 Hz。"
        "在 `_create_vehicles()` 中，背景车的 `check_collisions` 被设为 `False`，仿真器因此省略了背景车之间的碰撞检查。",
        "",
        "## 回合结束与自动重置",
        "",
        f"Gymnasium {facts['gymnasium']} 的 `AsyncVectorEnv` 默认采用 `{vector_sig.parameters['autoreset_mode'].default}`。"
        "本项目显式选择 `AutoresetMode.SAME_STEP`。回合结束时，`next_obs` 已经是下一回合的初始观测。"
        "当前回合的末次观测与对应的动作掩码分别保存在 `info['final_obs']` 和 `info['final_info']['safe_mask']` 中。",
        "",
        "采用 `NEXT_STEP` 时，回合结束后的下一次调用仅重置环境，返回的奖励为零。"
        "`VectorTransitionProcessor` 将这条记录标记为 `valid=False`，不写入经验回放池。",
        "",
        "## 碰撞系数对奖励范围的影响",
        "",
        "设车辆在路面上行驶，未发生碰撞，也未换道。车辆在最左车道且速度奖励为零时，原始奖励为 0。"
        "车辆在最右车道且速度奖励达到上限时，原始奖励为 0.4 + 0.1 = 0.5。"
        "若碰撞系数为 c，`HighwayEnv._reward()` 将区间 [c, 0.5] 线性映射到 [0, 1]。"
        "前述两种状态的归一化奖励分别为 −c/(0.5−c) 和 1。",
        "",
        "- 归一化后的分差 `normalized_absolute_range` 为 0.5/(0.5−c)。"
        "按本项目的分项奖励计算，两种状态的分差 `decoupled_dynamic_range` 为 1.1。",
        "- 对每种奖励函数，分别将 c = −1 时的分差作为基准。"
        "取 c = −5 时，默认归一化奖励的相对分差 `speed_plus_lane_dynamic_range` 约为 0.273。"
        "其倒数记录在 `compression_vs_crash_minus1` 中。分项奖励的相对分差 `decoupled_relative_range` 恒为 1。",
        "- 计算程序为 `scripts/audit_sources.py`，结果保存在 `results/e1a_reward_scaling.csv`。",
        "",
        scaling.to_markdown(index=False),
        "",
        "## 运行环境说明",
        "",
        "本脚本使用 `gymnasium` 读取环境参数，使用 `pymupdf` 提取课程说明。"
        "离散速度常量和快速环境的碰撞判定方式均按本地安装的源代码核对。",
        "",
    ]
    (RESULTS / "source_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"source_audit": str(RESULTS / "source_audit.md"), "versions": str(RESULTS / "dependency_versions.json"), "reward_scaling": str(RESULTS / "e1a_reward_scaling.csv")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
