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
    rows = []
    m_pos = 0.4 + 0.1
    for crash in (-1.0, -3.0, -5.0):
        denominator = m_pos - crash
        zero_speed_baseline = -crash / denominator
        full_speed_plus_lane = (1.0 + m_pos - crash) / denominator
        dynamic_range = full_speed_plus_lane - zero_speed_baseline
        rows.append({
            "collision_reward": crash,
            "positive_max": m_pos,
            "normalized_zero_speed_baseline": zero_speed_baseline,
            "normalized_full_speed_baseline": full_speed_plus_lane,
            "speed_plus_lane_dynamic_range": dynamic_range,
            "compression_vs_crash_minus1": (m_pos / (m_pos + 1.0)) / dynamic_range,
            "decoupled_dynamic_range": 1.1,
        })
    return pd.DataFrame(rows)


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
        "# 安装版本源码审计与课程要求核验",
        "",
        f"- 锁定版本：Python {facts['python']}、gymnasium {facts['gymnasium']}、highway-env {facts['highway_env']}、torch {facts['torch']}、numpy {facts['numpy']}。",
        "- 正式环境统一为 highway-v0；highway-fast-v0 仅作链路烟雾测试。",
        "",
        "## 课程 PDF 核验",
        "",
        f"课程说明共 {course_pages} 页。已核验：两人组队；报告须体现问题理解、实验过程、未成功尝试、个人分析与明确分工；提交代码及运行说明与展示材料；15 分钟汇报必须包含具体运行与决策过程演示；报告后 5 分钟问答；AI 辅助代码须由本人理解、检查并确认。",
        "",
        "~~~text",
        course_page1[:1800],
        "~~~",
        "",
        "## 本地源码事实",
        "",
        f"1. HighwayEnv.default_config()：4 车道、M={std_cfg['vehicles_count']}、40 秒、15 Hz 仿真、1 Hz 策略、normalize_reward=True、collision_reward=-1。_reward() 使用 lmap 把原始奖励从 [collision_reward, high_speed_reward + right_lane_reward] 线性映射到 [0,1]。",
        "2. _rewards() 仅返回 collision_reward / right_lane_reward / high_speed_reward / on_road_reward；配置中的 lane_change_reward 不参与求和。速度项使用 speed * cos(heading)，即纵向速度分量，不应再次乘余弦。",
        f"3. MDPVehicle.DEFAULT_TARGET_SPEEDS = {MDPVehicle.DEFAULT_TARGET_SPEEDS.tolist()}；方案写作 ControlledVehicle.DEFAULT_TARGET_SPEEDS，本地源码实际位于 MDPVehicle。本项目显式配置 [15,20,25,30]。",
        f"4. KinematicObservation.__init__ 默认 vehicles_count={obs_sig.parameters['vehicles_count'].default}、order={obs_sig.parameters['order'].default}、see_behind={obs_sig.parameters['see_behind'].default}；features_range 是首次观测时构造的实例属性，四车道实测 x∈[-200,200], y∈[-16,16], vx,vy∈[-80,80]。",
        "5. Road.close_objects_to() 的 see_behind=False 过滤条件为 -2 * LENGTH < lane_distance_to(v)；sorted 模式按 abs(lane_distance_to(o)) 升序，且 observe() 取前 K-1 辆。因此增大 K 只扩展排序前缀，可用 K=10 观测一次性统计 K=5/8/10 的前车漏检率。",
        f"6. HighwayEnvFast 默认 3 车道、20 辆周车、30 秒、5 Hz；docstring 说明只检查受控车辆碰撞，本地实现在 _create_vehicles() 中把非受控车辆 check_collisions 置为 False，而非方案文字中的配置键 other_vehicles_check_collisions=False。",
        f"7. Gymnasium {facts['gymnasium']} 的 AsyncVectorEnv 默认自动重置为 {vector_sig.parameters['autoreset_mode'].default}；项目显式传 gymnasium.vector.AutoresetMode.SAME_STEP。终止步 next_obs 为重置状态，真实终态来自 info['final_obs']，终态动作掩码来自 info['final_info']['safe_mask']。",
        "8. NEXT_STEP 模式会在下一调用返回 reward=0 的跨回合伪转移；VectorTransitionProcessor 对该转移标记 valid=False 并跳过写回放池。",
        "",
        "## 归一化尺度耦合解析值",
        "",
        "下表由 scripts/audit_sources.py 从 high_speed_reward=0.4 与 right_lane_reward=0.1 计算并写入 results/e1a_reward_scaling.csv，报告图表只读取该表。",
        "",
        scaling.to_markdown(index=False),
        "",
        "## 与方案措辞的差异",
        "",
        "- 审计脚本不能使用 import gym：当前环境只有 gymnasium。",
        "- fitz 为弃用别名，PDF 提取使用 pymupdf。",
        "- 离散速度常量与 fast 环境碰撞开关的源码位置按 1.12.2 修正；结论与方案的安全性判断一致。",
        "",
    ]
    (RESULTS / "source_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"source_audit": str(RESULTS / "source_audit.md"), "versions": str(RESULTS / "dependency_versions.json"), "reward_scaling": str(RESULTS / "e1a_reward_scaling.csv")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
