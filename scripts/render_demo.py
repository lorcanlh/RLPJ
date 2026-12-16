"""Headless Decision-HUD comparison videos, PDF keyframes and attention diagnostic."""
from __future__ import annotations

import json
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from functools import lru_cache

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()

from agents.iqn_agent import build_agent
from configs.exp_registry import TRAIN_GROUPS, TRAIN_HYPERPARAMS
from envs.kinematics import DEFAULT_FEATURE_RANGES, own_front_state
from envs.make_env import make_env
from scripts.manifest_paths import artifact_path, manifest_path
from scripts.policy_utils import rollout_episode

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VIDEOS = RESULTS / "videos"
FIGS = ROOT / "report" / "figs"
VIDEOS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
ACTIONS = ("向左换道", "保持", "向右换道", "加速", "减速")
PANEL_TITLES = {
    "Double DQN": "Double DQN",
    "IQN alpha=1.0": "IQN　α = 1",
    "IQN alpha=0.1": "IQN　α = 0.1",
    "No shield": "不使用动作掩码",
    "Test-only shield": "仅在测试时使用掩码",
    "Train+Test shield": "训练与测试均使用掩码",
}
SCENES = {"Nominal": "标准车流", "Nominal-Stoch": "随机减速车流", "Dense": "拥挤车流"}
VIDEO_HEADINGS = {
    "demo_ddqn_iqn": ("Double DQN 与 IQN 的决策比较",
                      "第 4 步，两种模型在相同的观测下首次选择了不同的动作。"),
    "demo_alpha_control": ("风险参数对动作选择的影响",
                           "第 2 步，同一模型在 α = 1 时选择向右换道，在 α = 0.1 时选择减速。"),
    "demo_shield": ("动作掩码对换道和加速的限制",
                    "第 8 步，本车已在最右车道。第 35 步，第二组车辆的前车净距约为 8 米，低于加速所需的 15 米。"),
}


@lru_cache(maxsize=24)
def font(size: int, bold: bool = False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(ROOT / "report" / "fonts" / f"NotoSansSC-{weight}.ttf"), size)


def display_number(value, places=1):
    """Match the browser's Number.toFixed for the recorded float, including ties."""
    return str(Decimal.from_float(float(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def hud_record(frame):
    """把逐帧 HUD 数值导出为 JSON，供 HTML 幻灯片绘制可交互数值层。"""
    front = own_front_state(frame["obs"], DEFAULT_FEATURE_RANGES)
    ttc = float(front["ttc"])
    return {
        "step": int(frame["step"]),
        "action": int(frame["action"]),
        "raw": int(frame["raw_action"]),
        "speed": round(float(frame["speed"]), 2),
        "gap": round(float(front["gap_capped"]), 2),
        "ttc": None if not np.isfinite(ttc) else round(ttc, 2),
        "brake": bool(frame["stochastic_brake"]),
        "mask": [int(bool(x)) for x in frame["safe_mask"]],
        "shield": bool(frame["shield_triggered"]),
        "q": [round(float(x), 3) for x in np.asarray(frame["q_values"], dtype=float)[:5]],
        "crashed": bool(frame["crashed"]),
    }


def road_image(frame):
    """Return an unlabelled simulator frame for the browser replay."""
    rgb = frame.get("rgb")
    if rgb is None:
        return np.zeros((150, 600, 3), dtype=np.uint8)
    return np.asarray(rgb, dtype=np.uint8)


def compose(frames_by_panel, titles, step, include_hud=True, *, name=None, scenario=None):
    """The original recordings use zero-based indices. All visible steps start at 1."""
    frames = [panel[step] for panel in frames_by_panel]
    if include_hud:
        if name is None or scenario is None:
            name, scenario = next(
                (key, spec) for key, spec in demo_scenarios(set(TRAIN_GROUPS))
                if [p["label"] for p in spec["panels"]] == list(titles)
            )
        return classroom_frame(frames, titles, step, name, scenario)
    images = [road_image(frame) for frame in frames]
    height = min(image.shape[0] for image in images)
    gap = np.full((height, 16, 3), (12, 26, 41), dtype=np.uint8)
    gap[:, 7:9] = (0, 169, 157)
    parts = []
    for image in images:
        if parts:
            parts.append(gap)
        parts.append(image[:height])
    return np.concatenate(parts, axis=1)


def classroom_frame(frames, titles, step, name, scenario):
    """Draw the saved decisions, scores and observations on a 16:9 video frame."""
    ink, teal, paper = "#14202B", "#006F67", "#F6F4EF"
    panel, light, grey, orange = "#142734", "#86E0D0", "#C9D6DC", "#FFB953"
    image = Image.new("RGB", (1600, 900), paper)
    draw = ImageDraw.Draw(image)

    def put(x, y, text, size, color=ink, bold=False, anchor="lm"):
        draw.text((x, y), str(text), fill=color, font=font(size, bold), anchor=anchor)

    draw.rectangle((0, 0, 1599, 5), fill="#D7DEDA")
    draw.rectangle((0, 0, round((step + 1) / 40 * 1600) - 1, 5), fill=teal)
    heading, caption = VIDEO_HEADINGS[name]
    put(64, 49, f"{SCENES[scenario['eval_env']]}　 /　测试种子 {scenario['episode_seed']}", 24, teal, True)
    put(1536, 49, f"第 {step + 1} 步　/　共 40 步", 25, teal, True, "rm")
    put(64, 114, heading, 49, ink, True)
    put(1536, 120, "绿色车辆为本车，高亮项为实际发出的指令。", 23, "#435562", False, "rm")

    n = len(frames)
    gap = 20
    width = (1472 - gap * (n - 1)) // n
    for j, (frame, title) in enumerate(zip(frames, titles, strict=True)):
        x = 64 + j * (width + gap)
        right = x + width
        draw.rounded_rectangle((x, 176, right, 748), radius=10, fill=panel)
        state = hud_record(frame)
        put(x + 22, 211, PANEL_TITLES[title], 27, light, True)
        if state["brake"]:
            put(right - 20, 211, "邻车目标速度下调", 21, orange, True, "rm")
        road = Image.fromarray(road_image(frame))
        road_h = round(road.height * width / road.width)
        image.paste(road.resize((width, road_h), Image.Resampling.LANCZOS), (x, 248))
        y = 248 + road_h
        action = state["action"]
        put(x + 22, y + 46, ACTIONS[action], 38, "white", True)
        if state["shield"]:
            put(right - 19, y + 46, "排除" + ACTIONS[state["raw"]], 22, "#FF9A82", True, "rm")
        elif state["crashed"]:
            put(right - 19, y + 46, "发生碰撞", 22, "#FF9A82", True, "rm")
        elif n == 2:
            put(right - 19, y + 46, f"车速 {display_number(state['speed'])} m/s", 23, grey, False, "rm")
        draw.line((x + 22, y + 84, right - 22, y + 84), fill="#415662", width=2)
        ttc = state["ttc"]
        metrics = [
            ("前车净距", "上限 60 米" if state["gap"] >= 60 else f"{display_number(state['gap'])} 米"),
            ("预计碰撞时间", "—" if ttc is None or ttc > 99 else f"{display_number(ttc)} 秒"),
            ("符合掩码条件", f"{sum(state['mask'])} / 5"),
        ]
        if n == 3:
            metrics.append(("车速", f"{display_number(state['speed'])} m/s"))
        for k, (key, value) in enumerate(metrics):
            col = 0 if n == 2 else k % 2
            row = 0 if n == 2 else k // 2
            if n == 2:
                cx = x + 23 + k * (width - 32) // 3
                put(cx, 544, key, 22, grey)
                put(cx, 580, value, 27, "white", True)
            else:
                cx = x + 22 + col * (width - 24) // 2
                cy = 480 + row * 66
                put(cx, cy, key, 21, grey)
                put(cx, cy + 32, value, 24, "white", True)
        draw.line((x + 22, 611, right - 22, 611), fill="#415662", width=2)
        values = np.asarray(state["q"], dtype=float)
        span = max(float(np.ptp(values)), 1e-12)
        for k, (label, q) in enumerate(zip(ACTIONS, values, strict=True)):
            col_width = (width - 32) / 5
            px = round(x + 16 + (k + 0.5) * col_width)
            color = orange if action == k else ("white" if state["mask"][k] else "#9BACB5")
            put(px, 642, label, 22 if n == 2 else 19, color, action == k, "mm")
            put(px, 682, display_number(q, 2), 27, color, True, "mm")
            left = round(px - col_width * 0.41)
            length = round(col_width * 0.82)
            draw.rectangle((left, 709, left + length, 718), fill="#40515F")
            relative = max(0.03, (q - values.min()) / span)
            bar = orange if action == k else ("#38A3A1" if state["mask"][k] else "#687781")
            draw.rectangle((left, 709, left + round(length * relative), 718), fill=bar)
    put(64, 798, caption, 27, ink, True)
    put(64, 853, "前车净距、预计碰撞时间和得分取自动作执行前。画面和车速取自执行后。", 22, "#415461")
    if n == 3:
        put(1536, 853, "第三组回放选用该组唯一未碰撞的回合。", 21, teal, False, "rm")
    else:
        put(1536, 853, "未观测到前车时，净距按上限显示。", 21, teal, False, "rm")
    return np.asarray(image, dtype=np.uint8)


def make_agent(group_id: str, seed: int, checkpoint_path: str, alpha_train: float):
    cfg = TRAIN_GROUPS[group_id]
    agent = build_agent(
        cfg["algorithm"], cfg["encoder"], cfg["k"],
        alpha_train=float(alpha_train), seed=int(seed),
        gamma=TRAIN_HYPERPARAMS["gamma"], lr=TRAIN_HYPERPARAMS["learning_rate"],
        rho=TRAIN_HYPERPARAMS["polyak_rho"], max_grad_norm=TRAIN_HYPERPARAMS["max_grad_norm"],
    )
    agent.load(artifact_path(checkpoint_path))
    return agent


def make_demo_env(preset: str, group_id: str):
    cfg = TRAIN_GROUPS[group_id]
    return make_env(
        preset, k=cfg["k"], crash_penalty=cfg["crash_penalty"], lc_penalty=cfg["lc_penalty"],
        reward_mode=cfg["reward_mode"], normalize_reward=cfg["normalize_reward"],
        collision_reward=cfg["collision_reward"], p_brake_override=cfg["p_brake_override"],
        record_metrics=True, record_occlusion=False, render_mode="rgb_array",
    )


def scenario_panels(manifest, scenario):
    by_key = {(e["group_id"], int(e["seed"])): e for e in manifest if e.get("status") == "ok"}
    seed = int(scenario["train_seed"])
    tracks = []
    for panel in scenario["panels"]:
        key = (panel["group_id"], seed)
        if key not in by_key:
            continue
        entry = by_key[key]
        agent = make_agent(panel["group_id"], seed, entry["best_checkpoint"], entry["alpha_train"])
        env = make_demo_env(scenario["eval_env"], panel["group_id"])
        # highway-env 1.12.2 disables its viewer whenever SDL_VIDEODRIVER=dummy.
        # With offscreen_rendering=True, force drawing onto sim_surface instead.
        env.reset(seed=int(scenario["episode_seed"]))
        env.render()
        if env.unwrapped.viewer is not None:
            env.unwrapped.viewer.enabled = True
        result = rollout_episode(
            agent, env, int(scenario["episode_seed"]),
            alpha_eval=float(panel["alpha_eval"]), shield_mode=panel["shield_mode"],
            collect_frames=True, render_frame=True,
        )
        env.close()
        tracks.append((result["frames"], panel["label"]))
    return tracks


def write_video_and_keyframes(name, scenario, tracks):
    if not tracks:
        return None
    frames_by_panel = [x[0] for x in tracks]
    titles = [x[1] for x in tracks]
    n_frames = min(len(x) for x in frames_by_panel)
    video_path = VIDEOS / f"{name}.mp4"
    keyframes = {}
    key_steps = [i for i in (0, 10, 20, 30) if i < n_frames]
    with imageio.get_writer(
        str(video_path), fps=5, codec="libx264", quality=8,
        macro_block_size=None, pixelformat="yuv420p",
        output_params=["-threads", "2", "-movflags", "+faststart"],
    ) as writer:
        for i in range(n_frames):
            composed = compose(frames_by_panel, titles, i, name=name, scenario=scenario)
            writer.append_data(composed)
            if i in key_steps:
                keyframes[i] = composed
    pdf_path = FIGS / f"{name}_keyframes.pdf"
    keyframe_pngs = []
    with PdfPages(pdf_path, metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for step, composed in keyframes.items():
            png_path = FIGS / f"{name}_frame_{step:02d}.png"
            Image.fromarray(composed).save(png_path)
            keyframe_pngs.append(manifest_path(png_path))
            fig = plt.figure(figsize=(max(8, composed.shape[1] / 100), max(2.5, composed.shape[0] / 100)))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(composed, interpolation="none")
            ax.axis("off")
            pdf.savefig(fig, dpi=100)
            plt.close(fig)
    return {
        "video": manifest_path(video_path),
        "keyframes_pdf": manifest_path(pdf_path),
        "keyframe_pngs": keyframe_pngs,
        "poster_png": keyframe_pngs[0] if keyframe_pngs else None,
        "frames": int(n_frames),
        "fps": 5,
        "key_steps": key_steps,
        "episode_seed": int(scenario["episode_seed"]),
        "eval_env": scenario["eval_env"],
        "panels": [x[1] for x in tracks],
    }


def attention_diagnostic(manifest):
    entries = [e for e in manifest if e.get("group_id") == "T7-attn" and e.get("status") == "ok"]
    if not entries:
        return None
    entry = sorted(entries, key=lambda e: int(e["seed"]))[0]
    agent = make_agent("T7-attn", int(entry["seed"]), entry["best_checkpoint"], entry["alpha_train"])
    env = make_demo_env("Nominal", "T7-attn")
    obs, info = env.reset(seed=20000)
    env.close()
    q = agent.q_values(obs[None], alpha_eval=1.0)[0]
    attention = agent.attention_weights(obs[None], alpha_eval=1.0)[0]
    rng = np.random.default_rng(0)
    order = np.concatenate([[0], 1 + rng.permutation(7)])
    q_permuted = agent.q_values(obs[order][None], alpha_eval=1.0)[0]
    max_diff = float(np.max(np.abs(q - q_permuted)))
    np.savez(RESULTS / "attention_demo.npz", attention=attention, q_values=q, q_permuted=q_permuted)
    result = {
        "checkpoint": manifest_path(entry["best_checkpoint"]),
        "max_q_difference_after_neighbor_permutation": max_diff,
        "attention_shape": list(attention.shape),
        "observation_seed": 20000,
    }
    (RESULTS / "attention_permutation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def demo_scenarios(available):
    scenarios = [
        ("demo_ddqn_iqn", {
            "eval_env": "Nominal", "train_seed": 0, "episode_seed": 20099,
            "panels": [
                {"group_id": "T2-base", "alpha_eval": 1.0, "shield_mode": "no", "label": "Double DQN"},
                {"group_id": "T3-iqn", "alpha_eval": 1.0, "shield_mode": "no", "label": "IQN alpha=1.0"},
            ],
        }),
        ("demo_alpha_control", {
            "eval_env": "Nominal-Stoch", "train_seed": 0, "episode_seed": 20099,
            "panels": [
                {"group_id": "T3-stoch-iqn", "alpha_eval": 1.0, "shield_mode": "no", "label": "IQN alpha=1.0"},
                {"group_id": "T3-stoch-iqn", "alpha_eval": 0.1, "shield_mode": "no", "label": "IQN alpha=0.1"},
            ],
        }),
        ("demo_shield", {
            "eval_env": "Dense", "train_seed": 0, "episode_seed": 20035,
            "panels": [
                {"group_id": "T3-iqn", "alpha_eval": 1.0, "shield_mode": "no", "label": "No shield"},
                {"group_id": "T3-iqn", "alpha_eval": 1.0, "shield_mode": "test_only", "label": "Test-only shield"},
                {"group_id": "T6-shield", "alpha_eval": 1.0, "shield_mode": "train_test", "label": "Train+Test shield"},
            ],
        }),
    ]
    # Fallback when P1 is not available keeps the three required comparison videos reproducible.
    if "T3-stoch-iqn" not in available:
        scenarios[1][1]["eval_env"] = "Nominal"
        scenarios[1][1]["panels"][0]["group_id"] = "T3-iqn"
        scenarios[1][1]["panels"][1]["group_id"] = "T3-iqn"
    return scenarios


def main():
    checkpoint_manifest = RESULTS / "checkpoint_manifest.json"
    if not checkpoint_manifest.exists():
        raise SystemExit("未找到 results/checkpoint_manifest.json，请先核对模型权重清单。")
    manifest = json.loads(checkpoint_manifest.read_text(encoding="utf-8"))
    available = {e["group_id"] for e in manifest if e.get("status") == "ok"}
    scenarios = demo_scenarios(available)
    outputs = {}
    for name, scenario in scenarios:
        tracks = scenario_panels(manifest, scenario)
        result = write_video_and_keyframes(name, scenario, tracks)
        if result is not None:
            outputs[name] = result
    attention = attention_diagnostic(manifest)
    manifest_out = {
        "headless": {"SDL_VIDEODRIVER": "dummy", "MPLBACKEND": "Agg"},
        "videos": outputs,
        "video_count": len(outputs),
        "attention_diagnostic": attention,
        "available_groups": sorted(available),
    }
    (RESULTS / "demo_manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"videos": len(outputs), "attention": attention is not None, "manifest": str(RESULTS / "demo_manifest.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
