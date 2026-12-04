"""Headless Decision-HUD comparison videos, PDF keyframes and attention diagnostic."""
from __future__ import annotations

import json
import os
from pathlib import Path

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
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()

from agents.iqn_agent import build_agent
from configs.exp_registry import TRAIN_GROUPS, TRAIN_HYPERPARAMS
from envs.kinematics import DEFAULT_FEATURE_RANGES, own_front_state
from envs.make_env import make_env
from scripts.policy_utils import rollout_episode

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VIDEOS = RESULTS / "videos"
FIGS = ROOT / "report" / "figs"
VIDEOS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
ACTIONS = ["LL", "IDLE", "LR", "FAST", "SLOW"]
ACTION_NAMES = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]


def font(size: int):
    try:
        path = font_manager.findfont("DejaVu Sans")
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def format_q(values):
    return " ".join(f"{x:+.2f}" for x in np.asarray(values, dtype=float)[:5])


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


def panel_image(frame, title, include_hud=True):
    rgb = frame.get("rgb")
    if rgb is None:
        rgb = np.zeros((150, 600, 3), dtype=np.uint8)
    rgb = np.asarray(rgb, dtype=np.uint8)
    image = Image.fromarray(rgb).convert("RGB")
    if not include_hud:
        return np.asarray(image, dtype=np.uint8)
    width, height = image.size
    hud_height = 118
    canvas = Image.new("RGB", (width, height + hud_height), (18, 22, 28))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    f_main = font(13)
    f_small = font(11)
    front = own_front_state(frame["obs"], DEFAULT_FEATURE_RANGES)
    ttc = float(front["ttc"])
    ttc_text = "inf" if not np.isfinite(ttc) else f"{ttc:.1f}s"
    draw.text((8, height + 4), title, fill=(255, 255, 255), font=f_main)
    draw.text((8, height + 23), f"t={frame['step']:02d}  action={ACTION_NAMES[int(frame['action'])]}  v={frame['speed']:.1f} m/s", fill=(210, 225, 240), font=f_small)
    draw.text((8, height + 40), f"front gap={front['gap_capped']:.1f} m  TTC={ttc_text}  brake={'YES' if frame['stochastic_brake'] else 'no'}", fill=(210, 225, 240), font=f_small)
    mask = "".join("1" if bool(x) else "0" for x in frame["safe_mask"])
    shield = "TRIGGERED" if frame["shield_triggered"] else "no"
    draw.text((8, height + 57), f"safe mask={mask}  shield={shield}  raw={ACTION_NAMES[int(frame['raw_action'])]}", fill=(255, 120, 120) if frame["shield_triggered"] else (180, 235, 180), font=f_small)
    draw.text((8, height + 74), "Q/CVaR: " + format_q(frame["q_values"]), fill=(235, 235, 180), font=f_small)
    q = np.asarray(frame["q_values"], dtype=float)
    q_range = max(float(q.max() - q.min()), 1e-6)
    q_norm = (q - q.min()) / q_range
    bar_x = 8
    bar_w = (width - 20) // 5
    for i, value in enumerate(q_norm):
        x0 = bar_x + i * bar_w
        color = (255, 190, 70) if i == int(frame["action"]) else (90, 140, 190)
        draw.rectangle([x0, height + 94, x0 + int((bar_w - 6) * value), height + 105], fill=color)
        draw.text((x0, height + 106), ACTIONS[i], fill=(210, 210, 210), font=font(9))
    if frame.get("attention") is not None:
        attn = np.asarray(frame["attention"], dtype=float).mean(axis=0)
        draw.text((width - 190, height + 4), "attn " + " ".join(f"{x:.2f}" for x in attn[:8]), fill=(200, 230, 255), font=font(9))
    return np.asarray(canvas, dtype=np.uint8)


def compose(frames_by_panel, titles, step, include_hud=True):
    images = [panel_image(panel[step], title, include_hud) for panel, title in zip(frames_by_panel, titles)]
    min_height = min(x.shape[0] for x in images)
    images = [x[:min_height] for x in images]
    # 两个/三个面板是各自独立的仿真画面，硬拼会让道路渐变和车道线在接缝处
    # 看起来像「路断了」。插入一条深色分栏带 + 细青线，把接缝变成有意的分隔。
    gap_width = 16
    gap = np.full((min_height, gap_width, 3), (12, 26, 41), dtype=np.uint8)
    gap[:, gap_width // 2 - 1, :] = (0, 169, 157)
    gap[:, gap_width // 2, :] = (0, 169, 157)
    parts = []
    for index, image in enumerate(images):
        if index:
            parts.append(gap)
        parts.append(image)
    return np.concatenate(parts, axis=1)


def make_agent(group_id: str, seed: int, checkpoint_path: str, alpha_train: float):
    cfg = TRAIN_GROUPS[group_id]
    agent = build_agent(
        cfg["algorithm"], cfg["encoder"], cfg["k"],
        alpha_train=float(alpha_train), seed=int(seed),
        gamma=TRAIN_HYPERPARAMS["gamma"], lr=TRAIN_HYPERPARAMS["learning_rate"],
        rho=TRAIN_HYPERPARAMS["polyak_rho"], max_grad_norm=TRAIN_HYPERPARAMS["max_grad_norm"],
    )
    agent.load(checkpoint_path)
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
    writer = imageio.get_writer(
        str(video_path), fps=5, codec="libx264", quality=8,
        macro_block_size=None, output_params=["-pix_fmt", "yuv420p"],
    )
    keyframes = {}
    key_steps = [i for i in (0, 10, 20, 30) if i < n_frames]
    for i in range(n_frames):
        composed = compose(frames_by_panel, titles, i)
        writer.append_data(composed)
        if i in key_steps:
            keyframes[i] = composed
    writer.close()
    pdf_path = FIGS / f"{name}_keyframes.pdf"
    keyframe_pngs = []
    with PdfPages(pdf_path) as pdf:
        for step, composed in keyframes.items():
            png_path = FIGS / f"{name}_frame_{step:02d}.png"
            Image.fromarray(composed).save(png_path)
            keyframe_pngs.append(str(png_path))
            fig = plt.figure(figsize=(max(8, composed.shape[1] / 100), max(2.5, composed.shape[0] / 100)))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(composed)
            ax.axis("off")
            ax.set_title(f"{name} - decision step {step}", fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
    return {
        "video": str(video_path),
        "keyframes_pdf": str(pdf_path),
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
        "checkpoint": entry["best_checkpoint"],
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
    manifest_path = RESULTS / "checkpoint_manifest.json"
    if not manifest_path.exists():
        raise SystemExit("results/checkpoint_manifest.json not found; run training first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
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
