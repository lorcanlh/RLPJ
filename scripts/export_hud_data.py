"""导出逐帧 HUD 真值与纯道路帧，供 HTML 幻灯片绘制可交互数值层。

复用 render_demo.py 的同一套 rollout / checkpoint / 固定种子，不新增训练，
不改动 MP4 与报告关键帧；输出 road_XX.jpg、results/hud_data.json 与 slides/hud_data.js。
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from scripts.render_demo import (
    FIGS, RESULTS, ROOT, compose, demo_scenarios, hud_record, scenario_panels,
)

SLIDES = ROOT / "slides"
SLUGS = {
    "demo_ddqn_iqn": "ddqniqn",
    "demo_alpha_control": "alphacontrol",
    "demo_shield": "shield",
}
ACTIONS = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]


def key_steps(series, n_panels):
    """标记掩码首次改变决策、首次排除动作、预计碰撞时间较短以及发生碰撞前的关键帧。"""
    marks = {0, 10, 20, 30}
    for j in range(n_panels):
        first_blocked = next((i for i, snap in enumerate(series)
                              if 0 in snap[j]["mask"]), None)
        if first_blocked is not None:
            marks.add(first_blocked)
        prev = False
        for i, snap in enumerate(series):
            cur = snap[j]["shield"]
            if cur and not prev:
                marks.add(i)
            prev = cur
            if snap[j]["crashed"]:
                for k in range(max(0, i - 2), i + 1):
                    marks.add(k)
        ttcs = [(i, snap[j]["ttc"]) for i, snap in enumerate(series)
                if snap[j]["ttc"] is not None]
        for i, _ in sorted(ttcs, key=lambda x: x[1])[:2]:
            marks.add(i)
    merged = []
    for x in sorted(marks):
        if not merged or x - merged[-1] >= 2:
            merged.append(x)
    return merged[:14]


def main() -> None:
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    available = {e["group_id"] for e in manifest if e.get("status") == "ok"}
    out = {}
    for name, scenario in demo_scenarios(available):
        tracks = scenario_panels(manifest, scenario)
        if not tracks:
            continue
        frames_by_panel = [t[0] for t in tracks]
        titles = [t[1] for t in tracks]
        n = min(len(x) for x in frames_by_panel)
        folder = FIGS / "anim" / SLUGS[name]
        folder.mkdir(parents=True, exist_ok=True)
        series = []
        for i in range(40):
            idx = min(i, n - 1)
            road = compose(frames_by_panel, titles, idx, include_hud=False)
            Image.fromarray(road).save(folder / ("road_%02d.jpg" % i), quality=88)
            series.append([hud_record(panel[idx]) for panel in frames_by_panel])
        slug = SLUGS[name]
        out[slug] = {
            "titles": titles,
            "frames": series,
            "eval_env": scenario["eval_env"],
            "episode_seed": int(scenario["episode_seed"]),
            "key_steps": key_steps(series, len(titles)),
            "actions": ACTIONS,
        }
        print(slug, "panels", len(titles), "frames", len(series),
              "key_steps", out[slug]["key_steps"])
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    (RESULTS / "hud_data.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    (SLIDES / "hud_data.js").write_text("window.PJ_HUD_DATA=" + payload + ";\n", encoding="utf-8")
    print("wrote results/hud_data.json and slides/hud_data.js")


if __name__ == "__main__":
    main()
