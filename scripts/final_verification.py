"""Final verification including real two-member course-compliance data."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
HUMAN = RESULTS / "human_inputs.json"
FORBIDDEN = ("待填写", "待确认", "待补齐", "提交前补齐", "TBD", "TODO", "自动化执行不代替本人核验", "暂缓", "xxxxx", "未完成", "未提供", "占位符")
checks = {}


def ok(name, condition, detail=None):
    checks[name] = {"pass": bool(condition), "detail": detail}


def no_placeholders(text):
    return not any(word in text for word in FORBIDDEN)


r = subprocess.run([".venv/bin/python", "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
ok("unit_tests", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:])
ok("locked_dependencies", (ROOT / "requirements.txt").exists() and (ROOT / "requirements.txt").read_text().startswith("--extra-index-url"))
ok("source_audit", all((RESULTS / f).exists() for f in ("source_audit.md", "dependency_versions.json", "e1a_reward_scaling.csv")))

benchmark = json.loads((RESULTS / "benchmark_decision.json").read_text())
ok("ten_minute_benchmark", benchmark["benchmark_seconds"] >= 600 and benchmark["parallel_envs"] in benchmark["worker_grid"])

e0 = pd.read_csv(RESULTS / "e0_calibration.csv")
occ = pd.read_csv(RESULTS / "e0_occlusion.csv")
mono = True
for _, group in occ.groupby("density"):
    values = {int(row.prefix_k): float(row.mean_front_occlusion_pct) for row in group.itertuples()}
    mono = mono and values[5] >= values[8] >= values[10]
ok("e0_calibration", len(e0) == 400 and mono)

manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text())
ok("training_runs", len(manifest) == 36 and all(x["status"] == "ok" and x["total_timesteps"] == 30000 and x["gradient_updates"] == 15000 for x in manifest))

episodes = pd.read_csv(RESULTS / "eval_episodes.csv")
ok("fixed_test_evaluation", len(episodes) == 11400 and episodes["eval_id"].nunique() == 38 and set(episodes["episode_seed"]) == set(range(20000, 20100)) and set(episodes["train_seed"]) == {0, 1, 2})
paired = pd.read_csv(RESULTS / "paired_bootstrap.csv")
ok("paired_bootstrap", len(paired) == 13 and set(paired["n_bootstrap"]) == {10000})
summary = pd.read_csv(RESULTS / "eval_summary.csv")
ci_cols = [c for c in summary.columns if "seed_ci" in c]
ok("summary_and_ci", not any(summary[c].isna().any() for c in ci_cols))

figs = json.loads((RESULTS / "figure_manifest.json").read_text())["figures"]
ok("vector_figures", len(figs) == 10 and all(Path(f["pdf"]).exists() and Path(f["png"]).exists() for f in figs))
demo = json.loads((RESULTS / "demo_manifest.json").read_text())
videos = demo.get("videos", {})
ok("demo_videos", demo.get("video_count") == 3 and len(videos) == 3 and all(Path(v["video"]).stat().st_size > 0 for v in videos.values()))
animations = demo.get("animation_frames", {})
anim_ok = len(animations) == 3 and all(
    len(list((ROOT / item["frame_dir"]).glob("frame_*.jpg"))) == 40
    and (ROOT / item["frame_dir"] / "frame_00.jpg").exists()
    and (ROOT / item["frame_dir"] / "frame_39.jpg").exists()
    for item in animations.values()
)
ok("beamer_animation_frames", anim_ok, {"sequences": len(animations)})
slide_source = (REPORT / "slides.tex").read_text(encoding="utf-8")
ok("beamer_animation_markup", slide_source.count("\\pjanimation{") >= 3 and "\\animategraphics" in slide_source and "\\transfade" in slide_source and "12pt" in slide_source and "\\pause" not in slide_source)
review_path = RESULTS / "slides_page_review.md"
ok("slides_page_review", review_path.exists() and "\\pause" not in slide_source and "逐页" in review_path.read_text(encoding="utf-8"))
round2_path = RESULTS / "slides_page_review_round2.md"
ok("slides_content_depth", round2_path.exists() and slide_source.count("\\[") >= 12 and "\\begin{aligned}" in slide_source and "\\begin{tabular}" in slide_source and "\\animategraphics" in slide_source)

pause_path = RESULTS / "human_compliance_status.json"
pause_data = json.loads(pause_path.read_text(encoding="utf-8")) if pause_path.exists() else {}
human_ok = False
human_detail = pause_data.get("note", "results/human_inputs.json missing")
if HUMAN.exists():
    try:
        data = json.loads(HUMAN.read_text())
        a, b = data["member_a_name"].strip(), data["member_b_name"].strip()
        source_files = [ROOT / "README.md", REPORT / "main.tex", REPORT / "slides.tex", RESULTS / "rehearsal_checklist.md", REPORT / "tables" / "division_table.tex", REPORT / "tables" / "human_compliance.tex"]
        text = "\n".join(path.read_text(encoding="utf-8") for path in source_files if path.exists())
        pdf_text = ""
        for pdf in (REPORT / "main.pdf", REPORT / "slides.pdf"):
            if pdf.exists():
                doc = pymupdf.open(pdf)
                pdf_text += "\n".join(page.get_text() for page in doc)
                doc.close()
        flags = [
            bool(a and b and a != b),
            len(data["member_a_reflection"].strip()) >= 30,
            len(data["member_b_reflection"].strip()) >= 30,
            data["rehearsal"]["confirmed"] is True,
            int(data["rehearsal"]["duration_minutes"]) == 15,
            int(data["rehearsal"]["qa_minutes"]) == 5,
            a in data["rehearsal"]["participants"] and b in data["rehearsal"]["participants"],
            data["qa_self_test"]["confirmed"] is True,
            data["code_and_report_verification"]["member_a_confirmed"] is True,
            data["code_and_report_verification"]["member_b_confirmed"] is True,
            no_placeholders(text),
            no_placeholders(pdf_text),
            a in pdf_text and b in pdf_text,
            "AI" in pdf_text,
            (REPORT / "main.pdf").stat().st_mtime >= HUMAN.stat().st_mtime,
            (REPORT / "slides.pdf").stat().st_mtime >= HUMAN.stat().st_mtime,
        ]
        human_ok = all(flags)
        human_detail = {"names": [a, b], "source_placeholders": not no_placeholders(text), "pdf_placeholders": not no_placeholders(pdf_text)}
    except Exception as exc:
        human_ok = False
        human_detail = repr(exc)
ok("course_human_compliance", human_ok, human_detail)

visual = json.loads((RESULTS / "visual_check.json").read_text())
main_log = (REPORT / "main.log").read_text(errors="replace")
slide_log = (REPORT / "slides.log").read_text(errors="replace")
no_tex_errors = all(term not in main_log + slide_log for term in ("Undefined control sequence", "Emergency stop", "Missing character:", "Package keyval Error"))
ok("tex_compile_and_visual", visual["compile_ok"] and no_tex_errors and "Overfull" not in main_log and "Overfull" not in slide_log and visual["main"]["render"]["pages"] > 0 and visual["slides"]["render"]["pages"] > 0)
macros = (REPORT / "tables" / "result_macros.tex").read_text()
ok("data_driven_report_numbers", "--" not in macros and (REPORT / "tables" / "findings.tex").exists())
ok("readme", (ROOT / "README.md").exists() and "Beamer" in (ROOT / "README.md").read_text())
ok("tuning_notes", len([x for x in (RESULTS / "tuning_notes.md").read_text().splitlines() if x.startswith("## ") and x[3:4].isdigit()]) >= 15)

manual_items = [] if human_ok else ["提供 results/human_inputs.json 中两位组员真实姓名、个人反思、真人联排/Q&A 与代码核验确认"]
all_pass = all(v["pass"] for v in checks.values())
out = {"all_pass": all_pass, "course_human_compliance_complete": human_ok, "user_pause": pause_data.get("user_response"), "checks": checks, "manual_items": manual_items}
(RESULTS / "final_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
lines = ["# 最终核验", "", f"- 全部检查通过：{'是' if all_pass else '否'}。", f"- 课程真人合规完成：{'是' if human_ok else '否'}。", "- 详细结果：results/final_verification.json。"]
if pause_data:
    names = pause_data.get("known_names") or []
    if human_ok and names:
        lines.append(f"- 真人合规姓名：{'、'.join(names)}；本人反思、联排/Q&A 与核验确认均已完成。".replace("完成。", "完成。"))
    elif names:
        lines.append(f"- 已确认真实姓名：{'、'.join(names)}；其余真人字段按用户回复处理。")
    else:
        lines.append("- 真人合规状态见详细结果。")
    lines.append(f"- 用户回复：{pause_data.get('user_response', '')}")
if anim_ok:
    lines.append("- Beamer 动画：3 组 40 帧序列与淡入切换已生成；逐页视觉审查记录见 slides_page_review.md。")
if checks.get("slides_content_depth", {}).get("pass"):
    lines.append("- Beamer 内容深度：显式公式、实验矩阵、训练/统计协议与 Q\&A 答案要点已加入。")
if manual_items:
    lines += ["- 仍须完成：", *[f"  - {x}" for x in manual_items]]
(RESULTS / "final_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"all_pass": all_pass, "course_human_compliance_complete": human_ok, "passed": sum(v["pass"] for v in checks.values()), "total": len(checks)}, ensure_ascii=False))
if not all_pass:
    raise SystemExit(1)
