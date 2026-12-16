"""Final verification including real two-member course-compliance data."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from scripts import build_standalone

RESULTS = ROOT / "results"
REPORT = ROOT / "report"
HUMAN = RESULTS / "human_inputs.json"
FORBIDDEN = ("待填写", "待确认", "待补齐", "提交前补齐", "TBD", "TODO", "自动化执行不代替本人核验", "暂缓", "xxxxx", "未完成", "未提供", "占位符")
checks = {}


def ok(name, condition, detail=None):
    checks[name] = {"pass": bool(condition), "detail": detail}


def no_placeholders(text):
    return not any(word in text for word in FORBIDDEN)


def pdf_words(text):
    """Ignore typesetting, line wraps, and half/full-width punctuation."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
test_summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
# The runtime varies from one machine to another. Keep the published snapshot stable.
ok("unit_tests", r.returncode == 0, re.sub(r" in [\d.]+s.*$", "", test_summary))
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
ok("vector_figures", len(figs) == 10 and all((ROOT / f["pdf"]).exists() and (ROOT / f["png"]).exists() for f in figs))
demo = json.loads((RESULTS / "demo_manifest.json").read_text())
videos = demo.get("videos", {})
ok("demo_videos", demo.get("video_count") == 3 and len(videos) == 3 and all((ROOT / v["video"]).stat().st_size > 0 for v in videos.values()))
slides = ROOT / "slides"
standalone = (slides / "standalone.html").read_text()
rendered, resources = build_standalone.render()
ok("offline_presentation", rendered == standalone and not resources["external_refs"]
   and resources["inline_replays"] == resources["mp4"] == 3)
frames = resources["frame_sequences"]
hud = json.loads((RESULTS / "hud_data.json").read_text())
panels = {"ddqniqn": 2, "alphacontrol": 2, "shield": 3}
ok("classroom_replays", frames == dict.fromkeys(panels, 40) and set(hud) == set(panels)
   and all(len(hud[k]["frames"]) == frames[k] and
           all(len(row) == count and all(v["step"] == i for v in row)
               for i, row in enumerate(hud[k]["frames"])) for k, count in panels.items()), frames)

pause_path = RESULTS / "human_compliance_status.json"
pause_data = json.loads(pause_path.read_text(encoding="utf-8")) if pause_path.exists() else {}
human_ok = False
human_detail = pause_data.get("note", "results/human_inputs.json missing")
if HUMAN.exists():
    try:
        data = json.loads(HUMAN.read_text())
        a, b = data["member_a_name"].strip(), data["member_b_name"].strip()
        source_files = [ROOT / "README.md", REPORT / "main.tex", slides / "speaker_notes.md", RESULTS / "rehearsal_checklist.md", REPORT / "tables" / "division_table.tex", REPORT / "tables" / "human_compliance.tex"]
        text = "\n".join(path.read_text(encoding="utf-8") for path in source_files if path.exists())
        documents = []
        for pdf in (REPORT / "main.pdf", slides / "classroom_slides.pdf"):
            with pymupdf.open(pdf) as doc:
                documents.append("\n".join(page.get_text() for page in doc))
        pdf_text = "\n".join(documents)
        report_words = pdf_words(documents[0])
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
            all(a in text and b in text for text in documents),
            "AI" in documents[0],
            # Check the actual content. Git and ZIP do not preserve edit chronology.
            all(pdf_words(data[f"member_{who}_reflection"]) in report_words for who in ("a", "b")),
            data["code_and_report_verification"]["confirmed_date"] in documents[0],
        ]
        human_ok = all(flags)
        human_detail = {"names": [a, b], "source_placeholders": not no_placeholders(text), "pdf_placeholders": not no_placeholders(pdf_text)}
    except Exception as exc:
        human_ok = False
        human_detail = repr(exc)
ok("historical_human_record", human_ok, human_detail)

visual = json.loads((RESULTS / "visual_check.json").read_text())
# Git checkouts ship the recorded build metadata and PDFs. Also inspect the
# TeX logs when a local build is available; transient logs are never required.
tex_ok = bool(visual["compile_ok"])
item = visual["main"]
built = item["compile"]
tex_ok &= bool(built["outputs"]) and all(run["exit_code"] == 0 for run in built["outputs"])
tex_ok &= built["overfull_hbox"] == 0
with pymupdf.open(REPORT / "main.pdf") as document:
    tex_ok &= len(document) == item["render"]["pages"] > 0
log_path = REPORT / "main.log"
if log_path.is_file():
    log = log_path.read_text(errors="replace")
    tex_ok &= all(term not in log for term in (
        "Undefined control sequence", "Emergency stop", "Missing character:",
        "Package keyval Error", "Overfull"))
ok("tex_compile_and_visual", tex_ok)
macros = (REPORT / "tables" / "result_macros.tex").read_text()
ok("data_driven_report_numbers", "--" not in macros and (REPORT / "tables" / "findings.tex").exists())
ok("readme", all((ROOT / f).is_file() for f in
                 ("README.md", "docs/REPRODUCE.md", "docs/CLASSROOM.md", "results/README.md")))
ok("tuning_notes", len([x for x in (RESULTS / "tuning_notes.md").read_text().splitlines() if x.startswith("## ") and x[3:4].isdigit()]) >= 15)

# Distinguish machine-verifiable artifacts and dated human sign-off.
with pymupdf.open(slides / "classroom_slides.pdf") as deck, pymupdf.open(slides / "speaker_notes.pdf") as notes:
    ok("classroom_exports", len(deck) == 27 and len(notes) == 16 and
       all(page.get_text().strip() for doc in (deck, notes) for page in doc)
       and "新样本复测" in deck[16].get_text() and "0.23" in deck[24].get_text())
demo_math = json.loads((RESULTS / "controls/iqn_demo_check.json").read_text())
ok("iqn_offline_demo", demo_math["decisions"] == 3640 and demo_math["argmax_mismatches"] == 0
   and demo_math["max_absolute_score_error"] < 1e-5
   and "window.iqnScores" in standalone and "window.riskRetest=" in standalone
   and 'src="iqn_weights.js"' not in standalone)
matched = pd.read_csv(RESULTS / "controls/matched_rule_episodes.csv")
transfer = pd.read_csv(RESULTS / "controls/risk_transfer_episodes.csv")
fresh = pd.read_csv(RESULTS / "controls/holdout_episodes.csv")
rule = pd.read_csv(RESULTS / "controls/holdout_rule.csv")
fresh_seeds = set(range(30000, 30100))
ok("same_observation_rule", len(matched) == 500 and (matched.k == 8).all()
   and matched.groupby("scenario").episode_seed.nunique().tolist() == [100]*5
   and set(matched.episode_seed) == set(range(20000, 20100)))
ok("transfer_pairs", len(transfer) == 1500 and transfer.eval_id.nunique() == 5
   and not set(transfer.eval_id).intersection(episodes.eval_id)
   and transfer.groupby(["eval_id","train_seed"]).episode_seed.nunique().tolist() == [100]*15
   and set(transfer.episode_seed) == set(range(20000, 20100)))
audit = json.loads((RESULTS / "controls/reset_seed_audit.json").read_text())
ok("fresh_test_seeds", len(fresh) == 600 and set(fresh.episode_seed) == fresh_seeds and
   fresh.groupby(["alpha_eval","train_seed"]).episode_seed.nunique().tolist() == [100]*6 and
   all(not d["holdout_overlap"] for d in audit) and len(rule) == 100
   and set(rule.episode_seed) == fresh_seeds and (rule.k == 8).all())
replication = pd.read_csv(RESULTS / "controls/risk_replication.csv").set_index("comparison")
joined = fresh.pivot(index=["train_seed", "episode_seed"], columns="alpha_eval", values="crashed")
stats = replication.loc["holdout"]
ok("replication_counts", int(joined[1.0].sum()) == stats.left_crashes and
   int(joined[0.25].sum()) == stats.right_crashes and
   int((joined[1.0] > joined[0.25]).sum()) == stats.prevented and
   int((joined[1.0] < joined[0.25]).sum()) == stats.added)
fresh_mask = pd.read_csv(RESULTS / "controls/holdout_mask_episodes.csv")
ok("fresh_mask_pairs", len(fresh_mask) == len(fresh) == 600 and
   set(fresh_mask.shield_mode) == {"test_only"} and
   set(fresh_mask.episode_seed) == fresh_seeds and
   fresh_mask.groupby(["alpha_eval","train_seed"]).episode_seed.nunique().tolist() == [100]*6 and
   "window.riskComparison=" in standalone)
extra = subprocess.run([sys.executable, "-ISB", "scripts/check_tradeoff.py"], cwd=ROOT,
                       text=True, capture_output=True)
ok("calibration_ppo_tradeoff", extra.returncode == 0, (extra.stdout or extra.stderr).strip())
with pymupdf.open(slides / "classroom_slides.pdf") as deck, pymupdf.open(REPORT / "main.pdf") as report:
    text = pdf_words("".join(page.get_text() for page in report))
    ok("lecture_buttons", all(name in standalone for name in
        ('id="btn-prev"', 'id="btn-next"', 'id="btn-full"', 'data-pair="first"',
         'data-pair="second"', 'id="iq-swap"', 'class="risk-zoom"', 'class="speed-tabs"', 'data-panel="2"'))
        and all("上一页" not in p.get_text() and "下一页" not in p.get_text() and "查看复测" not in p.get_text() for p in deck))
    study = json.loads((RESULTS / "replication/summary.json").read_text(encoding="utf-8"))
    c = study["comparison"]
    counts = f"{study['unmodified_crashes']}减至{study['target_crashes']}"
    ok("independent_results_in_pdfs",
       counts in pdf_words(deck[26].get_text()) and counts in text and
       all(pdf_words(f"{c[key]:.2f}") in text for key in ["target_speed_ms", "matched_speed_ms", "matched_crash_pct"])
       and "新训练的三个IQN" in text)
    ok("supplementary_materials",
       "window.speedRisk=" in standalone and "window.ppoReward=" in standalone and "window.iqnRepeat=" in standalone
       and "PPO" in deck[14].get_text() and "均速对照" in pdf_words(deck[17].get_text())
       and "测试时用掩码" in pdf_words(deck[18].get_text())
       and "近端策略优化" in text and "均速对照" in text and "IQN新模型复核" in text
       and (ROOT / "docs/tradeoff.html").stat().st_size > 5000)
manual_items = [] if human_ok else ["核对两位组员的真实分工、个人反思和联排记录"]
confirmed_date = data.get("code_and_report_verification", {}).get("confirmed_date", "") if HUMAN.exists() else ""
if confirmed_date < "2026-12-16":
    manual_items.append("原确认记录仅涵盖当时的版本。提交前，两位组员仍需亲自核对后来补充的实验、代码和演示。")
all_pass = all(v["pass"] for v in checks.values())
out = {"all_pass": all_pass, "historical_human_record_present": human_ok,
       "human_record_date": pause_data.get("recorded_at"), "checks": checks, "manual_items": manual_items}
(RESULTS / "final_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
lines = ["# 最终核验", "", f"- 自动检查通过 {sum(v['pass'] for v in checks.values())}/{len(checks)} 项，详见 final_verification.json。",
         "- 课堂放映使用 slides/standalone.html，提交的展示材料是 slides/classroom_slides.pdf。"]
if human_ok:
    lines.append(f"- 组员确认记录日期为 {pause_data.get('recorded_at')}。")
if checks["classroom_replays"]["pass"] and checks["offline_presentation"]["pass"]:
    lines.append("- 已核对离线网页及三段回放。每段 40 步，画面与动作记录的步数一致。")
if manual_items:
    lines += ["", "## 提交前的核对", "", *[f"- {x}" for x in manual_items]]
(RESULTS / "final_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"all_pass": all_pass, "historical_human_record_present": human_ok, "passed": sum(v["pass"] for v in checks.values()), "total": len(checks)}, ensure_ascii=False))
if not all_pass:
    raise SystemExit(1)
