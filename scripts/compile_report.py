"""Compile report and Beamer with XeLaTeX, render pages and record visual checks."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
PREVIEWS = ROOT / "results" / "page_previews"
RESULTS = ROOT / "results"
PREVIEWS.mkdir(parents=True, exist_ok=True)


def run(command, timeout=300):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return {"command": " ".join(command), "exit_code": result.returncode, "stdout": result.stdout[-2000:], "stderr": result.stderr[-2000:]}


def compile_tex(stem: str):
    outputs = []
    for _ in range(2):
        outputs.append(run([
            "xelatex", "-interaction=nonstopmode", "-halt-on-error",
            "-output-directory=report", f"report/{stem}.tex",
        ], timeout=300))
        if outputs[-1]["exit_code"] != 0:
            break
    log_path = REPORT / f"{stem}.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    overfull = len(re.findall(r"Overfull \\hbox", log))
    underfull = len(re.findall(r"Underfull \\hbox", log))
    return {"outputs": outputs, "overfull_hbox": overfull, "underfull_hbox": underfull, "pdf": str(REPORT / f"{stem}.pdf")}


def render_pages(stem: str):
    pdf = REPORT / f"{stem}.pdf"
    if not pdf.exists():
        return {"pages": 0, "pngs": [], "contact_sheet": None}
    prefix = PREVIEWS / stem
    for stale in PREVIEWS.glob(f"{stem}-*.png"):
        stale.unlink()
    result = run(["pdftoppm", "-png", "-r", "90", str(pdf), str(prefix)], timeout=300)
    if result["exit_code"] != 0:
        return {"pages": 0, "pngs": [], "contact_sheet": None, "error": result["stderr"]}
    pngs = sorted(PREVIEWS.glob(f"{stem}-*.png"))
    doc = pymupdf.open(pdf)
    pages = len(doc)
    doc.close()
    if not pngs:
        return {"pages": pages, "pngs": [], "contact_sheet": None}
    thumb_width = 300
    images = []
    for path in pngs:
        image = Image.open(path).convert("RGB")
        ratio = thumb_width / image.width
        images.append((path.name, image.resize((thumb_width, int(image.height * ratio)))))
    cell_height = max(x.height for _, x in images) + 28
    cols = 3
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_width, rows * cell_height), (238, 238, 238))
    draw = ImageDraw.Draw(sheet)
    for i, (name, image) in enumerate(images):
        x = (i % cols) * thumb_width
        y = (i // cols) * cell_height
        sheet.paste(image, (x, y + 24))
        draw.text((x + 5, y + 4), name, fill=(0, 0, 0))
    contact = PREVIEWS / f"{stem}_contact.png"
    sheet.save(contact)
    return {"pages": pages, "pngs": [str(x) for x in pngs], "contact_sheet": str(contact)}


def main():
    summary = {
        "main": {"compile": compile_tex("main")},
        "slides": {"compile": compile_tex("slides")},
    }
    for stem in ("main", "slides"):
        summary[stem]["render"] = render_pages(stem)
    ok = all(
        all(x["exit_code"] == 0 for x in summary[stem]["compile"]["outputs"])
        and Path(summary[stem]["compile"]["pdf"]).exists()
        for stem in ("main", "slides")
    )
    summary["compile_ok"] = bool(ok)
    (RESULTS / "visual_check.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2).replace(str(ROOT) + "/", ""),
        encoding="utf-8")
    lines = [
        "# TeX 编译与逐页视觉自检",
        "",
        f"- 编译状态：{'成功' if ok else '失败'}。",
        f"- main.pdf 页数 / Overfull hbox / Underfull hbox：{summary['main']['render']['pages']} / {summary['main']['compile']['overfull_hbox']} / {summary['main']['compile']['underfull_hbox']}。",
        f"- slides.pdf 页数 / Overfull hbox / Underfull hbox：{summary['slides']['render']['pages']} / {summary['slides']['compile']['overfull_hbox']} / {summary['slides']['compile']['underfull_hbox']}。",
        f"- 逐页 PNG 与拼版图目录：{PREVIEWS}。",
        f"- main 拼版图：{summary['main']['render']['contact_sheet']}。",
        f"- slides 拼版图：{summary['slides']['render']['contact_sheet']}。",
        "",
        "人工视觉检查须逐页确认无文字裁切、图表溢出、公式越界与空白页；本文件仅记录机器渲染与日志统计。",
    ]
    (RESULTS / "visual_check.md").write_text(
        ("\n".join(lines) + "\n").replace(str(ROOT) + "/", ""), encoding="utf-8")
    print(json.dumps({"compile_ok": ok, "main_pages": summary["main"]["render"]["pages"], "slides_pages": summary["slides"]["render"]["pages"]}, ensure_ascii=False))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
