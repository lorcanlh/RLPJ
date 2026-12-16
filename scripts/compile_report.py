"""Compile the project report with XeLaTeX, render pages and record visual checks."""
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
    built = compile_tex("main")
    rendered = render_pages("main")
    ok = (all(x["exit_code"] == 0 for x in built["outputs"])
          and rendered["pages"] == len(rendered["pngs"]) > 0)
    summary = {"main": {"compile": built, "render": rendered}, "compile_ok": ok}
    (RESULTS / "visual_check.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2).replace(str(ROOT) + "/", ""),
        encoding="utf-8")
    lines = [
        "# TeX 编译与页面预览",
        "",
        "项目报告已编译并生成逐页预览。" if ok else "编译或预览生成失败，请查阅日志。",
        "",
        "| 文档 | 页数 | 行宽超出次数 | 行内间距过大次数 |",
        "|---|---:|---:|---:|",
    ]
    lines.append(f"| 项目报告（`main.pdf`） | {rendered['pages']} | "
                 f"{built['overfull_hbox']} | {built['underfull_hbox']} |")
    lines += [
        "",
        "表中两项排版统计分别对应 TeX 的 Overfull hbox 和 Underfull hbox。"
        "预览图用于检查文字裁切、图表位置、公式边界和空白页。",
        "",
        f"运行 `make report` 后可在 `{PREVIEWS}` 目录内查看各页预览图，"
        "以及项目报告的缩略图汇总。",
        "课堂正式放映使用 `slides/standalone.html`，课堂展示 PDF 为 `slides/classroom_slides.pdf`。",
    ]
    (RESULTS / "visual_check.md").write_text(
        ("\n".join(lines) + "\n").replace(str(ROOT) + "/", ""), encoding="utf-8")
    print(json.dumps({"compile_ok": ok, "main_pages": summary["main"]["render"]["pages"]}, ensure_ascii=False))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
