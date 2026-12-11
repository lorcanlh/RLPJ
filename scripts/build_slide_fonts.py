"""生成 slides/fonts/ 下的中文子集字体（思源黑体 400/500/700 + 思源宋体 Bold）。

子集只保留幻灯片实际用到的字：slides/index.html、slides/hud_data.js 与
scripts/plot_slide_figures.py 的全部字符，加全量 ASCII 与常用符号。

源字体不在仓库里（体积大），需要时从 notofonts/noto-cjk 下载：
  Sans  可变字体  https://github.com/notofonts/noto-cjk/raw/main/Sans/Variable/TTF/NotoSansSC-VF.ttf
  Serif 静态字重  https://github.com/notofonts/noto-cjk/raw/main/Serif/SubsetOTF/SC/NotoSerifSC-Bold.otf

用法：
  .venv/bin/python scripts/build_slide_fonts.py --sans-vf /path/NotoSansSC-VF.ttf --serif-dir /path/to/serif
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "fonts"
SOURCES = [
    ROOT / "slides" / "index.html",
    ROOT / "slides" / "hud_data.js",
    ROOT / "scripts" / "plot_slide_figures.py",
]
EXTRA = ("−–—·×÷±≈≤≥→←↑↓∞√∑∏∫αβγδεζηθκλμπρστφψωΔΛΣΩ′″“”‘’…"
         "、。，；：？！（）《》【】％°‰①②③④⑤⑥⑦⑧⑨⑩")


def used_chars() -> str:
    chars = set(EXTRA) | {chr(c) for c in range(0x20, 0x7F)}
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".html":
            text = re.sub(r"<script.*?</script>|<style.*?</style>", "", text, flags=re.S)
        chars |= {c for c in text if ord(c) >= 0x20}
    return "".join(sorted(chars))


def make(src: Path, dst: Path, text: str) -> int:
    opts = subset.Options()
    opts.layout_features = ["*"]
    opts.name_IDs = ["*"]
    opts.notdef_outline = True
    opts.glyph_names = False
    opts.hinting = False
    opts.desubroutinize = True
    font = subset.load_font(str(src), opts)
    sub = subset.Subsetter(opts)
    sub.populate(text=text)
    sub.subset(font)
    subset.save_font(font, str(dst), opts)
    return len(TTFont(str(dst)).getBestCmap())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sans-vf", type=Path, required=True, help="NotoSansSC-VF.ttf")
    ap.add_argument("--serif-dir", type=Path, required=True,
                    help="含 NotoSerifSC-Bold.otf 的目录")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    text = used_chars()
    report = {"chars": len(text), "files": {}}

    for weight, name in ((400, "Regular"), (500, "Medium"), (700, "Bold")):
        inst = instantiateVariableFont(TTFont(str(args.sans_vf)), {"wght": weight},
                                       inplace=False, updateFontNames=True)
        tmp = OUT / f".inst-{name}.ttf"
        inst.save(str(tmp))
        dst = OUT / f"NotoSansSC-{name}.ttf"
        report["files"][dst.name] = {"cmap": make(tmp, dst, text), "bytes": dst.stat().st_size}
        tmp.unlink()

    for weight in ("Bold",):
        dst = OUT / f"NotoSerifSC-{weight}.otf"
        src = args.serif_dir / dst.name
        report["files"][dst.name] = {"cmap": make(src, dst, text), "bytes": dst.stat().st_size}

    for line in report["files"].values():
        assert line["cmap"] >= len(text) - 2, line
    print(report)


if __name__ == "__main__":
    main()
