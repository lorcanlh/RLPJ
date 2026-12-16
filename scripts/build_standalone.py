"""把 slides/index.html 打包成完全自包含的 slides/standalone.html。

所有外部资源（KaTeX CSS/JS/字体、中文子集字体、slides/figs/ 图表 PNG、120 张逐帧
JPEG、回放与可下载的 MP4）都内联为 data URI；生成的单文件可脱离项目目录单独分发、双击打开。
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"


def resolve(rel: str) -> Path:
    """index.html 里的 ../ 是相对 slides/ 的。"""
    return ROOT / rel[3:] if rel.startswith("../") else SLIDES / rel


def font_mime(path: Path) -> str:
    return "font/otf" if path.suffix == ".otf" else "font/ttf"


def data_uri(path: Path, mime: str) -> str:
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def render() -> tuple[str, dict]:
    """Render in memory so a clean checkout can check for a stale offline copy."""
    html = (SLIDES / "index.html").read_text(encoding="utf-8")

    # Keep the notices with the embedded fonts and scripts even if someone
    # copies just standalone.html onto the classroom computer.
    licenses = {
        "KaTeX": SLIDES / "vendor/katex/LICENSE",
        "Noto Sans SC": ROOT / "report/fonts/OFL.txt",
        "Noto Serif SC": SLIDES / "fonts/OFL-Serif.txt",
    }
    notices = "\n\n".join(name + "\n" + path.read_text(encoding="utf-8").strip()
                           for name, path in licenses.items())
    notices = "\n".join(line.rstrip() for line in notices.splitlines())
    if "</script" in notices.lower():
        raise ValueError("Invalid closing tag in font or script notices")
    html = html.replace("</head>", '<script id="third-party-notices" type="text/plain">\n'
                        + notices + "\n</script>\n</head>", 1)

    # KaTeX CSS：去掉 woff/ttf 回退（项目只带 woff2），把 woff2 全部内嵌
    css = (SLIDES / "vendor/katex/katex.min.css").read_text(encoding="utf-8")
    css, _ = re.subn(
        r',url\(fonts/[^)]+\.woff\) format\("woff"\),url\(fonts/[^)]+\.ttf\) format\("truetype"\)',
        "", css,
    )
    css, n_fonts = re.subn(
        r"url\(fonts/([^)]+\.woff2)\)",
        lambda m: "url(" + data_uri(SLIDES / "vendor/katex/fonts" / m.group(1), "font/woff2") + ")",
        css,
    )
    html = html.replace(
        '<link rel="stylesheet" href="vendor/katex/katex.min.css">',
        "<style>\n" + css + "\n</style>", 1,
    )

    for name in ("NotoSansSC-Regular.ttf", "NotoSansSC-Medium.ttf",
                 "NotoSansSC-Bold.ttf", "NotoSerifSC-Bold.ttf"):
        html = html.replace(
            'url("fonts/' + name + '")',
            "url(" + data_uri(SLIDES / "fonts" / name, font_mime(SLIDES / "fonts" / name)) + ")",
        )

    for js in ("katex.min.js", "auto-render.min.js"):
        code = (SLIDES / "vendor/katex" / js).read_text(encoding="utf-8").replace("</script", "<\\/script")
        html = html.replace(
            '<script src="vendor/katex/' + js + '"></script>',
            "<script>\n" + code + "\n</script>", 1,
        )

    # 幻灯片自己的图（slides/figs/）与报告图（report/figs/）都内联
    html, n_png = re.subn(
        r'src="((?:figs|\.\./report/figs)/[^"?]+\.png)"',
        lambda m: 'src="' + data_uri(resolve(m.group(1)), "image/png") + '"',
        html,
    )

    slugs = list(dict.fromkeys(re.findall(r'data-sequence="([^"]+)"', html)))
    frames: dict[str, list[str]] = {}
    for slug in slugs:
        folder = ROOT / "report/figs/anim" / slug
        frames[slug] = [
            base64.b64encode((folder / ("road_%02d.jpg" % i)).read_bytes()).decode("ascii")
            for i in range(40)
        ]
        first = 'src="../report/figs/anim/' + slug + '/road_00.jpg?v2"'
        html = html.replace(first, 'src="data:image/jpeg;base64,' + frames[slug][0] + '"')
    html = html.replace("var embeddedFrames=null;",
                        "var embeddedFrames=" + json.dumps(frames, separators=(",", ":")) + ";", 1)
    html, n_replays = re.subn(
        r'src="(replay/[^"]+\.mp4)"',
        lambda m: 'src="' + data_uri(resolve(m.group(1)), "video/mp4") + '"',
        html,
    )

    # 逐帧 HUD 真值：内联为 JS 变量，避免 file:// 下的 fetch 限制
    hud_js = (SLIDES / "hud_data.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    html = html.replace(
        '<script src="hud_data.js"></script>',
        "<script>\n" + hud_js + "\n</script>", 1,
    )

    # Inference uses exported parameters and observations, never a lookup table of scores.
    for filename in ("risk_retest.js", "risk_mask.js", "tradeoff.js", "iqn_repeat.js", "ppo_reward.js", "ppo_example.js", "tradeoff_view.js", "iqn_weights.js", "iqn.js"):
        code = (SLIDES / filename).read_text(encoding="utf-8")
        html = html.replace(f'<script src="{filename}"></script>',
                            "<script>\n" + code + "\n</script>", 1)

    def mp4(m: re.Match[str]) -> str:
        name = m.group(1).split("/")[-1]
        return 'href="' + data_uri(ROOT / "results/videos" / name, "video/mp4") + '" download="' + name + '"'
    html, n_mp4 = re.subn(r'href="\.\./results/videos/([^"]+)"', mp4, html)
    # data: 链接改成下载，避免 Chrome 阻止顶层 data URL 导航
    html = re.sub(r'(<a class="anim-mp4" href="data:video/mp4[^>]*?) target="_blank" rel="noopener"', r"\1", html)

    external = re.findall(r'(?:src|href)="(?!data:|#|https?:)([^"]+)"', html)
    external += re.findall(r"url\((?!data:|#)([^)\"]+)", html)
    # KaTeX 内部有动态拼接的 img 模板字符串，不是静态外部资源
    external = [x for x in external if "'+" not in x]
    return html, {
        "katex_fonts": n_fonts,
        "png": n_png,
        "mp4": n_mp4,
        "inline_replays": n_replays,
        "frame_sequences": {k: len(v) for k, v in frames.items()},
        "external_refs": external,
    }


def main() -> None:
    html, info = render()
    if info["external_refs"]:
        raise SystemExit(f"离线放映存在未打包引用 {info['external_refs']}")
    out = SLIDES / "standalone.html"
    out.write_text(html, encoding="utf-8")
    print(json.dumps({"output": str(out), "bytes": out.stat().st_size, **info},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
