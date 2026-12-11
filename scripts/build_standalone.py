"""把 slides/index.html 打包成完全自包含的 slides/standalone.html。

所有外部资源（KaTeX CSS/JS/字体、中文子集字体、slides/figs/ 图表 PNG、120 张逐帧
JPEG、3 段 MP4）都内联为 data URI；生成的单文件可脱离项目目录单独分发、双击打开。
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


def main() -> None:
    html = (SLIDES / "index.html").read_text(encoding="utf-8")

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
                 "NotoSansSC-Bold.ttf", "NotoSerifSC-Bold.otf"):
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

    slugs = list(dict.fromkeys(re.findall(r'data-seq="\.\./report/figs/anim/([^/]+)/road_"', html)))
    frames: dict[str, list[str]] = {}
    for slug in slugs:
        folder = ROOT / "report/figs/anim" / slug
        frames[slug] = [
            base64.b64encode((folder / ("road_%02d.jpg" % i)).read_bytes()).decode("ascii")
            for i in range(40)
        ]
        first = 'src="../report/figs/anim/' + slug + '/road_00.jpg?v2"'
        html = html.replace(first, 'src="' + data_uri(folder / "road_00.jpg", "image/jpeg") + '"')
    html = re.sub(
        r'data-seq="\.\./report/figs/anim/([^/]+)/road_"',
        lambda m: 'data-key="' + m.group(1) + '"', html,
    )

    # 逐帧 HUD 真值：内联为 JS 变量，避免 file:// 下的 fetch 限制
    hud_js = (SLIDES / "hud_data.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    html = html.replace(
        '<script src="hud_data.js"></script>',
        "<script>\n" + hud_js + "\n</script>", 1,
    )

    def mp4(m: re.Match[str]) -> str:
        name = m.group(1).split("/")[-1]
        return 'href="' + data_uri(ROOT / "results/videos" / name, "video/mp4") + '" download="' + name + '"'
    html, n_mp4 = re.subn(r'href="\.\./results/videos/([^"]+)"', mp4, html)
    # data: 链接改成下载，避免 Chrome 阻止顶层 data URL 导航
    html = re.sub(r'(<a class="anim-mp4" href="data:video/mp4[^>]*?) target="_blank" rel="noopener"', r"\1", html)

    old_preload = """  function preloadSeq(seq){
    if(animPreloaded[seq])return;
    animPreloaded[seq]=true;
    for(var i=0;i<ANIM_FRAMES;i++){var im=new Image();im.src=seq+pad(i)+'.jpg?'+ANIM_VER;}
  }"""
    new_preload = """  var ANIM_DATA=""" + json.dumps(frames, separators=(",", ":")) + """;
  function frameSrc(slide,i){
    var im=slide.querySelector('.anim-frame');
    return 'data:image/jpeg;base64,'+ANIM_DATA[im.getAttribute('data-key')][i];
  }
  function preloadSeq(slide){
    var key=slide.querySelector('.anim-frame').getAttribute('data-key');
    if(animPreloaded[key])return;
    animPreloaded[key]=true;
    for(var i=0;i<ANIM_FRAMES;i++){var im=new Image();im.src=frameSrc(slide,i);}
  }"""
    if old_preload not in html:
        raise SystemExit("index.html 的 preloadSeq 结构已变化，请同步更新打包脚本")
    html = html.replace(old_preload, new_preload, 1)
    html = html.replace(
        "img.src=img.getAttribute('data-seq')+pad(idx)+'.jpg?'+ANIM_VER;",
        "img.src=frameSrc(slide,idx);", 1,
    )
    html = html.replace("preloadSeq(img.getAttribute('data-seq'));", "preloadSeq(slide);", 1)

    external = re.findall(r'(?:src|href)="(?!data:|#|https?:)([^"]+)"', html)
    external += re.findall(r"url\((?!data:|#)([^)\"]+)", html)
    # KaTeX 内部有动态拼接的 img 模板字符串，不是静态外部资源
    external = [x for x in external if "'+" not in x]
    out = SLIDES / "standalone.html"
    out.write_text(html, encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "bytes": out.stat().st_size,
        "katex_fonts": n_fonts,
        "png": n_png,
        "mp4": n_mp4,
        "frame_sequences": {k: len(v) for k, v in frames.items()},
        "external_refs": external,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
