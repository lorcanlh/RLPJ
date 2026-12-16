"""Build the offline, printable speaker view from the 27-slide PDF and Markdown.

Requires pdftoppm from Poppler. Print the resulting HTML to A4 with no
headers or footers to create speaker_notes.pdf.
"""
from base64 import b64encode
from html import escape
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

SLIDES = Path(__file__).resolve().parents[1] / "slides"
TEMPLATE = Path(__file__).with_name("speaker_notes.template.html")


def clock(seconds):
    return f"{seconds // 60:02}:{seconds % 60:02}"


def speaker(number):
    return "郭宇翔" if 11 <= number <= 22 else "刘林昊"


def parse_notes():
    source = (SLIDES / "speaker_notes.md").read_text(encoding="utf-8")
    pages = re.findall(
        r"^## (\d+) (.+?)（(\d+) 秒）\n\n> (.+)\n\n(.+)$", source, re.M
    )
    questions = re.findall(r"^### (\d+) (.+?)（(\d{2}、\d{2})）\n\n(.+)$", source, re.M)
    for rows, count in ((pages, 27), (questions, 12)):
        if [int(row[0]) for row in rows] != list(range(1, count + 1)):
            raise ValueError(f"Expected {count} consecutive sections in speaker_notes.md")
    return pages, questions


def presenter_extras():
    """Private rehearsal prompts are independent of the timed script and the 12 projected answers."""
    source = (SLIDES / "speaker_notes.md").read_text(encoding="utf-8")
    prompts = {}
    for num, question, answer in re.findall(r"^#### (\d{2}) (.+?)\n\n(.+)$", source, re.M):
        if not 1 <= int(num) <= 27:
            raise ValueError("补充问答的页码超出课堂正文")
        prompts.setdefault(num, []).append(
            f'<details class="rehearse screen"><summary>{escape(question)}</summary>'
            f'<p>{escape(answer)}</p></details>')
    return {k: "".join(v) for k, v in prompts.items()}


# The command targets a particular state even if the presenter skips a cue.
# The key is kept separately for the original keyboard controls.
CUES = {
    "样本一": ("K", "sample1"),
    "样本二": ("K", "sample2"),
    "全图": ("K", "all"),
    "查看复测": ("T", "holdout"),
    "第 4 步": ("K", "step4"),
    "第 2 步": ("K", "step2"),
    "单步推理": ("R", "infer"),
    "切换到 α = 0.23": ("R", "alpha23"),
    "返回回放": ("K", "replay"),
    "第 8 步": ("K", "step8"),
    "第 35 步": ("J", "step35"),
}


def format_speech(text):
    """Render the same short action names in Markdown, the presenter view and print."""
    def cue(match):
        label = match[1]
        if label not in CUES:
            raise ValueError(f"未识别的演示操作 {label}")
        key, action = CUES[label]
        return (f'<button type="button" class="cue-key" data-key="{key}" data-cue="{action}" '
                f'title="投影操作 · {label}（快捷键 {key}）">{label}</button>')

    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))
    return re.sub(r"`([^`]+)` *", cue, text)


def render(pages, questions, images):
    labels = ["使用指南"] + [f"{p[0]}  {p[1]}" for p in pages]
    labels += ["问答一 · 实验设计与结果", "问答二 · 算法与检验"]
    options = "".join(
        f'<option value="{i}">{escape(label)}</option>' for i, label in enumerate(labels)
    )
    parts = []
    times = [0]
    prompts = presenter_extras()
    for num, title, seconds, cue, speech in pages:
        i = int(num)
        start = times[-1]
        times.append(start + int(seconds))
        title = escape(title)
        speech = format_speech(speech)
        image = images[i - 1]
        after = "两人共同答疑　 /　 5 分钟"
        if i < len(pages):
            after = "下一页　" + escape(pages[i][1])
            if speaker(i) != speaker(i + 1):
                after = f"{speaker(i + 1)}主讲　 /　" + after
        side = "sheetEnd" if i % 2 else "sheetStart"
        parts.append(f'''<article class="{side}">
  <div class="meta"><span class="num">{num} / 27</span>{speaker(i)}
    <span class="timing">{clock(start)} – {clock(times[-1])}　·　{seconds} 秒</span>
  </div>
  <h1>{title}</h1>
  <div class="body">
    <div><img src="data:image/png;base64,{image}" alt="第 {i} 页　{title}" tabindex="0" role="button">
      <div class="cue">{escape(cue)}</div></div>
    <div><p class="speech">{speech}</p><div class="next">{after}</div>{prompts.get(num, "")}</div>
  </div>
</article>''')
    if times[-1] > 900:
        raise ValueError("The speaking plan exceeds 15 minutes.")
    for j, name in enumerate(("刘林昊", "郭宇翔")):
        parts.append(f'<aside class="questions"><div class="meta">共同答疑　 /　 {j+1}'
                     f'　·　建议由{name}先答<span class="qa-status screen"></span></div><h1>{labels[28+j]}</h1>')
        for num, question, refs, answer in questions[j*6:j*6+6]:
            main, appendix = map(int, refs.split("、"))
            if not 1 <= main <= 27 or appendix != 28 + int(num):
                raise ValueError(f"问答 {num} 的正文或附录页码有误")
            buttons = []
            for i, page in enumerate(refs.split("、")):
                label = f"第 {page} 页" if i == 0 else f"附录 {page}"
                buttons.append(f'<button type="button" class="qa-ref" data-page="{int(page)}" '
                               f'aria-label="投影第 {page} 页">{label}</button>')
            parts.append(f'<div class="qa" data-answer="{appendix}"><h3><small>{" ".join(buttons)}</small>{num}　'
                         f'{escape(question)}</h3>{escape(answer)}</div>')
        parts.append("</aside>")
    html = TEMPLATE.read_text(encoding="utf-8")
    fields = dict(OPTIONS=options, PAGES="\n".join(parts), FIRST=clock(times[10]),
                  SECOND=clock(times[22]), END=clock(times[-1]), LEFT=str(900-times[-1]),
                  LAST=str(len(pages) + 1 + len(questions)))
    return re.sub(r"@@([A-Z]+)@@", lambda m: fields[m[1]], html)


def main():
    pages, questions = parse_notes()
    with TemporaryDirectory() as folder:
        subprocess.run(["pdftoppm", "-scale-to", "1280", "-png",
                        SLIDES / "classroom_slides.pdf", Path(folder) / "slide"], check=True)
        images = sorted(Path(folder).glob("slide-*.png"))
        if len(images) != len(pages):
            raise ValueError(f"Found {len(images)} PDF pages for {len(pages)} notes")
        html = render(pages, questions, [b64encode(p.read_bytes()).decode("ascii") for p in images])
    (SLIDES / "speaker_notes.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
