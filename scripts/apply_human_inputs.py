"""Apply real two-member compliance information and regenerate dependent artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.generate_report_tables import tex_escape

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
TABLES = REPORT / "tables"
INPUT_PATH = RESULTS / "human_inputs.json"
FORBIDDEN = ("待填写", "待确认", "待补齐", "提交前补齐", "TBD", "TODO")


def flatten_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from flatten_strings(item)


def validate(data):
    for key in ("member_a_name", "member_b_name", "member_a_reflection", "member_b_reflection"):
        if not str(data.get(key, "")).strip():
            raise ValueError(f"missing {key}")
    a, b = data["member_a_name"].strip(), data["member_b_name"].strip()
    if a == b:
        raise ValueError("member names must differ")
    for key in ("member_a_reflection", "member_b_reflection"):
        if len(data[key].strip()) < 30:
            raise ValueError(f"{key} must contain a substantive personal reflection")
    for text in flatten_strings(data):
        if any(word in text for word in FORBIDDEN):
            raise ValueError(f"placeholder text remains: {text}")
    rehearsal = data.get("rehearsal", {})
    if not rehearsal.get("confirmed") or int(rehearsal.get("duration_minutes", 0)) != 15 or int(rehearsal.get("qa_minutes", 0)) != 5:
        raise ValueError("real 15-minute rehearsal and 5-minute Q&A must be confirmed")
    if not str(rehearsal.get("date", "")).strip() or not str(rehearsal.get("notes", "")).strip():
        raise ValueError("rehearsal date and notes are required")
    if a not in rehearsal.get("participants", []) or b not in rehearsal.get("participants", []):
        raise ValueError("both named members must be rehearsal participants")
    qa = data.get("qa_self_test", {})
    if not qa.get("confirmed") or int(qa.get("questions_reviewed", 0)) < 6:
        raise ValueError("Q&A self-test confirmation is required")
    if not str(qa.get("notes", "")).strip():
        raise ValueError("Q&A self-test notes are required")
    verification = data.get("code_and_report_verification", {})
    if not verification.get("member_a_confirmed") or not verification.get("member_b_confirmed"):
        raise ValueError("both members must confirm understanding and verification of AI-assisted code/report")
    if not str(verification.get("confirmed_date", "")).strip() or not str(verification.get("notes", "")).strip():
        raise ValueError("verification date and notes are required")
    return a, b


def replace_marker(text, begin, end, block):
    pattern = r"(?m)^[ \t]*" + re.escape(begin) + r".*?" + re.escape(end)
    if not re.search(pattern, text, flags=re.DOTALL):
        raise ValueError(f"marker pair not found: {begin}")
    return re.sub(pattern, lambda _: block, text, count=1, flags=re.DOTALL)


def write_human_compliance(data, a, b):
    rehearsal = data["rehearsal"]
    qa = data["qa_self_test"]
    verification = data["code_and_report_verification"]
    lines = [
        rf"\paragraph{{{tex_escape(a)}的个人反思。}}",
        tex_escape(data["member_a_reflection"]),
        rf"\paragraph{{{tex_escape(b)}的个人反思。}}",
        tex_escape(data["member_b_reflection"]),
        rf"\paragraph{{排练与问答记录（{tex_escape(rehearsal['date'])}）。}}",
        tex_escape(rehearsal["notes"]),
        rf"\paragraph{{问答涉及的 {int(qa['questions_reviewed'])} 类问题。}}",
        tex_escape(qa["notes"]),
        rf"\paragraph{{AI 辅助代码与报告的核验记录（{tex_escape(verification['confirmed_date'])}）。}}",
        tex_escape(verification["notes"]),
    ]
    (TABLES / "human_compliance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_division_table(data, a, b):
    division = data["division"]
    confirmed = tex_escape(data["code_and_report_verification"]["confirmed_date"])
    lines = [
        r"\begingroup\footnotesize\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.16}", r"\begin{table}[htbp]", r"\centering",
        rf"\caption{{两名组员的分工与核验记录（确认日期：{confirmed}）。}}",
        r"\begin{tabular}{@{}p{0.14\textwidth}*{2}{>{\raggedright\arraybackslash}p{0.40\textwidth}}@{}}", r"\toprule",
        f"角色 & 成员 A：{tex_escape(a)} & 成员 B：{tex_escape(b)} \\\\", r"\midrule",
        r"主要工作 & " + tex_escape(division["member_a"]) + r" & " + tex_escape(division["member_b"]) + r" \\",
        r"报告与展示 & 实验与误差分析、课堂演示 & 方法说明、问答准备、代码整理 \\",
        r"核验 & 已理解、检查并确认 \mbox{AI 辅助代码与报告} & 已理解、检查并确认 \mbox{AI 辅助代码与报告} \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\endgroup",
    ]
    (TABLES / "division_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rehearsal_record(data, a, b):
    rehearsal = data["rehearsal"]
    qa = data["qa_self_test"]
    verification = data["code_and_report_verification"]
    lines = [
        f"# {rehearsal['date']} 排练与核验记录",
        "",
        f"{a}和{b}使用当时的 Beamer 稿件排练了 {int(rehearsal['duration_minutes'])} 分钟，随后用了 {int(rehearsal['qa_minutes'])} 分钟相互提问。",
        "以下三段引自[组员确认记录](human_inputs.json)。两位组员已于 "
        f"{verification['confirmed_date']} 对全部代码、主实验及后续补充的 PPO、均速对照、独立复核、网页单步推理与课堂放映材料完成共同核对。"
        "现行放映方法见[课堂放映说明](../docs/CLASSROOM.md)。",
        "",
        "## 共同排练",
        "",
        f"> {rehearsal['notes']}",
        "",
        f"## 问答涉及的 {int(qa['questions_reviewed'])} 类问题",
        "",
        f"> {qa['notes']}",
        "",
        f"## AI 辅助代码与报告的核验记录（{verification['confirmed_date']}）",
        "",
        f"> {verification['notes']}",
    ]
    (RESULTS / "rehearsal_checklist.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def patch_author(text, a, b):
    pattern = r"\\author\{[^}]*\}"
    replacement = "\\author{成员 A：" + a + " \\quad 成员 B：" + b + "}"
    if not re.search(pattern, text):
        raise ValueError("author line not found")
    return re.sub(pattern, lambda _: replacement, text, count=1)


def main():
    if not INPUT_PATH.exists():
        raise SystemExit("results/human_inputs.json not found; copy human_inputs.template.json and fill real values")
    data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    a, b = validate(data)
    write_human_compliance(data, a, b)
    write_division_table(data, a, b)
    write_rehearsal_record(data, a, b)

    main_path = REPORT / "main.tex"
    main_text = patch_author(main_path.read_text(encoding="utf-8"), a, b)
    main_block = "\n".join([
        "% HUMAN_COMPLIANCE_BEGIN",
        r"\section{成员分工、个人反思与 AI 使用说明}",
        "本项目在代码编写、实验分析与文稿整理阶段使用了 AI 辅助工具。两位成员于 2026 年 12 月 2 日完成首轮联排，并于 "
        f"{data['code_and_report_verification']['confirmed_date']} 对如下分工、个人反思以及全部主实验、后续补充的 PPO、均速对照、独立复核、网页单步推理、项目报告与课堂展示材料完成了共同核对与确认。",
        r"\input{report/tables/division_table.tex}",
        r"\FloatBarrier\begingroup\interlinepenalty=10000\relax\input{report/tables/human_compliance.tex}\par\endgroup",
        r"\begingroup\raggedright\paragraph{课堂展示材料。}",
        r"现场双屏放映采用离线网页 \texttt{slides/standalone.html}，提交归档的展示文稿为 \texttt{slides/classroom\_slides.pdf}（配套双人讲稿与 12 组答疑预案见 \texttt{slides/speaker\_notes.html}）。其中第 17 页呈现相同初始路况下的配对回合对照，第 22 页对比风险参数与动作掩码的四种组合，第 25 页支持交互调节 $\alpha$ 并实时重算五个动作的估计得分。\par\endgroup",
        "% HUMAN_COMPLIANCE_END",
    ])
    main_text = replace_marker(main_text, "% HUMAN_COMPLIANCE_BEGIN", "% HUMAN_COMPLIANCE_END", main_block)
    main_path.write_text(main_text, encoding="utf-8")

    print(json.dumps({"applied": True, "member_a": a, "member_b": b}, ensure_ascii=False))


if __name__ == "__main__":
    main()
