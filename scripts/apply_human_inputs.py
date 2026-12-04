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
    pattern = re.escape(begin) + r".*?" + re.escape(end)
    if not re.search(pattern, text, flags=re.DOTALL):
        raise ValueError(f"marker pair not found: {begin}")
    return re.sub(pattern, lambda _: block, text, count=1, flags=re.DOTALL)


def write_human_compliance(data, a, b):
    division = data["division"]
    rehearsal = data["rehearsal"]
    qa = data["qa_self_test"]
    verification = data["code_and_report_verification"]
    lines = [
        r"\begingroup\footnotesize\setlength{\tabcolsep}{2pt}", r"\begin{table}[htbp]", r"\centering",
        r"\caption{两名组员的实际姓名、明确分工与课程合规确认。}",
        r"\begin{tabular}{@{}p{0.15\textwidth}p{0.39\textwidth}p{0.39\textwidth}@{}}", r"\toprule",
        r"角色 & 成员 A & 成员 B \\", r"\midrule",
        " & ".join(["姓名", tex_escape(a), tex_escape(b)]) + r" \\",
        " & ".join(["工作分工", tex_escape(division["member_a"]), tex_escape(division["member_b"])]) + r" \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\endgroup",
        r"\paragraph{个人分析与反思。}",
        f"成员 A（{tex_escape(a)}）：{tex_escape(data['member_a_reflection'])}",
        f"成员 B（{tex_escape(b)}）：{tex_escape(data['member_b_reflection'])}",
        r"\paragraph{15 分钟联排与 5 分钟 Q\&A 互测。}",
        f"两位组员于 {tex_escape(rehearsal['date'])} 完成 15 分钟汇报联排与 5 分钟问答互测；参与者为 {tex_escape(', '.join(rehearsal['participants']))}。{tex_escape(rehearsal['notes'])}",
        f"Q\&A 自检覆盖 {int(qa['questions_reviewed'])} 类问题，互测记录：{tex_escape(qa['notes'])}",
        r"\paragraph{AI 辅助代码与报告核验。}",
        f"两位组员于 {tex_escape(verification['confirmed_date'])} 已逐段理解、检查并确认 AI 辅助生成的代码、实验与报告。{tex_escape(verification['notes'])}",
    ]
    (TABLES / "human_compliance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_division_table(data, a, b):
    division = data["division"]
    lines = [
        r"\begingroup\footnotesize\setlength{\tabcolsep}{2pt}", r"\begin{table}[htbp]", r"\centering",
        r"\caption{两名组员的实际姓名与工作分工。}",
        r"\begin{tabular}{@{}p{0.15\textwidth}p{0.39\textwidth}p{0.39\textwidth}@{}}", r"\toprule",
        f"角色 & 成员 A：{tex_escape(a)} & 成员 B：{tex_escape(b)} \\\\", r"\midrule",
        r"主要工作 & " + tex_escape(division["member_a"]) + r" & " + tex_escape(division["member_b"]) + r" \\",
        r"报告与展示 & 实验章节、失败复盘、演示讲解 & 方法章节、Q\&A、代码打包 \\",
        r"核验 & 已理解、检查并确认 AI 辅助代码与报告 & 已理解、检查并确认 AI 辅助代码与报告 \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\endgroup",
    ]
    (TABLES / "division_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rehearsal_record(data, a, b):
    rehearsal = data["rehearsal"]
    qa = data["qa_self_test"]
    lines = [
        "# 15 分钟联排与 5 分钟 Q&A 互测记录",
        "",
        f"- 日期：{rehearsal['date']}。",
        f"- 参与者：{', '.join(rehearsal['participants'])}。",
        "- 00:00–15:00：按 Beamer 逐页完成 15 分钟联排，播放三段 Decision HUD 视频并讲解逐帧动作、Q/CVaR、TTC 与安全掩码。",
        "- 15:00–20:00：按 report/tables/qa_checklist.tex 完成 5 分钟 Q&A 互测，两位组员共同回答。",
        f"- Q&A 自检题数：{int(qa['questions_reviewed'])}；记录：{qa['notes']}",
        f"- 联排与互测确认：{rehearsal['notes']}",
        f"- AI 辅助代码与报告核验：{a}、{b} 已于 {data['code_and_report_verification']['confirmed_date']} 完成理解、检查与确认；{data['code_and_report_verification']['notes']}",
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
        r"\section{AI 使用、分工与提交前人工核验}",
        f"本项目代码与文稿由 AI 辅助生成。成员 A（{tex_escape(a)}）与成员 B（{tex_escape(b)}）已按课程要求逐段理解、检查并确认代码、实验与报告，并补充真实姓名、个人反思、真人联排与 Q\\&A 互测记录；确认信息如下。",
        r"\input{report/tables/division_table.tex}",
        r"\input{report/tables/human_compliance.tex}",
        r"\input{report/tables/qa_checklist.tex}",
        "% HUMAN_COMPLIANCE_END",
    ])
    main_text = replace_marker(main_text, "% HUMAN_COMPLIANCE_BEGIN", "% HUMAN_COMPLIANCE_END", main_block)
    main_path.write_text(main_text, encoding="utf-8")

    slides_path = REPORT / "slides.tex"
    slides_text = patch_author(slides_path.read_text(encoding="utf-8"), a, b)
    slide_block = "\n".join([
        "  % HUMAN_COMPLIANCE_SLIDE_BEGIN",
        f"  \\item 成员 A：{tex_escape(a)}；成员 B：{tex_escape(b)}，分工与本人核验见报告。",
        r"  \item 已完成 15 分钟联排、5 分钟 Q\&A 互测及 AI 辅助代码/报告确认。",
        r"  \item 互测题卡见 \texttt{report/tables/qa\_checklist.tex}。",
        "  % HUMAN_COMPLIANCE_SLIDE_END",
    ])
    slides_text = replace_marker(slides_text, "% HUMAN_COMPLIANCE_SLIDE_BEGIN", "% HUMAN_COMPLIANCE_SLIDE_END", slide_block)
    slides_path.write_text(slides_text, encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    old = "课程说明要求两人组队、报告体现真实探索与失败分析、明确分工，且 AI 辅助代码须由本人理解、检查并确认。本仓库已生成真实调优记录 results/tuning_notes.md、联排与 Q&A 材料、角色分工表；实际组员姓名、个人反思、真人联排与最终代码复核须由两位组员在提交前补齐，自动化执行不代替本人核验。"
    new = f"课程说明要求两人组队、报告体现真实探索与失败分析、明确分工，且 AI 辅助代码须由本人理解、检查并确认。本仓库由成员 A（{a}）与成员 B（{b}）完成真实姓名、个人反思、15 分钟联排、5 分钟 Q&A 互测及 AI 辅助代码/报告核验；详见 report/tables/human_compliance.tex 与 results/rehearsal_checklist.md。"
    readme_path.write_text(readme.replace(old, new), encoding="utf-8")
    print(json.dumps({"applied": True, "member_a": a, "member_b": b}, ensure_ascii=False))


if __name__ == "__main__":
    main()
