"""Offline, read-only checks for the course snapshot. Requires only Python 3.11."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))  # Also works when invoked with python -I.
from scripts import build_speaker_notes, build_standalone, package_course as package
from scripts.check_tradeoff import check_new_experiments


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def check_files(weights):
    names = sorted(package.project_names(ROOT))
    for name in names:
        package.source(ROOT, name)
    for page in (name for name in names if name.endswith(".md")):
        for link in re.findall(r"\]\(([^)\s#]+)", read(page)):
            if not re.match(r"[a-z]+:", link):
                path = ((ROOT / page).parent / link).resolve()
                require(path.is_relative_to(ROOT) and path.exists(), f"{page} 中的链接 {link} 无效")
    selected = set()
    for stem, folder, groups in package.MANIFESTS:
        rows = json.loads(read(f"results/{stem}.json"))
        selected.update(package.selected_paths(rows, folder, groups))
        if folder in ("ppo/checkpoints", "ppo_norm/checkpoints"):
            continue  # PPO retains the validation winner only.
        for row in rows:
            path = Path(row["final_checkpoint"])
            require(path.is_relative_to("results", folder) and ".." not in path.parts,
                    f"{stem} 中的最终模型权重路径 {path} 应相对于项目目录填写")
    if weights:
        package.checkpoint_files(ROOT)
    print(f"✓ 已核对项目文件、文档链接和 {len(selected)} 个模型的权重清单"
          + ("，已找到全部选定的权重文件。" if weights else "（本次未检查本地权重文件）。"))


def check_materials():
    for name in ("report/main.pdf", "slides/classroom_slides.pdf", "slides/speaker_notes.pdf"):
        with (ROOT / name).open("rb") as stream:
            require(stream.read(5) == b"%PDF-", f"{name} 缺少 PDF 文件头")
    deck = read("slides/standalone.html")
    notes = read("slides/speaker_notes.html")
    pages = re.findall(r'<section class="([^"]+)"', deck)
    require(["mainline" in p.split() for p in pages] == [True] * 27 + [False] * 13
            and "qa-hub" in pages[27].split() and all("qa-answer" in p.split() for p in pages[28:]),
            "第 1–27 页为课堂正文，第 28 页为答疑目录，第 29–40 页逐题作答")
    speeches, questions = build_speaker_notes.parse_notes()
    entries = re.findall(r'<section class="slide qa-answer"[^>]* data-question="(\d+)" '
                         r'data-main="(\d+)" data-title="([^"]+)">', deck)
    require(entries == [(num, refs.split("、")[0], title) for num, title, refs, _ in questions],
            "答疑目录中的题号、正文页码或题目与讲稿不一致")
    previews = re.findall(r'<img src="data:image/png;base64,([A-Za-z0-9+/=]+)"', notes)
    require(len(previews) == 27 and
            build_speaker_notes.render(speeches, questions, previews) == notes,
            "讲稿网页与源稿或模板不一致，请运行 make slides")
    generated, info = build_standalone.render()
    require(not info["external_refs"], "离线放映文件仍引用外部资源")
    require(deck == generated, "离线放映文件与源文件或资源不一致，请运行 make slides")
    demo = json.loads(read("results/controls/iqn_demo_check.json"))
    require(demo["decisions"] == 40 * 91 and demo["argmax_mismatches"] == 0
            and demo["max_absolute_score_error"] < 1e-5, "网页中的 IQN 推理结果未通过核对")
    cells = [c for c in json.loads(read("project_results.ipynb"))["cells"]
             if c["cell_type"] == "code"]
    require(cells and all(c["execution_count"] == i and
            all(out["output_type"] != "error" for out in c["outputs"])
            for i, c in enumerate(cells, 1)), "Notebook 缺少顺序执行记录或含错误输出")
    print(f"✓ 已核对放映文件、讲稿、12 题答疑目录、PDF、网页推理记录和 Notebook 中的 {len(cells)} 个代码单元。")


def slide_data(filename, variable):
    raw = read(f"slides/{filename}.js").split("window." + variable + "=", 1)
    require(len(raw) == 2, f"{filename}.js 中缺少 {variable}")
    return json.loads(raw[1].strip().removesuffix(";"))


def check_episodes():
    """Reconstruct the two interactive charts from individual outcomes, without JS."""
    panels = {}
    total = 0
    for name, start, count in (
        ("eval_episodes", 20000, 38), ("controls/risk_transfer_episodes", 20000, 5),
        ("controls/holdout_episodes", 30000, 2), ("controls/holdout_mask_episodes", 30000, 2),
        ("controls/matched_rule_episodes", 20000, 5), ("controls/holdout_rule", 30000, 1),
    ):
        rule = "rule" in name
        groups = defaultdict(dict)
        with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["scenario"] if rule else row["eval_id"]
                run = (0 if rule else int(row["train_seed"]), int(row["episode_seed"]))
                require(run not in groups[key], f"{name} 中的配置 {key} 存在重复的回合记录 {run}")
                require(not rule or row["k"] == "8", f"{name} 中规则策略与 IQN 的观测范围不一致")
                groups[key][run] = row
        require(len(groups) == count, f"{name} 应包含 {count} 种配置")
        runs = [(i, j) for i in range(1 if rule else 3) for j in range(start, start + 100)]
        for key, rows in groups.items():
            require(rows.keys() == set(runs), f"{name} 中配置 {key} 的训练种子或测试种子有误")
            require((start, key) not in panels, f"配置 {key} 重复，测试种子范围为 {start}–{start + 99}")
            panels[start, key] = [rows[r] for r in runs]
            total += len(rows)

    def signed_time(row):
        return int(row["episode_length"]) * (-1 if float(row["crashed"]) else 1)

    def average_speed(rows):
        return round(statistics.fmean(float(r["mean_speed_ms"]) for r in rows), 2)

    # 第 10 页及 Notebook 的奖励对照以每个回合为单位。只对最终差值取整。
    rq1 = json.loads((ROOT / "results/analysis/rq1_reward_comparison.json").read_text(encoding="utf-8"))
    first, second = (panels[20000, f"{group}__Nominal__alpha1p0__no"] for group in ("T1_norm", "T2_base"))
    for column, scale, key in (("crashed", 100, "crash_gap_pp"), ("mean_speed_ms", 1, "speed_gap_ms")):
        x, y = (statistics.fmean(float(row[column]) for row in group) for group in (first, second))
        require(rq1[key] == round(scale * (y - x), 2), f"奖励对照的组间差值 {key} 与逐回合记录不一致")

    with (ROOT / "results/controls/first_decisions.csv").open(encoding="utf-8", newline="") as f:
        pairs = list(csv.DictReader(f))
    choices = {(r["train_seed"], r["episode_seed"], r["checkpoint_step"]):
               [int(r[k]) for k in ("step", "mean_action", "tail_action")] for r in pairs}
    require(len(choices) == len(pairs) == 600, "第 17 页需要 600 对决策记录")
    charts = slide_data("risk_mask", "riskComparison")
    points = slide_data("risk_retest", "riskRetest")
    scenes = [("Dense", 20000), ("Nominal", 20000), ("Nominal", 30000)]
    require(len(points) == 2, "第 17 页应包含原测试和复测两组结果")
    for chart, (scene, start) in zip(charts, scenes, strict=True):
        cells = [panels[start, f"T3_iqn__{scene}__alpha{a}__{mask}"]
                 for a in ("1p0", "0p25") for mask in ("no", "test_only")]
        times = [[signed_time(r) for r in cell] for cell in cells]
        rules = panels[start, scene]
        require(chart["start"] == start
                and chart["maskedTimes"] == times[3]
                and chart["counts"] == [sum(t < 0 for t in cell) for cell in times]
                and chart["speeds"] == [average_speed(cell) for cell in cells]
                and chart["ruleCount"] == sum(signed_time(r) < 0 for r in rules)
                and chart["ruleSpeed"] == average_speed(rules),
                f"第 22 或 33 页的 {scene} 数据与逐回合记录不符，测试种子范围为 {start}–{start + 99}")
        if scene == "Nominal":
            panel = points[0 if start == 20000 else 1]
            require(panel["start"] == start and panel["times"] == times[::2],
                    f"第 17 页的点阵与逐回合记录不符，测试种子范围为 {start}–{start + 99}")
            values = [choices[r["train_seed"], r["episode_seed"], r["checkpoint_step"]]
                      for r in cells[0]]
            require(panel["first"] == values,
                    f"第 17 页中首次选择不同动作的记录有误，测试种子范围为 {start}–{start + 99}")
    print(f"✓ 已核对主实验和首轮补充实验的 {total:,} 条逐回合记录。第 17 页的碰撞时刻和首次选择不同动作的记录，"
          "以及第 22 页的碰撞回合数和平均车速，均与原始记录一致。")


def check_supplement_slides():
    """Compare projected data to the tables, including the two alternative PPO settings."""
    def table(filename):
        return list(csv.DictReader(read("results/" + filename).splitlines()))

    def check_values(rows, projected):
        require(len(rows) == len(projected), "投影数据与结果表行数不同")
        for row, data in zip(rows, projected, strict=True):
            for field, value in data.items():
                if isinstance(value, (float, int)) and not isinstance(value, bool):
                    match = math.isclose(float(row[field]), value, rel_tol=1e-10, abs_tol=1e-10)
                else:
                    match = row[field] == ("" if value is None else str(value))
                require(match, f"投影中的 {field} 与结果表不符")

    panels = slide_data("tradeoff", "speedRisk")
    points = table("tradeoff/points.csv")
    require([d["split"] for d in panels] == ["test", "holdout"], "标准车流的测试批次有误")
    check_values(points, [p for d in panels for p in d["points"]])
    differences = table("tradeoff/matched_speed.csv")
    check_values([r for r in differences if r["split"] != "trimmed"], [d["comparison"] for d in panels])
    for d in panels:
        alpha = next(p for p in d["points"] if p["series"] == "iqn" and p["setting"] == "0.25")
        control = next(p for p in d["points"] if p["series"] == "matched")
        diff = d["comparison"]
        for key, metric in [("mean_speed_ms", "speed_delta_ms"), ("crash_rate_pct", "crash_delta_pp")]:
            require(abs(alpha[key] - control[key] - diff[metric]) < 1e-8, f"均速对照的差值有误，{metric}")
    repeat = slide_data("iqn_repeat", "iqnRepeat")
    require(repeat == json.loads(read("results/replication/summary.json")),
            "第 18 页新模型复核与单独汇总的结果不符")
    graph = re.search(r'<script id="points" type="application/json">(.*?)</script>', read("docs/tradeoff.html"), re.S)
    require(graph, "交互图缺少实测数据")
    charts = json.loads(graph.group(1))
    compare = charts["repeats"]
    require([d["label"] for d in compare] == ["原测试", "复测", "新模型复核"], "均速对照的三组样本不符")
    for chart, row in zip(compare, [panels[0]["comparison"], panels[1]["comparison"], repeat["comparison"]], strict=True):
        for key, unit in [("speed", "ms"), ("crash", "pp")]:
            expected = [row[f"{key}_delta_{unit}"]]
            for tag in ["", "refit_"]:
                expected.append([row[f"{tag}{key}_{end}_{unit}"] for end in ("low", "high")])
            require(chart[key] == expected, f"交互图中{chart['label']}的差值或置信区间与配对结果不符")
    examples = slide_data("ppo_example", "ppoExample")
    require(examples == json.loads(read("results/ppo/action_example.json"))
            and set(examples) == {"test", "holdout"}, "PPO 两批测试的初始动作示例与原始记录不符")
    for split, e in [("test", 20000), ("holdout", 30000)]:
        example = examples[split]
        probs = example["probabilities"]
        require(example["train_seed"] == 1 and example["episode_seed"] == e
                and len(probs) == 5 and all(0 <= x <= 1 for x in probs) and abs(sum(probs) - 1.) < 1e-5
                and probs.index(max(probs)) == example["mode_actions"][0],
                "PPO 算例中第一步的动作概率或动作编号有误")
        for key, filename in [("mode_actions", "episodes.csv"), ("sample_actions", "sampled_episodes.csv")]:
            item = [r for r in table("ppo/" + filename) if r["split"] == split
                    and int(r["episode_seed"]) == e and int(r["train_seed"]) == example["train_seed"]]
            require(len(item) == 1 and int(item[0]["checkpoint_step"]) == example["checkpoint_step"]
                    and list(map(int, item[0]["action_sequence"].split())) == example[key],
                    "PPO 算例与逐回合动作不符")
    rewards = slide_data("ppo_reward", "ppoReward")
    require(len(rewards) == 10, "两批测试各有五种奖励与动作选择设置")
    check_values(table("ppo/reward_comparison.csv"), rewards)
    original = table("eval_episodes.csv")
    for r in rewards:
        normalized, fresh = r["reward"] == "source", r["split"] == "holdout"
        if r["algorithm"] == "ddqn":
            group = "T1-norm" if normalized else "T2-base"
            name = "ddqn_norm" if normalized else "ddqn"
            source = table(f"tradeoff/{name}_holdout.csv") if fresh else original
            part = [e for e in source if e["group_id"] == group and e["eval_env"] == "Nominal"
                    and e["shield_mode"] == "no" and float(e["alpha_eval"]) == 1]
        else:
            folder = "ppo_norm" if normalized else "ppo"
            prefix = "sampled_" if r["policy"] == "sample" else ""
            part = [e for e in table(f"{folder}/{prefix}episodes.csv") if e["split"] == r["split"]]
        start = 30000 if fresh else 20000
        ids = {(int(e["train_seed"]), int(e["episode_seed"])) for e in part}
        require(r["n"] == len(part) == 300 and ids == {(i, j) for i in range(3) for j in range(start, start+100)}
                and sum(float(e["crashed"]) for e in part) == r["crashes"]
                and abs(r["crashes"] / 3 - r["crash_rate_pct"]) < 1e-8
                and abs(statistics.fmean(float(e["mean_speed_ms"]) for e in part) - r["mean_speed_ms"]) < 1e-8,
                "奖励设置的比较结果与逐回合记录不符")
    print("✓ 已核对第 15、18、19 页，两批测试的 PPO 动作概率及三组均速对照的置信区间。")


def main():
    parser = argparse.ArgumentParser(description="离线核对项目文件、实验记录与课堂演示")
    parser.add_argument("--weights", action="store_true", help="同时检查本地是否包含全部 51 份选定的模型权重")
    options = parser.parse_args()
    try:
        check_files(options.weights)
        check_materials()
        check_episodes()
        check_new_experiments(ROOT)
        check_supplement_slides()
    except (ValueError, KeyError, TypeError, OSError, csv.Error, StopIteration) as exc:
        parser.exit(1, f"检查失败，{exc}\n")


if __name__ == "__main__":
    main()
