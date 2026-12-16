"""Build the offline classroom and submission ZIPs locally with Python 3.11+.

Run from pj with "python scripts/package_course.py --output-dir ..".
The classroom-only path needs neither the original checkpoints nor Git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COURSE = "2026Fall_RL_Course_Project.pdf"
CLASSROOM = "RL-Classroom.zip"
SUBMISSION = "RL-Submission.zip"
SLIDES = ("standalone.html", "speaker_notes.html", "classroom_slides.pdf",
          "speaker_notes.pdf", "speaker_notes.md")
VIDEOS = ("demo_ddqn_iqn", "demo_alpha_control", "demo_shield")
SEQUENCES = ("ddqniqn", "alphacontrol", "shield")
GROUPS = """T1-norm T2-base T2-sweep-clc0 T2-sweep-crash1 T2-sweep-crash5 T3-iqn
            T3-stoch-ddqn T3-stoch-iqn T4-align T5-dr T6-shield T7-attn""".split()
MANIFESTS = (
    ("checkpoint_manifest", "checkpoints", GROUPS),
    ("speedaware_checkpoint_manifest", "speedaware_checkpoints", ["T6-shield"]),
    ("speedaware_checkpoint_manifest_full", "speedaware_checkpoints_full", ["T6-shield"]),
    ("ppo/checkpoint_manifest", "ppo/checkpoints", ["PPO"]),
    ("ppo_norm/checkpoint_manifest", "ppo_norm/checkpoints", ["PPO-norm"]),
    ("replication/checkpoint_manifest", "replication/checkpoints", ["T3-iqn"]),
)
CLASSROOM_GUIDE = """高速公路换道决策　课堂放映说明

请先完整解压，再用 Chrome 或 Edge 在本地打开 HTML 文件。放映时无需联网。

一、设备设置

双屏放映时，将系统显示模式设为“扩展”。打开 speaker_notes.html，点击“打开投影”，允许浏览器弹出新窗口。
将新窗口移至投影屏，点击右下角的“全屏”。讲者在电脑上查看配图、讲稿和操作提示。
点击“上一页”或“下一页”可同步翻页。计时器需手动启动。如果两个窗口未能同步，请单独打开 standalone.html，分别翻页。

单屏放映时，投影设备只打开 standalone.html。讲者可用手机浏览 speaker_notes.html，或打印 speaker_notes.pdf。

二、排练与答疑

点击右下角的“目录”，跳到第 24 页检查演示回放。点击“第 4 步”暂停，再打开目录返回封面。
课堂正文共 27 页。刘林昊讲第 1–10 页和第 23–27 页，郭宇翔讲第 11–22 页。
建议在 04:39 和 11:18 更换主讲人，14:01 结束展示。请按两位组员的实际语速核对用时。
第 17、24、25、26 页的讲稿中有操作提示。双屏联动时可直接点击讲稿里的按钮，再讲下一句。

答疑时点击第 27 页的“答疑目录”，也可从任意页的“···”菜单打开。在第 28 页点击题目，便可查看相应的说明。
第 29–34 页讨论实验设计与结果，第 35–40 页讨论算法与检验。点击“答疑目录”重新选题，点击“返回正文”回到答疑前的页面。
双屏放映时，也可以只在讲稿中打开“问答”。点击题目旁的页码，投影会显示对应的正文图表或附录页。

三、实验结果与操作

第 15、19 页点击“查看复测”可以切换测试数据。第 18 页可直接选择“原测试”“复测”或“新模型复核”。
第 15 页比较 PPO 的两种奖励设置和动作选择方式。第 18 页的均速对照采用加权估计。
第 19 页点击表中不同的 α，可查看两条曲线上相应的平均车速和碰撞率。点击“放大左下角”可查看局部。

第 17 页 不同风险偏好下的碰撞率
α 表示参与求均值的最低回报比例。每个点表示一个回合。第 17、20 页均可点击点阵中的任一点，
比较相同测试种子下的结果，再次点击可取消选中。

点击“样本一”查看训练种子 0、测试种子 20002 的配对结果。α = 1 时首步加速，第 6 秒发生碰撞。
α = 0.25 时首步减速，40 秒内未发生碰撞。
点击“样本二”查看训练种子 1、测试种子 20016 的配对结果。α = 1 时首步向右换道，40 秒内未发生碰撞。
α = 0.25 时首步向左换道，第 9 秒发生碰撞。点击“全图”恢复。

点击“查看复测”切换至新的测试种子。α 从 1 降至 0.25 后，原测试的碰撞回合数由 97/300 降至 7/300，
复测的碰撞回合数由 102/300 降至 4/300。点击“复测样本”查看测试种子 30003 的配对回合。

第 22 页 风险偏好与动作掩码
默认显示拥挤车流。未启用动作掩码时，α 从 1 降至 0.25 后，碰撞回合数由 217/300 降至 16/300。
保持 α = 0.25 并在测试时启用动作掩码，碰撞回合数为 8/300。
点击“标准车流”和“标准复测”分别查看两批结果。右下格的碰撞回合数分别为 0/300 和 2/300。

第 24–26 页 决策回放
第 24 页点击“第 4 步”。Double DQN 选择向左换道，IQN 选择减速。
第 25 页点击“第 2 步”。两栏使用同一个在随机减速车流中训练的 IQN。该场景随机下调前方车辆的目标速度。
左栏对全部回报取平均，右栏对最低一成的回报取平均。第 17 页标准车流实验取的是最低四分之一。
点击“单步推理”，再点“切换到 α = 0.23”。此时所选动作由向右换道变为减速。点击“返回回放”继续演示。
第 26 页点击“第 8 步”。本车已在最右侧车道，动作掩码排除了向右换道。
再点“第 35 步”。中栏的前车净距约为 8 米，低于加速所需的 15 米，策略改选减速。
为使三栏都能完整回放，右栏选用了该组唯一未发生碰撞的回合。此例仅用于演示决策过程。
回放时点击暂停键旁的两个箭头，可后退或前进一步。快捷键说明见右下角“···”菜单中的“操作说明”。

四、备用材料

tradeoff.html 可在答疑时单独打开，查看两批测试中各策略的平均车速、碰撞率以及三组均速对照的置信区间。
classroom_slides.pdf 为 27 页静态版。videos 目录中的三段备用视频按页码排列。
备用视频与讲稿的步数一致。每段视频共 40 步，每秒播放 5 步。
speaker_notes.pdf 为 16 页打印稿，末两页为答辩问题。speaker_notes.md 为可编辑的讲稿源文件。

本压缩包仅供课堂放映。课程提交请使用包含报告、代码和运行说明的 RL-Submission.zip。
"""
SUBMISSION_GUIDE = """高速公路换道决策
复旦大学《强化学习与智能决策》2026 秋季课程项目
组员　刘林昊、郭宇翔

一、项目报告

pj/report/main.pdf    项目方法、实验结果、失败分析及组员分工。第 6 章为“统计推断与深入机制分析”。

二、代码与运行说明

pj/README.md                项目概况、外部资源及主要结果
pj/docs/REPRODUCE.md        运行环境与复现步骤
pj/docs/TRADEOFF.md         车速校准方法和两批测试的比较
pj/docs/PPO.md              PPO 训练、选模和动作采样方法
pj/docs/tradeoff.html       离线交互图，可查看各测试点的分母及区间
pj/requirements.txt         Python 依赖及版本
pj/agents/、pj/configs/、pj/envs/、pj/scripts/、pj/tests/    算法、配置、环境、实验脚本及测试
pj/project_results.ipynb    实验数据、计算程序与输出。查阅已有结果无需训练模型。
pj/results/                 逐回合记录、统计分析、演示视频和选定的模型权重

三、课堂展示

pj/slides/classroom_slides.pdf    正式提交的 27 页课堂展示材料
pj/docs/CLASSROOM.md              放映和排练说明
pj/slides/standalone.html         离线放映文件。用浏览器打开后，点击右下角的“全屏”。
pj/slides/speaker_notes.html      双人讲稿。点击“打开投影”可同步翻页。
pj/results/videos/                备用演示视频

第 17 页 不同风险偏好下的碰撞率
“样本一”和“样本二”对应测试种子 20002 和 20016。点击“全图”恢复，点击“查看复测”切换测试数据。
第 15、19 页可点击“查看复测”。第 18 页点击“新模型复核”可查看另行训练的三个模型。第 19 页点击表中不同的 α 可查看曲线上的数值。
第 25 页点击“单步推理”可根据当前观测重新计算动作得分。直接放映无需安装 Python。

四、运行示例

在 Linux 和 Python 3.11 环境下，进入解压后的 pj 目录，依次执行以下命令。

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH=.
.venv/bin/python -m pytest -q
.venv/bin/python scripts/replay_pair.py
.venv/bin/python scripts/analyze_risk_controls.py
.venv/bin/python scripts/check_iqn_demo.py

最后三条命令依次复现第 17 页的一组配对回合、根据逐回合记录重新计算统计量、核对网页推理结果。
核对网页推理结果还需安装 Node.js。

提交包包含经验证集选定的模型权重，主实验 36 份，两组车距阈值实验共 6 份，两种奖励下的 PPO 共 6 份，独立复核的 IQN 共 3 份。
清单中的路径以 pj 目录为基准。其余中间权重与末次权重未单独收录。
压缩包根目录中的课程说明供 scripts/audit_sources.py 读取。
"""

# Positive file lists keep personal configs, scratch files and the local archive out.
REQUIRED = """
README.md Makefile requirements.txt project_results.ipynb
docs/CLASSROOM.md docs/REPRODUCE.md docs/assets/preview.jpg
docs/PPO.md docs/TRADEOFF.md docs/tradeoff.html
scripts/train_ppo.py scripts/evaluate_ppo.py scripts/analyze_ppo.py scripts/evaluate_tradeoff.py scripts/analyze_tradeoff.py
scripts/plot_tradeoff.py scripts/check_tradeoff.py agents/ppo_agent.py
tests/test_ppo.py tests/test_tradeoff.py tests/test_check_tradeoff.py
tests/test_iqn_replication.py scripts/train_iqn_replication.py scripts/evaluate_iqn_replication.py
report/figs/tradeoff.pdf report/figs/tradeoff.png slides/tradeoff.js slides/iqn_repeat.js slides/tradeoff_view.js slides/ppo_reward.js slides/ppo_example.js
docs/history/presentation.md
scripts/README.md scripts/__init__.py scripts/speaker_notes.template.html scripts/export_classroom.cjs
scripts/train.py scripts/evaluate.py scripts/package_course.py scripts/check_repository.py
scripts/build_standalone.py scripts/build_speaker_notes.py scripts/analyze_risk_controls.py
scripts/check_iqn_demo.py scripts/final_verification.py
report/main.tex report/main.pdf
report/tables/qa_checklist.tex
report/fonts/OFL.txt report/fonts/NotoSansSC-Regular.ttf report/fonts/NotoSansSC-Bold.ttf
slides/index.html slides/hud_data.js slides/iqn.js slides/iqn_weights.js
slides/risk_mask.js slides/risk_retest.js slides/fonts/OFL-Serif.txt
slides/fonts/NotoSansSC-Regular.ttf slides/fonts/NotoSansSC-Medium.ttf
slides/fonts/NotoSansSC-Bold.ttf slides/fonts/NotoSerifSC-Bold.ttf
slides/vendor/katex/LICENSE slides/vendor/katex/katex.min.css slides/vendor/katex/katex.min.js slides/vendor/katex/auto-render.min.js
agents/__init__.py agents/encoders.py agents/iqn_agent.py agents/replay_buffer.py agents/rule_baseline.py
configs/__init__.py configs/exp_registry.py envs/__init__.py envs/kinematics.py envs/make_env.py
envs/metrics_wrapper.py envs/reward_wrapper.py envs/safety_shield.py envs/vector_transitions.py
tests/__init__.py tests/test_source_and_kinematics.py tests/test_risk_controls.py
tests/test_env_wrappers.py tests/test_autoreset.py tests/test_package_course.py
""".split()
RESULTS = """
README.md attention_demo.npz attention_permutation.json benchmark_decision.json benchmark_speed.csv
demo_manifest.json dependency_versions.json e0_calibration.csv e0_occlusion.csv e0_summary.csv
e1a_reward_scaling.csv eval_episodes.csv eval_manifest.csv eval_summary.csv figure_manifest.json
final_verification.json final_verification.md hud_data.json human_compliance_status.json
human_inputs.json paired_bootstrap.csv rehearsal_checklist.md source_audit.md
speedaware_eval_episodes.csv speedaware_eval_episodes_full.csv
speedaware_retrain.json speedaware_retrain.md speedaware_retrain_full.json speedaware_retrain_full.md
tuning_notes.md visual_check.json visual_check.md
""".split()
CONTROLS = """
first_decisions.csv fixed_model_interaction.csv holdout_episodes.csv holdout_mask_comparisons.csv holdout_mask_episodes.csv
holdout_rule.csv iqn_demo_check.json iqn_demo_reference.npz mask_interaction.csv
matched_rule_episodes.csv matched_rule_summary.csv reset_seed_audit.json risk_replication.csv
risk_transfer_comparisons.csv risk_transfer_episodes.csv rule_vs_combined.csv
""".split()
ANALYSIS = """
invalid_lc_analysis.json invalid_lc_analysis.md review_round3.json review_round3.md
rq1_reward_comparison.json rq1_reward_comparison.md shield_inference_threshold.csv
shield_inference_threshold.json shield_inference_threshold.md shield_mechanism.json
shield_mechanism.md shield_threshold_experiment.csv statistical_rigor.json statistical_rigor.md
""".split()
TRADEOFF = """
calibration_episodes.csv calibration.json test_episodes.csv holdout_episodes.csv ddqn_holdout.csv ddqn_norm_holdout.csv
points.csv matched_speed.csv matched_by_seed.csv
""".split()
PPO = """
training_seed0.jsonl training_seed1.jsonl training_seed2.jsonl validation.csv
episodes.csv summary.json
""".split()
SLIDE_FIGURES = """
e0_occlusion e1a_reward_scaling e2_alpha e3_density e4_shield e5_attention
paired_ci rq1_reward rule_baseline speedaware_retrain_full
""".split()
REPORT_FIGURES = SLIDE_FIGURES + """
e1b_pareto interaction seed_variability shield_inference_threshold shield_mechanism
speedaware_retrain throughput training_curves twolevel_ci
""".split()

# Local files are never selected by a raw path from a manifest.
Entries = dict[str, bytes | Path]


def source(root: Path, name: str) -> Path:
    rel = PurePosixPath(name)
    if not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name:
        raise ValueError(f"不安全的相对路径 {name!r}")
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"打包不跟随符号链接 {path}")
    if not path.is_file() or (path.stat().st_size == 0 and path.name != "__init__.py"):
        raise ValueError(f"缺少文件或文件为空 {path}")
    return path


def classroom_files(root: Path) -> Entries:
    files: Entries = {"00-放映说明.txt": CLASSROOM_GUIDE.encode("utf-8-sig")}
    files["tradeoff.html"] = source(root, "docs/tradeoff.html")
    for name in SLIDES:
        files[name] = source(root, f"slides/{name}")
    for page, video in enumerate(VIDEOS, 24):
        files[f"videos/{page}_{video}.mp4"] = source(root, f"results/videos/{video}.mp4")
    return files


def project_names(root: Path) -> set[str]:
    names = set(REQUIRED)
    names.update("slides/" + name for name in SLIDES)
    names.update("results/" + name for name in RESULTS)
    names.update("results/analysis/" + name for name in ANALYSIS)
    names.update("results/controls/" + name for name in CONTROLS)
    names.update("results/tradeoff/" + name for name in TRADEOFF)
    names.update(f"results/{subdir}/{name}" for subdir in ("ppo", "ppo_norm") for name in PPO)
    names.update("results/ppo/" + name for name in (
        "sampled_episodes.csv", "sampled_summary.json", "reward_comparison.csv", "reward_effects.csv",
        "action_example.json"))
    names.update(f"results/replication/training_logs/T3-iqn_seed{s}.jsonl" for s in range(3, 6))
    names.update("results/replication/" + name for name in (
        "calibration.json", "calibration_episodes.csv", "test_episodes.csv", "summary.json"))
    for stem in REPORT_FIGURES:
        names.update(f"report/figs/fig_{stem}.{ext}" for ext in ("pdf", "png"))
    names.update(f"slides/figs/fig_{stem}.png" for stem in SLIDE_FIGURES)
    for video, seq in zip(VIDEOS, SEQUENCES, strict=True):
        names.add(f"results/videos/{video}.mp4")
        names.add(f"slides/replay/{seq}.mp4")
        names.add(f"report/figs/{video}_keyframes.pdf")
        names.update(f"report/figs/{video}_frame_{i:02d}.png" for i in range(0, 40, 10))
        names.update(f"report/figs/anim/{seq}/road_{i:02d}.jpg" for i in range(40))
    names.update(f"results/training_logs/{group}_seed{i}.jsonl" for group in GROUPS for i in range(3))
    names.update(f"results/speedaware_training_logs{suffix}/T6-shield_seed{i}.jsonl"
                 for suffix in ("", "_full") for i in range(3))

    # The public script index and the document sources define their own inputs.
    # Unlisted local helpers are excluded; missing dependencies are reported.
    index = source(root, "scripts/README.md").read_text(encoding="utf-8")
    names.update("scripts/" + script for script in re.findall(r"\]\(([a-z][a-z0-9_]*\.py)\)", index))
    text = source(root, "report/main.tex").read_text(encoding="utf-8")
    names.update(re.findall(r"report/tables/[a-z0-9_]+\.tex", text))
    css = source(root, "slides/vendor/katex/katex.min.css").read_text(encoding="utf-8")
    names.update("slides/vendor/katex/" + name for name in
                 re.findall(r"fonts/KaTeX_[A-Za-z0-9]+-[A-Za-z]+\.woff2", css))
    return names


def portable(value):
    """Rebase old absolute entries, including a manifest copied from another PC."""
    if isinstance(value, dict):
        return {key: portable(v) for key, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if not isinstance(value, str):
        return value
    path = value.replace("\\", "/")
    if ".." in path.split("/"):
        raise ValueError(f"清单路径含上级目录 {value!r}")
    if path.startswith("/") or re.match(r"^[A-Za-z]:/", path):
        match = re.fullmatch(r".*/((?:report|results|slides)/.+)", path)
        if not match:
            raise ValueError(f"清单含项目之外的绝对路径 {value!r}")
        return match.group(1)
    return path


def metadata(path: Path) -> tuple[object, bytes]:
    data = path.read_bytes()
    try:
        rows = json.loads(data)
        normalized = portable(rows)
    except ValueError as exc:
        raise ValueError(f"{path.name} 清单无效，{exc}") from exc
    if normalized != rows:
        data = (json.dumps(normalized, ensure_ascii=False, indent=2) + "\n").encode()
    return normalized, data


def selected_paths(rows, folder: str, groups: list[str]) -> set[str]:
    """Verify the run identities and derive exact paths from known folders and steps."""
    seeds = range(3, 6) if folder == "replication/checkpoints" else range(3)
    expected = {(g, i) for g in groups for i in seeds}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError(f"{folder} 需要 {len(expected)} 条训练记录")
    paths = set()
    for row in rows:
        try:
            group = row["group_id"]
            seed = int(row["seed"])
            step = int(row["best_step"])
            selected = row["best_checkpoint"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{folder} 清单缺少有效的组别、种子、步数或权重路径") from exc
        if (not isinstance(group, str) or (group, seed) not in expected
                or str(seed) != str(row["seed"]) or str(step) != str(row["best_step"])
                or row.get("status") != "ok" or not 0 < step <= 30000):
            raise ValueError(f"{folder} 存在重复或无效训练记录 {group!r}，种子 {seed}")
        expected.remove((group, seed))
        run = "speedaware" if folder.startswith("speedaware_") else group
        name = f"results/{folder}/{run}_seed{seed}/ckpt_{step:06d}.pt"
        if folder in ("ppo/checkpoints", "ppo_norm/checkpoints"):
            name = f"results/{folder}/ppo_seed{seed}.pt"
        if folder in ("ppo/checkpoints", "ppo_norm/checkpoints", "replication/checkpoints"):
            if step % 3000 or not re.fullmatch(r"[a-f0-9]{64}", str(row.get("sha256"))):
                raise ValueError(f"{folder} 清单缺少有效的验证步数或权重校验值")
        if selected != name:
            raise ValueError(f"清单与验证集选中权重不符，应为 {name}，实际为 {selected!r}")
        paths.add(name)
    return paths


def checkpoint_files(root: Path) -> Entries:
    files: Entries = {}
    for stem, folder, groups in MANIFESTS:
        manifest = f"results/{stem}.json"
        rows, files[manifest] = metadata(source(root, manifest))
        weights = selected_paths(rows, folder, groups)
        if folder in ("ppo/checkpoints", "ppo_norm/checkpoints", "replication/checkpoints"):
            for row in rows:
                path = source(root, row["best_checkpoint"])
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"{row['group_id']} 权重与清单校验值不一致 {path}")
        for weight in sorted(weights):
            try:
                files[weight] = source(root, weight)
            except ValueError as exc:
                raise ValueError(f"{exc}。完整提交包需 51 份选定权重，"
                                 "仅放映可加 --classroom-only") from exc
        if folder == "checkpoints":
            table = "results/checkpoint_manifest.csv"
            raw = source(root, table).read_bytes()
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            records = list(reader)
            canonical = portable(records)
            if selected_paths(canonical, folder, groups) != weights:
                raise ValueError("主实验的 JSON 和 CSV 清单选择了不同权重")
            if canonical != records:
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=reader.fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(canonical)
                raw = buf.getvalue().encode()
            files[table] = raw
    return files


def submission_files(root: Path) -> Entries:
    files = checkpoint_files(root)
    for name in sorted(project_names(root)):
        path = source(root, name)
        if name in {"results/demo_manifest.json", "results/figure_manifest.json",
                    "results/attention_permutation.json"}:
            files[name] = metadata(path)[1]
        else:
            files[name] = path
    return {
        "00-材料目录与快速运行.txt": SUBMISSION_GUIDE.encode("utf-8-sig"),
        COURSE: source(root.parent, COURSE),
        **{"pj/" + name: data for name, data in files.items()},
    }


def write_archive(dest: Path, files: Entries) -> str:
    """Keep bytes reproducible by discarding local mtime, mode and traversal order."""
    # Extract generated PDFs after their sources even with tools that reset mtime.
    names = sorted(files, key=lambda name: (name.endswith(".pdf"), name))
    with zipfile.ZipFile(dest, "x") as archive:
        for name in names:
            value = files[name]
            data = value.read_bytes() if isinstance(value, Path) else value
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(dest) as archive:
        if archive.namelist() != names or archive.testzip() is not None:
            raise ValueError(f"{dest.name} 文件清单或 CRC 校验失败")
    with dest.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(root: Path, output: Path, classroom_only: bool = False) -> None:
    root = root.resolve()
    plans = {CLASSROOM: classroom_files(root)}
    if not classroom_only:
        plans[SUBMISSION] = submission_files(root)
    output.mkdir(parents=True, exist_ok=True)
    # Validate both archives before replacing either one. Staging on the same
    # filesystem keeps each replacement atomic, including on interrupted writes.
    with tempfile.TemporaryDirectory(dir=output, prefix=".rl-package-") as temp:
        stage = Path(temp)
        hashes = {}
        for name, files in plans.items():
            dest = output / name
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise ValueError(f"输出位置不是普通文件 {dest}")
            hashes[name] = write_archive(stage / name, files)
        published = []
        try:
            for name in plans:
                dest = output / name
                if dest.exists():
                    shutil.copy2(dest, stage / (name + ".previous"))
                (stage / name).replace(dest)
                published.append(name)
        except OSError:
            for name in reversed(published):
                backup = stage / (name + ".previous")
                if backup.exists():
                    backup.replace(output / name)
                else:
                    (output / name).unlink()
            raise
    for name, files in plans.items():
        print(f"{output / name}  {len(files)} 项  SHA-256 {hashes[name]}")


def main():
    parser = argparse.ArgumentParser(description="离线生成课程放映包与完整提交包")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist",
                        help="保存目录，默认 pj/dist")
    parser.add_argument("--classroom-only", action="store_true",
                        help="仅生成 RL-Classroom.zip，无需训练权重")
    args = parser.parse_args()
    try:
        package(ROOT, args.output_dir, args.classroom_only)
    except (ValueError, OSError, csv.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"打包失败，{exc}\n")


if __name__ == "__main__":
    main()
