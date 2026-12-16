"""Offline fixtures exercise packaging without real training or student data."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts import package_course as course


def put(path, body="example"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


@pytest.fixture
def classroom(tmp_path):
    root = tmp_path / "pj"
    put(root / "docs/tradeoff.html")
    for name in course.SLIDES:
        put(root / "slides" / name)
    for video in course.VIDEOS:
        put(root / "results/videos" / f"{video}.mp4")
    return root


def test_classroom_requires_no_git_or_model_and_is_reproducible(classroom, tmp_path):
    out = tmp_path / "out"
    course.package(classroom, out, classroom_only=True)
    archive = out / course.CLASSROOM
    first = archive.read_bytes()
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 10 and "tradeoff.html" in z.namelist()
        assert "videos/26_demo_shield.mp4" in z.namelist()
        assert "打开投影" in z.read("00-放映说明.txt").decode("utf-8-sig")
    (classroom / "slides/standalone.html").touch()
    course.package(classroom, out, classroom_only=True)
    assert first == archive.read_bytes()
    assert not (out / course.SUBMISSION).exists()


@pytest.fixture
def project(classroom):
    root = classroom
    put(root.parent / course.COURSE)
    put(root / "scripts/README.md", "[New utility](check_more.py)")
    put(root / "slides/vendor/katex/katex.min.css", "url(fonts/KaTeX_Main-Regular.woff2)")
    put(root / "report/main.tex", r"\input{report/tables/example.tex}")
    for name in course.project_names(root):
        if not (root / name).exists():
            put(root / name, "{}" if name.endswith(".json") else "content")
    for stem, folder, groups in course.MANIFESTS:
        rows = []
        for group in groups:
            for seed in (range(3, 6) if folder == "replication/checkpoints" else range(3)):
                run = "speedaware" if folder.startswith("speedaware_") else group
                weight = f"results/{folder}/{run}_seed{seed}/ckpt_003000.pt"
                if group in ("PPO", "PPO-norm"):
                    weight = f"results/{folder}/ppo_seed{seed}.pt"
                put(root / weight, group)
                rows.append(dict(group_id=group, seed=seed, best_step=3000, status="ok",
                                 best_checkpoint="/old/checkout/pj/" + weight))
                if group in ("PPO", "PPO-norm") or folder == "replication/checkpoints":
                    rows[-1]["sha256"] = hashlib.sha256(group.encode()).hexdigest()
        put(root / "results" / f"{stem}.json", json.dumps(rows))
        if folder == "checkpoints":
            with (root / "results/checkpoint_manifest.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    return root


def test_full_archive_rebases_selected_weights_and_excludes_scratch(project, tmp_path):
    for name in ("scripts/private.py", ".env", "configs/local.py", "results/human_inputs.draft.json",
                 "results/controls/risk_private.csv", "archive/old.pdf", "report/main.log",
                 "report/slides.pdf", "report/slides.tex", "report/figs/anim/shield/frame_00.jpg",
                 "results/checkpoints/T3-iqn_seed0/final_030000.pt"):
        put(project / name, "not-for-submission")
    out = tmp_path / "out"
    course.package(project, out)
    with zipfile.ZipFile(out / course.SUBMISSION) as z:
        names = z.namelist()
        assert len([n for n in names if n.endswith(".pt")]) == 51
        assert course.COURSE in names and "pj/scripts/check_more.py" in names
        assert "pj/report/tables/example.tex" in names
        assert {"pj/slides/standalone.html", "pj/slides/classroom_slides.pdf"} <= set(names)
        assert sum("/road_" in n and n.endswith(".jpg") for n in names) == 120
        assert not any(n.startswith("pj/report/slides.") or "/frame_" in n for n in names)
        assert "pj/slides/vendor/katex/fonts/KaTeX_Main-Regular.woff2" in names
        assert b"/old/checkout" not in z.read("pj/results/checkpoint_manifest.csv")
        assert all(z.read(name) != b"not-for-submission" for name in names)
        for stem, _, _ in course.MANIFESTS:
            for row in json.loads(z.read(f"pj/results/{stem}.json")):
                assert "pj/" + row["best_checkpoint"] in names


def test_ppo_corrupted_weights_rejected(project):
    put(project / "results/ppo/checkpoints/ppo_seed1.pt", "corrupt")
    with pytest.raises(ValueError, match="PPO 权重与清单校验值不一致"):
        course.checkpoint_files(project)


def test_missing_weight_preserves_previous_archives(project, tmp_path):
    out = tmp_path / "out"
    for name in (course.CLASSROOM, course.SUBMISSION):
        put(out / name, "previous")
    (project / "results/checkpoints/T3-iqn_seed0/ckpt_003000.pt").unlink()
    with pytest.raises(ValueError, match=r"T3-iqn_seed0.*--classroom-only"):
        course.package(project, out)
    assert [p.read_bytes() for p in out.iterdir()] == [b"previous"] * 2


def test_output_failure_rolls_back_first_zip(project, tmp_path, monkeypatch):
    out = tmp_path / "out"
    for name in (course.CLASSROOM, course.SUBMISSION):
        put(out / name, "previous")
    replace = Path.replace

    def fail_second(path, target):
        if path.name == course.SUBMISSION:
            raise OSError("simulated write failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_second)
    with pytest.raises(OSError, match="simulated"):
        course.package(project, out)
    assert [p.read_bytes() for p in out.iterdir()] == [b"previous"] * 2


def test_unsafe_manifest_and_links_are_rejected(classroom, tmp_path):
    with pytest.raises(ValueError, match="上级目录"):
        course.portable("/old/pj/results/../private.txt")
    with pytest.raises(ValueError, match="之外"):
        course.portable("/unrelated/secret.pt")
    link = classroom / "link"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError, match="符号链接"):
        course.source(classroom, "link/example")


def test_manifest_cannot_select_a_different_run_or_repeat_it(project):
    rows = course.portable(json.loads((project / "results/checkpoint_manifest.json").read_bytes()))
    assert course.portable(r"C:\old\pj\report\main.pdf") == "report/main.pdf"
    with pytest.raises(ValueError, match="重复"):
        course.selected_paths(rows[:-1] + [rows[0]], "checkpoints", course.GROUPS)
    rows[0]["best_checkpoint"] = rows[1]["best_checkpoint"]
    with pytest.raises(ValueError, match="权重不符"):
        course.selected_paths(rows, "checkpoints", course.GROUPS)
