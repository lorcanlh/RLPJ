"""Resolve project artifacts relative to the checkout, independent of the caller's cwd."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def artifact_path(value: str | Path) -> Path:
    """Read portable entries and earlier absolute paths, including external runs."""
    path = ROOT / value
    if not path.is_relative_to(ROOT) and not path.exists():
        # A pre-migration manifest may point into the original machine's pj tree.
        for parent in path.parents:
            if parent.name == "results" and parent.parent.name == "pj":
                local = ROOT / path.relative_to(parent.parent)
                if local.exists():
                    return local
    return path


def manifest_path(value: str | Path) -> str:
    """Use POSIX paths in manifests, preserving genuine out-of-tree outputs."""
    path = artifact_path(value)
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    return str(path)
