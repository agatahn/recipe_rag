"""Cohere on SageMaker is gone from the system (005-local-reranker, D-03)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Files allowed to name SageMaker, each with the reason. T-20 (variants-freeze-2) empties this.
EXEMPT = {
    Path("src/recipes_rag/eval/data/variant_freeze.toml"): (
        "the frozen variants-freeze-1 record names the old reranker backend until variants-freeze-2 "
        "rewrites it (T-20)"
    ),
}


def _files() -> list[Path]:
    found = [p for p in (ROOT / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return [*found, ROOT / "pyproject.toml"]


def test_no_sagemaker_in_src_and_pyproject() -> None:
    """AC-4.1: `grep -ri sagemaker src/ pyproject.toml` finds nothing (one documented exemption)."""
    hits = []
    for path in _files():
        relative = path.relative_to(ROOT)
        if relative in EXEMPT:
            continue
        if "sagemaker" in relative.as_posix().lower():
            hits.append(f"{relative.as_posix()} (file name)")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary data files never name a backend
        hits.extend(
            f"{relative.as_posix()}:{n}"
            for n, line in enumerate(text.splitlines(), 1)
            if "sagemaker" in line.lower()
        )
    assert hits == []
