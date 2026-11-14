"""Locations of the version-controlled evaluation files (no recipe text in any of them)."""

from __future__ import annotations

from pathlib import Path

EVAL_DATA_DIR = Path(__file__).resolve().parent / "data"
TEMPLATES_PATH = EVAL_DATA_DIR / "templates.toml"
QUERIES_PATH = EVAL_DATA_DIR / "queries.json"
GUIDE_PATH = EVAL_DATA_DIR / "annotation_guide.toml"
THRESHOLDS_PATH = EVAL_DATA_DIR / "thresholds.toml"
FREEZE_PATH = EVAL_DATA_DIR / "freeze.toml"
DICTIONARY_PATH = Path(__file__).resolve().parents[1] / "dictionary" / "data" / "ingredients.toml"


def reports_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / "eval" / "reports"


def sheets_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / "eval" / "sheets"
