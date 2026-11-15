"""The results summary explains every section and every metric column (readers do not know the jargon)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipes_rag.eval.metrics.render import METRIC_HEADERS, render_summary

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _summary() -> dict:
    candidates = sorted(RESULTS_DIR.glob("*.json"))
    if not candidates:
        pytest.skip("no committed results summary to render")
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _sections(markdown: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in markdown.splitlines():
        if line.startswith("## "):
            current = line[3:]
            sections[current] = []
        elif current:
            sections[current].append(line)
    return sections


def test_every_section_with_a_table_describes_it_before_the_table() -> None:
    sections = _sections(render_summary(_summary()))
    for title, body in sections.items():
        lines = [line for line in body if line.strip()]
        if not any(line.startswith("|") for line in lines):
            continue
        assert lines[0].startswith("|") is False, f"section {title!r} starts with a bare table"


def test_the_glossary_explains_every_metric_column() -> None:
    sections = _sections(render_summary(_summary()))
    glossary = "\n".join(sections["How to read the metrics"])
    for header in METRIC_HEADERS:
        if header in ("variant", "queries"):
            continue
        name = header.split(" (")[0]
        assert f"**{name}**" in glossary, f"the glossary does not explain {name!r}"
