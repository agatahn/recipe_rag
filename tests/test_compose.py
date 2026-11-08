"""Repository files that must match the code: the pinned database image and the README model table."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yml"


def compose_images() -> list[str]:
    return re.findall(r"^\s*image:\s*(\S+)\s*$", COMPOSE.read_text(encoding="utf-8"), re.MULTILINE)


def test_compose_pins_the_latest_patched_pgvector() -> None:
    assert compose_images() == ["pgvector/pgvector:0.8.7-pg16-trixie"]


def test_compose_binds_only_localhost() -> None:
    assert '"127.0.0.1:5432:5432"' in COMPOSE.read_text(encoding="utf-8")


def test_readme_lists_every_query_prefix_and_input_limit() -> None:
    from recipes_rag.core.embeddings import MODELS

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for model in MODELS.values():
        if model.query_prefix:
            shown = model.query_prefix.replace("\n", "\\n")  # the table writes the newline as \n
            assert f"`{shown}`" in readme, model.key
        assert f"{model.max_input_tokens:,}".replace(",", " ") in readme, model.key
