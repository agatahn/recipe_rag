"""docker-compose.yml is the single source of the pinned database image; the test fixture reads it."""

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
