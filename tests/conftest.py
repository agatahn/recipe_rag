"""Shared fixtures: a real PostgreSQL + pgvector container for tests marked `integration`."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
import pytest
from pgvector.psycopg import register_vector

from recipes_rag.db import apply_schema

if TYPE_CHECKING:
    from testcontainers.community.postgres import PostgresContainer

COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yml"


def pgvector_image() -> str:
    """The image pinned in docker-compose.yml, so tests and the local database never drift apart."""
    match = re.search(r"^\s*image:\s*(\S+)\s*$", COMPOSE.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"no image in {COMPOSE}"
    return match.group(1)


@pytest.fixture(scope="session")
def pg_url() -> Iterator[str]:
    from testcontainers.community.postgres import PostgresContainer

    container: PostgresContainer = PostgresContainer(
        pgvector_image(), username="test", password="test", dbname="test", driver=None
    )
    try:
        container.start()
    except Exception as exc:  # docker missing or daemon down: skip, the default run never gets here
        pytest.skip(f"Docker is not available for integration tests: {exc}")
    try:
        url = container.get_connection_url()
        with psycopg.connect(url) as conn:
            apply_schema(conn)
        yield url
    finally:
        container.stop()


@pytest.fixture
def pg_conn(pg_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(pg_url) as conn:
        register_vector(conn)
        conn.execute("TRUNCATE recipes")
        conn.commit()
        yield conn
