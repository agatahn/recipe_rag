"""Database access: schema application and a connection pool that understands pgvector types.

Order matters: `register_vector` needs the `vector` extension, so apply the schema on a plain
connection (`connect` + `apply_schema`) before opening the pool.
"""

from __future__ import annotations

import logging
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool, PoolTimeout

from recipes_rag.config import Settings
from recipes_rag.errors import DatabaseError

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
CONNECT_TIMEOUT_S = 10
POOL_TIMEOUT_S = 15

log = logging.getLogger(__name__)


def describe(url: str) -> str:
    """`host:port/dbname` for messages; never includes the password."""
    info = conninfo_to_dict(url)
    return f"{info.get('host', 'localhost')}:{info.get('port', 5432)}/{info.get('dbname', '')}"


def connect(settings: Settings) -> psycopg.Connection:
    try:
        return psycopg.connect(settings.database_url, connect_timeout=CONNECT_TIMEOUT_S)
    except psycopg.OperationalError as exc:
        raise DatabaseError(f"cannot connect to {describe(settings.database_url)}: {exc}") from exc


def apply_schema(conn: psycopg.Connection, path: Path = SCHEMA_PATH) -> None:
    """Run the idempotent schema file in one transaction."""
    try:
        script = path.read_bytes()
    except OSError as exc:
        raise DatabaseError(f"cannot read schema {path}: {exc}") from exc
    try:
        with conn.transaction():
            conn.execute(script)
    except psycopg.Error as exc:
        raise DatabaseError(f"cannot apply schema {path}: {exc}") from exc
    log.info("Schema applied: %s", path.name)


def connect_pool(
    settings: Settings, *, min_size: int = 1, max_size: int = 4
) -> ConnectionPool[psycopg.Connection]:
    """Open a pool whose connections have pgvector types registered; the schema must exist."""
    pool = ConnectionPool(
        settings.database_url,
        connection_class=psycopg.Connection,
        min_size=min_size,
        max_size=max_size,
        kwargs={"connect_timeout": CONNECT_TIMEOUT_S},
        configure=register_vector,
        open=False,
    )
    try:
        pool.open(wait=True, timeout=POOL_TIMEOUT_S)
    except (PoolTimeout, psycopg.OperationalError) as exc:
        pool.close()
        raise DatabaseError(f"cannot connect to {describe(settings.database_url)}: {exc}") from exc
    return pool
