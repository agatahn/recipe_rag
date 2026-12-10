"""The server as a stdio subprocess (006 WP-02, AC-3.1): it starts without its prerequisites."""

from __future__ import annotations

import asyncio
import logging
import os
import sys

import pytest
from mcp import Client, StdioServerParameters

from mcp_fakes import text_of

UNREACHABLE = "postgresql://recipes:recipes@127.0.0.1:1/recipes"


def test_stdio_lists_two_tools_with_clean_stdout(caplog: pytest.LogCaptureFixture) -> None:
    """AC-3.1: with no database (and nothing else loaded), the server process lists exactly two
    tools, answers a call that needs the database with an error, keeps running, and writes only
    JSON-RPC messages to stdout."""
    env = {**os.environ, "RECIPES_RAG_DATABASE_URL": UNREACHABLE}
    params = StdioServerParameters(command=sys.executable, args=["-m", "recipes_rag.mcp_server"], env=env)
    caplog.set_level(logging.DEBUG, logger="mcp")

    async def session() -> tuple[set[str], bool, str, set[str]]:
        async with Client(params, read_timeout_seconds=60) as client:
            first = {t.name for t in (await client.list_tools()).tools}
            failed = await client.call_tool("get_recipe", {"recipe_id": 1})
            again = {t.name for t in (await client.list_tools()).tools}
            return first, bool(failed.is_error), text_of(failed), again

    first, is_error, text, again = asyncio.run(session())
    assert first == again == {"search_recipes", "get_recipe"}
    assert is_error
    assert "docker compose up -d" in text
    unparsed = [r for r in caplog.records if "Failed to parse JSONRPC" in r.getMessage()]
    assert unparsed == []
