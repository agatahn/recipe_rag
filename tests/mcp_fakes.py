"""Fakes for the MCP server tests (006 WP-02): search, encoder, reranker and factories that can fail.

The server's `Resources` builds its database search, Titan encoder and reranker through
`Factories`; these fakes stand in for them so the tool tests run offline. The SQL and the
stripping behind them are covered by the WP-01 tests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from mcp import Client
from mcp.types import CallToolResult
from recipes_rag.mcp_server import Factories, Resources, build_server

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.rerank import RerankOutcome, RerankResult
from recipes_rag.core.search import RecipeDoc, SearchHit


def doc(recipe_id: int) -> RecipeDoc:
    ingredients = (f"{recipe_id} cups oats", "1 cup soy milk")
    directions = ("Mix everything.", "Cook for 5 minutes.")
    title = f"Recipe {recipe_id}"
    return RecipeDoc(recipe_id, title, ingredients, directions, f"{title}\n\n" + "\n".join(ingredients))


class FakeSearch:
    """The search backend over fixed ids; honours `exclude_ids` as the SQL does."""

    def __init__(self, ids: Sequence[int]) -> None:
        self.ids = list(ids)
        self.hybrid_calls: list[dict[str, Any]] = []
        self.fetched: list[list[int]] = []
        self.fail_with: BaseException | None = None

    def vector_top(self, model: Any, qvec: np.ndarray, k: int) -> list[SearchHit]:
        raise AssertionError("the server never runs the V0 search")

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        self.hybrid_calls.append(kwargs)
        if self.fail_with is not None:
            raise self.fail_with
        skipped = set(kwargs.get("exclude_ids", ()))
        kept = [i for i in self.ids if i not in skipped][: kwargs["fused"]]
        return [SearchHit(i, rank, None, 1 / (60 + rank)) for rank, i in enumerate(kept, 1)]

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        self.fetched.append(list(ids))
        if self.fail_with is not None:
            raise self.fail_with
        return {i: doc(i) for i in ids if i in self.ids}


class FakeEncoder:
    """Counts Titan calls; the only Bedrock call a server search may make."""

    def __init__(self) -> None:
        self.seen: list[str] = []
        self.fail_with: BaseException | None = None

    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        self.seen.append(query)
        if self.fail_with is not None:
            raise self.fail_with
        return np.zeros(1024, dtype=np.float32), 4


class FakeReranker:
    """Orders by descending id, so the reranked order differs visibly from the fused one."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[int], int]] = []
        self.fail_with: BaseException | None = None

    def rerank(self, query, docs, top_n, *, run_id, query_id, variant) -> RerankOutcome:
        self.calls.append((query, [i for i, _ in docs], top_n))
        if self.fail_with is not None:
            raise self.fail_with
        ranked = sorted(docs, key=lambda d: -d[0])
        results = tuple(RerankResult(i, 1 - n / 100) for n, (i, _) in enumerate(ranked[:top_n]))
        return RerankOutcome(results=results, truncated=0)


class Rig:
    """Fake parts, factories that hand them out (or raise a queued error first), and a server."""

    def __init__(self, ids: Sequence[int] = tuple(range(1, 31)), settings: Settings | None = None) -> None:
        self.settings = settings or get_settings(env_file=None)
        self.search = FakeSearch(ids)
        self.encoder = FakeEncoder()
        self.reranker = FakeReranker()
        self.built: dict[str, list[Settings]] = {"search": [], "encoder": [], "reranker": []}
        self.closed = 0
        self.failures: dict[str, list[BaseException]] = {"search": [], "encoder": [], "reranker": []}
        self.reranker_factory: Callable[[Settings], Any] | None = None
        self.resources = Resources(self.settings, Factories(self._search, self._encoder, self._reranker))
        self.server = build_server(self.resources)

    def _take(self, part: str, settings: Settings) -> None:
        self.built[part].append(settings)
        if self.failures[part]:
            raise self.failures[part].pop(0)

    def _close(self) -> None:
        self.closed += 1

    def _search(self, settings: Settings) -> tuple[FakeSearch, Callable[[], None]]:
        self._take("search", settings)
        return self.search, self._close

    def _encoder(self, settings: Settings) -> FakeEncoder:
        self._take("encoder", settings)
        return self.encoder

    def _reranker(self, settings: Settings) -> Any:
        if self.reranker_factory is not None:
            self.built["reranker"].append(settings)
            return self.reranker_factory(settings)
        self._take("reranker", settings)
        return self.reranker

    def call(self, tool: str, arguments: dict[str, Any]) -> CallToolResult:
        return call_tool(self.server, tool, arguments)


def call_tool(server: Any, tool: str, arguments: dict[str, Any]) -> CallToolResult:
    async def run() -> CallToolResult:
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def list_tools(server: Any) -> list[Any]:
    async def run() -> list[Any]:
        async with Client(server) as client:
            return list((await client.list_tools()).tools)

    return asyncio.run(run())


def text_of(result: CallToolResult) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)
