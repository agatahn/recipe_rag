"""The local MCP server (stdio): `search_recipes` and `get_recipe` over the measured V1 retrieval.

The agent gives structured constraints and a ranking text (D-05, D-16); the server runs the V1 steps
up to the reranker through `core.retrieval.retrieve` and returns data only (D-06). The heavy parts (database
pool, Titan encoder, local reranker) are built on the first call that needs them, under a lock, and a
failed build is not kept, so the next call tries again (D-22, A-09). Every expected failure becomes a
`ToolError`: the SDK hides the text of any other exception from the agent. Model calls are logged on
stderr with their step timings and never written to `llm_calls` (D-23).
"""

import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AfterValidator, BaseModel, Field

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.embeddings.titan import titan_encoder
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.parser import MAX_KEYWORDS, ParsedQuery
from recipes_rag.core.rerank import LocalCrossEncoderReranker, Reranker, check_local_reranker
from recipes_rag.core.retrieval import QueryEncoder, Retrieval, RetrievalDeps, RetrievalSwitches, retrieve
from recipes_rag.core.search import PostgresSearch, RecipeDoc, SearchBackend, SearchHit
from recipes_rag.core.topics import Topic, load_topics
from recipes_rag.db import connect_pool
from recipes_rag.dictionary import Dictionary, Diet, load_dictionary
from recipes_rag.errors import (
    ConfigError,
    CredentialsExpiredError,
    DatabaseError,
    EmptyRankingTextError,
    ModelCallError,
    RecipesRagError,
    RerankerError,
    RerankerUnavailableError,
    RerankerUnavailableReason,
)
from recipes_rag.variants.registry import VARIANTS

log = logging.getLogger(__name__)

NOTE = (
    "A diet tag means that no ingredient line was detected that violates the diet; it is not a "
    "guarantee. Ingredients listed in not_enforced were not filtered: check those recipes yourself, "
    "for example with get_recipe."
)
_V1 = VARIANTS["v1"]
V1_SWITCHES = RetrievalSwitches(embedding=_V1.embedding, filter=_V1.filter, fts=_V1.fts, rerank=_V1.rerank)

MAX_EXCLUDED_IDS = 100
MAX_LIMIT = 10
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1
SERVER_NAME = "recipes-rag"

DietName = Literal["vegan", "vegetarian", "gluten_free", "dairy_free", "nut_free"]
BigInt = Annotated[int, Field(ge=INT64_MIN, le=INT64_MAX)]


MAX_RANKING_TEXT = 500
MAX_KEYWORD_CHARS = 60
MAX_INGREDIENTS = 20
MAX_INGREDIENT_CHARS = 100


def _not_blank(text: str) -> str:
    if not text.strip():
        raise ValueError("must not be blank: describe the dish")
    return text.strip()


def _item_not_blank(text: str) -> str:
    if not text.strip():
        raise ValueError("must not be blank: give a non-empty value or drop the item")
    return text.strip()


RankingText = Annotated[str, Field(max_length=MAX_RANKING_TEXT), AfterValidator(_not_blank)]
Keyword = Annotated[str, Field(max_length=MAX_KEYWORD_CHARS), AfterValidator(_item_not_blank)]
Ingredient = Annotated[str, Field(max_length=MAX_INGREDIENT_CHARS), AfterValidator(_item_not_blank)]


class RecipeSummary(BaseModel):
    id: int
    title: str
    ingredients: list[str]


class RecipeDetail(BaseModel):
    id: int
    title: str
    ingredients: list[str]
    directions: list[str]


class SearchResponse(BaseModel):
    status: Literal["ok", "refused"]
    explanation: str | None = None
    results: list[RecipeSummary]
    not_enforced: list[str]
    note: str = NOTE


SEARCH_DESCRIPTION = f"""\
Search the recipe corpus with hard constraints and a ranking text, and get up to 10 ranked recipes
(id, title, raw ingredient lines). Use it to find recipes for a request; use get_recipe to read the
directions of one result. Nothing is generated: you write any summary.

Parameters:
- diets: hard filter, any of vegan, vegetarian, gluten_free, dairy_free, nut_free. Only when the request asks.
- require_ingredients: ingredients every recipe must contain, as short phrases ("ricotta"). Only what
  the request says the recipe must contain; do not invent a requirement from a dish name alone.
- exclude_ingredients: ingredients the recipe must not contain, as short phrases ("peanuts", "any nuts").
- ranking_text (required): the dish in positive wording only: dish type, cuisine, taste, technique,
  occasion and required ingredients. Never put diets or exclusions in it, and no words that introduce
  them ("without", "no", "free"). If nothing is left after removing them, the call fails: describe the dish.
- keywords: 1-8 concrete terms worth matching literally in a recipe (the dish type word, unusual
  ingredients and spices, technique, equipment); may be empty only when the request has no concrete
  word. No diets, no exclusions, no filler such as "quick", "easy" or "dish".
- exclude_ids: ids of recipes already shown, to leave out (at most {MAX_EXCLUDED_IDS});
  use it to ask for more.
- limit: how many recipes, 1-{MAX_LIMIT} (default {MAX_LIMIT}).

Constraints are never dropped: if no recipe satisfies them, or they contradict each other (vegan with
egg required), the status is "refused" with an explanation. If every match was already left out by
exclude_ids, the status is "ok" with no results.

{NOTE}

Example 1: "vegan curry" -> diets ["vegan"], ranking_text "curry", keywords ["curry"].
Example 2: "quick spicy Asian noodle dish, vegan, no peanuts" -> diets ["vegan"],
exclude_ingredients ["peanuts"], ranking_text "quick spicy Asian noodle dish", keywords ["noodles"].
Example 3: "lasagna that uses ricotta, without spinach" -> require_ingredients ["ricotta"],
exclude_ingredients ["spinach"], ranking_text "lasagna with ricotta", keywords ["lasagna", "ricotta"].
"""

GET_RECIPE_DESCRIPTION = """\
Read one recipe in full: id, title, raw ingredient lines and directions, in stored order, with no
tags. Use it with an id from search_recipes when you need to check a recipe's directions, for example
to see whether an ingredient listed in not_enforced is used, or to see how a dish is made.
"""


def _no_record(call: ModelCall) -> None:
    """The server writes no `llm_calls` rows (D-23)."""


_NEEDS_DOWNLOAD: frozenset[RerankerUnavailableReason] = frozenset({"not_cached", "revision_mismatch"})


def _hf_command(settings: Settings) -> str:
    revision = f" --revision {settings.reranker_revision}" if settings.reranker_revision else ""
    return f"uv run hf download {settings.reranker_model_id}{revision}"


def open_reranker(settings: Settings) -> Reranker:
    """The local reranker after its offline check; failures carry the fix, never another device."""
    try:
        check_local_reranker(settings)
    except RerankerUnavailableError as exc:
        text = str(exc)
        reason = exc.reason
        if reason in _NEEDS_DOWNLOAD:
            text = f"{text}. Download it once with: {_hf_command(settings)}"
        elif reason == "no_device":
            text = f"the reranker needs a CUDA GPU ({text}); no other device is used"
        raise RerankerUnavailableError(text, reason=exc.reason) from exc
    return LocalCrossEncoderReranker(settings, recorder=_no_record)


def open_search(settings: Settings) -> tuple[SearchBackend, Callable[[], None]]:
    pool = connect_pool(settings)
    return PostgresSearch(pool), pool.close


@dataclass(frozen=True)
class Factories:
    """How `Resources` builds its parts; tests replace them."""

    search: Callable[[Settings], tuple[SearchBackend, Callable[[], None]]] = open_search
    encoder: Callable[[Settings], QueryEncoder] = titan_encoder
    reranker: Callable[[Settings], Reranker] = open_reranker


class _LazyEncoders(Mapping[str, QueryEncoder]):
    """The Titan encoder, built only when `retrieve` reaches the embed step."""

    def __init__(self, resources: "Resources") -> None:
        self._resources = resources

    def __getitem__(self, key: str) -> QueryEncoder:
        if key != V1_SWITCHES.embedding.key:
            raise KeyError(key)
        return self._resources.encoder()

    def __iter__(self) -> Iterator[str]:
        return iter((V1_SWITCHES.embedding.key,))

    def __len__(self) -> int:
        return 1


class _LazySearch:
    """A `SearchBackend` that opens the database pool on its first method call."""

    def __init__(self, resources: "Resources") -> None:
        self._resources = resources

    def vector_top(self, model: Any, qvec: np.ndarray, k: int) -> list[SearchHit]:
        return self._resources.search().vector_top(model, qvec, k)

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        return self._resources.search().hybrid_search(**kwargs)

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return self._resources.search().fetch_texts(ids)


class _LazyReranker:
    """A `Reranker` that loads the model on its first `rerank` call."""

    def __init__(self, resources: "Resources") -> None:
        self._resources = resources

    def rerank(self, *args: Any, **kwargs: Any) -> Any:
        reranker = self._resources.reranker()
        with self._resources.rerank_lock:
            return reranker.rerank(*args, **kwargs)


class Resources:
    """The parts of a search, each built on first need under its own lock; a failed build keeps nothing.

    One lock per part, so a multi-second reranker load does not block `get_recipe` (the database part).
    """

    def __init__(self, settings: Settings, factories: Factories | None = None) -> None:
        self.settings = settings
        self._factories = factories or Factories()
        self._search_lock = threading.Lock()
        self._encoder_lock = threading.Lock()
        self._reranker_lock = threading.Lock()
        self._static_lock = threading.Lock()
        # One GPU model: parallel tool calls (worker threads) must not rerank at the same time.
        # Separate from the build lock, so get_recipe and builds never wait on a running rerank.
        self.rerank_lock = threading.Lock()
        self._search: SearchBackend | None = None
        self._encoder: QueryEncoder | None = None
        self._reranker: Reranker | None = None
        self._static: tuple[Dictionary, Mapping[str, Topic]] | None = None
        self._closers: list[Callable[[], None]] = []

    def search(self) -> SearchBackend:
        with self._search_lock:
            if self._search is None:
                backend, closer = self._factories.search(self.settings)
                self._search = backend
                self._closers.append(closer)
            return self._search

    def encoder(self) -> QueryEncoder:
        with self._encoder_lock:
            if self._encoder is None:
                try:
                    self._encoder = self._factories.encoder(self.settings)
                except ConfigError as exc:  # the Titan client needs an AWS profile or login
                    raise CredentialsExpiredError(str(exc)) from exc
            return self._encoder

    def reranker(self) -> Reranker:
        with self._reranker_lock:
            if self._reranker is None:
                self._reranker = self._factories.reranker(self.settings)
            return self._reranker

    def retrieval_deps(self) -> RetrievalDeps:
        """The deps for `retrieve`; the database, encoder and reranker are built when first used."""
        with self._static_lock:
            if self._static is None:
                self._static = (load_dictionary(), {t.name: t for t in load_topics()})
            dictionary, topics = self._static
        return RetrievalDeps(
            search=_LazySearch(self),
            encoders=_LazyEncoders(self),
            recorder=_no_record,
            settings=self.settings,
            dictionary=dictionary,
            topics=topics,
            reranker=_LazyReranker(self),
        )

    def close(self) -> None:
        with self._search_lock:
            closers, self._closers = self._closers, []
            self._search = None
        with self._encoder_lock:
            self._encoder = None
        with self._reranker_lock:
            self._reranker = None
        for closer in closers:
            closer()


def to_tool_error(exc: Exception) -> ToolError:
    """The one place where an expected failure becomes text the agent can show."""
    if isinstance(exc, DatabaseError | psycopg.OperationalError):
        return ToolError(f"the database is not reachable: {exc}. Start it with: docker compose up -d")
    if isinstance(exc, RerankerUnavailableError):
        return ToolError(str(exc))
    if isinstance(exc, CredentialsExpiredError):
        return ToolError(
            f"AWS credentials are missing or expired: {exc}. Set AWS_PROFILE in .env "
            "and run: aws login --profile <profile>"
        )
    if isinstance(exc, ConfigError):
        return ToolError(f"configuration error: {exc}")
    if isinstance(exc, EmptyRankingTextError):
        return ToolError(
            "ranking_text is empty once diets and excluded ingredients are removed: "
            "describe the dish in ranking_text (for example 'oat porridge with berries')"
        )
    if isinstance(exc, ModelCallError):
        return ToolError(f"embed failed: {exc}")
    if isinstance(exc, RerankerError):
        return ToolError(f"rerank failed: {exc}")
    if isinstance(exc, psycopg.Error):
        return ToolError(f"search failed: {exc}")
    return ToolError(str(exc))


def _response(retrieval: Retrieval, limit: int) -> SearchResponse:
    not_enforced = list(retrieval.not_enforced)
    if retrieval.refusal is not None:
        return SearchResponse(
            status="refused", explanation=retrieval.refusal_text, results=[], not_enforced=not_enforced
        )
    explanation = None
    if retrieval.all_left_out:
        explanation = "Every recipe that matches the constraints was left out by exclude_ids."
    results = [
        RecipeSummary(id=i, title=retrieval.docs[i].title, ingredients=list(retrieval.docs[i].ingredients))
        for i in retrieval.ids[:limit]
    ]
    return SearchResponse(status="ok", explanation=explanation, results=results, not_enforced=not_enforced)


def _log_timings(query_id: str, timings: Mapping[str, int], total_ms: int) -> None:
    log.info(
        "search %s: embed=%d ms search=%d ms rerank=%d ms total=%d ms",
        query_id,
        timings.get("embed", 0),
        timings.get("search", 0),
        timings.get("rerank", 0),
        total_ms,
    )


def run_search(
    resources: Resources, run_id: str, parsed: ParsedQuery, exclude_ids: Sequence[int], limit: int
) -> SearchResponse:
    query_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    timings: dict[str, int] = {}
    trace: dict[str, Any] = {"timings_ms": timings}
    try:
        retrieval = retrieve(
            parsed,
            parsed.search_text,
            resources.retrieval_deps(),
            V1_SWITCHES,
            trace,
            exclude_ids=tuple(exclude_ids),
            require_ranking_text=True,
            run_id=run_id,
            query_id=query_id,
            variant="mcp",
        )
    except (RecipesRagError, psycopg.Error) as exc:
        raise to_tool_error(exc) from exc
    except Exception:
        log.exception("search %s failed unexpectedly", query_id)
        raise
    _log_timings(query_id, timings, round((time.perf_counter() - started) * 1000))
    return _response(retrieval, limit)


def build_server(resources: Resources) -> MCPServer:
    server = MCPServer(SERVER_NAME)
    run_id = uuid.uuid4().hex[:12]

    @server.tool(name="search_recipes", description=SEARCH_DESCRIPTION)
    def search_recipes(
        ranking_text: RankingText,
        diets: Annotated[list[DietName], Field(default_factory=list)],
        require_ingredients: Annotated[
            list[Ingredient], Field(max_length=MAX_INGREDIENTS, default_factory=list)
        ],
        exclude_ingredients: Annotated[
            list[Ingredient], Field(max_length=MAX_INGREDIENTS, default_factory=list)
        ],
        keywords: Annotated[list[Keyword], Field(max_length=MAX_KEYWORDS, default_factory=list)],
        exclude_ids: Annotated[list[BigInt], Field(max_length=MAX_EXCLUDED_IDS, default_factory=list)],
        limit: Annotated[int, Field(ge=1, le=MAX_LIMIT)] = MAX_LIMIT,
    ) -> SearchResponse:
        parsed = ParsedQuery(
            topic=None,
            search_text=ranking_text,
            keywords=list(keywords),
            diets=[Diet(d) for d in diets],
            require_ingredients=list(require_ingredients),
            exclude_ingredients=list(exclude_ingredients),
        )
        return run_search(resources, run_id, parsed, exclude_ids, limit)

    @server.tool(name="get_recipe", description=GET_RECIPE_DESCRIPTION)
    def get_recipe(recipe_id: BigInt) -> RecipeDetail:
        try:
            docs = resources.search().fetch_texts([recipe_id])
        except (RecipesRagError, psycopg.Error) as exc:
            raise to_tool_error(exc) from exc
        except Exception:
            log.exception("get_recipe %d failed unexpectedly", recipe_id)
            raise
        recipe = docs.get(recipe_id)
        if recipe is None:
            raise ToolError(f"recipe {recipe_id} not found")
        return RecipeDetail(
            id=recipe.id,
            title=recipe.title,
            ingredients=list(recipe.ingredients),
            directions=list(recipe.directions),
        )

    return server


def main() -> None:
    try:
        resources = Resources(get_settings())
    except RecipesRagError as exc:
        log.error("cannot start the server: %s", exc)
        raise SystemExit(2) from exc
    server = build_server(resources)
    # the server's own init configures logging with a rich handler; this replaces it (stdout stays clean)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, force=True)
    try:
        server.run()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
