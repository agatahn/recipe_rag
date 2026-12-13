"""Lazy building, error mapping and input bounds of the MCP server (006-mcp-server, review regressions)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from psycopg import DatabaseError

from mcp_fakes import Rig, call_tool, list_tools, text_of
from recipes_rag.errors import ConfigError, RerankerUnavailableError
from recipes_rag.mcp_server import open_reranker, to_tool_error

CONTRADICTION = {"ranking_text": "omelette", "diets": ["vegan"], "require_ingredients": ["egg"]}


def _queue_all_failures(rig: Rig) -> None:
    rig.failures["search"].append(RuntimeError("no db"))
    rig.failures["reranker"].append(RerankerUnavailableError("no weights"))
    rig.failures["encoder"].append(ConfigError("no aws"))


def test_contradiction_builds_nothing() -> None:
    rig = Rig()
    _queue_all_failures(rig)
    result = rig.call("search_recipes", CONTRADICTION)
    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["status"] == "refused"
    assert all(not built for built in rig.built.values())


def test_empty_filter_needs_no_reranker() -> None:
    rig = Rig(ids=[])
    rig.failures["reranker"].append(RerankerUnavailableError("no weights"))
    result = rig.call("search_recipes", {"ranking_text": "soup", "diets": ["vegan"]})
    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["status"] == "refused"
    assert rig.built["reranker"] == []


def test_load_failed_with_cuda_text_gets_no_gpu_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(settings: object) -> None:
        raise RerankerUnavailableError("cannot load reranker x: CUDA out of memory", reason="load_failed")

    monkeypatch.setattr("recipes_rag.mcp_server.check_local_reranker", fail)
    with pytest.raises(RerankerUnavailableError) as info:
        open_reranker(Rig().settings)
    assert "needs a CUDA GPU" not in str(info.value)
    assert "CUDA out of memory" in str(info.value)


def test_no_device_gets_gpu_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(settings: object) -> None:
        raise RerankerUnavailableError("no gpu", reason="no_device")

    monkeypatch.setattr("recipes_rag.mcp_server.check_local_reranker", fail)
    with pytest.raises(RerankerUnavailableError, match="needs a CUDA GPU"):
        open_reranker(Rig().settings)


def test_encoder_config_error_gets_the_aws_login_hint() -> None:
    rig = Rig()
    rig.failures["encoder"].append(ConfigError("Bedrock model access denied"))
    result = rig.call("search_recipes", {"ranking_text": "soup"})
    assert result.is_error
    assert "aws login" in text_of(result)


def test_other_config_error_is_a_plain_configuration_error() -> None:
    text = str(to_tool_error(ConfigError("prompt file unreadable")))
    assert "configuration error" in text
    assert "aws login" not in text


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"ranking_text": "x" * 501}, "ranking_text"),
        ({"ranking_text": "soup", "keywords": ["k" * 61]}, "keywords"),
        ({"ranking_text": "soup", "require_ingredients": ["i"] * 21}, "require_ingredients"),
        ({"ranking_text": "soup", "exclude_ingredients": ["i" * 101]}, "exclude_ingredients"),
        ({"ranking_text": "soup", "exclude_ingredients": [""]}, "exclude_ingredients"),
    ],
)
def test_input_bounds(arguments: dict[str, object], field: str) -> None:
    rig = Rig()
    result = rig.call("search_recipes", arguments)
    assert result.is_error
    assert field in text_of(result)
    assert rig.built["search"] == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"ranking_text": "x" * 500},
        {"ranking_text": "soup", "require_ingredients": ["i" * 100] * 20},
        {"ranking_text": "soup", "keywords": ["k" * 60]},
    ],
)
def test_input_exact_bounds_are_accepted(arguments: dict[str, object]) -> None:
    result = Rig().call("search_recipes", arguments)
    assert not result.is_error


def test_failed_build_is_retried_on_the_next_call() -> None:
    rig = Rig()
    rig.failures["search"].append(DatabaseError("down"))
    assert rig.call("get_recipe", {"recipe_id": 1}).is_error
    assert not rig.call("get_recipe", {"recipe_id": 1}).is_error
    assert len(rig.built["search"]) == 2


def test_concurrent_first_calls_build_each_part_once() -> None:
    threads = 8
    rig = Rig()
    barrier = threading.Barrier(threads)

    def first_call() -> bool:
        barrier.wait(timeout=30)
        return call_tool(rig.server, "search_recipes", {"ranking_text": "soup"}).is_error

    with ThreadPoolExecutor(max_workers=threads) as pool:
        errors = list(pool.map(lambda _: first_call(), range(threads)))
    assert errors == [False] * threads
    assert len(rig.built["search"]) == len(rig.built["encoder"]) == len(rig.built["reranker"]) == 1


def test_schema_arrays_stay_plain() -> None:
    tool = next(t for t in list_tools(Rig().server) if t.name == "search_recipes")
    props = tool.input_schema["properties"]
    for name in ("require_ingredients", "exclude_ingredients", "keywords"):
        assert props[name]["type"] == "array"
        assert "anyOf" not in props[name]


@pytest.mark.parametrize("field", ["keywords", "require_ingredients", "exclude_ingredients"])
def test_blank_list_items_are_rejected(field: str) -> None:
    result = Rig().call("search_recipes", {"ranking_text": "soup", field: ["  "]})
    assert result.is_error
    assert "blank" in text_of(result)


def test_list_items_are_stripped() -> None:
    """An unknown phrase comes back in `not_enforced` as stripped, so the item reached the core stripped."""
    result = Rig().call("search_recipes", {"ranking_text": "soup", "exclude_ingredients": ["  zzqxberry "]})
    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["not_enforced"] == ["zzqxberry"]


def test_rerank_calls_are_serialised() -> None:
    state = {"now": 0, "max": 0}
    guard = threading.Lock()

    class SlowReranker:
        def rerank(self, *args, **kwargs):
            with guard:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.1)
            with guard:
                state["now"] -= 1

    rig = Rig()
    rig.reranker_factory = lambda _settings: SlowReranker()
    reranker = rig.resources.retrieval_deps().reranker
    assert reranker is not None
    meta = {"run_id": "r", "query_id": "q", "variant": "v1"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(reranker.rerank, "q", [], 1, **meta) for _ in range(2)]
        for future in futures:
            future.result(timeout=30)
    assert state["max"] == 1
