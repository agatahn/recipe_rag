"""The MCP server's two tools over an in-process client with fake parts (006 WP-02)."""

from __future__ import annotations

import inspect
import logging
import re
import sys
import types
from typing import Any

import psycopg
import pytest

from mcp_fakes import Rig, doc, list_tools, text_of
from recipes_rag import mcp_server
from recipes_rag.core.retrieval import RetrievalSwitches
from recipes_rag.dictionary import Diet
from recipes_rag.errors import (
    ConfigError,
    CredentialsExpiredError,
    DatabaseError,
    ModelCallError,
    RerankerError,
    RerankerUnavailableError,
)
from recipes_rag.mcp_server import NOTE, V1_SWITCHES, open_reranker
from recipes_rag.variants.registry import VARIANTS

DIETS = {"vegan", "vegetarian", "gluten_free", "dairy_free", "nut_free"}
PARAMETERS = (
    "diets",
    "require_ingredients",
    "exclude_ingredients",
    "ranking_text",
    "keywords",
    "exclude_ids",
    "limit",
)
HF_DOWNLOAD = "uv run hf download cross-encoder/ettin-reranker-150m-v1"


def porridge(**changes: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"diets": ["vegan"], "ranking_text": "oat porridge", "keywords": ["porridge"]}
    args.update(changes)
    return args


def structured(result: Any) -> dict[str, Any]:
    assert not result.is_error, text_of(result)
    assert result.structured_content is not None
    return result.structured_content


def ids_of(response: dict[str, Any]) -> list[int]:
    return [r["id"] for r in response["results"]]


def resolve(schema: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    if ref is None:
        return node
    return schema["$defs"][ref.rsplit("/", 1)[-1]]


def tools_by_name(rig: Rig) -> dict[str, Any]:
    return {t.name: t for t in list_tools(rig.server)}


def fake_torch(monkeypatch: pytest.MonkeyPatch, *, cuda: bool) -> None:
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(  # pyright: ignore[reportAttributeAccessIssue]
        is_available=lambda: cuda, get_device_name=lambda index=0: "Fake GPU"
    )
    monkeypatch.setitem(sys.modules, "torch", torch)


def no_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the reranker must not be loaded (nothing may be downloaded)")

    monkeypatch.setattr("recipes_rag.core.rerank.local.LocalCrossEncoderReranker.__init__", refuse)


# Flow 1: search_recipes


def test_search_returns_n_ranked_results() -> None:
    """AC-1.1: n results (default 10), each with id, title and raw ingredient lines, in the
    reranker's order, from a search filtered by the requested diets."""
    rig = Rig()
    response = structured(rig.call("search_recipes", porridge()))
    assert response["status"] == "ok"
    assert ids_of(response) == list(range(30, 20, -1))  # the fake reranker orders by descending id
    first = response["results"][0]
    assert first == {"id": 30, "title": "Recipe 30", "ingredients": list(doc(30).ingredients)}
    assert rig.search.hybrid_calls[0]["constraints"].diets == frozenset({Diet.VEGAN})
    assert ids_of(structured(rig.call("search_recipes", porridge(limit=4)))) == [30, 29, 28, 27]


def test_input_and_output_schema() -> None:
    """AC-1.2, AC-3.1 (in process): exactly two tools; the input and output schemas are as agreed;
    listing the tools builds no database pool, encoder or reranker."""
    rig = Rig()
    tools = tools_by_name(rig)
    assert set(tools) == {"search_recipes", "get_recipe"}
    assert rig.built == {"search": [], "encoder": [], "reranker": []}

    schema = tools["search_recipes"].input_schema
    props = schema["properties"]
    assert set(props) == set(PARAMETERS)
    assert set(schema["required"]) == {"ranking_text"}
    assert props["diets"]["type"] == "array"
    assert set(resolve(schema, props["diets"]["items"])["enum"]) == DIETS
    assert props["ranking_text"]["type"] == "string"
    assert props["keywords"]["type"] == "array"
    assert props["keywords"]["maxItems"] == 8
    assert props["keywords"].get("minItems", 0) == 0
    assert (props["limit"]["type"], props["limit"]["minimum"], props["limit"]["maximum"]) == (
        "integer",
        1,
        10,
    )
    assert props["limit"]["default"] == 10
    assert props["exclude_ids"]["type"] == "array"
    assert props["exclude_ids"]["items"]["type"] == "integer"

    output = tools["search_recipes"].output_schema
    assert set(output["properties"]) == {"status", "explanation", "results", "not_enforced", "note"}
    item = resolve(output, output["properties"]["results"]["items"])
    assert set(item["properties"]) == {"id", "title", "ingredients"}


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        (porridge(diets=["keto"]), "diets"),
        (porridge(limit=0), "limit"),
        (porridge(limit=11), "limit"),
        (porridge(keywords=[f"k{i}" for i in range(9)]), "keywords"),
        (porridge(exclude_ids=["a"]), "exclude_ids"),
        (porridge(exclude_ids=[1.5]), "exclude_ids"),
        ({"diets": ["vegan"]}, "ranking_text"),
        (porridge(ranking_text="   "), "ranking_text"),
    ],
)
def test_invalid_fields_rejected(arguments: dict[str, Any], field: str) -> None:
    """AC-1.3: an invalid field is an error naming it, and no search runs."""
    rig = Rig()
    result = rig.call("search_recipes", arguments)
    assert result.is_error
    assert field in text_of(result)
    assert rig.search.hybrid_calls == []
    assert rig.encoder.seen == []


def test_contradiction_refused_without_bedrock() -> None:
    """AC-1.4: a contradiction is refused with core's explanation and no results; the encoder is
    never built or called, so it is refused even when AWS credentials would fail."""
    rig = Rig()
    rig.failures["encoder"].append(ConfigError("AWS profile 'x' not found"))
    vegan_egg = structured(
        rig.call("search_recipes", porridge(ranking_text="omelette", require_ingredients=["eggs"]))
    )
    assert vegan_egg["status"] == "refused"
    assert "vegan excludes egg" in vegan_egg["explanation"]
    assert vegan_egg["results"] == []
    covered = structured(
        rig.call(
            "search_recipes",
            porridge(diets=[], require_ingredients=["butter"], exclude_ingredients=["butter"]),
        )
    )
    assert covered["status"] == "refused"
    assert covered["explanation"]
    assert rig.built["encoder"] == []
    assert rig.encoder.seen == []
    assert rig.search.hybrid_calls == []


def test_empty_filter_refused() -> None:
    """AC-1.5: constraints no recipe satisfies are refused with the empty-filter explanation; the
    search runs once, with every constraint kept."""
    rig = Rig(ids=[])
    response = structured(rig.call("search_recipes", porridge(exclude_ingredients=["peanuts"])))
    assert response["status"] == "refused"
    assert response["explanation"]
    assert response["results"] == []
    (only,) = rig.search.hybrid_calls
    assert only["constraints"].diets == frozenset({Diet.VEGAN})
    assert only["constraints"].exclude


def test_not_enforced_always_present() -> None:
    """AC-1.6: unmapped phrases and phrases with alternatives are searched and listed as not
    enforced; mapped phrases are not; the list is present and empty when nothing applies."""
    rig = Rig()
    response = structured(
        rig.call(
            "search_recipes",
            porridge(
                require_ingredients=["zzqxberry"], exclude_ingredients=["butter or margarine", "peanuts"]
            ),
        )
    )
    assert response["status"] == "ok"
    assert set(response["not_enforced"]) == {"zzqxberry", "butter or margarine"}
    assert structured(rig.call("search_recipes", porridge()))["not_enforced"] == []


def test_note_on_every_response() -> None:
    """AC-1.7: ok and refused responses carry the same fixed note: a diet tag is not a guarantee,
    and the not-enforced ingredients were not filtered."""
    assert "guarantee" in NOTE
    assert "not_enforced" in NOTE
    ok = structured(Rig().call("search_recipes", porridge()))
    refused = structured(Rig(ids=[]).call("search_recipes", porridge()))
    assert ok["note"] == refused["note"] == NOTE


def test_excluded_ids_absent() -> None:
    """AC-1.8: ids left out never come back, and n is still reached when enough recipes pass."""
    rig = Rig()
    response = structured(rig.call("search_recipes", porridge(exclude_ids=[30, 29, 28])))
    assert not set(ids_of(response)) & {30, 29, 28}
    assert len(response["results"]) == 10
    assert tuple(rig.search.hybrid_calls[0]["exclude_ids"]) == (30, 29, 28)


def test_exclude_ids_bounds_and_unknown_ids() -> None:
    """AC-1.9: unknown, duplicated and negative ids are ignored; more than 100 ids is an error
    naming the field."""
    rig = Rig()
    response = structured(rig.call("search_recipes", porridge(exclude_ids=[-5, 10**12, 25, 25])))
    assert response["status"] == "ok"
    assert len(response["results"]) == 10
    assert 25 not in ids_of(response)
    too_many = rig.call("search_recipes", porridge(exclude_ids=list(range(1, 102))))
    assert too_many.is_error
    assert "exclude_ids" in text_of(too_many)


def test_ranking_text_stripped() -> None:
    """AC-1.10: diet names and excluded ingredients never reach the embedding, the full-text
    channel or the reranker."""
    rig = Rig()
    structured(
        rig.call(
            "search_recipes",
            porridge(
                ranking_text="vegan pancakes without peanuts",
                keywords=["pancakes", "peanuts", "vegan"],
                exclude_ingredients=["peanuts"],
            ),
        )
    )
    assert rig.encoder.seen == ["pancakes"]
    assert rig.search.hybrid_calls[0]["keywords_query"] == '"pancakes"'
    assert rig.reranker.calls[0][0] == "pancakes"


def test_fewer_results_and_all_left_out() -> None:
    """AC-1.11: fewer than n matches are all returned with status ok; when every match is left out
    by id the response is ok, empty, and says so (not an empty-filter refusal)."""
    rig = Rig(ids=[1, 2, 3])
    few = structured(rig.call("search_recipes", porridge()))
    assert (few["status"], ids_of(few)) == ("ok", [3, 2, 1])
    left_out = structured(rig.call("search_recipes", porridge(exclude_ids=[1, 2, 3])))
    assert (left_out["status"], left_out["results"]) == ("ok", [])
    assert re.search(r"(?i)left out", left_out["explanation"])


def test_empty_ranking_text_error() -> None:
    """AC-1.12: a ranking text that is empty after stripping is an error asking for a description of
    the dish; no embedding, no search, no fallback."""
    rig = Rig()
    result = rig.call("search_recipes", porridge(ranking_text="vegan", keywords=[]))
    assert result.is_error
    assert re.search(r"(?i)describ", text_of(result))
    assert rig.encoder.seen == []
    assert rig.search.hybrid_calls == []


def test_keywordless_search_ok() -> None:
    """AC-1.13: without keywords, or with keywords all stripped, the full-text query is empty and the
    search still returns ok."""
    rig = Rig()
    for keywords in ([], ["vegan"]):
        response = structured(rig.call("search_recipes", porridge(keywords=keywords)))
        assert response["status"] == "ok"
        assert len(response["results"]) == 10
        assert rig.search.hybrid_calls[-1]["keywords_query"] == ""


def test_one_bedrock_call_no_parser_or_answer() -> None:
    """AC-1.14: a search makes exactly one Titan call; the server has no parser or answer step."""
    rig = Rig()
    structured(rig.call("search_recipes", porridge()))
    assert len(rig.encoder.seen) == 1
    source = inspect.getsource(mcp_server)
    for name in ("BedrockQueryParser", "QueryParser", "BedrockAnswerer", "Answerer", "run_query"):
        assert name not in source


def test_retrieval_settings_equal_v1() -> None:
    """AC-1.15: the server runs with the `v1` switches and passes the same settings to the search
    and the reranker as the variants do."""
    v1 = VARIANTS["v1"]
    assert RetrievalSwitches(embedding=v1.embedding, filter=v1.filter, fts=v1.fts, rerank=v1.rerank) == (
        V1_SWITCHES
    )
    rig = Rig()
    structured(rig.call("search_recipes", porridge()))
    settings = rig.settings
    assert rig.resources.retrieval_deps().settings is settings
    assert rig.built["reranker"] == [settings]
    call = rig.search.hybrid_calls[0]
    assert (call["model"], call["use_fts"]) == (v1.embedding, v1.fts)
    assert (call["depth"], call["rrf_k"], call["fused"]) == (
        settings.channel_depth,
        settings.rrf_k,
        settings.fused_depth,
    )
    assert rig.reranker.calls[0][2] == settings.final_k
    assert mcp_server.Factories().reranker is open_reranker  # the real reranker reads these settings


def test_tool_descriptions_content() -> None:
    """AC-1.16: the search description names every parameter, gives the rules for `ranking_text`
    and `keywords`, carries the note, and has at least two examples; `get_recipe` says when to use
    it."""
    tools = tools_by_name(Rig())
    search = tools["search_recipes"].description
    for name in PARAMETERS:
        assert name in search
    assert NOTE in search
    assert re.search(r"(?i)without|do not|never", search)  # what stays out of the ranking text
    assert re.search(r"1\s*(?:\u2013|-|to)\s*8", search)  # 1 to 8 keywords, with a dash or in words
    assert len(re.findall(r"(?i)example", search)) >= 2
    assert "directions" in tools["get_recipe"].description


# Flow 2: get_recipe


def test_get_recipe_full_text() -> None:
    """AC-2.1: an existing id returns id, title, ingredient lines and directions in stored order,
    and no tags; only the database is needed."""
    rig = Rig()
    detail = structured(rig.call("get_recipe", {"recipe_id": 5}))
    recipe = doc(5)
    assert detail == {
        "id": 5,
        "title": recipe.title,
        "ingredients": list(recipe.ingredients),
        "directions": list(recipe.directions),
    }
    output = tools_by_name(rig)["get_recipe"].output_schema
    assert set(output["properties"]) == {"id", "title", "ingredients", "directions"}
    assert (rig.built["encoder"], rig.built["reranker"]) == ([], [])


def test_get_recipe_unknown_id_error() -> None:
    """AC-2.2: an id that is not in `recipes` is an error naming the id."""
    result = Rig().call("get_recipe", {"recipe_id": 999})
    assert result.is_error
    assert "999" in text_of(result)


# Flow 3: errors, refusals, retry, logging


def test_database_down_error() -> None:
    """AC-3.2: an unreachable database is an error that names `docker compose up -d`, both when the
    pool cannot be opened and when a query fails to connect."""
    rig = Rig()
    rig.failures["search"].append(DatabaseError("cannot connect to 127.0.0.1:5432: connection refused"))
    result = rig.call("get_recipe", {"recipe_id": 5})
    assert result.is_error
    assert "docker compose up -d" in text_of(result)

    rig = Rig()
    rig.search.fail_with = psycopg.OperationalError("server closed the connection")
    result = rig.call("search_recipes", porridge())
    assert result.is_error
    assert "docker compose up -d" in text_of(result)


def test_weights_missing_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-3.3: Ettin weights missing from the cache are an error with the `hf download` command;
    nothing is downloaded or loaded."""
    fake_torch(monkeypatch, cuda=True)
    monkeypatch.setattr("recipes_rag.core.rerank.local.cached_revision", lambda model_id, revision=None: None)
    no_model_load(monkeypatch)
    rig = Rig()
    rig.reranker_factory = open_reranker
    result = rig.call("search_recipes", porridge())
    assert result.is_error
    assert HF_DOWNLOAD in text_of(result)


def test_no_cuda_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-3.4: without a CUDA device the error says the reranker needs a GPU; no other device is
    tried."""
    fake_torch(monkeypatch, cuda=False)
    monkeypatch.setattr(
        "recipes_rag.core.rerank.local.cached_revision", lambda model_id, revision=None: "abc"
    )
    no_model_load(monkeypatch)
    rig = Rig()
    rig.reranker_factory = open_reranker
    for _ in range(2):  # the second call is refused the same way: no fallback was kept
        result = rig.call("search_recipes", porridge())
        assert result.is_error
        text = text_of(result)
        assert re.search(r"(?i)reranker.*GPU", text)
        assert HF_DOWNLOAD not in text


@pytest.mark.parametrize(
    ("break_it", "expected"),
    [
        (lambda rig: rig.failures["encoder"].append(ConfigError("AWS profile 'x' not found")), ()),
        (
            lambda rig: setattr(rig.encoder, "fail_with", CredentialsExpiredError("titan: ExpiredToken")),
            (),
        ),
        (
            lambda rig: setattr(rig.encoder, "fail_with", ModelCallError("titan throttled after retries")),
            ("embed", "throttled after retries"),
        ),
        (
            lambda rig: setattr(rig.search, "fail_with", psycopg.ProgrammingError("syntax error at or near")),
            ("search", "syntax error at or near"),
        ),
        (
            lambda rig: setattr(rig.reranker, "fail_with", RerankerError("rerank timed out")),
            ("rerank", "rerank timed out"),
        ),
    ],
    ids=["no-profile", "expired", "embed", "search", "rerank"],
)
def test_credentials_and_step_errors(break_it: Any, expected: tuple[str, ...]) -> None:
    """AC-3.5: missing or expired credentials name `AWS_PROFILE` and `aws login`; any other failure
    names the failed step and its reason."""
    rig = Rig()
    break_it(rig)
    result = rig.call("search_recipes", porridge())
    assert result.is_error
    text = text_of(result)
    if not expected:
        assert "AWS_PROFILE" in text
        assert "aws login" in text
    for part in expected:
        assert part.lower() in text.lower()


def test_refusals_are_results() -> None:
    """AC-3.6: refusals and an all-left-out result are normal results, not errors."""
    contradiction = Rig().call(
        "search_recipes", porridge(ranking_text="omelette", require_ingredients=["eggs"])
    )
    empty = Rig(ids=[]).call("search_recipes", porridge())
    left_out = Rig(ids=[1]).call("search_recipes", porridge(exclude_ids=[1]))
    for result in (contradiction, empty, left_out):
        assert not result.is_error
        assert result.structured_content is not None


def test_retry_after_fix() -> None:
    """AC-3.7: after a failed build (database down, weights missing) the next call builds again and
    succeeds, without a server restart."""
    rig = Rig()
    rig.failures["search"].append(DatabaseError("cannot connect to 127.0.0.1:5432"))
    rig.failures["reranker"].append(
        RerankerUnavailableError("reranker cross-encoder/ettin-reranker-150m-v1 is not in the local cache")
    )
    assert rig.call("search_recipes", porridge()).is_error  # database down
    assert rig.call("search_recipes", porridge()).is_error  # database up, weights missing
    response = structured(rig.call("search_recipes", porridge()))
    assert response["status"] == "ok"
    assert len(rig.built["search"]) == 2
    assert len(rig.built["reranker"]) == 2


def test_no_llm_calls_and_timings_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """AC-3.8: a server search writes no `llm_calls` row; its step timings are logged."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the server must not write llm_calls")

    monkeypatch.setattr("recipes_rag.core.llm_calls.record_call", refuse)
    caplog.set_level(logging.INFO, logger="recipes_rag.mcp_server")
    structured(Rig().call("search_recipes", porridge()))
    lines = [r.getMessage() for r in caplog.records if r.name == "recipes_rag.mcp_server"]
    assert any(all(step in line for step in ("embed", "search", "rerank", "total")) for line in lines)
