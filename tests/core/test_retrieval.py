"""The shared V1 retrieval (006 WP-01): what the MCP server relies on beyond today's `run_query`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from pipeline_fakes import Encoder, Reranker, Search

from recipes_rag.config import get_settings
from recipes_rag.core.embeddings.models import TITAN
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import QueryEncoder
from recipes_rag.core.retrieval import Retrieval, RetrievalDeps, RetrievalSwitches, retrieve
from recipes_rag.core.search import SearchHit
from recipes_rag.core.topics import load_topics
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.errors import ConfigError, EmptyRankingTextError

SWITCHES = RetrievalSwitches(embedding=TITAN, filter=True, fts=True, rerank=True)


class ExcludingSearch(Search):
    """A search fake that honours `exclude_ids`, as the SQL does."""

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        self.order.append("search")
        self.hybrid_calls.append(kwargs)
        skipped = set(kwargs.get("exclude_ids", ()))
        kept = [i for i in self.ids if i not in skipped][: kwargs["fused"]]
        return [SearchHit(i, rank, None, 1 / (60 + rank)) for rank, i in enumerate(kept, 1)]


class ExplodingEncoders(Mapping[str, QueryEncoder]):
    def __getitem__(self, key: str) -> QueryEncoder:
        raise ConfigError("no AWS credentials resolve")

    def __iter__(self) -> Iterator[str]:
        return iter(["titan"])

    def __len__(self) -> int:
        return 1


class Setup:
    def __init__(self, dictionary: Dictionary, ids: Sequence[int]) -> None:
        self.encoder = Encoder()
        self.search = ExcludingSearch(ids)
        self.reranker = Reranker()
        self.calls: list[ModelCall] = []
        self.deps = RetrievalDeps(
            search=self.search,
            encoders={"titan": self.encoder},
            recorder=self.calls.append,
            settings=get_settings(env_file=None),
            dictionary=dictionary,
            topics={t.name: t for t in load_topics()},
            reranker=self.reranker,
        )
        self.trace: dict[str, Any] = {"variant": "mcp", "timings_ms": {}}

    def run(self, parsed: ParsedQuery, **kwargs: Any) -> Retrieval:
        args: dict[str, Any] = {
            "require_ranking_text": True,
            "run_id": "r",
            "query_id": "q",
            "variant": "mcp",
        }
        args.update(kwargs)
        return retrieve(parsed, parsed.search_text, self.deps, SWITCHES, self.trace, **args)


VEGAN_PANCAKES = ParsedQuery(
    search_text="vegan pancakes without peanuts",
    keywords=["pancakes", "peanuts"],
    diets=[Diet.VEGAN],
    exclude_ingredients=["peanuts"],
)


@pytest.fixture
def setup(dictionary: Dictionary) -> Setup:
    return Setup(dictionary, list(range(1, 31)))


def test_exclude_ids_passed_only_when_given(setup: Setup) -> None:
    """AC-1.8: the exclusion reaches the search only when ids are given, so variant calls stay as
    they were; excluded ids never come back and n is still reached."""
    setup.run(VEGAN_PANCAKES)
    assert "exclude_ids" not in setup.search.hybrid_calls[0]
    outcome = setup.run(VEGAN_PANCAKES, exclude_ids=(1, 2, 3))
    assert tuple(setup.search.hybrid_calls[1]["exclude_ids"]) == (1, 2, 3)
    assert not set(outcome.ids) & {1, 2, 3}
    assert len(outcome.ids) == 10


def test_all_left_out_is_ok_not_refusal(dictionary: Dictionary) -> None:
    """AC-1.11: when the filter admits recipes but every one is left out by id, the outcome is
    "all left out", not a refusal; the re-check is cheap and adds no candidates."""
    setup = Setup(dictionary, [1, 2, 3])
    outcome = setup.run(VEGAN_PANCAKES, exclude_ids=(1, 2, 3))
    assert outcome.refusal is None
    assert outcome.all_left_out is True
    assert outcome.ids == ()
    _first, second = setup.search.hybrid_calls
    assert "exclude_ids" not in second
    assert (second["depth"], second["fused"], second["keywords_query"]) == (10, 10, "")
    assert setup.trace["candidates"] == ()
    assert setup.reranker.calls == []


def test_empty_filter_still_refused_with_exclusion(dictionary: Dictionary) -> None:
    """AC-1.5, AC-1.11: a filter that admits nothing is the empty-filter refusal even with ids left out."""
    setup = Setup(dictionary, [])
    outcome = setup.run(VEGAN_PANCAKES, exclude_ids=(1,))
    assert outcome.refusal == "empty_filter"
    assert outcome.refusal_text
    assert outcome.all_left_out is False
    assert outcome.ids == ()


def test_empty_ranking_text_raises_before_embedding(setup: Setup) -> None:
    """AC-1.12: a ranking text that is empty after stripping is rejected before any embedding, with
    no fallback to a topic or other text."""
    parsed = ParsedQuery(topic="soup", search_text="vegan", diets=[Diet.VEGAN])
    with pytest.raises(EmptyRankingTextError):
        setup.run(parsed)
    assert setup.encoder.seen == []
    assert setup.search.hybrid_calls == []


def test_unmapped_phrases_reported_not_enforced(setup: Setup) -> None:
    """AC-1.6: phrases with no dictionary entry, and phrases with alternatives, are reported as not
    enforced; mapped phrases are not."""
    parsed = ParsedQuery(
        search_text="breakfast porridge",
        keywords=["porridge"],
        require_ingredients=["zzqxberry"],
        exclude_ingredients=["butter or margarine", "peanuts"],
    )
    outcome = setup.run(parsed)
    assert set(outcome.not_enforced) == {"zzqxberry", "butter or margarine"}


def test_keywordless_search_skips_fts(setup: Setup) -> None:
    """AC-1.13: no keywords, or keywords all removed by stripping, leave the full-text query empty
    (the SQL then skips that channel) and the search still succeeds."""
    for keywords in ([], ["vegan", "peanuts"]):
        parsed = VEGAN_PANCAKES.model_copy(update={"keywords": keywords})
        outcome = setup.run(parsed)
        assert setup.search.hybrid_calls[-1]["keywords_query"] == ""
        assert outcome.refusal is None
        assert len(outcome.ids) == 10


def test_ranking_inputs_stripped(setup: Setup) -> None:
    """AC-1.10: diet names and excluded ingredients never reach the embedding, the full-text channel
    or the reranker."""
    setup.run(VEGAN_PANCAKES)
    assert setup.encoder.seen == ["pancakes"]
    assert setup.search.hybrid_calls[0]["keywords_query"] == '"pancakes"'
    assert setup.reranker.calls[0][0] == "pancakes"


def test_contradiction_does_not_build_encoder(dictionary: Dictionary) -> None:
    """AC-1.4: a contradiction is refused before the encoder is looked up, so missing AWS
    credentials cannot turn a refusal into an error."""
    setup = Setup(dictionary, [1, 2])
    deps = RetrievalDeps(**{**setup.deps.__dict__, "encoders": ExplodingEncoders()})
    parsed = ParsedQuery(search_text="omelette", diets=[Diet.VEGAN], require_ingredients=["eggs"])
    outcome = retrieve(
        parsed,
        "omelette",
        deps,
        SWITCHES,
        setup.trace,
        require_ranking_text=True,
        run_id="r",
        query_id="q",
        variant="mcp",
    )
    assert outcome.refusal == "contradiction"
    assert outcome.refusal_text is not None
    assert "vegan excludes egg" in outcome.refusal_text
    assert setup.search.hybrid_calls == []


def test_ranked_ids_come_with_their_docs(setup: Setup) -> None:
    """AC-1.1: the outcome carries the reranked ids in order with the fetched recipe text."""
    outcome = setup.run(VEGAN_PANCAKES)
    assert list(outcome.ids) == list(range(1, 11))
    assert set(outcome.docs) >= set(outcome.ids)
    assert [c.step for c in setup.calls] == ["embed"]  # one embedding record, through the recorder
