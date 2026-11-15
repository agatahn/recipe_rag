"""`recipes-search` (T019): one query through one variant, from the shell."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from recipes_rag.config import Settings, get_settings
from recipes_rag.core.answer import Answer
from recipes_rag.core.embeddings.models import EmbeddingModel
from recipes_rag.core.pipeline import PipelineDeps
from recipes_rag.core.search import RecipeDoc, SearchHit
from recipes_rag.variants.cli import main


class Search:
    def vector_top(self, model: EmbeddingModel, qvec: np.ndarray, k: int) -> list[SearchHit]:
        return [SearchHit(i, i, None, 0.9) for i in (5, 6, 7)][:k]

    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        raise NotImplementedError

    def fetch_texts(self, ids: Sequence[int]) -> dict[int, RecipeDoc]:
        return {i: RecipeDoc(i, f"Title {i}", ("a",), ("b",), "t") for i in ids}


class Encoder:
    def encode_query_with_tokens(self, query: str) -> tuple[np.ndarray, int | None]:
        return np.zeros(384, dtype=np.float32), None


class Answerer:
    def answer(self, query, recipes, *, run_id, query_id, variant) -> Answer:
        return Answer("Make the first one.", 0, 1)


def fake_build(settings: Settings, specs, **_kwargs) -> PipelineDeps:
    return PipelineDeps(
        search=Search(),
        encoders={"bge": Encoder(), "titan": Encoder(), "qwen": Encoder()},
        answerer=Answerer(),
        recorder=lambda call: None,
        settings=settings,
    )


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr("recipes_rag.variants.cli.get_settings", lambda: get_settings(env_file=None))


def test_prints_ids_titles_status_and_answer(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["vegan curry", "--variant", "v0_bge"], build=fake_build) == 0
    out = capsys.readouterr().out
    assert "Title 5" in out
    assert "Title 7" in out
    assert "ok" in out
    assert "Make the first one." in out


def test_json_prints_the_contract_and_the_trace(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["vegan curry", "--variant", "v0_bge", "--json"], build=fake_build) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output"] == {"recipe_ids": [5, 6, 7], "answer": "Make the first one.", "status": "ok"}
    assert payload["trace"]["variant"] == "v0_bge"
    assert "total" in payload["trace"]["timings_ms"]


def test_the_oracle_variant_is_refused_as_evaluation_input(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["q", "--variant", "v1_oracle"], build=fake_build)
    assert info.value.code == 2
    assert "evaluation" in capsys.readouterr().err.lower()


def test_unknown_variant_exits_2() -> None:
    with pytest.raises(SystemExit) as info:
        main(["q", "--variant", "v9"], build=fake_build)
    assert info.value.code == 2
