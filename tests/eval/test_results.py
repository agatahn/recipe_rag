"""The variant output contract (constitution IV): at most 10 distinct ids, status ok or refused."""

from __future__ import annotations

from typing import Any

import pytest

from recipes_rag.errors import ResultError
from recipes_rag.eval.results import VariantOutput, record_result


class NoConnection:
    """Validation must fail before any SQL is attempted."""

    def execute(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("no SQL expected")


def _record(**fields: object) -> None:
    payload = {"recipe_ids": [1, 2], "answer": "text", "status": "ok", **fields}
    record_result(NoConnection(), "run", "dev-feasible-01", "v0_titan", payload)  # pyright: ignore[reportArgumentType]


def test_too_many_ids_names_the_problem() -> None:
    with pytest.raises(ResultError, match=r"recipe_ids: 11 ids, at most 10"):
        _record(recipe_ids=list(range(11)))


def test_duplicate_id_names_the_problem() -> None:
    with pytest.raises(ResultError, match=r"recipe_ids: duplicate 123"):
        _record(recipe_ids=[123, 5, 123])


def test_unknown_status_names_the_problem() -> None:
    with pytest.raises(ResultError, match=r"status: 'failed'"):
        _record(status="failed")


def test_refused_output_without_ids_is_valid() -> None:
    output = VariantOutput(recipe_ids=[], answer="Vegan and egg contradict.", status="refused")
    assert output.recipe_ids == []


def test_ten_ids_are_valid() -> None:
    assert len(VariantOutput(recipe_ids=list(range(10)), answer="", status="ok").recipe_ids) == 10
