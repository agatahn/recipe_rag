"""System output types (T014): the variant contract, the trace and the pipeline result."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from recipes_rag.core.pipeline import PipelineResult, Trace, VariantOutput

TIMING_KEYS = {"total", "embed", "parse", "search", "rerank", "answer"}


def test_contract_accepts_up_to_ten_distinct_ids() -> None:
    output = VariantOutput(recipe_ids=list(range(10)), answer="Try these.", status="ok")
    assert output.recipe_ids == list(range(10))


@pytest.mark.parametrize(
    "fields",
    [
        {"recipe_ids": list(range(11)), "answer": "", "status": "ok"},
        {"recipe_ids": [1, 1], "answer": "", "status": "ok"},
        {"recipe_ids": [], "answer": "", "status": "maybe"},
    ],
)
def test_contract_rejects_violations(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        VariantOutput.model_validate(fields)


def test_refusal_is_a_valid_output() -> None:
    output = VariantOutput(recipe_ids=[], answer="vegan excludes egg", status="refused")
    assert output.status == "refused"


def test_trace_serialises_to_json_with_known_timing_keys() -> None:
    trace = Trace(variant="v0_titan", timings_ms={"total": 120, "embed": 40, "search": 5, "answer": 75})
    payload = json.loads(trace.to_json())
    assert payload["variant"] == "v0_titan"
    assert set(payload["timings_ms"]) <= TIMING_KEYS
    assert payload["retried_calls"] == 0


def test_trace_rejects_unknown_timing_keys() -> None:
    with pytest.raises(ValueError, match="timing"):
        Trace(variant="v1", timings_ms={"warmup": 3})


def test_result_holds_an_output_or_an_error_never_both() -> None:
    output = VariantOutput(recipe_ids=[1], answer="a", status="ok")
    ok = PipelineResult(output=output, trace=Trace(variant="v1"))
    failed = PipelineResult(output=None, trace=Trace(variant="v1", error="parser reply invalid"))
    assert ok.output is output
    assert failed.output is None
    with pytest.raises(ValueError, match="error"):
        PipelineResult(output=output, trace=Trace(variant="v1", error="boom"))
    with pytest.raises(ValueError, match="error"):
        PipelineResult(output=None, trace=Trace(variant="v1"))
