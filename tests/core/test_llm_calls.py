from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

import pytest

from recipes_rag.core.llm_calls import ModelCall


def _call(**overrides: object) -> ModelCall:
    base = ModelCall(
        run_id="r1",
        query_id="dev-feasible-01",
        variant="judge:llm",
        step="judge_topic",
        model="claude-sonnet-4-6",
        backend="claude_code",
        tokens_in=900,
        tokens_out=12,
        latency_ms=2100,
        cost_usd=Decimal("0"),
        cost_equivalent_usd=Decimal("0.0031"),
        status="ok",
    )
    return replace(base, **overrides)  # pyright: ignore[reportArgumentType]


def test_model_call_is_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        _call().status = "error"  # pyright: ignore[reportAttributeAccessIssue]


def test_equivalent_cost_may_be_missing() -> None:
    assert _call(cost_equivalent_usd=None).cost_equivalent_usd is None


@pytest.mark.parametrize("status", ["maybe", ""])
def test_status_must_be_ok_or_error(status: str) -> None:
    with pytest.raises(ValueError, match="status"):
        _call(status=status)


@pytest.mark.parametrize("backend", ["openai", ""])
def test_backend_must_be_known(backend: str) -> None:
    with pytest.raises(ValueError, match="backend"):
        _call(backend=backend)


@pytest.mark.parametrize("backend", ["bedrock", "claude_code", "local", "sagemaker"])
def test_known_backends_are_accepted(backend: str) -> None:
    assert _call(backend=backend).backend == backend


def test_rerank_call_on_sagemaker_has_zero_per_call_cost() -> None:
    """Block 5 (FR-004): the endpoint is billed per hour, so a rerank call records latency and cost 0."""
    call = _call(
        variant="v1",
        step="rerank",
        model="cohere-rerank-v3-5",
        backend="sagemaker",
        tokens_in=None,
        tokens_out=None,
        latency_ms=180,
        cost_usd=Decimal("0"),
        cost_equivalent_usd=None,
    )
    assert (call.backend, call.cost_usd, call.latency_ms) == ("sagemaker", Decimal("0"), 180)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tokens_in": -1},
        {"tokens_out": -1},
        {"latency_ms": -5},
        {"cost_usd": Decimal("-0.01")},
        {"cost_equivalent_usd": Decimal("-0.01")},
    ],
)
def test_negative_numbers_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="negative"):
        _call(**overrides)
