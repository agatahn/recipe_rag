"""Model-call records shared by the pipeline variants and the LLM judge.

Cost and latency of every call go to the `llm_calls` table, not to logs. This module knows nothing
about the evaluation schema (constitution I).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from psycopg import Connection

BACKENDS = frozenset({"bedrock", "claude_code", "local", "sagemaker"})
STATUSES = frozenset({"ok", "error"})

INSERT_CALL = (
    "INSERT INTO llm_calls (run_id, query_id, variant, step, model, backend, tokens_in, tokens_out,"
    " latency_ms, cost_usd, cost_equivalent_usd, status)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


@dataclass(frozen=True)
class ModelCall:
    run_id: str
    query_id: str
    variant: str  # v0_titan, ..., v1_oracle, judge:llm
    step: str  # embed, parse, rerank, answer, judge_topic, judge_constraint
    model: str
    backend: str  # bedrock | claude_code | local | sagemaker
    tokens_in: int | None
    tokens_out: int | None
    latency_ms: int | None
    cost_usd: Decimal
    cost_equivalent_usd: Decimal | None  # list-price equivalent on a subscription
    status: Literal["ok", "error"]

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {sorted(STATUSES)}, got {self.status!r}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {sorted(BACKENDS)}, got {self.backend!r}")
        numbers = {
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "cost_equivalent_usd": self.cost_equivalent_usd,
        }
        for name, value in numbers.items():
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")


def record_call(conn: Connection, call: ModelCall) -> None:
    """Insert one call; the caller owns the transaction."""
    conn.execute(
        INSERT_CALL,
        (
            call.run_id,
            call.query_id,
            call.variant,
            call.step,
            call.model,
            call.backend,
            call.tokens_in,
            call.tokens_out,
            call.latency_ms,
            call.cost_usd,
            call.cost_equivalent_usd,
            call.status,
        ),
    )


# How pipeline steps report a model call: the caller wires it to `record_call` on a connection, or to
# a list in tests. Steps never open their own database connections.
type CallRecorder = Callable[[ModelCall], None]
