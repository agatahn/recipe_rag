"""Variant results: the output contract of constitution IV and its writer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from psycopg import Connection, errors
from pydantic import BaseModel, Field, ValidationError, field_validator

from recipes_rag.errors import ResultError

MAX_IDS = 10

INSERT_RESULT = (
    "INSERT INTO eval.results (run_id, query_id, variant, status, recipe_ids, answer)"
    " VALUES (%s, %s, %s, %s, %s, %s)"
)
REPLACE_RESULT = (
    INSERT_RESULT + " ON CONFLICT (run_id, query_id, variant) DO UPDATE SET"
    " status = EXCLUDED.status, recipe_ids = EXCLUDED.recipe_ids, answer = EXCLUDED.answer,"
    " created_at = now()"
)


class VariantOutput(BaseModel):
    """What every variant returns: `{recipe_ids (<= 10), answer, status: ok | refused}`."""

    recipe_ids: list[int] = Field(max_length=MAX_IDS)
    answer: str
    status: Literal["ok", "refused"]

    @field_validator("recipe_ids")
    @classmethod
    def _distinct(cls, ids: list[int]) -> list[int]:
        seen: set[int] = set()
        for recipe_id in ids:
            if recipe_id in seen:
                raise ValueError(f"duplicate {recipe_id}")
            seen.add(recipe_id)
        return ids


def _describe(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        field = ".".join(str(p) for p in error["loc"])
        if error["type"] == "too_long":
            parts.append(f"{field}: {len(error['input'])} ids, at most {MAX_IDS}")
        elif error["type"] == "value_error":
            parts.append(f"{field}: {error['msg'].removeprefix('Value error, ')}")
        else:
            parts.append(f"{field}: {error['input']!r} ({error['msg']})")
    return "; ".join(parts)


def record_result(
    conn: Connection,
    run_id: str,
    query_id: str,
    variant: str,
    output: VariantOutput | Mapping[str, Any],
    *,
    replace: bool = False,
) -> None:
    """Validate the output against the contract and store it; the caller owns the transaction.

    Raises `ResultError` for a contract violation or, unless `replace`, an existing (run, query, variant).
    """
    try:
        valid = output if isinstance(output, VariantOutput) else VariantOutput.model_validate(output)
    except ValidationError as exc:
        raise ResultError(f"{variant} on {query_id}: {_describe(exc)}") from exc
    params = (run_id, query_id, variant, valid.status, valid.recipe_ids, valid.answer)
    try:
        conn.execute(REPLACE_RESULT if replace else INSERT_RESULT, params)
    except errors.UniqueViolation as exc:
        raise ResultError(
            f"a result for run {run_id}, query {query_id}, variant {variant} already exists"
        ) from exc
