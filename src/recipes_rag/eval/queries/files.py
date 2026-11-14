"""`queries.json`: the approved query set as canonical JSON, reloadable without regenerating (FR-019)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from recipes_rag.errors import EvalInputError
from recipes_rag.eval.fingerprints import canonical_json
from recipes_rag.eval.queries.model import EvalQuery


def write_queries_file(path: Path, inputs: Mapping[str, Any], queries: Sequence[EvalQuery]) -> None:
    """Write `{"inputs": ..., "queries": [...]}` sorted by query id, in canonical JSON."""
    body = {
        "inputs": dict(inputs),
        "queries": [q.model_dump(mode="json") for q in sorted(queries, key=lambda q: q.query_id)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(body))


def read_queries_file(path: Path) -> tuple[dict[str, Any], list[EvalQuery]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        queries = [EvalQuery.model_validate(raw) for raw in data["queries"]]
    except (OSError, json.JSONDecodeError, KeyError, ValidationError) as exc:
        raise EvalInputError(f"cannot read the query file {path}: {exc}") from exc
    return dict(data.get("inputs", {})), queries
