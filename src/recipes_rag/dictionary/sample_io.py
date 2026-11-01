"""Reading the block 1 sample with an explicit column list, so the NER column can never be loaded."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from recipes_rag.errors import DatasetFormatError


def read_sample_columns(path: Path, columns: Sequence[str], *, what: str = "sample") -> pd.DataFrame:
    """Read exactly `columns` from a parquet file; raise `DatasetFormatError` if it or a column is missing."""
    if not path.is_file():
        raise DatasetFormatError(f"{what} not found: {path}")
    try:
        available = set(pq.read_schema(path).names)
    except OSError as exc:
        raise DatasetFormatError(f"cannot read {what} {path}: {exc}") from exc
    missing = [c for c in columns if c not in available]
    if missing:
        raise DatasetFormatError(f"{what} {path} lacks required column(s): {missing}")
    return pd.read_parquet(path, columns=list(columns))


LABEL_COLUMNS = ("recipe_id", "step_index", "diet", "role")
LABEL_ROLES = frozenset({"main", "serving_or_variant", "not_an_ingredient"})


def read_labels(path: Path) -> dict[tuple[int, int, str], str]:
    """Hand-labelled direction roles keyed by (recipe_id, step_index, diet); a local, untracked file."""
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetFormatError(f"cannot read labels {path}: {exc}") from exc
    missing = [c for c in LABEL_COLUMNS if c not in frame.columns]
    if missing:
        raise DatasetFormatError(f"labels {path} lack required column(s): {missing}")
    labels: dict[tuple[int, int, str], str] = {}
    for row in frame[list(LABEL_COLUMNS)].to_dict("records"):
        role = str(row["role"]).strip()
        if role not in LABEL_ROLES:
            raise DatasetFormatError(
                f"labels {path}: unknown role {role!r}; expected one of {sorted(LABEL_ROLES)}"
            )
        labels[(int(row["recipe_id"]), int(row["step_index"]), str(row["diet"]).strip())] = role
    return labels
