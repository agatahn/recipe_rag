"""Reading the block 1 sample with an explicit column list, so the NER column can never be loaded."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from recipes_rag.errors import DatasetFormatError


def read_sample_columns(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Read exactly `columns` from a sample parquet; raise `DatasetFormatError` if any is missing."""
    if not path.is_file():
        raise DatasetFormatError(f"sample not found: {path}")
    try:
        available = set(pq.read_schema(path).names)
    except OSError as exc:
        raise DatasetFormatError(f"cannot read sample {path}: {exc}") from exc
    missing = [c for c in columns if c not in available]
    if missing:
        raise DatasetFormatError(f"sample {path} lacks required column(s): {missing}")
    return pd.read_parquet(path, columns=list(columns))
