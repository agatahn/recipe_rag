"""Recipe sample stratified proportionally by domain taken from the `link` column.

Two passes over the CSV (about 2 GB), both streamed in chunks:
1. only `id` + `link` -> domain of each recipe -> allocation and id draw;
2. full rows, keeping only the drawn ids.
"""

from __future__ import annotations

import ast
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from recipes_rag.errors import DatasetFormatError

REQUIRED_COLUMNS = ("title", "ingredients", "directions", "link", "source", "NER")
LIST_COLUMNS = ("ingredients", "directions", "NER")
UNKNOWN_DOMAIN = "unknown"
CHUNK_SIZE = 200_000

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleResult:
    sample: pd.DataFrame
    full_domain_counts: dict[str, int]
    full_size: int


def extract_domain(link: object) -> str:
    """'www.cookbooks.com/Recipe-Details.cfm?id=1' -> 'cookbooks.com'."""
    if not isinstance(link, str) or not link.strip():
        return UNKNOWN_DOMAIN
    raw = link.strip()
    url = raw if "://" in raw else f"http://{raw}"
    host = (urlsplit(url).hostname or "").lower()
    host = host.removeprefix("www.")
    return host or UNKNOWN_DOMAIN


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation by largest remainder; sums to n (or to the total when n >= total)."""
    total = sum(counts.values())
    if n >= total:
        return dict(counts)
    quotas = {d: n * c / total for d, c in counts.items()}
    base = {d: math.floor(q) for d, q in quotas.items()}
    missing = n - sum(base.values())
    # ties broken by domain name so the result is deterministic
    by_remainder = sorted(quotas, key=lambda d: (-(quotas[d] - base[d]), d))
    bonus = set(by_remainder[:missing])
    return {d: base[d] + (1 if d in bonus else 0) for d in counts}


def parse_list(value: object) -> list[str]:
    """RecipeNLG list columns are JSON-encoded text; ast as a fallback."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
    return [str(x) for x in parsed] if isinstance(parsed, list) else [str(parsed)]


def _read_header(csv_path: Path) -> pd.Index:
    columns = pd.read_csv(csv_path, nrows=0).columns
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise DatasetFormatError(f"{csv_path} is missing columns: {missing}")
    return columns


def _id_position(columns: pd.Index) -> int | None:
    """The first RecipeNLG column is an unnamed index; we use it as a stable id."""
    first = columns[0]
    return 0 if first not in REQUIRED_COLUMNS else None


def _iter_chunks(csv_path: Path, usecols: list[int] | None):
    columns = _read_header(csv_path)
    id_pos = _id_position(columns)
    cols = None if usecols is None else sorted({*usecols, *([id_pos] if id_pos is not None else [])})
    offset = 0
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=CHUNK_SIZE, dtype=str, keep_default_na=False):
        if id_pos is not None:
            ids = chunk[columns[id_pos]].astype("int64")
            chunk = chunk.drop(columns=[columns[id_pos]])
        else:
            ids = pd.Series(range(offset, offset + len(chunk)), index=chunk.index, dtype="int64")
        offset += len(chunk)
        yield chunk.assign(id=ids.to_numpy())


def scan_domains(csv_path: Path) -> pd.DataFrame:
    """Pass 1: (id, domain) frame for the whole dataset."""
    columns = _read_header(csv_path)
    link_pos = columns.tolist().index("link")
    parts = [
        pd.DataFrame({"id": chunk["id"], "domain": chunk["link"].map(extract_domain)})
        for chunk in _iter_chunks(csv_path, usecols=[link_pos])
    ]
    return pd.concat(parts, ignore_index=True)


def choose_ids(domains: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Draw ids according to the allocation; same seed -> same sample."""
    counts = Counter(domains["domain"])
    quota = allocate(counts, n)
    rng = np.random.default_rng(seed)
    grouped = domains.groupby("domain")["id"]
    picks = [
        rng.choice(grouped.get_group(d).to_numpy(), size=k, replace=False)
        for d, k in sorted(quota.items())
        if k > 0
    ]
    return np.sort(np.concatenate(picks)) if picks else np.array([], dtype="int64")


def collect_rows(csv_path: Path, ids: np.ndarray, id_to_domain: pd.Series) -> pd.DataFrame:
    """Pass 2: full rows for the drawn ids, with list columns parsed."""
    wanted = set(ids.tolist())
    parts = [chunk[chunk["id"].isin(wanted)] for chunk in _iter_chunks(csv_path, usecols=None)]
    rows = pd.concat(parts, ignore_index=True)
    parsed = {col: rows[col].map(parse_list) for col in LIST_COLUMNS}
    return (
        rows.assign(**parsed, domain=rows["id"].map(id_to_domain))
        .loc[:, ["id", "title", "ingredients", "directions", "link", "source", "domain", "NER"]]
        .sort_values("id", ignore_index=True)
    )


def build_sample(csv_path: Path, n: int, seed: int) -> SampleResult:
    log.info("Pass 1/2: domains from %s", csv_path)
    domains = scan_domains(csv_path)
    ids = choose_ids(domains, n, seed)
    log.info("Drew %d ids out of %d recipes", len(ids), len(domains))
    log.info("Pass 2/2: full rows")
    id_to_domain = domains.set_index("id")["domain"]
    sample = collect_rows(csv_path, ids, id_to_domain)
    if len(sample) != len(ids):
        raise DatasetFormatError(f"Expected {len(ids)} rows, read {len(sample)} (duplicate ids in the CSV?)")
    return SampleResult(
        sample=sample,
        full_domain_counts=dict(Counter(domains["domain"]).most_common()),
        full_size=len(domains),
    )
