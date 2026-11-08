"""Load the block 1 sample and the block 2 tags into `recipes`, idempotently (FR-005 to FR-009).

The sample is read with an explicit column list, so the NER column never reaches system code
(constitution I). Rows go through a staging table: unchanged rows are not rewritten, and a row whose
`text` changes loses its vectors, so a stored vector always matches the current text (R4, R5).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import psycopg

from recipes_rag.core.embeddings import MODELS, build_text
from recipes_rag.dictionary.sample_io import read_sample_columns
from recipes_rag.errors import IndexLoadError

SAMPLE_COLUMNS = ("id", "title", "ingredients", "directions", "domain")
TAG_COLUMNS = ("id", "ingredient_terms", "all_terms", "diets")
ROW_COLUMNS = ("id", "title", "ingredients", "directions", "domain", "text", *TAG_COLUMNS[1:])
MAX_LISTED_IDS = 20

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadResult:
    inserted: int
    updated: int
    unchanged: int

    @property
    def total(self) -> int:
        return self.inserted + self.updated + self.unchanged


def _strings(values: Iterable[Iterable[object]]) -> list[list[str]]:
    return [[str(v) for v in value] for value in values]


def _check_unique(frame: pd.DataFrame, what: str) -> None:
    duplicated = frame.loc[frame["id"].duplicated(), "id"].tolist()
    if duplicated:
        raise IndexLoadError(f"{what} has duplicate ids, e.g. {sorted(duplicated)[:MAX_LISTED_IDS]}")


def _check_same_ids(sample: pd.DataFrame, tags: pd.DataFrame) -> None:
    sample_ids, tag_ids = set(sample["id"].tolist()), set(tags["id"].tolist())
    if sample_ids == tag_ids:
        return
    only_sample = sorted(sample_ids - tag_ids)
    only_tags = sorted(tag_ids - sample_ids)
    raise IndexLoadError(
        "sample and tags cover different ids (was the tags file built from another sample?): "
        f"{len(only_sample)} id(s) only in the sample (e.g. {only_sample[:MAX_LISTED_IDS]}), "
        f"{len(only_tags)} id(s) only in the tags (e.g. {only_tags[:MAX_LISTED_IDS]}); "
        f"sample has {len(sample_ids)}, tags have {len(tag_ids)}"
    )


def _texts(frame: pd.DataFrame) -> list[str]:
    titles = frame["title"].fillna("").astype(str).tolist()
    blank = [int(i) for i, title in zip(frame["id"].tolist(), titles, strict=True) if not title.strip()]
    if blank:
        raise IndexLoadError(f"{len(blank)} recipe(s) with a blank title, e.g. {blank[:MAX_LISTED_IDS]}")
    return [
        build_text(title, ingredients, directions)
        for title, ingredients, directions in zip(
            titles, frame["ingredients"].tolist(), frame["directions"].tolist(), strict=True
        )
    ]


def prepare_rows(sample: Path, tags: Path) -> pd.DataFrame:
    """Join sample and tags by id and build `text`; columns are `ROW_COLUMNS`, ordered by id."""
    recipes = read_sample_columns(sample, SAMPLE_COLUMNS)
    tag_frame = read_sample_columns(tags, TAG_COLUMNS, what="tags")
    _check_unique(recipes, "sample")
    _check_unique(tag_frame, "tags")
    _check_same_ids(recipes, tag_frame)

    merged = recipes.merge(tag_frame, on="id", how="inner").sort_values("id", ignore_index=True)
    return pd.DataFrame(
        {
            "id": merged["id"].astype("int64"),
            "title": merged["title"].astype(str).str.strip(),
            "ingredients": _strings(merged["ingredients"].tolist()),
            "directions": _strings(merged["directions"].tolist()),
            "domain": merged["domain"].astype(object).where(merged["domain"].notna(), None),
            "text": _texts(merged),
            "ingredient_terms": _strings(merged["ingredient_terms"].tolist()),
            "all_terms": _strings(merged["all_terms"].tolist()),
            "diets": _strings(merged["diets"].tolist()),
        },
        columns=list(ROW_COLUMNS),
    )


_STAGE_DDL = """
CREATE TEMP TABLE recipes_stage (
    id bigint, title text, ingredients text[], directions text[], domain text, text text,
    ingredient_terms text[], all_terms text[], diets text[]
) ON COMMIT DROP
"""

_CONTENT = ("title", "ingredients", "directions", "domain", "text", "ingredient_terms", "all_terms", "diets")


def _upsert_sql() -> str:
    columns = ", ".join(ROW_COLUMNS)
    updates = [f"{c} = EXCLUDED.{c}" for c in _CONTENT]
    vector_columns = [*(m.column for m in MODELS.values()), "emb_titan_tokens"]
    updates += [
        f"{c} = CASE WHEN r.text IS DISTINCT FROM EXCLUDED.text THEN NULL ELSE r.{c} END"
        for c in vector_columns
    ]
    old = ", ".join(f"r.{c}" for c in _CONTENT)
    new = ", ".join(f"EXCLUDED.{c}" for c in _CONTENT)
    return (
        f"INSERT INTO recipes AS r ({columns}) SELECT {columns} FROM recipes_stage "
        f"ON CONFLICT (id) DO UPDATE SET {', '.join(updates)} "
        f"WHERE ({old}) IS DISTINCT FROM ({new}) "
        "RETURNING (xmax = 0) AS inserted"
    )


def load_index(conn: psycopg.Connection, sample: Path, tags: Path) -> LoadResult:
    """Upsert every sample recipe in one transaction; the schema must already be applied."""
    rows = prepare_rows(sample, tags)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(_STAGE_DDL.encode())
        copy_sql = f"COPY recipes_stage ({', '.join(ROW_COLUMNS)}) FROM STDIN"
        with cur.copy(copy_sql.encode()) as copy:
            for record in rows.itertuples(index=False, name=None):
                copy.write_row(record)
        cur.execute(_upsert_sql().encode())
        flags = [bool(row[0]) for row in cur.fetchall()]
    inserted = sum(flags)
    result = LoadResult(inserted=inserted, updated=len(flags) - inserted, unchanged=len(rows) - len(flags))
    extra = conn.execute("SELECT count(*) FROM recipes").fetchone()
    if extra and int(extra[0]) != len(rows):
        log.warning("recipes holds %d rows but the sample has %d", int(extra[0]), len(rows))
    conn.commit()
    return result
