"""Reading the author-filled label sheet (FR-033) and the labels stored in `eval.labels`.

The sheet is validated against its sidecar: unknown items, edited read-only fields, answers outside the
allowed set (naming item and field) and a sheet built for another guide version are all rejected. Only
answered questions become labels; an empty answer means "not answered yet", so a half-labelled sheet can
be imported and imported again.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from psycopg import Connection

from recipes_rag.errors import EvalInputError
from recipes_rag.eval.fingerprints import canonical_json, sha256_bytes
from recipes_rag.eval.sheets import import_sheet

CONSTRAINT_ANSWERS = frozenset({"yes", "no", "cannot_tell"})
TOPIC_GRADES = frozenset({"0", "1", "2", "3"})
STAGE = "stage1"
UPSERT_LABEL = """
    INSERT INTO eval.labels (recipe_id, question_id, answer, labeller, guide_version, stage, query_id,
                             stratum, selection_probability, sheet)
    VALUES (%(recipe_id)s, %(question_id)s, %(answer)s, %(labeller)s, %(guide_version)s, %(stage)s,
            %(query_id)s, %(stratum)s, %(probability)s, %(sheet)s)
    ON CONFLICT (recipe_id, question_id, labeller, stage) DO UPDATE SET
        answer = EXCLUDED.answer, guide_version = EXCLUDED.guide_version, query_id = EXCLUDED.query_id,
        stratum = EXCLUDED.stratum, selection_probability = EXCLUDED.selection_probability,
        sheet = EXCLUDED.sheet
"""


@dataclass(frozen=True)
class LabelRow:
    recipe_id: int
    question_id: str
    answer: str
    query_id: str
    stratum: str
    selection_probability: float


@dataclass(frozen=True)
class StoredLabel:
    recipe_id: int
    question_id: str
    answer: str
    stratum: str
    selection_probability: float


def read_meta(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalInputError(f"cannot read the label sidecar {path}: {exc}") from exc


def allowed_answers(question_id: str) -> frozenset[str]:
    return TOPIC_GRADES if question_id.startswith("topic:") else CONSTRAINT_ANSWERS


def read_label_sheet(sheet: Path, meta_path: Path, guide_version: int) -> list[LabelRow]:
    """The answered questions of the sheet as label rows, after every check."""
    meta = read_meta(meta_path)
    if meta.get("guide_version") != guide_version:
        raise EvalInputError(
            f"{sheet.name} was built for guide version {meta.get('guide_version')}, "
            f"but the current guide is version {guide_version}; draw a new sample"
        )
    items = import_sheet(
        sheet,
        "labels",
        known_ids=set(meta["items"]),
        allowed={"answers": CONSTRAINT_ANSWERS | TOPIC_GRADES | {""}},
    )
    rows: list[LabelRow] = []
    for item in items:
        shown = set(item.readonly["questions"])
        info = meta["items"][item.item_id]
        for question_id, answer in item.editable["answers"].items():
            if question_id not in shown:
                raise EvalInputError(f"{item.item_id}: answers.{question_id}: not a question of this recipe")
            if answer == "":
                continue
            if answer not in allowed_answers(question_id):
                allowed = " | ".join(sorted(allowed_answers(question_id)))
                raise EvalInputError(
                    f"{item.item_id}: answers.{question_id}: {answer!r} is not one of {allowed}"
                )
            rows.append(
                LabelRow(
                    info["recipe_id"],
                    question_id,
                    answer,
                    info["query_id"],
                    info["stratum"],
                    float(info["selection_probability"]),
                )
            )
    return rows


def write_labels(
    conn: Connection, rows: Sequence[LabelRow], *, labeller: str, guide_version: int, sheet: str
) -> int:
    """Upsert the labels (idempotent); the caller commits. Returns the number of rows written."""
    with conn.cursor() as cur:
        cur.executemany(
            UPSERT_LABEL,
            [
                {
                    "recipe_id": r.recipe_id,
                    "question_id": r.question_id,
                    "answer": r.answer,
                    "labeller": labeller,
                    "guide_version": guide_version,
                    "stage": STAGE,
                    "query_id": r.query_id,
                    "stratum": r.stratum,
                    "probability": r.selection_probability,
                    "sheet": sheet,
                }
                for r in rows
            ],
        )
    return len(rows)


def read_labels(conn: Connection) -> list[StoredLabel]:
    rows = conn.execute(
        "SELECT recipe_id, question_id, answer, stratum, selection_probability FROM eval.labels"
        " WHERE stage = %s ORDER BY recipe_id, question_id",
        (STAGE,),
    ).fetchall()
    return [StoredLabel(r[0], r[1], r[2], r[3], float(r[4])) for r in rows]


def labels_fingerprint(labels: Sequence[StoredLabel]) -> str:
    body = [[x.recipe_id, x.question_id, x.answer, x.selection_probability] for x in labels]
    return sha256_bytes(canonical_json(body))


def load_sheet_items(sheet: Path) -> list[dict[str, Any]]:
    """The raw `[[item]]` tables of a sheet (used to judge exactly what the author sees)."""
    try:
        return list(tomllib.loads(sheet.read_text(encoding="utf-8")).get("item", []))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read sheet {sheet}: {exc}") from exc
