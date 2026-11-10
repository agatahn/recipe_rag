"""Evaluation query values and the template file (contracts/files.md)."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from recipes_rag.dictionary import Diet
from recipes_rag.errors import EvalInputError

QueryKind = Literal["feasible", "empty", "contradiction"]
Split = Literal["dev", "test"]
TopicKind = Literal["concrete", "abstract"]
Status = Literal["active", "replaced", "frozen"]
Condition = Literal["none", "exclude", "require", "contradiction_diet", "contradiction_exclude"]

QUERY_ID = re.compile(r"^(dev|test)-(feasible|empty|contradiction)-\d{2}$")
SLOTS = frozenset({"topic", "diets", "ingredient", "excluded"})
CONDITIONS_BY_KIND: dict[str, tuple[str, ...]] = {
    "feasible": ("none", "exclude", "require"),
    "empty": ("none", "exclude", "require"),
    "contradiction": ("contradiction_diet", "contradiction_exclude"),
}
REQUIRED_SLOTS: dict[str, frozenset[str]] = {
    "none": frozenset({"topic", "diets"}),
    "exclude": frozenset({"topic", "diets", "ingredient"}),
    "require": frozenset({"topic", "diets", "ingredient"}),
    "contradiction_diet": frozenset({"topic", "diets", "ingredient"}),
    "contradiction_exclude": frozenset({"topic", "ingredient", "excluded"}),
}
MIN_PHRASINGS = 2


class QueryConstraints(BaseModel):
    """The ideal parser output of a query; the same fields as the block 5 parser."""

    model_config = ConfigDict(extra="forbid")

    topic: str | None
    search_text: str
    keywords: list[str]
    diets: list[Diet]
    exclude_ingredients: list[str]
    require_ingredients: list[str]


class EvalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    text: str
    kind: QueryKind
    split: Split
    topic_kind: TopicKind | None
    constraints: QueryConstraints
    candidate_count: int | None
    template_id: str
    status: Status
    supply_d: int | None = None
    replaces: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        match = QUERY_ID.match(self.query_id)
        if not match:
            raise ValueError(f"query_id {self.query_id!r} must look like <dev|test>-<kind>-<nn>")
        if match.group(1) != self.split:
            raise ValueError(f"query_id {self.query_id!r} does not match split {self.split!r}")
        if match.group(2) != self.kind:
            raise ValueError(f"query_id {self.query_id!r} does not match kind {self.kind!r}")
        if (self.kind == "feasible") != (self.topic_kind is not None):
            raise ValueError("topic_kind is set if and only if kind is feasible")
        if (self.kind == "contradiction") != (self.candidate_count is None):
            raise ValueError("candidate_count is none if and only if kind is contradiction")
        return self


@dataclass(frozen=True)
class Template:
    id: str
    kind: QueryKind
    condition: Condition
    phrasings: tuple[str, ...]


def _slots(phrasing: str) -> frozenset[str]:
    return frozenset(name for _, name, _, _ in Formatter().parse(phrasing) if name)


def _template(raw: dict[str, object]) -> Template:
    template_id = str(raw.get("id", ""))
    kind, condition = raw.get("kind"), raw.get("condition")
    if kind not in CONDITIONS_BY_KIND:
        raise EvalInputError(f"template {template_id}: unknown kind {kind!r}")
    if condition not in REQUIRED_SLOTS:
        raise EvalInputError(f"template {template_id}: unknown condition {condition!r}")
    if condition not in CONDITIONS_BY_KIND[str(kind)]:
        raise EvalInputError(f"template {template_id}: condition {condition} does not fit kind {kind}")
    phrasings = raw.get("phrasings")
    if not isinstance(phrasings, list) or len(phrasings) < MIN_PHRASINGS:
        raise EvalInputError(f"template {template_id}: needs at least {MIN_PHRASINGS} phrasings")
    for phrasing in phrasings:
        slots = _slots(str(phrasing))
        unknown = slots - SLOTS
        if unknown:
            raise EvalInputError(f"template {template_id}: unknown slot {sorted(unknown)} in {phrasing!r}")
        if slots != REQUIRED_SLOTS[str(condition)]:
            raise EvalInputError(
                f"template {template_id}: condition {condition} needs exactly the slots "
                f"{sorted(REQUIRED_SLOTS[str(condition)])}, {phrasing!r} has {sorted(slots)}"
            )
    return Template(template_id, kind, condition, tuple(str(p) for p in phrasings))  # pyright: ignore[reportArgumentType]


def load_templates(path: Path) -> tuple[Template, ...]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read templates {path}: {exc}") from exc
    templates = tuple(_template(raw) for raw in data.get("template", []))
    ids = [t.id for t in templates]
    for template_id in ids:
        if ids.count(template_id) > 1:
            raise EvalInputError(f"template id {template_id!r} appears more than once")
    return templates


@dataclass(frozen=True)
class Proposal:
    """A generated candidate query; it gets its id when the author's approval is imported."""

    kind: QueryKind
    split: Split
    topic_kind: TopicKind | None
    constraints: QueryConstraints
    text: str
    template_id: str
    candidate_count: int | None
