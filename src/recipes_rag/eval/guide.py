"""The annotation guide: definitions and question templates the judges and the author share (FR-020).

`annotation_guide.toml` is written from public dietary principles, not from the system dictionary.
Its `version` is part of every judge version, so editing the guide invalidates the judgment cache by
construction (contracts/files.md).
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable
from pathlib import Path
from string import Formatter
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from recipes_rag.dictionary import Diet
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.judges.base import Question
from recipes_rag.eval.paths import GUIDE_PATH
from recipes_rag.eval.queries.model import EvalQuery

TOPIC_SCALE_SIZE = 4
DISPUTED_TOPICS = (
    "plain flour",
    "beer",
    "broth",
    "soy sauce",
    "oats",
    "honey",
    "gelatin",
    "worcestershire sauce",
)
TEMPLATE_SLOTS: dict[str, frozenset[str]] = {
    "diet": frozenset({"definition"}),
    "contains": frozenset({"ingredient", "description"}),
    "contains_derived": frozenset({"ingredient", "description"}),
}


class DietDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    definition: str
    source: str

    @field_validator("definition", "source")
    @classmethod
    def _not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty (every diet needs a definition and a public source)")
        return value


class DisputedCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingredient: str
    decision: str


class GroupDescription(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str

    @field_validator("description")
    @classmethod
    def _not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value


class QuestionTemplates(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diet: str
    contains: str
    contains_derived: str

    @field_validator("diet", "contains", "contains_derived")
    @classmethod
    def _exact_slots(cls, value: str, info: ValidationInfo) -> str:
        slots = {name for _, name, _, _ in Formatter().parse(value) if name}
        expected = TEMPLATE_SLOTS[info.field_name or ""]
        if slots != expected:
            raise ValueError(
                f"template must have exactly the slots {sorted(expected)}, found {sorted(slots)}"
            )
        return value


class TopicInstructions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instructions: str
    scale: list[str]

    @field_validator("scale")
    @classmethod
    def _scale_size(cls, value: list[str]) -> list[str]:
        if len(value) != TOPIC_SCALE_SIZE:
            raise ValueError(f"the scale needs {TOPIC_SCALE_SIZE} items (grades 0-3), found {len(value)}")
        return value


class Guide(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: StrictInt
    general_rules: list[str]
    diets: dict[str, DietDefinition]
    disputed_cases: list[DisputedCase]
    groups: dict[str, GroupDescription] = {}
    questions: QuestionTemplates
    topic: TopicInstructions

    @field_validator("general_rules")
    @classmethod
    def _rules(cls, value: list[str]) -> list[str]:
        text = " ".join(value).lower()
        for needed in ("cannot_tell", "directions"):
            if needed not in text:
                raise ValueError(f"must contain the {needed!r} rule")
        return value

    @model_validator(mode="after")
    def _complete(self) -> Self:
        missing_diets = sorted({d.value for d in Diet} - set(self.diets))
        if missing_diets:
            raise ValueError(f"diets missing a definition: {missing_diets}")
        decided = {case.ingredient.lower() for case in self.disputed_cases}
        missing_cases = sorted(set(DISPUTED_TOPICS) - decided)
        if missing_cases:
            raise ValueError(f"disputed_cases must decide {missing_cases}")
        return self


def load_guide(path: Path = GUIDE_PATH) -> Guide:
    try:
        return Guide.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read the annotation guide {path}: {exc}") from exc
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'guide'}: {e['msg']}" for e in exc.errors()
        )
        raise EvalInputError(f"invalid annotation guide {path}: {problems}") from exc


def build_questions(guide: Guide, query: EvalQuery | None, *, entries: Iterable[str] = ()) -> list[Question]:
    """The questions for one recipe: `diet:*` always, `contains*:<entry>` per entry, `topic:*` per query.

    Every entry needs a `groups.<entry>.description` in the guide; the text is the template filled
    verbatim, so what the judge is asked is what the guide says.
    """
    questions = [
        Question(f"diet:{diet}", guide.questions.diet.format(definition=guide.diets[diet].definition))
        for diet in sorted(guide.diets)
    ]
    for entry in sorted(set(entries)):
        group = guide.groups.get(entry)
        if group is None:
            raise EvalInputError(f"the annotation guide has no description for {entry!r} (groups.{entry})")
        questions.append(
            Question(
                f"contains:{entry}",
                guide.questions.contains.format(ingredient=entry, description=group.description),
            )
        )
        questions.append(
            Question(
                f"contains_derived:{entry}",
                guide.questions.contains_derived.format(ingredient=entry, description=group.description),
            )
        )
    if query is not None:
        questions.append(Question(f"topic:{query.query_id}", guide.topic.instructions))
    return questions
