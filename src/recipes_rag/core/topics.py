"""The topic list: dish and style vocabulary shared by the query parser (block 5) and the evaluation set.

Domain vocabulary like the ingredient dictionary, but never used for filtering or ranking (FR-011).
This module must not import `recipes_rag.eval` (constitution I).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from recipes_rag.errors import TopicListError

DEFAULT_TOPICS_PATH = Path(__file__).resolve().parent / "data" / "topics.toml"
KINDS = ("concrete", "abstract")
MIN_PER_KIND = 18
MAX_PER_KIND = 22
REQUIRED_FIELDS = ("name", "kind", "description", "search_phrase", "keywords")


@dataclass(frozen=True)
class Topic:
    name: str
    kind: Literal["concrete", "abstract"]
    description: str
    search_phrase: str  # what goes into `search_text`
    keywords: tuple[str, ...]  # for the full-text channel


def _text(raw: dict[str, object], field: str, label: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise TopicListError(f"topic {label}: {field} must be a non-empty string")
    return value.strip()


def _topic(raw: dict[str, object], position: int) -> Topic:
    label = repr(raw["name"]) if isinstance(raw.get("name"), str) else f"#{position}"
    missing = [f for f in REQUIRED_FIELDS if f not in raw]
    if missing:
        raise TopicListError(f"topic {label}: missing {', '.join(missing)}")
    name = _text(raw, "name", label)
    if name != name.lower():
        raise TopicListError(f"topic {name!r}: name must be lowercase")
    kind = raw["kind"]
    if kind not in KINDS:
        raise TopicListError(f"topic {name!r}: kind must be one of {KINDS}, got {kind!r}")
    keywords = raw["keywords"]
    if (
        not isinstance(keywords, list)
        or not keywords
        or not all(isinstance(k, str) and k.strip() for k in keywords)
    ):
        raise TopicListError(f"topic {name!r}: keywords must be a non-empty list of words")
    return Topic(
        name=name,
        kind=kind,  # pyright: ignore[reportArgumentType]
        description=_text(raw, "description", label),
        search_phrase=_text(raw, "search_phrase", label),
        keywords=tuple(k.strip() for k in keywords),
    )


def load_topics(path: Path | None = None) -> tuple[Topic, ...]:
    """Read and validate the topic list; raises `TopicListError` naming the topic or the count."""
    target = path or DEFAULT_TOPICS_PATH
    try:
        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TopicListError(f"topic list not found or unreadable: {target}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise TopicListError(f"topic list {target.name} is not valid TOML: {exc}") from exc
    topics = tuple(_topic(raw, i) for i, raw in enumerate(data.get("topic", []), start=1))
    seen: set[str] = set()
    for topic in topics:
        if topic.name in seen:
            raise TopicListError(f"topic {topic.name!r} appears more than once")
        seen.add(topic.name)
    for kind in KINDS:
        count = sum(1 for t in topics if t.kind == kind)
        if not MIN_PER_KIND <= count <= MAX_PER_KIND:
            raise TopicListError(f"{count} {kind} topics, expected {MIN_PER_KIND} to {MAX_PER_KIND} per kind")
    return topics
