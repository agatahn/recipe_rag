"""The seeded query generator: templates x topics x dictionary entries, filtered by the query checks.

Deterministic for a given seed, ground truth, dictionary, topic list and template set (FR-012):
every random choice comes from one `random.Random` over sorted inputs. The bound of 50 candidates is
never lowered; when a template's attempt budget runs out the generator stops with a shortfall report.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.eval.queries.checks import MIN_CANDIDATES, check_query, to_constraints
from recipes_rag.eval.queries.index import GroundTruthIndex
from recipes_rag.eval.queries.model import Proposal, QueryConstraints, Split, Template, TopicKind

log = logging.getLogger(__name__)

DIET_DISPLAY: dict[Diet, str] = {
    Diet.VEGAN: "vegan",
    Diet.VEGETARIAN: "vegetarian",
    Diet.GLUTEN_FREE: "gluten-free",
    Diet.DAIRY_FREE: "dairy-free",
    Diet.NUT_FREE: "nut-free",
}
MAX_DIETS = {"feasible": 2, "empty": 3, "contradiction": 1}
EMPTY_MAX_SUPPORT = 20  # required ingredients of `empty` queries are rare in the corpus
DEFAULT_PER_TEMPLATE = 4
DEFAULT_ATTEMPTS = 400


class HasQuery(Protocol):
    @property
    def text(self) -> str: ...

    @property
    def constraints(self) -> QueryConstraints: ...


@dataclass(frozen=True)
class Shortfall:
    template_id: str
    topic_kind: TopicKind | None
    found: int
    wanted: int
    attempts: int
    reason: str


@dataclass(frozen=True)
class GenerationResult:
    proposals: tuple[Proposal, ...]
    shortfalls: tuple[Shortfall, ...]
    inputs: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class _Pools:
    """Dictionary entries by role, sorted so that the random draws are reproducible."""

    entries: tuple[str, ...]
    frequent: tuple[str, ...]  # at least MIN_CANDIDATES recipes: usable as a condition of a feasible query
    rare: tuple[str, ...]  # few recipes: usable as a required ingredient of an empty query
    with_parents: tuple[str, ...]  # have an ancestor group or a base entry: contradiction by membership


def _pools(dictionary: Dictionary, index: GroundTruthIndex) -> _Pools:
    counts = index.term_counts()
    names = tuple(sorted(dictionary.entries))
    return _Pools(
        entries=names,
        frequent=tuple(n for n in names if counts.get(n, 0) >= MIN_CANDIDATES),
        rare=tuple(n for n in names if counts.get(n, 0) <= EMPTY_MAX_SUPPORT),
        with_parents=tuple(
            n for n in names if dictionary.entries[n].ancestors | dictionary.entries[n].base_terms
        ),
    )


def _query_key(constraints: QueryConstraints, kind: str) -> tuple[object, ...]:
    return (
        constraints.topic if kind == "feasible" else None,
        frozenset(constraints.diets),
        frozenset(constraints.exclude_ingredients),
        frozenset(constraints.require_ingredients),
    )


def _kind_of(item: HasQuery) -> str:
    return str(getattr(item, "kind", "feasible"))


def _render_diets(diets: Sequence[Diet]) -> str:
    return " and ".join(DIET_DISPLAY[d] for d in diets)


def _draw_diets(rng: random.Random, kind: str, template: Template) -> list[Diet]:
    if template.condition == "contradiction_exclude":
        return []
    ordered = sorted(Diet, key=lambda d: d.value)
    count = rng.randint(1, MAX_DIETS[kind])
    return sorted(rng.sample(ordered, count), key=lambda d: d.value)


def _pick(rng: random.Random, names: Sequence[str]) -> str | None:
    return rng.choice(names) if names else None


def _conditions(
    template: Template, rng: random.Random, pools: _Pools, dictionary: Dictionary, diets: list[Diet]
) -> tuple[list[Diet], list[str], list[str], str | None] | None:
    """Diets, excluded and required entries and the entry shown as `{excluded}` for one draw."""
    condition = template.condition
    if condition == "none":
        return diets, [], [], None
    if condition == "exclude":
        name = _pick(rng, pools.frequent)
        if name is None or dictionary.entries[name].effective_violations & set(diets):
            return None  # the diets already exclude it: a redundant condition
        return diets, [name], [], None
    if condition == "require":
        name = _pick(rng, pools.rare if template.kind == "empty" else pools.frequent)
        return None if name is None else (diets, [], [name], None)
    if condition == "contradiction_diet":
        violating = [n for n in pools.entries if dictionary.entries[n].effective_violations & set(diets)]
        name = _pick(rng, violating)
        return None if name is None else (diets, [], [name], None)
    required = _pick(rng, pools.with_parents)
    if required is None:
        return None
    entry = dictionary.entries[required]
    excluded = _pick(rng, sorted(entry.ancestors | entry.base_terms))
    return None if excluded is None else ([], [excluded], [required], excluded)


def _candidate(
    template: Template,
    topic_kind: TopicKind | None,
    split: Split,
    rng: random.Random,
    topics: Sequence[Topic],
    pools: _Pools,
    dictionary: Dictionary,
    index: GroundTruthIndex,
) -> Proposal | None:
    eligible = [t for t in topics if topic_kind is None or t.kind == topic_kind]
    if not eligible:
        return None
    topic = rng.choice(eligible)
    drawn = _conditions(template, rng, pools, dictionary, _draw_diets(rng, template.kind, template))
    if drawn is None:
        return None
    diets, excluded, required, shown_excluded = drawn
    phrasing = rng.choice(template.phrasings)
    ingredient = (required or excluded or [""])[0]
    text = phrasing.format(
        topic=topic.name,
        diets=_render_diets(diets),
        ingredient=ingredient,
        excluded=shown_excluded or "",
    )
    constraints = QueryConstraints(
        topic=topic.name,
        search_text=" ".join([topic.search_phrase, *required]),
        keywords=[*topic.keywords, *required],
        diets=diets,
        exclude_ingredients=excluded,
        require_ingredients=required,
    )
    count: int | None
    if template.kind == "feasible":
        count = index.satisfying(to_constraints(constraints))
    else:
        count = 0 if template.kind == "empty" else None
    return Proposal(
        kind=template.kind,
        split=split,
        topic_kind=topic_kind if template.kind == "feasible" else None,
        constraints=constraints,
        text=text,
        template_id=template.id,
        candidate_count=count,
    )


def generate(
    *,
    split: Split,
    seed: int,
    topics: Sequence[Topic],
    templates: Sequence[Template],
    dictionary: Dictionary,
    index: GroundTruthIndex,
    existing: Sequence[HasQuery] = (),
    per_template: int = DEFAULT_PER_TEMPLATE,
    attempts: int = DEFAULT_ATTEMPTS,
    fingerprints: Mapping[str, str] | None = None,
) -> GenerationResult:
    """Propose queries for `split`; every proposal has passed `check_query`."""
    rng = random.Random(f"{split}:{seed}")
    pools = _pools(dictionary, index)
    taken_texts = {e.text.strip().lower() for e in existing}
    taken_keys = {_query_key(e.constraints, _kind_of(e)) for e in existing}
    proposals: list[Proposal] = []
    shortfalls: list[Shortfall] = []
    for template in templates:
        groups: tuple[TopicKind | None, ...] = (
            ("concrete", "abstract") if template.kind == "feasible" else (None,)
        )
        for topic_kind in groups:
            found: list[Proposal] = []
            used = 0
            while len(found) < per_template and used < attempts:
                used += 1
                proposal = _candidate(template, topic_kind, split, rng, topics, pools, dictionary, index)
                if proposal is None:
                    continue
                key = _query_key(proposal.constraints, proposal.kind)
                if proposal.text.strip().lower() in taken_texts or key in taken_keys:
                    continue
                if check_query(proposal, dictionary, index):
                    continue
                taken_texts.add(proposal.text.strip().lower())
                taken_keys.add(key)
                found.append(proposal)
            proposals.extend(found)
            if len(found) < per_template:
                shortfalls.append(
                    Shortfall(
                        template.id,
                        topic_kind,
                        len(found),
                        per_template,
                        used,
                        f"attempt budget of {attempts} exhausted",
                    )
                )
                log.warning(
                    "Template %s (%s): %d of %d proposals after %d attempts",
                    template.id,
                    topic_kind or "-",
                    len(found),
                    per_template,
                    used,
                )
    inputs: dict[str, object] = {"seed": seed, "split": split, **(fingerprints or {})}
    return GenerationResult(tuple(proposals), tuple(shortfalls), inputs)
