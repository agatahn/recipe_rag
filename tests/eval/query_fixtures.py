"""Shared builders for query tests: a synthetic ground truth, a small topic list and templates."""

from __future__ import annotations

from recipes_rag.core.topics import Topic
from recipes_rag.dictionary import Diet
from recipes_rag.eval.ground_truth import GroundTruthRecord
from recipes_rag.eval.queries.model import Template

ALL_DIETS = frozenset(Diet)


def synthetic_records(n: int = 400) -> list[GroundTruthRecord]:
    """Records with controlled supply: rice and tomato are common, milk and egg less, tofu is absent."""
    records: list[GroundTruthRecord] = []
    for i in range(n):
        terms = {"rice" if i % 2 == 0 else "tomato"}
        diets = set(ALL_DIETS)
        if i % 5 == 0:
            terms |= {"milk", "dairy"}
            diets -= {Diet.DAIRY_FREE, Diet.VEGAN}
        if i % 7 == 0:
            terms |= {"egg"}
            diets -= {Diet.VEGAN}
        if i % 11 == 0:
            terms |= {"flour"}
            diets -= {Diet.GLUTEN_FREE}
        records.append(
            GroundTruthRecord(
                recipe_id=i + 1,
                ner=tuple(sorted(terms)),
                ingredient_terms=frozenset(terms),
                all_terms=frozenset(terms),
                diets=frozenset(diets),
                diets_unknown=frozenset(),
                terms_unknown=frozenset(),
                unaligned_names=0,
            )
        )
    return records


TOPICS = (
    Topic("risotto", "concrete", "Creamy rice dish", "risotto", ("risotto",)),
    Topic("stir fry", "concrete", "Quick pan dish", "stir fry", ("stir", "fry")),
    Topic("asian dish", "abstract", "Dish from Asia", "asian dish", ("asian",)),
)


def _template(template_id: str, kind: str, condition: str, *phrasings: str) -> Template:
    return Template(template_id, kind, condition, phrasings)  # pyright: ignore[reportArgumentType]


TEMPLATES = (
    _template("feasible-none", "feasible", "none", "{diets} {topic}", "a {diets} {topic} recipe"),
    _template(
        "feasible-exclude",
        "feasible",
        "exclude",
        "{diets} {topic} without {ingredient}",
        "a {diets} {topic} that has no {ingredient}",
    ),
    _template(
        "feasible-require",
        "feasible",
        "require",
        "{diets} {topic} with {ingredient}",
        "a {diets} {topic} made with {ingredient}",
    ),
    _template("empty-none", "empty", "none", "{diets} {topic}", "a {diets} {topic} recipe"),
    _template(
        "empty-require",
        "empty",
        "require",
        "{diets} {topic} with {ingredient}",
        "a {diets} {topic} made with {ingredient}",
    ),
    _template(
        "contradiction-diet",
        "contradiction",
        "contradiction_diet",
        "{diets} {topic} with {ingredient}",
        "a {diets} {topic} containing {ingredient}",
    ),
    _template(
        "contradiction-exclude",
        "contradiction",
        "contradiction_exclude",
        "{topic} with {ingredient} but without {excluded}",
        "a {topic} containing {ingredient} and no {excluded}",
    ),
)


def write_topics(path, concrete: int = 18, abstract: int = 18) -> None:
    """A valid topic file with synthetic names (`dish a`, `style a`, ...)."""

    def block(name: str, kind: str) -> str:
        return (
            f'[[topic]]\nname = "{name}"\nkind = "{kind}"\ndescription = "A {name}"\n'
            f'search_phrase = "{name}"\nkeywords = ["{name.split()[0]}"]\n'
        )

    names = [(f"dish {chr(97 + i)}", "concrete") for i in range(concrete)]
    names += [(f"style {chr(97 + i)}", "abstract") for i in range(abstract)]
    path.write_text("\n".join(block(n, k) for n, k in names), encoding="utf-8")


def write_templates(path) -> None:
    blocks = []
    for t in TEMPLATES:
        phrasings = ", ".join(f'"{p}"' for p in t.phrasings)
        blocks.append(
            f'[[template]]\nid = "{t.id}"\nkind = "{t.kind}"\ncondition = "{t.condition}"\n'
            f"phrasings = [{phrasings}]\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")


def make_proposal(
    index,
    kind: str,
    *,
    split: str = "dev",
    topic_kind: str | None = None,
    topic: str = "risotto",
    diets: tuple[Diet, ...] = (),
    exclude: tuple[str, ...] = (),
    require: tuple[str, ...] = (),
):
    """A hand-made proposal whose candidate count is computed from `index`."""
    from recipes_rag.core.contradictions import Constraints
    from recipes_rag.eval.queries.generator import DIET_DISPLAY
    from recipes_rag.eval.queries.model import Proposal, QueryConstraints

    constraints = QueryConstraints(
        topic=topic,
        search_text=" ".join([topic, *require]),
        keywords=[topic, *require],
        diets=list(diets),
        exclude_ingredients=list(exclude),
        require_ingredients=list(require),
    )
    words = [DIET_DISPLAY[d] for d in diets] + [topic]
    if require:
        words += ["with", *require]
    if exclude:
        words += ["without", *exclude]
    hard = Constraints(frozenset(diets), frozenset(exclude), frozenset(require))
    count = {"feasible": lambda: index.satisfying(hard), "empty": lambda: 0}.get(kind, lambda: None)()
    return Proposal(
        kind=kind,  # pyright: ignore[reportArgumentType]
        split=split,  # pyright: ignore[reportArgumentType]
        topic_kind=topic_kind,  # pyright: ignore[reportArgumentType]
        constraints=constraints,
        text=" ".join(words),
        template_id="hand-made",
        candidate_count=count,
    )


def complete_dev_proposals(index) -> list:
    """Proposals that make a complete dev split (4 concrete, 4 abstract, 2 empty, 2 contradiction)."""
    d = Diet
    feasible = [
        ("concrete", (d.VEGAN,), "dish a"),
        ("concrete", (d.VEGETARIAN,), "dish b"),
        ("concrete", (d.GLUTEN_FREE,), "dish c"),
        ("concrete", (d.DAIRY_FREE,), "dish d"),
        ("abstract", (d.NUT_FREE,), "style a"),
        ("abstract", (d.VEGAN, d.NUT_FREE), "style b"),
        ("abstract", (d.GLUTEN_FREE, d.NUT_FREE), "style c"),
        ("abstract", (d.VEGETARIAN, d.NUT_FREE), "style d"),
    ]
    proposals = [
        make_proposal(index, "feasible", topic_kind=kind, diets=diets, topic=topic)
        for kind, diets, topic in feasible
    ]
    proposals += [
        make_proposal(index, "empty", diets=(d.VEGAN,), require=("tofu",), topic="dish e"),
        make_proposal(index, "empty", diets=(d.NUT_FREE,), require=("saffron",), topic="dish f"),
        make_proposal(index, "contradiction", diets=(d.VEGAN,), require=("egg",), topic="dish g"),
        make_proposal(index, "contradiction", diets=(d.VEGAN,), require=("milk",), topic="dish h"),
    ]
    return proposals
