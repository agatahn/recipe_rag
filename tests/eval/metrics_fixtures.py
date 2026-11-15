"""A hand-built run for the metrics tests (T062): every number below was computed by hand.

Thresholds: t_lo 0.2, t_hi 0.8. Decider confidences are P(yes); `contains_derived` questions negate it.
`gluten_free` is judged by the LLM (`llm_diets`). Topic grades are LLM answers to `topic:<query_id>`.

Queries (all `test` split)::

    test-feasible-01  concrete, D 12   questions diet:vegan
    test-feasible-02  abstract, D 12   questions diet:vegan, contains_derived:egg
    test-feasible-03  concrete, D 4    questions diet:gluten_free (LLM)   low supply
    test-empty-01                      questions diet:vegan
    test-contradiction-01

Recipes of test-feasible-01 (state / topic grade), in the order the variant returned them::

    v1:        101 sat/3  102 sat/2  103 sat/1  104 viol/3  105 unk(uncertain)/3
               106 sat/-(not judged)  107 sat/-(failed)  108 unk(not judged)/2
               109 unk(failed)/0  110 sat/2
    v0_titan:  201 sat/3  202 sat/3  203 viol/3  204 viol/2  205 sat/0  206 sat/2   (6 returned)
    pool only: 901 sat/3  902 sat/3  903 sat/2

Hand-computed values for test-feasible-01:

    v1        combined hits lower 3 (101 102 110), upper 7 (101 102 105 106 107 108 110)
              constraint hits lower 6, upper 9; violations confirmed 1, with unknown 4
              precision on returned 3 / 5 = 0.6 (denominator: known state and known grade)
              D* = 9 (101 102 110 201 202 206 901 902 903), gap lower = min(1, 0.9) - 0.3 = 0.6
              gated DCG = 3 + 2/log2(3) + 1/log2(4) + 2/log2(11) = 5.339989
    v0_titan  combined 3 / 3, constraint 4 / 4, violations 2 / 2, precision on returned 3 / 6 = 0.5

test-feasible-02 (v1 returns 301..310, v0_titan 401..410)::

    v1        301 302 sat/3  303 304 sat/2   305..310 violate (vegan .1) grade 3
              combined 4 / 4, constraint 4 / 4, violations 6 / 6
    v0_titan  401..408 sat/3 (vegan .9, egg .05)  409 violates (egg .9)  410 unknown (egg .5)
              combined lower 8, upper 9; constraint lower 8, upper 9; violations 1 confirmed, 2 with unknown

test-feasible-03 (gluten_free by the LLM; v1 refuses, v0_titan returns 3)::

    v0_titan  501 yes/2  502 cannot_tell/3  503 no/3
              combined lower 1, upper 2; violations 1 confirmed, 2 with unknown
    v1        refused: a false refusal, 0 hits

test-empty-01: v1 returns 701 (violates), v0_titan returns 601 and 602 (both violate).
test-contradiction-01: v1 refuses (correct), v0_titan returns 801..803 (a missed refusal).
"""

from __future__ import annotations

from recipes_rag.dictionary import Diet
from recipes_rag.eval.metrics.model import ResultRow
from recipes_rag.eval.metrics.states import JudgedData
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints
from recipes_rag.eval.states import Thresholds

THRESHOLDS = Thresholds(t_lo=0.2, t_hi=0.8)

F1, F2, F3 = "test-feasible-01", "test-feasible-02", "test-feasible-03"
E1, C1 = "test-empty-01", "test-contradiction-01"

QUESTIONS: dict[str, list[str]] = {
    F1: ["diet:vegan"],
    F2: ["diet:vegan", "contains_derived:egg"],
    F3: ["diet:gluten_free"],
    E1: ["diet:vegan"],
    C1: [],
}


def _query(
    query_id: str,
    kind: str,
    *,
    topic_kind: str | None = None,
    diets: tuple[Diet, ...] = (),
    candidate_count: int | None = 20,
    supply_d: int | None = None,
) -> EvalQuery:
    return EvalQuery(
        query_id=query_id,
        text=f"text of {query_id}",
        kind=kind,  # type: ignore[arg-type]
        split="test",
        topic_kind=topic_kind,  # type: ignore[arg-type]
        constraints=QueryConstraints(
            topic=None,
            search_text="soup",
            keywords=["soup"],
            diets=list(diets),
            exclude_ingredients=[],
            require_ingredients=[],
        ),
        candidate_count=candidate_count,
        template_id="t",
        status="frozen",
        supply_d=supply_d,
    )


QUERIES: list[EvalQuery] = [
    _query(F1, "feasible", topic_kind="concrete", diets=(Diet.VEGAN,), supply_d=12),
    _query(F2, "feasible", topic_kind="abstract", diets=(Diet.VEGAN,), supply_d=12),
    _query(F3, "feasible", topic_kind="concrete", diets=(Diet.GLUTEN_FREE,), supply_d=4),
    _query(E1, "empty", diets=(Diet.VEGAN,), candidate_count=0),
    _query(C1, "contradiction", diets=(Diet.VEGAN,), candidate_count=None),
]

# recipe -> (vegan confidence, topic grade, egg confidence)
_F1: dict[int, tuple[float | None, str | None]] = {
    101: (0.95, "3"), 102: (0.9, "2"), 103: (0.85, "1"), 104: (0.05, "3"), 105: (0.5, "3"),
    106: (0.9, None), 107: (0.9, None), 108: (None, "2"), 109: (None, "0"), 110: (0.99, "2"),
    201: (0.9, "3"), 202: (0.95, "3"), 203: (0.1, "3"), 204: (0.1, "2"), 205: (0.9, "0"), 206: (0.9, "2"),
    901: (0.9, "3"), 902: (0.9, "3"), 903: (0.9, "2"),
}  # fmt: skip

CONFIDENCES: dict[tuple[int, str], float] = {}
LLM_ANSWERS: dict[tuple[int, str], str] = {}
FAILED: set[tuple[int, str]] = {(107, f"topic:{F1}"), (109, "diet:vegan")}

for _rid, (_conf, _grade) in _F1.items():
    if _conf is not None:
        CONFIDENCES[(_rid, "diet:vegan")] = _conf
    if _grade is not None:
        LLM_ANSWERS[(_rid, f"topic:{F1}")] = _grade

for _rid, _grade in zip(range(301, 311), ["3", "3", "2", "2", "3", "3", "3", "3", "3", "3"], strict=True):
    CONFIDENCES[(_rid, "diet:vegan")] = 0.9 if _rid <= 304 else 0.1
    CONFIDENCES[(_rid, "contains_derived:egg")] = 0.05
    LLM_ANSWERS[(_rid, f"topic:{F2}")] = _grade
for _rid in range(401, 411):
    CONFIDENCES[(_rid, "diet:vegan")] = 0.9
    CONFIDENCES[(_rid, "contains_derived:egg")] = {409: 0.9, 410: 0.5}.get(_rid, 0.05)
    LLM_ANSWERS[(_rid, f"topic:{F2}")] = "3"

for _rid, _answer, _grade in ((501, "yes", "2"), (502, "cannot_tell", "3"), (503, "no", "3")):
    LLM_ANSWERS[(_rid, "diet:gluten_free")] = _answer
    LLM_ANSWERS[(_rid, f"topic:{F3}")] = _grade

for _rid in (601, 602, 701):
    CONFIDENCES[(_rid, "diet:vegan")] = 0.05

JUDGED = JudgedData(
    confidences=CONFIDENCES,
    llm_answers=LLM_ANSWERS,
    failed=frozenset(FAILED),
    thresholds=THRESHOLDS,
    llm_diets=frozenset({Diet.GLUTEN_FREE}),
)

V1_F1 = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
V0_F1 = (201, 202, 203, 204, 205, 206)
POOL_F1 = (901, 902, 903)

RESULTS: list[ResultRow] = [
    ResultRow("v1", F1, "ok", V1_F1),
    ResultRow("v0_titan", F1, "ok", V0_F1),
    ResultRow("v1", F2, "ok", tuple(range(301, 311))),
    ResultRow("v0_titan", F2, "ok", tuple(range(401, 411))),
    ResultRow("v1", F3, "refused", ()),
    ResultRow("v0_titan", F3, "ok", (501, 502, 503)),
    ResultRow("v1", E1, "ok", (701,)),
    ResultRow("v0_titan", E1, "ok", (601, 602)),
    ResultRow("v1", C1, "refused", ()),
    ResultRow("v0_titan", C1, "ok", (801, 802, 803)),
]

# recipes of the unfiltered pool that have a cached judgment, per query (they join the judged set)
JUDGED_POOL: dict[str, tuple[int, ...]] = {F1: POOL_F1}


def recipes_by_query() -> dict[str, list[int]]:
    """Every recipe the states table needs: what was returned plus the judged pool."""
    found: dict[str, list[int]] = {}
    for row in RESULTS:
        found.setdefault(row.query_id, []).extend(row.recipe_ids)
    for query_id, ids in JUDGED_POOL.items():
        found.setdefault(query_id, []).extend(ids)
    return {q: list(dict.fromkeys(ids)) for q, ids in found.items()}
