from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from recipes_rag.errors import EvalInputError
from recipes_rag.eval.queries.model import EvalQuery, QueryConstraints, load_templates


def _constraints(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "topic": "risotto",
        "search_text": "risotto",
        "keywords": ["risotto"],
        "diets": ["vegan"],
        "exclude_ingredients": [],
        "require_ingredients": [],
    }
    return base | overrides


def _query(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "query_id": "dev-feasible-01",
        "text": "vegan risotto",
        "kind": "feasible",
        "split": "dev",
        "topic_kind": "concrete",
        "constraints": _constraints(),
        "candidate_count": 80,
        "template_id": "feasible-diet",
        "status": "active",
    }
    return base | overrides


def test_constraints_have_exactly_the_parser_fields() -> None:
    assert set(QueryConstraints.model_fields) == {
        "topic",
        "search_text",
        "keywords",
        "diets",
        "exclude_ingredients",
        "require_ingredients",
    }


def test_constraints_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        QueryConstraints.model_validate(_constraints(extra="x"))


def test_valid_query() -> None:
    query = EvalQuery.model_validate(_query())
    assert query.supply_d is None
    assert query.replaces is None


@pytest.mark.parametrize(
    "query_id", ["dev-feasible-1", "prod-feasible-01", "dev-vague-01", "DEV-feasible-01"]
)
def test_query_id_format(query_id: str) -> None:
    with pytest.raises(ValidationError):
        EvalQuery.model_validate(_query(query_id=query_id))


def test_query_id_must_match_split_and_kind() -> None:
    with pytest.raises(ValidationError, match="split"):
        EvalQuery.model_validate(_query(query_id="test-feasible-01"))
    with pytest.raises(ValidationError, match="kind"):
        EvalQuery.model_validate(_query(query_id="dev-empty-01"))


def test_topic_kind_is_set_only_for_feasible() -> None:
    with pytest.raises(ValidationError, match="topic_kind"):
        EvalQuery.model_validate(_query(topic_kind=None))
    empty = _query(query_id="dev-empty-01", kind="empty", topic_kind="concrete", candidate_count=0)
    with pytest.raises(ValidationError, match="topic_kind"):
        EvalQuery.model_validate(empty)


def test_candidate_count_is_none_only_for_contradiction() -> None:
    with pytest.raises(ValidationError, match="candidate_count"):
        EvalQuery.model_validate(_query(candidate_count=None))
    contradiction = _query(query_id="dev-contradiction-01", kind="contradiction", topic_kind=None)
    with pytest.raises(ValidationError, match="candidate_count"):
        EvalQuery.model_validate(contradiction)
    ok = _query(query_id="dev-contradiction-01", kind="contradiction", topic_kind=None, candidate_count=None)
    assert EvalQuery.model_validate(ok).candidate_count is None


def test_status_values() -> None:
    for status in ("active", "replaced", "frozen"):
        assert EvalQuery.model_validate(_query(status=status)).status == status
    with pytest.raises(ValidationError):
        EvalQuery.model_validate(_query(status="proposed"))


TEMPLATE = """
[[template]]
id = "{id}"
kind = "{kind}"
condition = "{condition}"
phrasings = {phrasings}
"""


def _templates(tmp_path: Path, *blocks: dict[str, str]) -> Path:
    defaults = {
        "id": "feasible-diet",
        "kind": "feasible",
        "condition": "none",
        "phrasings": '["{diets} {topic}", "a {diets} {topic} dish"]',
    }
    text = "".join(TEMPLATE.format(**(defaults | block)) for block in blocks)
    path = tmp_path / "templates.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_templates(tmp_path: Path) -> None:
    loaded = load_templates(_templates(tmp_path, {}))
    assert loaded[0].id == "feasible-diet"
    assert loaded[0].condition == "none"
    assert len(loaded[0].phrasings) == 2


def test_template_needs_two_phrasings(tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="feasible-diet"):
        load_templates(_templates(tmp_path, {"phrasings": '["{diets} {topic}"]'}))


def test_template_rejects_unknown_condition_and_slot(tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="condition"):
        load_templates(_templates(tmp_path, {"condition": "sometimes"}))
    with pytest.raises(EvalInputError, match="slot"):
        load_templates(_templates(tmp_path, {"phrasings": '["{diets} {dish}", "{topic}"]'}))


def test_template_condition_must_fit_kind(tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="kind"):
        load_templates(_templates(tmp_path, {"kind": "contradiction", "condition": "exclude"}))
    with pytest.raises(EvalInputError, match="kind"):
        load_templates(_templates(tmp_path, {"kind": "feasible", "condition": "contradiction_diet"}))


def test_template_ids_must_be_unique(tmp_path: Path) -> None:
    with pytest.raises(EvalInputError, match="feasible-diet"):
        load_templates(_templates(tmp_path, {}, {}))


def test_shipped_templates_cover_every_kind_and_condition() -> None:
    from recipes_rag.eval.paths import TEMPLATES_PATH

    loaded = load_templates(TEMPLATES_PATH)
    assert {(t.kind, t.condition) for t in loaded} >= {
        ("feasible", "none"),
        ("feasible", "exclude"),
        ("feasible", "require"),
        ("empty", "none"),
        ("empty", "exclude"),
        ("empty", "require"),
        ("contradiction", "contradiction_diet"),
        ("contradiction", "contradiction_exclude"),
    }
    assert all(len(t.phrasings) >= 3 for t in loaded)
