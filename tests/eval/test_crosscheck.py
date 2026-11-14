"""Cross-check of the system tags against the auxiliary ground truth (spec 003, US1 acceptance 5)."""

from __future__ import annotations

import json
from pathlib import Path

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.crosscheck import build_crosscheck, render_crosscheck_markdown, write_audit_queue
from recipes_rag.eval.ground_truth import GroundTruthRecord

VEGAN = frozenset({Diet.VEGAN})
NONE: frozenset[Diet] = frozenset()


def _gt(
    recipe_id: int,
    *,
    diets: frozenset[Diet] = NONE,
    unknown: frozenset[Diet] = NONE,
    ner: tuple[str, ...] = ("butter",),
) -> GroundTruthRecord:
    return GroundTruthRecord(
        recipe_id=recipe_id,
        ner=ner,
        ingredient_terms=frozenset(),
        all_terms=frozenset(),
        diets=diets,
        diets_unknown=unknown,
        terms_unknown=frozenset(),
        unaligned_names=0,
    )


def _tags(recipe_id: int, diets: frozenset[Diet]) -> RecipeTags:
    return RecipeTags(recipe_id, frozenset(), frozenset(), diets)


def _fixture() -> tuple[list[GroundTruthRecord], dict[int, RecipeTags]]:
    records = [
        _gt(1, diets=VEGAN),  # both satisfy
        _gt(2),  # system satisfies, ground truth violates: missed violation
        _gt(3, diets=VEGAN),  # system violates, ground truth satisfies: false violation
        _gt(4, unknown=VEGAN),  # undecidable
        _gt(5),  # both violate
    ]
    tags = {1: _tags(1, VEGAN), 2: _tags(2, VEGAN), 3: _tags(3, NONE), 4: _tags(4, VEGAN), 5: _tags(5, NONE)}
    return records, tags


def test_counts_per_diet(dictionary: Dictionary) -> None:
    records, tags = _fixture()
    report = build_crosscheck(records, tags, dictionary)
    vegan = next(d for d in report.diets if d.diet == Diet.VEGAN)
    assert (vegan.both, vegan.system_only, vegan.ground_truth_only, vegan.undecidable, vegan.neither) == (
        1,
        1,
        1,
        1,
        1,
    )
    assert {d.diet for d in report.diets} == set(Diet)


def test_audit_queue_lists_ids_sorted(dictionary: Dictionary) -> None:
    records, tags = _fixture()
    report = build_crosscheck(records, tags, dictionary)
    assert report.audit.missed_violations == (2,)
    assert report.audit.false_violations == (3,)


def test_unrecognised_name_share_and_top_names(dictionary: Dictionary) -> None:
    records = [
        _gt(1, ner=("butter", "zzzqx", "zzzqx")),
        _gt(2, ner=("flour", "qqqwz")),
    ]
    tags = {1: _tags(1, NONE), 2: _tags(2, NONE)}
    report = build_crosscheck(records, tags, dictionary)
    assert report.names_total == 5
    assert report.names_unrecognised == 3
    assert report.top_unrecognised[0] == ("zzzqx", 2)
    assert ("qqqwz", 1) in report.top_unrecognised


def test_top_unrecognised_is_capped_at_30(dictionary: Dictionary) -> None:
    names = tuple(f"qqq{chr(97 + i % 26)}{chr(97 + i // 26)}x" for i in range(45))
    report = build_crosscheck([_gt(1, ner=names)], {1: _tags(1, NONE)}, dictionary)
    assert len(report.top_unrecognised) == 30


def test_markdown_holds_counts_names_and_ids_only(dictionary: Dictionary) -> None:
    records, tags = _fixture()
    records[0] = _gt(1, diets=VEGAN, ner=("butter", "zzzqx"))
    text = render_crosscheck_markdown(build_crosscheck(records, tags, dictionary))
    assert "| vegan | 1 | 1 | 1 | 1 | 1 |" in text
    assert "zzzqx" in text
    assert "missed_violations" in text
    assert "2" in text


def test_audit_queue_file(tmp_path: Path, dictionary: Dictionary) -> None:
    records, tags = _fixture()
    path = tmp_path / "reports" / "audit_queue.json"
    write_audit_queue(path, build_crosscheck(records, tags, dictionary).audit)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "false_violations": [3],
        "missed_violations": [2],
    }
