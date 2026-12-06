"""The results report: keys, no recipe text, preliminary marking, determinism (T069, FR-043, FR-043a)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from metrics_fixtures import E1, F1, F2, JUDGED, RESULTS
from report_fixtures import TITLES, report_inputs

from recipes_rag.config import get_settings
from recipes_rag.dictionary import Dictionary
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import cli
from recipes_rag.eval.metrics import commands as metrics_commands
from recipes_rag.eval.metrics.render import render_summary
from recipes_rag.eval.metrics.report import (
    ReportTextError,
    check_splits,
    compute_report,
    summary_has_no_recipe_text,
    write_reports,
)

CONTRACT_KEYS = {
    "run_ids", "split", "fingerprint", "eval_freeze", "variant_freeze", "preliminary", "judges", "subsets",
    "variants", "comparisons", "unknown_shares", "parser_agreement", "refusals", "cost", "latency",
    "embedding_maintenance", "low_supply_queries", "notes",
}  # fmt: skip


def test_the_summary_has_the_top_level_keys_of_the_contract(dictionary: Dictionary) -> None:
    summary = compute_report(report_inputs(dictionary)).summary
    assert set(summary) >= CONTRACT_KEYS


def test_the_summary_carries_every_subset_and_both_bounds(dictionary: Dictionary) -> None:
    summary = compute_report(report_inputs(dictionary)).summary
    assert summary["subsets"] == {
        "all": 3, "d10": 2, "concrete": 2, "abstract": 1, "empty": 1, "contradiction": 1,
    }  # fmt: skip
    v1 = summary["variants"]["v1"]["all"]
    assert v1["combined_p10_lo"] == pytest.approx((0.3 + 0.4 + 0.0) / 3, abs=1e-6)
    assert v1["combined_p10_hi"] == pytest.approx((0.7 + 0.4 + 0.0) / 3, abs=1e-6)
    assert v1["queries"] == 3
    assert summary["variants"]["v1"]["d10"]["queries"] == 2


def test_g1_is_tested_and_g2_is_pending_without_its_variant(dictionary: Dictionary) -> None:
    comparisons = {c["id"]: c for c in compute_report(report_inputs(dictionary)).summary["comparisons"]}
    assert comparisons["G1"]["verdict"] in {"holds", "does_not_hold"}
    assert set(comparisons["G1"]["bounds"]) == {"lower", "upper"}
    assert comparisons["G2"]["verdict"] == "pending"


def test_a_report_over_incomplete_judging_is_preliminary(dictionary: Dictionary) -> None:
    report = compute_report(report_inputs(dictionary))
    assert report.summary["preliminary"] is True  # the fixture has recipes with no judgment (106, 108)


def test_a_fully_judged_run_is_final(dictionary: Dictionary) -> None:
    rows = [r for r in RESULTS if r.query_id == F2]
    queries = [q for q in report_inputs(dictionary).queries if q.query_id == F2]
    inputs = report_inputs(dictionary, results=rows, queries=queries, pool={})
    assert compute_report(inputs).summary["preliminary"] is False


def test_the_summary_names_the_judges_and_the_notes_of_fr_043(dictionary: Dictionary) -> None:
    summary = compute_report(report_inputs(dictionary)).summary
    text = " ".join(summary["notes"] + [summary["judges"]["note"]])
    assert "about 40 recipes" in text
    assert "three `empty` queries" in text
    assert "7 dev runs" in text  # FR-031a: the dev run count and the V1-only tuning note
    assert "only V1 has tunable parts" in text
    assert "laptop" in text  # FR-032: the measurement environment
    assert summary["low_supply_queries"] == ["test-feasible-03"]


def test_a_missing_pair_is_refused_unless_incomplete_is_allowed(dictionary: Dictionary) -> None:
    inputs = report_inputs(dictionary, results=[r for r in RESULTS if (r.variant, r.query_id) != ("v1", F1)])
    with pytest.raises(EvalInputError, match=r"v1 on test-feasible-01"):
        compute_report(inputs)
    allowed = compute_report(replace(inputs, allow_incomplete=True)).summary
    assert allowed["missing_pairs"] == [{"variant": "v1", "query_id": F1}]
    assert allowed["preliminary"] is True


def test_a_with_run_of_another_split_is_a_usage_error() -> None:
    check_splits("test", {"test-b": "test"})
    with pytest.raises(EvalInputError, match="split"):
        check_splits("test", {"dev-x": "dev"})
    with pytest.raises(EvalInputError, match="split"):
        check_splits("dev", {"test-b": "test"})


def test_a_variant_of_a_with_run_is_exploratory_and_never_primary(dictionary: Dictionary) -> None:
    extra = [replace(r, variant="v1_no_filter") for r in RESULTS if r.variant == "v1"]
    summary = compute_report(
        report_inputs(dictionary, with_results=extra, with_run_ids=("test-cccc",))
    ).summary
    comparisons = {c["id"]: c for c in summary["comparisons"]}
    assert comparisons["G2"]["verdict"] == "pending"  # the variant is only in the `--with` run
    exploratory = [c for c in summary["comparisons"] if c.get("exploratory")]
    assert any("v1_no_filter" in c["variants"] and c["cross_freeze"] for c in exploratory)


def test_the_check_flags_a_string_outside_the_allowed_keys() -> None:
    clean = {"run_ids": ["test-a"], "variants": {"v1": {"all": {"queries": 3}}}, "notes": ["fixed note"]}
    assert summary_has_no_recipe_text(clean, TITLES.values()) == []
    leaked = {"variants": {"v1": {"top": {"title": "something"}}}}
    assert summary_has_no_recipe_text(leaked, []) != []


def test_the_check_flags_a_returned_title_inside_an_allowed_string() -> None:
    summary = {"notes": ["see Lemon Soup of the Evening for details"]}
    problems = summary_has_no_recipe_text(summary, TITLES.values())
    assert any("Lemon Soup of the Evening" in p for p in problems)


def test_a_query_text_equal_to_a_title_is_not_a_leak() -> None:
    summary = {"queries": [{"query_id": "q", "text": "Hidden Tofu Curry"}]}
    assert summary_has_no_recipe_text(summary, TITLES.values(), allowed_texts={"Hidden Tofu Curry"}) == []


def test_the_summary_of_the_fixture_run_holds_no_recipe_text(dictionary: Dictionary) -> None:
    inputs = report_inputs(dictionary)
    summary = compute_report(inputs).summary
    texts = {q.text for q in inputs.queries}
    assert summary_has_no_recipe_text(summary, TITLES.values(), allowed_texts=texts) == []


def test_the_writer_aborts_on_a_hit_and_writes_no_summary(dictionary: Dictionary, tmp_path: Path) -> None:
    report = compute_report(report_inputs(dictionary))
    leaking = replace(report, summary={**report.summary, "notes": ["Lemon Soup of the Evening"]})
    with pytest.raises(ReportTextError):
        write_reports(leaking, run_id="test-x", full_dir=tmp_path / "full", summary_dir=tmp_path / "summary",
                      titles=TITLES.values(), allowed_texts=())  # fmt: skip
    assert not (tmp_path / "summary").exists()


def test_two_computations_write_identical_bytes(dictionary: Dictionary, tmp_path: Path) -> None:
    written: list[bytes] = []
    for name in ("a", "b"):
        report = compute_report(report_inputs(dictionary))
        full, md, js = write_reports(
            report, run_id="test-x", full_dir=tmp_path / name / "full", summary_dir=tmp_path / name / "s",
            titles=TITLES.values(), allowed_texts={q.text for q in report_inputs(dictionary).queries},
        )  # fmt: skip
        written.append(full.read_bytes() + md.read_bytes() + js.read_bytes())
    assert written[0] == written[1]


def test_the_written_json_is_the_summary(dictionary: Dictionary, tmp_path: Path) -> None:
    report = compute_report(report_inputs(dictionary))
    _, md, js = write_reports(
        report, run_id="test-x", full_dir=tmp_path / "f", summary_dir=tmp_path / "s",
        titles=TITLES.values(), allowed_texts={q.text for q in report_inputs(dictionary).queries},
    )  # fmt: skip
    loaded: dict[str, Any] = json.loads(js.read_text(encoding="utf-8"))
    assert loaded["run_ids"] == ["test-aaaa1111-bbbb2222"]
    assert md.read_text(encoding="utf-8").startswith("# Results")


def test_the_full_report_may_quote_titles_but_the_summary_may_not(
    dictionary: Dictionary, tmp_path: Path
) -> None:
    report = compute_report(report_inputs(dictionary))
    full, md, js = write_reports(
        report, run_id="test-x", full_dir=tmp_path / "f", summary_dir=tmp_path / "s",
        titles=TITLES.values(), allowed_texts={q.text for q in report_inputs(dictionary).queries},
    )  # fmt: skip
    assert "Lemon Soup of the Evening" in full.read_text(encoding="utf-8")
    for path in (md, js):
        assert "Lemon Soup of the Evening" not in path.read_text(encoding="utf-8")


def test_the_empty_query_with_returned_recipes_is_listed(dictionary: Dictionary) -> None:
    refusals = compute_report(report_inputs(dictionary)).summary["refusals"]
    assert refusals["v1"]["empty_admitted"] == [E1]
    assert refusals["v1"]["contradiction_correct"] == 1
    assert refusals["v1"]["false_refusals"] == 1
    assert JUDGED is not None


# --- the local reranker in the report (005-local-reranker) ---------------------------------------

RERANKER_INFO = {
    "model_id": "cross-encoder/ettin-reranker-150m-v1",
    "revision": "025501c4e0f9bbeb4c5b198318e0089ff061cc14",
    "device": "cuda",
    "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
    "dtype": "float16",
    "max_length": 4096,
    "batch_size": 16,
    "instruction_version": None,
    "instruction_sha256": None,
}


def _section(markdown: str, heading: str) -> str:
    body = markdown.split(f"## {heading}", 1)[1]
    return body.split("\n## ", 1)[0]


def _rendered(inputs: Any) -> tuple[dict[str, Any], str]:
    summary = compute_report(inputs).summary
    return summary, render_summary(summary)


@pytest.mark.parametrize(
    ("info", "where"),
    [
        (RERANKER_INFO, "NVIDIA GeForce RTX 3060 Laptop GPU"),
        ({**RERANKER_INFO, "device": "cpu", "device_name": "cpu", "dtype": "float32"}, "cpu"),
    ],
)
def test_latency_note_names_local_reranker_device(
    dictionary: Dictionary, info: dict[str, Any], where: str
) -> None:
    """AC-6.3: the Latency section says the reranker runs locally, on which device; the model name adds
    no recipe text to the committed summary."""
    summary, markdown = _rendered(report_inputs(dictionary, reranker=info))
    assert f"the reranker runs locally on {where}" in _section(markdown, "Latency")
    texts = {q.text for q in report_inputs(dictionary).queries}
    assert summary_has_no_recipe_text(summary, TITLES.values(), allowed_texts=texts) == []
    _, plain = _rendered(report_inputs(dictionary))
    assert "the reranker runs locally" not in plain


def test_cost_section_sc008_line_test_runs(dictionary: Dictionary) -> None:
    """AC-6.3, AC-9.2: a test run's Cost section judges SC-008 on the summed call cost; a dev run's
    does not."""
    _, cheap = _rendered(report_inputs(dictionary, llm_cost_rows=[("v1", 0.2), ("v0_titan", 0.001)]))
    assert "SC-008 (≤ 10 USD): pass" in _section(cheap, "Cost")
    _, dear = _rendered(report_inputs(dictionary, llm_cost_rows=[("v1", 6.0), ("v0_titan", 4.5)]))
    assert "SC-008 (≤ 10 USD): fail" in _section(dear, "Cost")
    _, dev = _rendered(report_inputs(dictionary, split="dev"))
    assert "SC-008" not in dev


def test_supersedes_note(dictionary: Dictionary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-6.3: `report results --supersedes RUN_ID` adds a note that the named run's numbers were
    preliminary and are superseded."""
    old = "test-ee37d755-a0b0d77d"
    args = cli.build_parser().parse_args(
        ["--data-dir", str(tmp_path), "report", "results", "--run", "test-aaaa1111-bbbb2222",
         "--supersedes", old]
    )  # fmt: skip
    monkeypatch.setattr(metrics_commands, "assert_frozen", lambda settings: None)
    # run through the command with a fake loader, so no database is needed
    metrics_commands.results_command(
        args,
        get_settings(env_file=None),
        load=lambda *a, **k: report_inputs(dictionary),
        summary_dir=tmp_path / "results",
    )
    written = json.loads((tmp_path / "results" / "test-aaaa1111-bbbb2222.json").read_text(encoding="utf-8"))
    (note,) = [n for n in written["notes"] if old in n]
    assert "preliminary" in note.lower()
    assert "supersede" in note.lower()


def test_old_summary_without_reranker_or_with_hosting_renders(dictionary: Dictionary) -> None:
    """F8: summaries written before this feature still render: no reranker information, or a leftover
    `reranker_hosting` block."""
    summary = dict(compute_report(report_inputs(dictionary)).summary)
    summary.pop("reranker", None)
    assert render_summary(summary).startswith("# Results")
    summary["reranker_hosting"] = {"sessions": 1, "cost_usd": 2.5, "uptime_s": 900}
    assert render_summary(summary).startswith("# Results")


def test_sc008_judges_the_cost_of_the_run_alone(dictionary: Dictionary) -> None:
    """AC-9.2: with `run_cost_usd` known, the cost rows (which hold the `--with` runs) do not count."""
    dear_rows = [("v1", 6.0), ("v0_titan", 4.5)]
    _, passing = _rendered(report_inputs(dictionary, run_cost_usd=0.2, llm_cost_rows=dear_rows))
    assert "SC-008 (≤ 10 USD): pass" in _section(passing, "Cost")
    _, failing = _rendered(report_inputs(dictionary, run_cost_usd=10.5, llm_cost_rows=[("v1", 0.2)]))
    assert "SC-008 (≤ 10 USD): fail" in _section(failing, "Cost")
