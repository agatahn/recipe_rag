from __future__ import annotations

import argparse
import logging

import pytest

from recipes_rag.config import Settings
from recipes_rag.errors import EvalInputError
from recipes_rag.eval import cli


def _register_probe(behaviour: str):
    """A registrar adding a `probe` subcommand whose run function does `behaviour`."""

    def run(args: argparse.Namespace, settings: Settings) -> bool | None:
        assert isinstance(settings, Settings)
        if behaviour == "raise":
            raise EvalInputError("sheet is broken")
        return behaviour != "fail"

    def register(subparsers: argparse._SubParsersAction) -> None:  # pyright: ignore[reportPrivateUsage]
        parser = subparsers.add_parser("probe", help="test probe")
        parser.set_defaults(run=run)

    return register


@pytest.fixture
def isolated_registrars(monkeypatch: pytest.MonkeyPatch):
    def install(behaviour: str) -> None:
        monkeypatch.setattr(cli, "REGISTRARS", [_register_probe(behaviour)])

    return install


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(["--help"])
    assert info.value.code == 0
    assert "recipes-eval" in capsys.readouterr().out


def test_unknown_subcommand_exits_two() -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(["no-such-command"])
    assert info.value.code == 2


def test_success_returns_zero(isolated_registrars) -> None:
    isolated_registrars("ok")
    assert cli.main(["probe"]) == 0


def test_recipes_rag_error_exits_two_and_logs_one_line(
    isolated_registrars, caplog: pytest.LogCaptureFixture
) -> None:
    isolated_registrars("raise")
    with caplog.at_level(logging.ERROR):
        assert cli.main(["probe"]) == 2
    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert messages == ["sheet is broken"]


def test_failed_check_exits_one(isolated_registrars) -> None:
    isolated_registrars("fail")
    assert cli.main(["probe"]) == 1


def test_logging_is_configured_only_inside_main(isolated_registrars, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(1))
    assert calls == []  # importing the module configured nothing
    isolated_registrars("ok")
    cli.main(["probe"])
    assert calls == [1]


# --- ground-truth subcommand -------------------------------------------------------------------------


def test_ground_truth_command_writes_reports(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from contextlib import contextmanager

    import pandas as pd

    from recipes_rag.dictionary.model import RecipeTags
    from recipes_rag.eval import ground_truth_job

    sample = tmp_path / "sample.parquet"
    pd.DataFrame(
        {
            "id": pd.Series([1, 2], dtype="int64"),
            "ingredients": [["1 cup butter"], ["1 cup rice"]],
            "NER": [["butter"], ["rice"]],
        }
    ).to_parquet(sample, index=False)

    class FakeStore:
        def __init__(self) -> None:
            self.written: list = []

        def check_same_ids(self, ids) -> None:
            assert sorted(ids) == [1, 2]

        def write_ground_truth(self, records) -> int:
            self.written = list(records)
            return len(self.written)

        def read_system_tags(self) -> dict[int, RecipeTags]:
            return {
                1: RecipeTags(1, frozenset({"butter"}), frozenset({"butter"}), frozenset()),
                2: RecipeTags(2, frozenset({"rice"}), frozenset({"rice"}), frozenset()),
            }

    fake = FakeStore()

    @contextmanager
    def fake_open_store(settings):
        yield fake

    monkeypatch.setattr(ground_truth_job, "open_store", fake_open_store)
    data_dir = tmp_path / "data"
    with caplog.at_level(logging.INFO):
        code = cli.main(["--data-dir", str(data_dir), "ground-truth", "--sample", str(sample)])
    assert code == 0
    reports = data_dir / "eval" / "reports"
    assert (reports / "crosscheck.md").is_file()
    assert (reports / "audit_queue.json").is_file()
    assert len(fake.written) == 2
    assert any("2" in r.getMessage() and "ground truth" in r.getMessage().lower() for r in caplog.records)


# --- title-report and queries subcommands ------------------------------------------------------------------


class MemoryQueryStore:
    def __init__(self) -> None:
        self.queries: list = []

    def read_queries(self) -> list:
        return sorted(self.queries, key=lambda q: q.query_id)

    def write_queries(self, queries) -> int:
        by_id = {q.query_id: q for q in self.queries}
        by_id.update({q.query_id: q for q in queries})
        self.queries = list(by_id.values())
        return len(queries)


@pytest.fixture
def query_session(monkeypatch: pytest.MonkeyPatch, dictionary):
    from contextlib import contextmanager

    from query_fixtures import synthetic_records

    from recipes_rag.eval.queries import commands
    from recipes_rag.eval.queries.index import MemoryIndex

    memory_store = MemoryQueryStore()
    index = MemoryIndex(synthetic_records(), dictionary)

    @contextmanager
    def fake_open_session(settings, dictionary, data_dir):
        yield commands.QuerySession(
            index=index,
            store=memory_store,
            support=lambda query, case: 5,
            fingerprints={"ground_truth": "sha256:g"},
            conn=None,  # pyright: ignore[reportArgumentType]
        )

    monkeypatch.setattr(commands, "open_session", fake_open_session)
    return memory_store, index


def test_title_report_command(tmp_path) -> None:
    import pandas as pd

    sample = tmp_path / "sample.parquet"
    pd.DataFrame({"title": ["Chicken Risotto", "Mushroom Risotto"]}).to_parquet(sample, index=False)
    code = cli.main(["--data-dir", str(tmp_path / "data"), "title-report", "--sample", str(sample)])
    assert code == 0
    report = (tmp_path / "data" / "eval" / "reports" / "title_words.md").read_text(encoding="utf-8")
    assert "risotto" in report


def test_propose_writes_a_sheet_without_recipe_data(tmp_path, query_session) -> None:
    import tomllib

    from query_fixtures import write_templates, write_topics

    topics, templates = tmp_path / "topics.toml", tmp_path / "templates.toml"
    write_topics(topics)
    write_templates(templates)
    argv = [
        "--data-dir",
        str(tmp_path / "data"),
        "queries",
        "propose",
        "--split",
        "dev",
        "--seed",
        "1",
        "--topics",
        str(topics),
        "--templates",
        str(templates),
        "--queries-file",
        str(tmp_path / "queries.json"),
    ]
    assert cli.main(argv) == 0
    sheet = tmp_path / "data" / "eval" / "sheets" / "queries_dev_1.toml"
    data = tomllib.loads(sheet.read_text(encoding="utf-8"))
    assert data["kind"] == "queries"
    assert data["seed"] == 1
    assert data["item"]
    for item in data["item"]:
        assert {"text", "kind", "diets", "search_text", "keywords"} <= set(item)
        assert not {"recipe_id", "recipe_ids", "title", "ingredients", "directions"} & set(item)
        assert item["approved"] == ""
    # same seed and inputs: the same items in the same order (only the creation time differs)
    first = sheet.read_text(encoding="utf-8").split("[[item]]", 1)[1]
    sheet.unlink()
    assert cli.main(argv) == 0
    assert sheet.read_text(encoding="utf-8").split("[[item]]", 1)[1] == first


def _approved_sheet(tmp_path, proposals):
    from recipes_rag.eval.queries import commands

    sheet = tmp_path / "queries_dev_1.toml"
    commands.export_proposals(sheet, proposals, seed=1, created_at="2026-11-08T10:00:00+00:00")
    sheet.write_text(
        sheet.read_text(encoding="utf-8").replace('approved = ""', "approved = true"), encoding="utf-8"
    )
    return sheet


def test_import_of_a_complete_split_logs_the_counts_and_exits_zero(
    tmp_path, query_session, caplog: pytest.LogCaptureFixture
) -> None:
    from query_fixtures import complete_dev_proposals

    memory_store, index = query_session
    sheet = _approved_sheet(tmp_path, complete_dev_proposals(index))
    queries_file = tmp_path / "queries.json"
    with caplog.at_level(logging.INFO):
        code = cli.main(["queries", "import", str(sheet), "--queries-file", str(queries_file)])
    assert code == 0
    assert len(memory_store.queries) == 12
    assert queries_file.is_file()
    assert any("feasible/concrete" in r.getMessage() and "4" in r.getMessage() for r in caplog.records)


def test_import_of_an_incomplete_split_exits_one_and_logs_what_is_missing(
    tmp_path, query_session, caplog: pytest.LogCaptureFixture
) -> None:
    from query_fixtures import complete_dev_proposals

    memory_store, index = query_session
    sheet = _approved_sheet(tmp_path, complete_dev_proposals(index)[:9])
    with caplog.at_level(logging.INFO):
        code = cli.main(["queries", "import", str(sheet), "--queries-file", str(tmp_path / "queries.json")])
    assert code == 1
    assert len(memory_store.queries) == 9
    assert any("missing" in r.getMessage() for r in caplog.records)


def test_queries_load_reads_the_file_into_the_store(tmp_path, query_session) -> None:
    from query_fixtures import complete_dev_proposals

    memory_store, index = query_session
    sheet = _approved_sheet(tmp_path, complete_dev_proposals(index))
    queries_file = tmp_path / "queries.json"
    assert cli.main(["queries", "import", str(sheet), "--queries-file", str(queries_file)]) == 0
    imported = memory_store.read_queries()
    memory_store.queries.clear()
    assert cli.main(["queries", "load", "--queries-file", str(queries_file)]) == 0
    assert memory_store.read_queries() == imported


# --- judge subcommand (T059) -------------------------------------------------------------------------------


class _FakeDecider:
    version = "decider|StrandsAgents/strands-decider-2B-hobson-v21@2b52a62|base@b1485b2|q1|guide2"

    def judge(self, recipe, questions, *, run_id):  # pragma: no cover - `judge check` never judges
        raise AssertionError("unexpected call")


class _FakeClaude:
    name = "claude_code"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.closed = False

    def calibrate(self) -> int:
        if self.error:
            raise self.error
        return 845

    def close(self) -> None:
        self.closed = True

    def complete(self, system, user, schema):  # pragma: no cover - not used by `judge check`
        raise AssertionError("unexpected call")


class _FakeBedrock:
    name = "bedrock"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def complete(self, system, user, schema):
        from decimal import Decimal

        from recipes_rag.eval.judges.base import LlmReply

        if self.error:
            raise self.error
        return LlmReply(
            {"answer": "yes"},
            "raw",
            "eu.anthropic.claude-sonnet-4-6",
            "bedrock",
            120,
            9,
            400,
            Decimal("0.0005"),
        )


@pytest.fixture
def judge_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    from test_guide import _guide_text

    from recipes_rag.eval.judges import commands

    guide = tmp_path / "guide.toml"
    guide.write_text(_guide_text(), encoding="utf-8")

    def install(claude: _FakeClaude | None = None, bedrock: _FakeBedrock | None = None):
        fakes = commands.Factories(
            decider=lambda settings, version: _FakeDecider(),
            claude=lambda settings: claude or _FakeClaude(),
            bedrock=lambda settings: bedrock or _FakeBedrock(),
        )
        monkeypatch.setattr(commands, "FACTORIES", fakes)
        return str(guide)

    return install


def test_judge_check_logs_the_decider_version_and_the_claude_code_baseline(
    judge_env, caplog: pytest.LogCaptureFixture
) -> None:
    guide = judge_env()
    with caplog.at_level(logging.INFO):
        assert cli.main(["judge", "--guide", guide, "check"]) == 0
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "decider|StrandsAgents/strands-decider-2B-hobson-v21@2b52a62|base@b1485b2|q1|guide2" in text
    assert "baseline 845 input tokens" in text
    assert "Bedrock" not in text


def test_judge_check_with_bedrock_logs_one_bedrock_answer(
    judge_env, caplog: pytest.LogCaptureFixture
) -> None:
    guide = judge_env()
    with caplog.at_level(logging.INFO):
        assert cli.main(["judge", "--guide", guide, "check", "--backend", "bedrock"]) == 0
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Bedrock ready" in text
    assert "eu.anthropic.claude-sonnet-4-6" in text


def test_judge_check_releases_the_claude_working_directory(judge_env) -> None:
    claude = _FakeClaude()
    guide = judge_env(claude=claude)
    cli.main(["judge", "--guide", guide, "check"])
    assert claude.closed


def test_not_signed_in_claude_code_exits_two_with_a_configuration_message(
    judge_env, caplog: pytest.LogCaptureFixture
) -> None:
    from recipes_rag.errors import JudgeConfigError

    guide = judge_env(
        claude=_FakeClaude(JudgeConfigError("Claude Code is not signed in (run `claude`, then /login)"))
    )
    with caplog.at_level(logging.ERROR):
        assert cli.main(["judge", "--guide", guide, "check"]) == 2
    assert any("/login" in r.getMessage() for r in caplog.records)


def test_bedrock_access_denied_exits_two(judge_env, caplog: pytest.LogCaptureFixture) -> None:
    from recipes_rag.errors import JudgeConfigError

    guide = judge_env(bedrock=_FakeBedrock(JudgeConfigError("AccessDeniedException calling the model")))
    with caplog.at_level(logging.ERROR):
        assert cli.main(["judge", "--guide", guide, "check", "--backend", "bedrock"]) == 2
    assert any("AccessDenied" in r.getMessage() for r in caplog.records)


def test_an_invalid_guide_exits_two(judge_env, tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    judge_env()
    broken = tmp_path / "broken.toml"
    broken.write_text("version = 1\n", encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        assert cli.main(["judge", "--guide", str(broken), "check"]) == 2


def test_judge_run_requires_a_judge_choice() -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(["judge", "run"])
    assert info.value.code == 2
