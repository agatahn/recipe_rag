from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fakes import FakeEncoder, InMemoryStore

from recipes_rag.config import get_settings
from recipes_rag.core.embeddings import EmbeddingModel
from recipes_rag.errors import ConfigError
from recipes_rag.index import embed as embed_cli
from recipes_rag.index import load_index as load_cli
from recipes_rag.index.loader import LoadResult


class DummyConn:
    def __enter__(self) -> DummyConn:
        return self

    def __exit__(self, *_: object) -> None:
        return None


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(load_cli, "get_settings", lambda: object())
    monkeypatch.setattr(load_cli, "connect", lambda _settings: DummyConn())
    monkeypatch.setattr(load_cli, "apply_schema", lambda _conn: calls.append("schema"))
    return calls


def test_load_index_success(
    no_database: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def fake_load(_conn: object, sample: Path, tags: Path) -> LoadResult:
        no_database.append(f"load {sample.name} {tags.name}")
        return LoadResult(inserted=3, updated=1, unchanged=2)

    monkeypatch.setattr(load_cli, "load_index", fake_load)
    caplog.set_level(logging.INFO)
    code = load_cli.main(["--sample", str(tmp_path / "s.parquet"), "--tags", str(tmp_path / "t.parquet")])
    assert code == 0
    assert no_database == ["schema", "load s.parquet t.parquet"]
    assert "inserted=3 updated=1 unchanged=2 total=6" in caplog.text


def test_load_index_missing_file_exits_1(
    no_database: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "missing.parquet"
    code = load_cli.main(["--sample", str(missing), "--tags", str(missing)])
    assert code == 1
    assert str(missing) in caplog.text


def test_load_index_config_error_exits_1(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> object:
        raise ConfigError("invalid settings: titan_concurrency")

    monkeypatch.setattr(load_cli, "get_settings", broken)
    assert load_cli.main([]) == 1
    assert "titan_concurrency" in caplog.text


# --- embed-recipes -------------------------------------------------------------------------------


@pytest.fixture
def fake_embedding(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    state: dict[str, object] = {"store": InMemoryStore(texts={i: "w " * i for i in range(1, 31)})}

    def build_encoder(model: EmbeddingModel, _settings: object) -> FakeEncoder:
        encoder = FakeEncoder(model, explode_on_call=state.get("explode"))  # type: ignore[arg-type]
        state["encoder"] = encoder
        return encoder

    @contextmanager
    def open_store(_settings: object) -> Iterator[InMemoryStore]:
        yield state["store"]  # type: ignore[misc]

    monkeypatch.setattr(embed_cli, "get_settings", lambda: get_settings(env_file=None))
    monkeypatch.setattr(embed_cli, "build_encoder", build_encoder)
    monkeypatch.setattr(embed_cli, "open_store", open_store)
    monkeypatch.setattr(embed_cli, "count_truncated", lambda _encoder, texts: sum(len(t) > 40 for t in texts))
    return state


def test_embed_requires_a_known_model() -> None:
    with pytest.raises(SystemExit):
        embed_cli.parse_args([])
    with pytest.raises(SystemExit):
        embed_cli.parse_args(["--model", "openai"])


def test_limit_and_benchmark_are_exclusive() -> None:
    with pytest.raises(SystemExit):
        embed_cli.parse_args(["--model", "bge", "--limit", "5", "--benchmark", "5"])


def test_benchmark_without_value_means_1000() -> None:
    assert embed_cli.parse_args(["--model", "qwen", "--benchmark"]).benchmark == 1000
    assert embed_cli.parse_args(["--model", "qwen"]).benchmark is None


def test_embed_full_run_writes_records_and_summary(fake_embedding: dict[str, object], tmp_path: Path) -> None:
    assert embed_cli.main(["--model", "bge", "--data-dir", str(tmp_path)]) == 0
    store = fake_embedding["store"]
    assert isinstance(store, InMemoryStore)
    assert len(store.vectors["emb_bge"]) == 30
    record = json.loads((tmp_path / "stats" / "embedding_runs.jsonl").read_text(encoding="utf-8"))
    assert record["model_key"] == "bge"
    assert record["mode"] == "full"
    assert record["embedded"] == 30
    assert record["truncated"] == sum(len("w " * i) > 40 for i in range(1, 31))
    summary = (tmp_path / "stats" / "embeddings.md").read_text(encoding="utf-8")
    assert "| bge | 30 / 30 | 1 |" in summary
    assert "| qwen | 0 / 30 | 0 |" in summary


def test_embed_limit_and_benchmark_modes(fake_embedding: dict[str, object], tmp_path: Path) -> None:
    assert embed_cli.main(["--model", "qwen", "--limit", "7", "--data-dir", str(tmp_path)]) == 0
    assert embed_cli.main(["--model", "qwen", "--benchmark", "10", "--data-dir", str(tmp_path)]) == 0
    lines = (tmp_path / "stats" / "embedding_runs.jsonl").read_text(encoding="utf-8").splitlines()
    modes = [json.loads(line)["mode"] for line in lines]
    assert modes == ["limit", "benchmark"]
    store = fake_embedding["store"]
    assert isinstance(store, InMemoryStore)
    assert len(store.vectors["emb_qwen"]) == 7
    assert json.loads(lines[0]).get("truncated") is None  # truncation is counted for bge only


def test_embed_interrupt_exits_130(fake_embedding: dict[str, object], tmp_path: Path) -> None:
    fake_embedding["explode"] = 1
    assert embed_cli.main(["--model", "bge", "--data-dir", str(tmp_path)]) == 130
    assert not (tmp_path / "stats" / "embedding_runs.jsonl").exists()


def test_embed_titan_records_tokens_and_cost(fake_embedding: dict[str, object], tmp_path: Path) -> None:
    assert embed_cli.main(["--model", "titan", "--data-dir", str(tmp_path)]) == 0
    record = json.loads((tmp_path / "stats" / "embedding_runs.jsonl").read_text(encoding="utf-8"))
    expected_tokens = sum(len(("w " * i).split()) for i in range(1, 31))
    assert record["input_tokens"] == expected_tokens
    assert record["cost_usd"] == round(expected_tokens * 0.20 / 1_000_000, 4)
    assert record["price_source"] == "AWS Price List 2026-11-02, eu-central-1 on-demand"
    assert record["truncated"] is None


def test_embed_titan_without_credentials_reads_no_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def no_store(_settings: object) -> object:
        raise AssertionError("the store must not be opened without credentials")

    monkeypatch.setattr(embed_cli, "get_settings", lambda: get_settings(env_file=None))
    monkeypatch.setattr(embed_cli, "open_store", no_store)
    monkeypatch.setattr("boto3.Session.get_credentials", lambda _self: None)
    assert embed_cli.main(["--model", "titan", "--data-dir", str(tmp_path)]) == 1
    assert "AWS credentials" in caplog.text
