from __future__ import annotations

import logging
from pathlib import Path

import pytest

from recipes_rag.errors import ConfigError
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
