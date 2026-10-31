import sys
from types import SimpleNamespace

import pytest

from recipes_rag.data.download import CSV_NAME, download_recipenlg, find_csv
from recipes_rag.errors import DownloadError


def test_find_csv_searches_recursively(tmp_path):
    nested = tmp_path / "versions" / "1"
    nested.mkdir(parents=True)
    (nested / CSV_NAME).write_text("x", encoding="utf-8")
    assert find_csv(tmp_path) == nested / CSV_NAME
    assert find_csv(tmp_path / "missing") is None


def test_download_skips_when_csv_already_present(tmp_path):
    (tmp_path / CSV_NAME).write_text("x", encoding="utf-8")
    assert download_recipenlg(tmp_path) == tmp_path / CSV_NAME


def test_download_wraps_kaggle_failure(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("401 Unauthorized")

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_download=fail))
    with pytest.raises(DownloadError, match="Kaggle") as exc_info:
        download_recipenlg(tmp_path / "raw")
    assert isinstance(exc_info.value.__cause__, OSError)


def test_download_fails_when_archive_has_no_csv(tmp_path, monkeypatch):
    empty = tmp_path / "downloaded"
    empty.mkdir()
    monkeypatch.setitem(
        sys.modules, "kagglehub", SimpleNamespace(dataset_download=lambda *_a, **_k: str(empty))
    )
    with pytest.raises(DownloadError, match=CSV_NAME):
        download_recipenlg(tmp_path / "raw")
