from __future__ import annotations

from pathlib import Path

from recipes_rag.eval.fingerprints import canonical_json, sha256_file


def test_canonical_json_sorts_keys_and_is_stable() -> None:
    a = canonical_json({"b": 1, "a": [3, 2], "c": {"y": 1, "x": 2}})
    b = canonical_json({"c": {"x": 2, "y": 1}, "a": [3, 2], "b": 1})
    assert a == b
    assert a.startswith(b'{"a":')


def test_canonical_json_is_utf8_with_newline_endings() -> None:
    data = canonical_json({"name": "crème brûlée"})
    assert "crème brûlée".encode() in data
    assert b"\r" not in data


def test_sha256_file_ignores_crlf(tmp_path: Path) -> None:
    lf = tmp_path / "lf.txt"
    crlf = tmp_path / "crlf.txt"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert sha256_file(lf) == sha256_file(crlf)
    assert sha256_file(lf).startswith("sha256:")


def test_sha256_file_detects_changes(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"one\n")
    first = sha256_file(path)
    path.write_bytes(b"two\n")
    assert sha256_file(path) != first
