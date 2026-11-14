"""Canonical JSON and file fingerprints for the frozen evaluation inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_json(obj: object) -> bytes:
    """Sorted keys, compact separators, UTF-8 and a single trailing `\\n`: byte-identical across runs."""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def sha256_file(path: Path) -> str:
    """SHA-256 of a file with CRLF normalised to LF, so Windows checkouts fingerprint like Linux ones."""
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
