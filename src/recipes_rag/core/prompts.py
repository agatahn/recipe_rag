"""Prompt files with a version in the front matter and a SHA-256 of the whole file.

The hash goes into the variant configuration fingerprint, so editing a prompt by a single byte
makes the run a different configuration (FR-028).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from recipes_rag.errors import ConfigError

PROMPT_DIR = Path(__file__).resolve().parent / "data" / "prompts"
FRONT_MATTER = re.compile(r"\A---\nversion:\s*(\d+)\n---\n", re.ASCII)


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    text: str  # without the front matter
    sha256: str  # of the file bytes


def load_prompt(name: str) -> Prompt:
    path = PROMPT_DIR / f"{name}.md"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"prompt file {path} cannot be read: {exc}") from exc
    content = raw.decode("utf-8").replace("\r\n", "\n")
    match = FRONT_MATTER.match(content)
    if match is None:
        raise ConfigError(f"prompt file {path} has no `version` front matter")
    return Prompt(
        name=name,
        version=int(match.group(1)),
        text=content[match.end() :].strip(),
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )
