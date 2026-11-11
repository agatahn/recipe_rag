"""Write nested dictionaries as TOML (for `thresholds.toml` and `freeze.toml`); reading is `tomllib`.

Only what the evaluation files need: strings, numbers, booleans, lists of those and nested tables.
Scalars are written first and sub-tables after them, so a file reads top to bottom.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(name: str) -> str:
    return name if BARE_KEY.match(name) else json.dumps(name, ensure_ascii=False)


def _scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


def _lines(data: Mapping[str, Any], path: tuple[str, ...]) -> list[str]:
    lines: list[str] = []
    tables = {k: v for k, v in data.items() if isinstance(v, Mapping)}
    for key, value in data.items():
        if key not in tables:
            lines.append(f"{_key(key)} = {_scalar(value)}")
    for key, table in tables.items():
        here = (*path, key)
        if lines:
            lines.append("")
        lines.append("[" + ".".join(_key(part) for part in here) + "]")
        lines.extend(_lines(table, here))
    return lines


def dump_toml(data: Mapping[str, Any]) -> str:
    """The TOML text of `data`, ending with a newline."""
    return "\n".join(_lines(data, ())) + "\n"


def update_table(path: Path, name: str, table: Mapping[str, Any]) -> None:
    """Replace the top-level table `name` in the TOML file at `path`, keeping everything else."""
    current: dict[str, Any] = {}
    if path.is_file():
        current = tomllib.loads(path.read_text(encoding="utf-8"))
    current[name] = dict(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_toml(current), encoding="utf-8", newline="\n")
