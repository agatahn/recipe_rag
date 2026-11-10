"""Review sheets: the TOML files in which the author approves, labels or reviews (research R5).

A sheet has a header (`sheet`, `kind`, `seed`, `created_at`, `editable`) and one `[[item]]` per row.
Every item carries a checksum of its read-only fields; the importer rejects edits to them, unknown
item ids and question ids, and answers outside the allowed set, always naming item and field.
"""

from __future__ import annotations

import json
import logging
import random
import re
import tomllib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from recipes_rag.errors import EvalInputError
from recipes_rag.eval.fingerprints import canonical_json, sha256_bytes

log = logging.getLogger(__name__)

SheetKind = Literal["queries", "labels", "empty_review"]
RESERVED_KEYS = frozenset({"id", "checksum"})
BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class SheetItem:
    item_id: str
    readonly: Mapping[str, Any]
    editable: Mapping[str, Any]


def _key(name: str) -> str:
    return name if BARE_KEY.match(name) else json.dumps(name, ensure_ascii=False)


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Mapping):
        inner = ", ".join(f"{_key(str(k))} = {_value(v)}" for k, v in value.items())
        return f"{{ {inner} }}" if inner else "{}"
    if isinstance(value, Sequence):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to a sheet")


def _checksum(item_id: str, readonly: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json({"id": item_id, "readonly": dict(readonly)}))


def export_sheet(
    path: Path,
    kind: SheetKind,
    seed: int,
    items: Sequence[SheetItem],
    *,
    created_at: str | None = None,
) -> None:
    """Write the sheet with items shuffled by `seed` (same seed, same order)."""
    editable_names = sorted({name for item in items for name in item.editable})
    clash = [i.item_id for i in items if RESERVED_KEYS & (set(i.readonly) | set(i.editable))]
    if clash:
        raise EvalInputError(f"items use the reserved keys id/checksum: {clash[:3]}")
    ordered = list(items)
    random.Random(seed).shuffle(ordered)
    lines = [
        f"sheet = {_value(path.stem)}",
        f"kind = {_value(kind)}",
        f"seed = {seed}",
        f"created_at = {_value(created_at or datetime.now(UTC).isoformat())}",
        f"editable = {_value(editable_names)}",
    ]
    for item in ordered:
        lines += ["", "[[item]]", f"id = {_value(item.item_id)}"]
        lines.append(f"checksum = {_value(_checksum(item.item_id, item.readonly))}")
        lines += [f"{_key(k)} = {_value(v)}" for k, v in item.readonly.items()]
        lines += [f"{_key(k)} = {_value(v)}" for k, v in item.editable.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log.info("Sheet written: %s (%d items)", path, len(ordered))


def import_sheet(
    path: Path,
    kind: SheetKind,
    *,
    known_ids: Collection[str],
    allowed: Mapping[str, Collection[object]],
    known_keys: Mapping[str, Collection[str]] | None = None,
) -> tuple[SheetItem, ...]:
    """Read the author-filled sheet. Empty strings mean "not answered" and are returned as they are.

    `allowed[field]` is the set of accepted values of an editable field (for a mapping field, of every
    entry); `known_keys[field]` is the set of accepted keys (question ids) of a mapping field.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read sheet {path}: {exc}") from exc
    if data.get("kind") != kind:
        raise EvalInputError(f"{path.name}: sheet kind is {data.get('kind')!r}, expected {kind!r}")
    editable_names = set(data.get("editable", []))
    keys = known_keys or {}
    items: list[SheetItem] = []
    for raw in data.get("item", []):
        item_id = str(raw.get("id", ""))
        if item_id not in known_ids:
            raise EvalInputError(f"{path.name}: unknown item {item_id!r}")
        readonly = {k: v for k, v in raw.items() if k not in RESERVED_KEYS and k not in editable_names}
        if _checksum(item_id, readonly) != raw.get("checksum"):
            names = ", ".join(sorted(readonly))
            raise EvalInputError(
                f"{item_id}: read-only fields were edited (checksum mismatch; fields: {names})"
            )
        editable = {name: raw[name] for name in editable_names if name in raw}
        for name, value in editable.items():
            _validate_field(item_id, name, value, allowed.get(name), keys.get(name))
        items.append(SheetItem(item_id=item_id, readonly=readonly, editable=_plain(editable)))
    return tuple(items)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _validate_field(
    item_id: str,
    field: str,
    value: Any,
    allowed: Collection[object] | None,
    known_keys: Collection[str] | None,
) -> None:
    if isinstance(value, Mapping):
        for key, answer in value.items():
            if known_keys is not None and key not in known_keys:
                raise EvalInputError(f"{item_id}: {field}: unknown question id {key!r}")
            if answer != "" and allowed is not None and answer not in allowed:
                raise EvalInputError(f"{item_id}: {field}[{key}]: {answer!r} is not one of {_show(allowed)}")
    elif value != "" and allowed is not None and value not in allowed:
        raise EvalInputError(f"{item_id}: {field}: {value!r} is not one of {_show(allowed)}")


def _show(allowed: Collection[object]) -> str:
    return ", ".join(sorted(repr(a) for a in allowed))
