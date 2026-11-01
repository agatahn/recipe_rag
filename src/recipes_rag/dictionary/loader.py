"""Load and validate the TOML dictionary into an immutable `Dictionary`."""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

from recipes_rag.dictionary.model import Dictionary, Diet, Entry, Qualifier, TrieNode
from recipes_rag.dictionary.normalize import normalize_line, plural_forms
from recipes_rag.errors import DictionaryError

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_TOP_LEVEL_KEYS = frozenset({"schema_version", "entries", "qualifiers", "directions"})
_ENTRY_KEYS = frozenset({"group", "parents", "derived_from", "synonyms", "irregular_plurals", "violates"})
_ALTERNATIVE_TOKEN = "or"


def load_dictionary(path: Path | None = None) -> Dictionary:
    """Read `path` (the packaged `ingredients.toml` when None) and validate every rule."""
    raw = _read_toml(path)
    unknown = set(raw) - _TOP_LEVEL_KEYS
    if unknown:
        raise DictionaryError(f"unknown top-level key(s): {sorted(unknown)}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise DictionaryError(
            f"unsupported schema_version {raw.get('schema_version')!r}; this loader supports {SCHEMA_VERSION}"
        )
    declared = _parse_entries(_table(raw, "entries"))
    entries = _complete_entries(declared)
    surface_index = _build_surface_index(entries)
    dictionary = Dictionary(
        entries=entries,
        surface_index=surface_index,
        qualifiers=_parse_qualifiers(_table(raw, "qualifiers")),
        role_cues=_parse_role_cues(_table(raw, "directions")),
        verb_tokens=_parse_verb_tokens(_table(raw, "directions")),
        trie=_build_trie(surface_index),
    )
    log.debug("Loaded dictionary: %d entries, %d surface forms", len(entries), len(surface_index))
    return dictionary


def _read_toml(path: Path | None) -> dict[str, Any]:
    try:
        if path is None:
            data = (resources.files("recipes_rag.dictionary") / "data" / "ingredients.toml").read_bytes()
        else:
            data = path.read_bytes()
        return tomllib.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise DictionaryError(f"cannot read dictionary {path or 'ingredients.toml'}: {exc}") from exc


def _table(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise DictionaryError(f"missing or invalid table [{key}]")
    return value


def _str_list(entry: str, key: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise DictionaryError(f"entry {entry!r}: {key} must be a list of strings")
    return tuple(value)


def _diets(owner: str, key: str, value: Any) -> frozenset[Diet]:
    found: set[Diet] = set()
    for name in _str_list(owner, key, value):
        try:
            found.add(Diet(name))
        except ValueError as exc:
            raise DictionaryError(f"{owner!r}: unknown diet {name!r} in {key}") from exc
    return frozenset(found)


def _parse_entries(table: Mapping[str, Any]) -> dict[str, Entry]:
    entries: dict[str, Entry] = {}
    for name, body in table.items():
        if not name.strip() or name != " ".join(name.lower().split()):
            raise DictionaryError(f"invalid entry name {name!r}: must be non-empty, lowercase, single-spaced")
        if not isinstance(body, dict):
            raise DictionaryError(f"entry {name!r} must be a table")
        unknown = set(body) - _ENTRY_KEYS
        if unknown:
            raise DictionaryError(f"entry {name!r}: unknown key(s) {sorted(unknown)}")
        base = body.get("derived_from")
        if base is not None and not isinstance(base, str):
            raise DictionaryError(f"entry {name!r}: derived_from must be a string")
        entries[name] = Entry(
            name=name,
            synonyms=_str_list(name, "synonyms", body.get("synonyms", [])),
            irregular_plurals=_str_list(name, "irregular_plurals", body.get("irregular_plurals", [])),
            parents=_str_list(name, "parents", body.get("parents", [])),
            derived_from=base,
            violates=_diets(name, "violates", body.get("violates", [])),
            is_group=bool(body.get("group", False)),
        )
    return entries


def _complete_entries(declared: Mapping[str, Entry]) -> dict[str, Entry]:
    """Check references and cycles, then fill in ancestors, effective violations and base terms."""
    for entry in declared.values():
        for parent in entry.parents:
            if parent not in declared:
                raise DictionaryError(f"entry {entry.name!r}: unknown parent {parent!r}")
        if entry.derived_from is not None:
            if entry.derived_from == entry.name:
                raise DictionaryError(f"entry {entry.name!r}: derived_from points to itself")
            if entry.derived_from not in declared:
                raise DictionaryError(f"entry {entry.name!r}: unknown derived_from {entry.derived_from!r}")

    completed: dict[str, Entry] = {}

    def complete(name: str, path: tuple[str, ...]) -> Entry:
        if name in completed:
            return completed[name]
        if name in path:
            raise DictionaryError(f"cycle in parents/derived_from: {' -> '.join((*path, name))}")
        entry = declared[name]
        links = [*entry.parents, *([entry.derived_from] if entry.derived_from else [])]
        resolved = {link: complete(link, (*path, name)) for link in links}
        ancestors: set[str] = set()
        violations = set(entry.violates)
        for parent in entry.parents:
            ancestors |= {parent, *resolved[parent].ancestors}
            violations |= resolved[parent].effective_violations
        base_terms: set[str] = set()
        if entry.derived_from:
            base = resolved[entry.derived_from]
            base_terms = {base.name, *base.ancestors, *base.base_terms}
            violations |= base.effective_violations
        if Diet.VEGAN not in violations and violations & {Diet.VEGETARIAN, Diet.DAIRY_FREE}:
            raise DictionaryError(
                f"entry {name!r}: vegan must be stricter than vegetarian and dairy_free "
                "(an entry that violates one of them must violate vegan)"
            )
        completed[name] = Entry(
            name=entry.name,
            synonyms=entry.synonyms,
            irregular_plurals=entry.irregular_plurals,
            parents=entry.parents,
            derived_from=entry.derived_from,
            violates=entry.violates,
            is_group=entry.is_group,
            ancestors=frozenset(ancestors),
            effective_violations=frozenset(violations),
            base_terms=frozenset(base_terms),
        )
        return completed[name]

    for name in declared:
        complete(name, ())
    return {name: completed[name] for name in declared}


def _surface_tokens(entry: str, form: str) -> tuple[str, ...]:
    tokens = normalize_line(form)
    if not tokens:
        raise DictionaryError(f"entry {entry!r}: surface form {form!r} has no tokens after normalisation")
    if _ALTERNATIVE_TOKEN in tokens:
        raise DictionaryError(f"entry {entry!r}: surface form {form!r} contains the reserved word 'or'")
    return tokens


def _build_surface_index(entries: Mapping[str, Entry]) -> dict[tuple[str, ...], str]:
    """Explicit forms (name, synonyms, irregular plurals) win over generated plurals."""
    index: dict[tuple[str, ...], str] = {}
    generated: dict[tuple[str, ...], str] = {}
    for entry in entries.values():
        explicit = (entry.name, *entry.synonyms, *entry.irregular_plurals)
        for form in explicit:
            tokens = _surface_tokens(entry.name, form)
            owner = index.setdefault(tokens, entry.name)
            if owner != entry.name:
                raise DictionaryError(f"surface form {form!r} is claimed by {owner!r} and {entry.name!r}")
        for form in (entry.name, *entry.synonyms):
            for plural in plural_forms(form):
                generated_tokens = _surface_tokens(entry.name, plural)
                other = generated.setdefault(generated_tokens, entry.name)
                if other != entry.name:
                    raise DictionaryError(
                        f"generated plural {plural!r} is claimed by {other!r} and {entry.name!r}; "
                        "list one of them explicitly"
                    )
    for tokens, name in generated.items():
        index.setdefault(tokens, name)
    return index


def _build_trie(surface_index: Mapping[tuple[str, ...], str]) -> TrieNode:
    root = TrieNode()
    for tokens, name in surface_index.items():
        node = root
        for token in tokens:
            node = node.children.setdefault(token, TrieNode())
        node.entry = name
    return root


def _parse_qualifiers(raw: Mapping[str, Any]) -> dict[str, Qualifier]:
    qualifiers: dict[str, Qualifier] = {}
    for token, value in raw.items():
        if not token or " " in token:
            raise DictionaryError(f"invalid qualifier token {token!r}")
        diets = _diets(f"qualifier {token}", "neutralises", value)
        if not diets:
            raise DictionaryError(f"qualifier {token!r} must neutralise at least one diet")
        qualifiers[token] = Qualifier(token, diets)
    return qualifiers


def _parse_role_cues(directions: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    cues = directions.get("role_cues")
    if not isinstance(cues, list) or not cues or not all(isinstance(c, str) for c in cues):
        raise DictionaryError("[directions] role_cues must be a non-empty list of strings")
    tokenised = tuple(normalize_line(c, keep_parentheticals=True) for c in cues)
    if not all(tokenised):
        raise DictionaryError("[directions] role_cues contains a cue without tokens")
    return tokenised


def _parse_verb_tokens(directions: Mapping[str, Any]) -> frozenset[str]:
    verbs = directions.get("verb_tokens")
    if not isinstance(verbs, list) or not verbs or not all(isinstance(v, str) for v in verbs):
        raise DictionaryError("[directions] verb_tokens must be a non-empty list of strings")
    tokens = [normalize_line(v) for v in verbs]
    if any(len(t) != 1 for t in tokens):
        raise DictionaryError("[directions] verb_tokens must each be a single word")
    return frozenset(t[0] for t in tokens)
