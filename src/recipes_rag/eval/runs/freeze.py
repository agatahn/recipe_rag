"""The variant freeze and the test-run gate (FR-028, SC-004, research R8).

The evaluation freeze (`freeze.py` one level up) fixes the test set and the judges. This one fixes
the pipeline: the effective configuration (`VariantConfig` fingerprint) and the committed code of
the paths that decide a variant's output. A test run is refused unless both freezes hold.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recipes_rag.config import Settings
from recipes_rag.core.rerank import check_local_reranker
from recipes_rag.errors import RerankerUnavailableError, VariantConfigError
from recipes_rag.eval.toml_io import dump_toml
from recipes_rag.variants.config import VariantConfig, config_fingerprint, variant_config, variant_fingerprint
from recipes_rag.variants.registry import VARIANTS

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
# Code and data that decide what a variant returns; prompt files live under core/.
PIPELINE_PATHS = ("src/recipes_rag/core", "src/recipes_rag/variants", "src/recipes_rag/dictionary", "sql")
VARIANT_FREEZE_PATH = Path(__file__).resolve().parents[1] / "data" / "variant_freeze.toml"

type GitFn = Callable[[Sequence[str]], str]


def default_git(args: Sequence[str]) -> str:
    try:
        done = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VariantConfigError(f"git {' '.join(args)} failed: {exc}") from exc
    return done.stdout


def pipeline_hash(git: GitFn = default_git) -> str:
    """Hash of the committed tree ids of the pipeline paths."""
    lines = [f"{path}={git(['rev-parse', f'HEAD:{path}']).strip()}" for path in PIPELINE_PATHS]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def dirty_paths(git: GitFn = default_git) -> list[str]:
    """Pipeline paths with uncommitted changes (modified, staged or untracked)."""
    status = git(["status", "--porcelain", "--", *PIPELINE_PATHS])
    return [line[3:] for line in status.splitlines() if line.strip()]


def current_fingerprint(settings: Settings) -> str:
    return config_fingerprint(variant_config(settings))


def current_variant_fingerprints(
    settings: Settings, names: Sequence[str], config: VariantConfig | None = None
) -> dict[str, str]:
    """The per-variant fingerprints (DP-027) of the named variants under the current configuration."""
    effective = config or variant_config(settings)
    return {name: variant_fingerprint(effective, VARIANTS[name]) for name in names}


def available_variants(settings: Settings) -> tuple[str, ...]:
    """Reranked variants count only when the local reranker passes its offline pre-flight (AC-4.3)."""
    try:
        check_local_reranker(settings)
        has_reranker = True
    except RerankerUnavailableError as exc:
        log.warning("reranked variants are not included: %s", exc)
        has_reranker = False
    return tuple(n for n, s in VARIANTS.items() if has_reranker or not s.requires_reranker)


def find_dev_runs(
    reports_dir: Path,
    fingerprint: str,
    variants: Sequence[str],
    expected_pairs: int,
    variant_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The latest complete dev run per variant, from the run summaries.

    A run counts for a variant when the summary's own fingerprint of that variant equals the wanted one
    (`variant_fingerprints`, DP-027) or, for a summary that has none, when the whole-configuration
    fingerprint equals `fingerprint`.
    """
    wanted = variant_fingerprints or {}
    found: dict[str, str] = {}
    for path in sorted(reports_dir.glob("run_dev-*.json"), key=lambda p: p.stem.rsplit("-", 1)[-1]):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("split") != "dev":
            continue
        own = data.get("variant_fingerprints") or {}
        for variant, counts in data.get("counts", {}).items():
            if variant in own and variant in wanted:
                matches = own[variant] == wanted[variant]
            else:
                matches = data.get("fingerprint") == fingerprint
            done = sum(n for status, n in counts.items() if status in ("ok", "refused"))
            clean = not counts.get("failed") and not counts.get("pending")
            if matches and variant in variants and clean and done >= expected_pairs:
                found[variant] = data["run_id"]  # later files overwrite earlier ones
    return found


def _drop_none(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    return value


def read_variant_freeze(path: Path = VARIANT_FREEZE_PATH) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return tomllib.loads(path.read_text(encoding="utf-8"))


def write_variant_freeze(
    settings: Settings,
    reason: str,
    *,
    expected_queries: int,
    reports_dir: Path,
    path: Path = VARIANT_FREEZE_PATH,
    git: GitFn = default_git,
    config: VariantConfig | None = None,
    now: datetime | None = None,
) -> Path:
    """Write the record; refuses when a dev run is missing or the pipeline paths are dirty."""
    if not reason.strip():
        raise VariantConfigError("a variant freeze needs a reason (--reason TEXT)")
    dirty = dirty_paths(git)
    if dirty:
        raise VariantConfigError(f"commit the pipeline paths first; uncommitted: {', '.join(dirty)}")
    effective = config or variant_config(settings)
    fingerprint = config_fingerprint(effective)
    variants = available_variants(settings)
    own = current_variant_fingerprints(settings, variants, effective)
    runs = find_dev_runs(reports_dir, fingerprint, variants, expected_queries, own)
    missing = [v for v in variants if v not in runs]
    if missing:
        raise VariantConfigError(
            f"no complete dev run under the current configuration for: {', '.join(missing)} "
            f"(`recipes-eval run --split dev`); fingerprint {fingerprint[:8]}"
        )
    previous = read_variant_freeze(path)
    number = (previous["number"] if previous else 0) + 1
    record = {
        "number": number,
        "reason": reason.strip(),
        "created_at": (now or datetime.now(UTC)).isoformat(),
        "git_sha": git(["rev-parse", "--short", "HEAD"]).strip(),
        "git_tag": f"variants-freeze-{number}",
        "fingerprint": fingerprint,
        "pipeline_hash": pipeline_hash(git),
        "variants": list(variants),
        "variant_fingerprints": own,
        "config": _drop_none(json.loads(effective.canonical_json())),
        "dev_runs": dict(runs),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_toml(record), encoding="utf-8", newline="\n")
    return path


def differences(
    record: Mapping[str, Any],
    settings: Settings,
    git: GitFn = default_git,
    config: VariantConfig | None = None,
) -> list[str]:
    """What differs between the record and the current configuration and committed code."""
    problems: list[str] = []
    fingerprint = config_fingerprint(config or variant_config(settings))
    if record.get("fingerprint") != fingerprint:
        recorded = str(record.get("fingerprint"))[:8]
        problems.append(f"configuration fingerprint {fingerprint[:8]} differs from the record {recorded}")
    dirty = dirty_paths(git)
    if dirty:
        problems.append(f"uncommitted pipeline files: {', '.join(dirty)}")
    if record.get("pipeline_hash") != pipeline_hash(git):
        problems.append("the committed pipeline code differs from the record (pipeline hash)")
    return problems


def assert_test_gate(
    settings: Settings,
    variants: Sequence[str],
    *,
    assert_eval_frozen: Callable[[Settings], None],
    path: Path = VARIANT_FREEZE_PATH,
    git: GitFn = default_git,
    config: VariantConfig | None = None,
) -> dict[str, Any]:
    """Refuse a test run unless the test set and the variants are frozen and unchanged (R8)."""
    assert_eval_frozen(settings)
    record = read_variant_freeze(path)
    if record is None:
        raise VariantConfigError(
            "the variants are not frozen: run `recipes-eval variants freeze --reason TEXT`"
        )
    problems = differences(record, settings, git, config)
    not_frozen = sorted(set(variants) - set(record.get("variants", [])))
    if not_frozen:
        problems.append(f"variants not in the freeze: {', '.join(not_frozen)}")
    if problems:
        raise VariantConfigError("the variant freeze does not hold: " + "; ".join(problems))
    return record
