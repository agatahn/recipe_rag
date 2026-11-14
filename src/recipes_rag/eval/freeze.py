"""The freeze record of the test set (FR-039): what was frozen, and the check that nothing changed since.

`freeze.toml` holds fingerprints of every input that defines the test set, the allowed judge versions per
judge, the per-diet judge choice and the pre-registered primary comparisons G1 and G2 (DP-015). A run on
test queries must call `assert_frozen`; dev runs never do. Earlier freezes stay in git history.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recipes_rag.config import Settings
from recipes_rag.errors import EvalInputError
from recipes_rag.eval.fingerprints import sha256_file
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.eval.toml_io import dump_toml

# DP-015, verbatim in meaning: both are fixed before any variant sees a test query.
PRIMARY_COMPARISONS: tuple[dict[str, Any], ...] = (
    {
        "id": "G1",
        "variants": ["v1", "v0_titan"],
        "metric": "strict combined P@10",
        "population": "test split, feasible",
        "expected": "v1 > v0_titan",
        "test": "paired bootstrap over queries, Holm over G1 and G2, must hold at both unknown bounds",
    },
    {
        "id": "G2",
        "variants": ["v1", "v1_no_filter"],
        "metric": "violations@10 (mean number of returned recipes with a confirmed violation)",
        "population": "test split, feasible",
        "expected": "v1 < v1_no_filter",
        "test": "paired bootstrap over queries, Holm over G1 and G2, must hold at both unknown bounds",
    },
)


@dataclass(frozen=True)
class FreezePaths:
    queries: Path
    guide: Path
    thresholds: Path
    topics: Path
    templates: Path
    dictionary: Path


@dataclass(frozen=True)
class FreezeInputs:
    paths: FreezePaths
    ground_truth: str  # fingerprint of all `eval.ground_truth` rows
    judge_versions: Mapping[str, Sequence[str]]  # per judge, primary first
    diet_judge: Mapping[str, str]

    def fingerprints(self) -> dict[str, str]:
        p = self.paths
        return {
            "queries": sha256_file(p.queries),
            "guide": sha256_file(p.guide),
            "thresholds": sha256_file(p.thresholds),
            "topics": sha256_file(p.topics),
            "templates": sha256_file(p.templates),
            "dictionary": sha256_file(p.dictionary),
            "ground_truth": self.ground_truth,
        }


def next_number(path: Path) -> int:
    return int(read_freeze(path)["number"]) + 1 if path.is_file() else 1


def read_freeze(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalInputError(f"cannot read the freeze record {path}: {exc}") from exc


def write_freeze(
    path: Path, inputs: FreezeInputs, *, reason: str, number: int, created_at: str | None = None
) -> None:
    """Write the record; the git tag is `eval-freeze-<number>` and is created by the author."""
    if not reason.strip():
        raise EvalInputError("a freeze needs a reason (--reason TEXT)")
    head = {
        "number": number,
        "reason": reason.strip(),
        "created_at": created_at or datetime.now(UTC).isoformat(),
        "git_tag": f"eval-freeze-{number}",
    }
    tables = {
        "fingerprints": inputs.fingerprints(),
        "judge_versions": {judge: list(versions) for judge, versions in inputs.judge_versions.items()},
        "diet_judge": dict(inputs.diet_judge),
    }
    blocks = [dump_toml({**head, **tables})]
    for comparison in PRIMARY_COMPARISONS:
        blocks.append("[[primary_comparisons]]\n" + dump_toml(comparison))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8", newline="\n")


def check_freeze(record: Mapping[str, Any], current: FreezeInputs) -> list[str]:
    """What differs from the record: one line per changed input (empty list means frozen and unchanged)."""
    problems: list[str] = []
    now = current.fingerprints()
    for name, was in record.get("fingerprints", {}).items():
        if now.get(name) != was:
            problems.append(f"{name} changed since freeze {record.get('number')} (fingerprint differs)")
    for judge, versions in record.get("judge_versions", {}).items():
        if list(current.judge_versions.get(judge, [])) != list(versions):
            problems.append(f"{judge} judge version list changed since freeze {record.get('number')}")
    if dict(record.get("diet_judge", {})) != dict(current.diet_judge):
        problems.append(f"diet judge choice changed since freeze {record.get('number')}")
    return problems


def eligibility_problems(queries: Sequence[EvalQuery], reviewed_empty: set[str]) -> list[str]:
    """Why the test set cannot be frozen yet: a feasible query without D, an `empty` query not reviewed.

    Low supply does not block (DP-021); replaced queries and the dev split are not part of the freeze.
    """
    problems: list[str] = []
    for query in sorted(queries, key=lambda q: q.query_id):
        if query.split != "test" or query.status not in ("active", "frozen"):
            continue
        if query.kind == "feasible" and query.supply_d is None:
            problems.append(f"{query.query_id}: supply D has not been computed (run `supply`)")
        if query.kind == "empty" and query.query_id not in reviewed_empty:
            problems.append(f"{query.query_id}: the empty review has no confirmed-empty result for it")
    return problems


def assert_frozen(settings: Settings) -> None:
    """Refuse to run on test queries unless `freeze.toml` matches the current inputs (FR-039)."""
    from recipes_rag.eval import paths
    from recipes_rag.eval.freeze_job import current_inputs

    if not paths.FREEZE_PATH.is_file():
        raise EvalInputError("the test set is not frozen: run `recipes-eval freeze --reason TEXT`")
    problems = check_freeze(read_freeze(paths.FREEZE_PATH), current_inputs(settings))
    if problems:
        raise EvalInputError("the test set no longer matches its freeze record: " + "; ".join(problems))
