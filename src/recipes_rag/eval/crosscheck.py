"""Cross-check of the system tags against the ground truth, and the audit queue for block 6.

Reports hold counts, dictionary names and recipe ids only; never titles or ingredient lines.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from recipes_rag.dictionary import Dictionary, Diet
from recipes_rag.dictionary.matcher import match_line
from recipes_rag.dictionary.model import RecipeTags
from recipes_rag.eval.ground_truth import GroundTruthRecord

TOP_UNRECOGNISED = 30


@dataclass(frozen=True)
class DietCrosscheck:
    diet: Diet
    both: int  # system tag and ground truth both say the diet holds
    system_only: int  # system satisfies, ground truth violates
    ground_truth_only: int  # ground truth satisfies, system violates
    undecidable: int  # ground truth cannot decide
    neither: int  # both say it is violated


@dataclass(frozen=True)
class AuditQueue:
    missed_violations: tuple[int, ...]  # tag satisfies, NER violates (a tagging gap, or a NER artefact)
    false_violations: tuple[int, ...]  # tag violates, NER satisfies


@dataclass(frozen=True)
class Crosscheck:
    diets: tuple[DietCrosscheck, ...]
    names_total: int
    names_unrecognised: int
    top_unrecognised: tuple[tuple[str, int], ...]
    audit: AuditQueue


def build_crosscheck(
    records: Iterable[GroundTruthRecord], system_tags: Mapping[int, RecipeTags], dictionary: Dictionary
) -> Crosscheck:
    both = Counter[Diet]()
    system_only = Counter[Diet]()
    gt_only = Counter[Diet]()
    undecidable = Counter[Diet]()
    neither = Counter[Diet]()
    missed: set[int] = set()
    false: set[int] = set()
    unrecognised = Counter[str]()
    names_total = 0
    for record in records:
        tags = system_tags[record.recipe_id]
        for diet in Diet:
            system_ok = diet in tags.diets
            if diet in record.diets_unknown:
                undecidable[diet] += 1
            elif diet in record.diets:
                if system_ok:
                    both[diet] += 1
                else:
                    gt_only[diet] += 1
                    false.add(record.recipe_id)
            elif system_ok:
                system_only[diet] += 1
                missed.add(record.recipe_id)
            else:
                neither[diet] += 1
        for name in record.ner:
            names_total += 1
            if not match_line(name, dictionary).matches:
                unrecognised[name] += 1
    rows = tuple(
        DietCrosscheck(d, both[d], system_only[d], gt_only[d], undecidable[d], neither[d]) for d in Diet
    )
    ranked = sorted(unrecognised.items(), key=lambda item: (-item[1], item[0]))[:TOP_UNRECOGNISED]
    return Crosscheck(
        diets=rows,
        names_total=names_total,
        names_unrecognised=sum(unrecognised.values()),
        top_unrecognised=tuple(ranked),
        audit=AuditQueue(tuple(sorted(missed)), tuple(sorted(false))),
    )


def _ids(ids: Sequence[int], limit: int = 20) -> str:
    shown = ", ".join(str(i) for i in ids[:limit])
    return shown + (f", ... ({len(ids)} in total)" if len(ids) > limit else "")


def render_crosscheck_markdown(report: Crosscheck) -> str:
    lines = [
        "# Ground truth cross-check",
        "",
        "System tags (from ingredient lines) against the auxiliary ground truth (from NER names).",
        "`undecidable` counts recipes where NER cannot decide the diet (R4); they are neither agreement"
        " nor disagreement.",
        "",
        "| diet | both | system only | ground truth only | undecidable | neither |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {d.diet} | {d.both} | {d.system_only} | {d.ground_truth_only} | {d.undecidable} | {d.neither} |"
        for d in report.diets
    ]
    share = report.names_unrecognised / report.names_total if report.names_total else 0.0
    lines += [
        "",
        f"NER names not recognised by the dictionary: {report.names_unrecognised} of {report.names_total}"
        f" ({share:.1%}).",
        "",
        f"## Most frequent unrecognised names (top {TOP_UNRECOGNISED})",
        "",
    ]
    lines += [f"- {name}: {count}" for name, count in report.top_unrecognised]
    lines += [
        "",
        "## Audit queue (block 6)",
        "",
        f"- missed_violations (tag satisfies, NER violates): {len(report.audit.missed_violations)}"
        f" - ids: {_ids(report.audit.missed_violations)}",
        f"- false_violations (tag violates, NER satisfies): {len(report.audit.false_violations)}"
        f" - ids: {_ids(report.audit.false_violations)}",
        "",
    ]
    return "\n".join(lines)


def write_audit_queue(path: Path, audit: AuditQueue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "false_violations": list(audit.false_violations),
        "missed_violations": list(audit.missed_violations),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
