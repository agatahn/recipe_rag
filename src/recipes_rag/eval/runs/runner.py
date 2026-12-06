"""Planning and executing a run: every selected variant over every active query of a split.

A run is a set of (query, variant) pairs. Dev runs use a bounded thread pool; the test run goes one
query at a time (SC-001, FR-027). Pairs that already have a stored result are skipped, so a run
resumes where it stopped. Nothing here knows the database: results go through a `sink`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recipes_rag.config import Settings
from recipes_rag.core.parser import ParsedQuery
from recipes_rag.core.pipeline import PipelineDeps, PipelineResult, run_query
from recipes_rag.core.rerank import RerankerInfo
from recipes_rag.errors import CredentialsExpiredError, EvalInputError, RerankerUnavailableError
from recipes_rag.eval.queries.model import EvalQuery
from recipes_rag.variants.registry import VARIANTS, VariantSpec

log = logging.getLogger(__name__)

Sink = Callable[[str, str, str, PipelineResult], None]  # run id, query id, variant, result
SIGN_IN_MESSAGE = "the AWS login expired: sign in with `aws login` and resume with --resume"


@dataclass(frozen=True)
class RunPlan:
    run_id: str
    split: str
    variants: tuple[str, ...]  # the variants that will run
    refused: Mapping[str, str]  # variant with missing pairs -> why it will not run
    queries: tuple[EvalQuery, ...]
    pending: tuple[tuple[EvalQuery, str], ...]  # pairs still to run
    concurrency: int
    fingerprint: str
    pipeline_hash: str | None
    dirty: bool
    resumed: bool
    variant_fingerprints: Mapping[str, str] = field(default_factory=dict)  # DP-027
    reranker: RerankerInfo | None = None  # set only when a reranked variant will run

    @property
    def pending_variants(self) -> tuple[str, ...]:
        """The variants this session has pairs to run for."""
        names = {name for _, name in self.pending}
        return tuple(n for n in self.variants if n in names)


@dataclass
class RunSummary:
    run_id: str
    split: str
    fingerprint: str
    pipeline_hash: str | None
    dirty: bool
    counts: dict[str, dict[str, int]] = field(default_factory=dict)  # variant -> status -> n
    variant_fingerprints: dict[str, str] = field(default_factory=dict)  # variants that ran, DP-027
    failures: list[dict[str, str]] = field(default_factory=list)
    refused_variants: dict[str, str] = field(default_factory=dict)
    stopped: str | None = None
    cost_usd: float = 0.0
    duration_s: float = 0.0
    reranker: dict[str, Any] | None = None  # model, revision, device, dtype of the reranker
    rerank_truncated: int = 0  # documents cut to fit the reranker input

    @property
    def complete(self) -> bool:
        return (
            self.stopped is None
            and not self.failures
            and not any(c.get("pending") for c in self.counts.values())
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "complete": self.complete}


def _timestamp(now: datetime | None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


def plan_run(
    split: str,
    variant_names: Sequence[str],
    settings: Settings,
    *,
    queries: Sequence[EvalQuery],
    fingerprint: str,
    pipeline_hash: str | None,
    git_sha: str,
    dirty: bool = False,
    reranker_available: bool = False,
    reranker_problem: str | None = None,
    reranker: RerankerInfo | None = None,
    resume: str | None = None,
    stored: Collection[tuple[str, str]] = (),
    query_ids: Sequence[str] = (),
    concurrency: int | None = None,
    now: datetime | None = None,
    variant_fingerprints: Mapping[str, str] | None = None,
) -> RunPlan:
    if split not in ("dev", "test"):
        raise EvalInputError(f"unknown split {split!r}")
    if split == "test" and (query_ids or concurrency is not None):
        raise EvalInputError(
            "a test run covers every active test query, one at a time: no --query or --concurrency"
        )
    unknown = [n for n in variant_names if n not in VARIANTS]
    if unknown:
        raise EvalInputError(f"unknown variants {unknown}; choose from {sorted(VARIANTS)}")
    names = tuple(variant_names) or tuple(VARIANTS)

    selected = tuple(
        sorted(
            (q for q in queries if q.split == split and q.status != "replaced"),
            key=lambda q: q.query_id,
        )
    )
    if query_ids:
        missing = sorted(set(query_ids) - {q.query_id for q in selected})
        if missing:
            raise EvalInputError(f"queries not found in the {split} split: {missing}")
        selected = tuple(q for q in selected if q.query_id in set(query_ids))

    why = "needs the reranker, which is not available (FR-024)"
    if reranker_problem is not None:
        why = f"{why}: {reranker_problem}"
    done = set(stored)
    refused = {
        name: why
        for name in names
        if VARIANTS[name].requires_reranker
        and not reranker_available
        and any((q.query_id, name) not in done for q in selected)  # a finished variant needs no reranker
    }
    runnable = tuple(n for n in names if n not in refused)

    if resume is not None:
        if not resume.startswith(f"{split}-"):
            raise EvalInputError(f"run {resume} is not a {split} run")
        run_id = resume
    elif split == "test":
        if pipeline_hash is None:
            raise EvalInputError("a test run needs the pipeline hash")
        run_id = f"test-{fingerprint[:8]}-{pipeline_hash[:8]}"
    else:
        run_id = f"dev-{fingerprint[:8]}-{git_sha[:7]}-{_timestamp(now)}"

    pending = tuple((q, n) for q in selected for n in runnable if (q.query_id, n) not in done)
    return RunPlan(
        run_id=run_id,
        split=split,
        variants=runnable,
        refused=refused,
        queries=selected,
        pending=pending,
        concurrency=1 if split == "test" else (concurrency or settings.dev_concurrency),
        fingerprint=fingerprint,
        pipeline_hash=pipeline_hash,
        dirty=dirty,
        resumed=resume is not None,
        variant_fingerprints=dict(variant_fingerprints or {}),
        reranker=reranker if any(VARIANTS[n].requires_reranker for n in runnable) else None,
    )


def override_for(spec: VariantSpec, query: EvalQuery) -> ParsedQuery | None:
    """The ideal parse of the query, only for the oracle variant."""
    if not spec.needs_override:
        return None
    return ParsedQuery.model_validate(query.constraints.model_dump(mode="json"))


def execute(plan: RunPlan, deps: PipelineDeps, sink: Sink) -> RunSummary:
    """Run the pending pairs and store each through `sink`; returns what happened."""
    started = time.perf_counter()
    reranks = any(VARIANTS[n].requires_reranker for n in plan.pending_variants)
    summary = RunSummary(
        run_id=plan.run_id,
        split=plan.split,
        fingerprint=plan.fingerprint,
        pipeline_hash=plan.pipeline_hash,
        dirty=plan.dirty,
        refused_variants=dict(plan.refused),
        reranker=asdict(plan.reranker) if reranks and plan.reranker is not None else None,
        variant_fingerprints={
            name: plan.variant_fingerprints[name]
            for name in plan.variants
            if name in plan.variant_fingerprints
        },
    )
    tally: dict[str, Counter[str]] = {name: Counter() for name in plan.variants}
    lock = threading.Lock()
    stop = threading.Event()
    skipped_variants: set[str] = set()

    def run_pair(query: EvalQuery, name: str) -> None:
        if stop.is_set() or name in skipped_variants:
            return
        spec = VARIANTS[name]
        try:
            result = run_query(
                spec, query.text, deps, run_id=plan.run_id, query_id=query.query_id,
                constraints_override=override_for(spec, query),
            )  # fmt: skip
        except CredentialsExpiredError:
            stop.set()
            with lock:
                summary.stopped = SIGN_IN_MESSAGE
            return
        except RerankerUnavailableError as exc:
            with lock:
                skipped_variants.add(name)
                summary.refused_variants[name] = str(exc)
            return
        sink(plan.run_id, query.query_id, name, result)
        with lock:
            summary.rerank_truncated += result.trace.rerank_truncated or 0
            if result.output is None:
                tally[name]["failed"] += 1
                summary.failures.append(
                    {"query_id": query.query_id, "variant": name, "error": result.trace.error or ""}
                )
            else:
                tally[name][result.output.status] += 1

    if plan.concurrency == 1:
        for query, name in plan.pending:
            run_pair(query, name)
    else:
        with ThreadPoolExecutor(max_workers=plan.concurrency, thread_name_prefix="run") as pool:
            list(pool.map(lambda pair: run_pair(*pair), plan.pending))

    expected = Counter(name for _, name in plan.pending)
    for name in plan.variants:
        counts = dict(tally[name])
        counts["pending"] = expected[name] - sum(tally[name].values()) if name in expected else 0
        summary.counts[name] = counts
    summary.duration_s = round(time.perf_counter() - started, 1)
    return summary


def summary_path(reports_dir: Path, run_id: str) -> Path:
    return reports_dir / f"run_{run_id}.json"


def read_summary(reports_dir: Path, run_id: str) -> Mapping[str, Any] | None:
    """The summary file written for the run; None when there is none."""
    path = summary_path(reports_dir, run_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_summary(summary: RunSummary, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = summary_path(reports_dir, summary.run_id)
    path.write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
