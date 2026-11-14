"""Pool runners for the two judges: cache lookups, bounded concurrency, call records, run limits.

The LLM runner submits at most `concurrency` calls at a time and handles every result in the calling
thread, so the database connection is never shared. A usage limit stops submitting and keeps the
finished work (FR-022b); a context leak discards the whole run and stops (FR-022a). A pair that is
already judged under the same judge version is never asked again (FR-024, SC-004).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal, Protocol

from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.errors import ContextLeakError, JudgeCallError, UsageLimitError
from recipes_rag.eval.guide import Guide
from recipes_rag.eval.judges.base import (
    ConstraintJudge,
    Judgment,
    JudgmentFailure,
    LlmBackend,
    LlmReply,
    Question,
    RecipeText,
    llm_version,
    reply_to_call,
)
from recipes_rag.eval.judges.llm import (
    JUDGE_NAME as LLM_JUDGE,
)
from recipes_rag.eval.judges.llm import (
    PROMPT_VERSION,
    Kind,
    PairContext,
    build_system_prompt,
    build_user_prompt,
    parse_reply,
    reply_schema,
)

log = logging.getLogger(__name__)

DECIDER_JUDGE = "decider"
STEPS: dict[str, str] = {"topic": "judge_topic", "constraint": "judge_constraint"}
Stopped = Literal["usage_limit", "context_leak", "budget"]


class JudgmentCache(Protocol):
    """The cache operations the runners need (`cache.py` for PostgreSQL, a dictionary in tests)."""

    def pending(
        self, judge: str, judge_version: str, pairs: Iterable[tuple[int, str]]
    ) -> list[tuple[int, str]]: ...

    def store(self, judgments: Sequence[Judgment]) -> int: ...

    def store_failures(self, failures: Sequence[JudgmentFailure]) -> int:
        """Record failed attempts; returns how many of them were stored as permanent (FR-025a)."""
        ...

    def discard_run(self, run_id: str) -> int: ...


@dataclass(frozen=True)
class LlmTask:
    """One (recipe, question) pair for the LLM judge; `query_id` is only used to label the call."""

    recipe_id: int
    question_id: str
    query_id: str
    kind: Kind
    question: str | None = None  # constraint: the guide's question text
    search_text: str | None = None  # topic: the query's search_text, and nothing else of the query


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    requested: int  # distinct pairs asked for
    cached: int  # pairs that needed no work: judged before or permanently failed
    judged: int
    calls: int
    failures: dict[str, int]
    remaining: int  # pending pairs that were neither judged nor failed in this run
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal(0)
    cost_equivalent_usd: Decimal = Decimal(0)
    stopped: Stopped | None = None
    discarded: int = 0
    permanent: int = 0  # failures stored as permanent in this run, counted apart from the retryable ones
    elapsed_s: float = 0.0
    depth: int | None = None  # ranks taken from each pool, set by the command that limited the pools


@dataclass(frozen=True)
class Projection:
    calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    cost_equivalent_usd: Decimal
    seconds: float = 0.0


@dataclass
class _Tally:
    """Mutable counters of one run, local to `judge_pairs`."""

    judged: int = 0
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal(0)
    cost_equivalent_usd: Decimal = Decimal(0)
    failures: Counter[str] = field(default_factory=Counter)
    attempted: int = 0
    stopped: Stopped | None = None
    discarded: int = 0
    permanent: int = 0
    fatal: Exception | None = None


@dataclass(frozen=True)
class _Outcome:
    task: LlmTask
    reply: LlmReply | None = None
    error: Exception | None = None


def judge_pairs(
    tasks: Sequence[LlmTask],
    *,
    recipes: dict[int, RecipeText],
    backend: LlmBackend,
    guide: Guide,
    cache: JudgmentCache,
    record: Callable[[ModelCall], None],
    run_id: str,
    concurrency: int,
    model: str,
    budget_usd: Decimal | None = None,
) -> RunSummary:
    """Ask the LLM judge every pending pair; see the module docstring for the stop rules.

    With `budget_usd` the run stops submitting once the cost recorded for this run reaches it (FR-029).
    """
    started = time.monotonic()
    version = llm_version(
        model=model, backend=backend.name, prompt_version=PROMPT_VERSION, guide_version=guide.version
    )
    unique = list({(t.recipe_id, t.question_id): t for t in tasks}.values())
    pending_keys = set(cache.pending(LLM_JUDGE, version, [(t.recipe_id, t.question_id) for t in unique]))
    queue = [t for t in unique if (t.recipe_id, t.question_id) in pending_keys]
    tally = _Tally()
    systems = {kind: build_system_prompt(guide, kind) for kind in ("topic", "constraint")}

    def ask(task: LlmTask) -> _Outcome:
        recipe = recipes[task.recipe_id]
        user = build_user_prompt(task.kind, recipe, question=task.question, search_text=task.search_text)
        try:
            return _Outcome(task, reply=backend.complete(systems[task.kind], user, reply_schema(task.kind)))
        except Exception as exc:  # classified in the calling thread
            return _Outcome(task, error=exc)

    def handle(outcome: _Outcome) -> None:
        _handle(outcome, tally, cache, record, version, run_id, model, backend.name)
        if budget_usd is not None and tally.stopped is None and tally.cost_usd >= budget_usd:
            log.warning(
                "the run's recorded cost %s USD reached the budget of %s USD", tally.cost_usd, budget_usd
            )
            tally.stopped = "budget"

    in_flight: set[Future[_Outcome]] = set()
    iterator = iter(queue)
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="judge") as pool:
        while True:
            while tally.stopped is None and tally.fatal is None and len(in_flight) < concurrency:
                task = next(iterator, None)
                if task is None:
                    break
                in_flight.add(pool.submit(ask, task))
            if not in_flight:
                break
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                handle(future.result())
    if tally.stopped == "context_leak":
        tally.discarded = cache.discard_run(run_id)
        tally.judged = 0
    if tally.fatal is not None:
        raise tally.fatal
    if tally.stopped == "context_leak":
        remaining = len(queue)
    else:
        remaining = len(queue) - tally.judged - sum(tally.failures.values())
    return RunSummary(
        run_id=run_id,
        requested=len(unique),
        cached=len(unique) - len(queue),
        judged=tally.judged,
        calls=tally.calls,
        failures=dict(tally.failures),
        remaining=remaining,
        tokens_in=tally.tokens_in,
        tokens_out=tally.tokens_out,
        cost_usd=tally.cost_usd,
        cost_equivalent_usd=tally.cost_equivalent_usd,
        stopped=tally.stopped,
        discarded=tally.discarded,
        permanent=tally.permanent,
        elapsed_s=time.monotonic() - started,
    )


def _failure(
    task: LlmTask, version: str, run_id: str, reason: str, raw: str | None = None
) -> JudgmentFailure:
    return JudgmentFailure(
        recipe_id=task.recipe_id,
        question_id=task.question_id,
        judge=LLM_JUDGE,
        judge_version=version,
        run_id=run_id,
        reason=reason,  # type: ignore[arg-type]  # one of the schema's reasons
        raw=raw,
    )


def _error_call(task: LlmTask, run_id: str, model: str, backend_name: str) -> ModelCall:
    return ModelCall(
        run_id=run_id,
        query_id=task.query_id,
        variant="judge:llm",
        step=STEPS[task.kind],
        model=model,
        backend=backend_name,
        tokens_in=None,
        tokens_out=None,
        latency_ms=None,
        cost_usd=Decimal(0),
        cost_equivalent_usd=None,
        status="error",
    )


def _handle(
    outcome: _Outcome,
    tally: _Tally,
    cache: JudgmentCache,
    record: Callable[[ModelCall], None],
    version: str,
    run_id: str,
    model: str,
    backend_name: str,
) -> None:
    task = outcome.task
    tally.attempted += 1
    tally.calls += 1
    if outcome.reply is None:
        record(_error_call(task, run_id, model, backend_name))
        _handle_error(outcome.error, task, tally, cache, version, run_id)
        return
    reply = outcome.reply
    record(reply_to_call(reply, run_id=run_id, query_id=task.query_id, step=STEPS[task.kind]))
    tally.tokens_in += reply.tokens_in or 0
    tally.tokens_out += reply.tokens_out or 0
    tally.cost_usd += reply.cost_usd
    tally.cost_equivalent_usd += reply.cost_equivalent_usd or Decimal(0)
    context = PairContext(task.recipe_id, task.question_id, version, run_id)
    parsed = parse_reply(reply, task.kind, context)
    if isinstance(parsed, JudgmentFailure):
        tally.permanent += cache.store_failures([parsed])
        tally.failures[parsed.reason] += 1
        return
    cache.store([Judgment(task.recipe_id, task.question_id, LLM_JUDGE, version, run_id, parsed, None)])
    tally.judged += 1


def _handle_error(
    error: Exception | None, task: LlmTask, tally: _Tally, cache: JudgmentCache, version: str, run_id: str
) -> None:
    if isinstance(error, UsageLimitError):
        log.warning("usage limit reached: %s", error)
        tally.stopped = tally.stopped or "usage_limit"
    elif isinstance(error, ContextLeakError):
        log.error("context leak: %s", error)
        tally.permanent += cache.store_failures([_failure(task, version, run_id, "context_leak")])
        tally.failures["context_leak"] += 1
        tally.stopped = "context_leak"
    elif isinstance(error, JudgeCallError) and error.reason is not None:
        log.warning("judge call failed (%s): %s", error.reason, error)
        tally.permanent += cache.store_failures([_failure(task, version, run_id, error.reason)])
        tally.failures[error.reason] += 1
    else:
        tally.fatal = tally.fatal or error or RuntimeError("judge call failed without an error")


def judge_with_decider(
    items: Sequence[tuple[RecipeText, Sequence[Question]]],
    *,
    judge: ConstraintJudge,
    cache: JudgmentCache,
    run_id: str,
) -> RunSummary:
    """One model call per recipe, asking only the questions that are still pending."""
    version = judge.version
    requested = 0
    cached = 0
    judged = 0
    failures: Counter[str] = Counter()
    permanent = 0
    started = time.monotonic()
    for recipe, questions in items:
        unique = list({q.question_id: q for q in questions}.values())
        pending = set(
            cache.pending(DECIDER_JUDGE, version, [(recipe.recipe_id, q.question_id) for q in unique])
        )
        requested += len(unique)
        cached += len(unique) - len(pending)
        todo = [q for q in unique if (recipe.recipe_id, q.question_id) in pending]
        if not todo:
            continue
        result = judge.judge(recipe, todo, run_id=run_id)
        judged += cache.store(result.judgments)
        if result.failures:
            permanent += cache.store_failures(result.failures)
            failures.update(f.reason for f in result.failures)
    return RunSummary(
        run_id=run_id,
        requested=requested,
        cached=cached,
        judged=judged,
        calls=0,
        failures=dict(failures),
        remaining=0,
        permanent=permanent,
        elapsed_s=time.monotonic() - started,
    )


def project_cost(measured: RunSummary, pairs: int) -> Projection:
    """Scale the calls, tokens and cost of a measured run (one query) to `pairs` pairs (FR-029)."""
    if measured.judged <= 0:
        raise ValueError("project_cost needs a measured run that judged at least one pair")
    scale = Decimal(pairs) / Decimal(measured.judged)
    return Projection(
        calls=round(measured.calls * scale),
        tokens_in=round(measured.tokens_in * scale),
        tokens_out=round(measured.tokens_out * scale),
        cost_usd=measured.cost_usd * scale,
        cost_equivalent_usd=measured.cost_equivalent_usd * scale,
        seconds=float(Decimal(measured.elapsed_s) * scale),
    )


__all__ = [
    "JudgmentCache",
    "LlmTask",
    "Projection",
    "RunSummary",
    "judge_pairs",
    "judge_with_decider",
    "project_cost",
]
