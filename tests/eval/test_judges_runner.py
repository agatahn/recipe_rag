"""Pool runner tests with fake backends and an in-memory cache (acceptance US4-4/US4-5, SC-004, FR-022)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from test_guide import _guide_text

from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.errors import ContextLeakError, JudgeCallError, JudgeConfigError, UsageLimitError
from recipes_rag.eval.guide import Guide, load_guide
from recipes_rag.eval.judges.base import (
    JudgeResult,
    Judgment,
    JudgmentFailure,
    LlmReply,
    Question,
    RecipeText,
)
from recipes_rag.eval.judges.runner import (
    LlmTask,
    RunSummary,
    judge_pairs,
    judge_with_decider,
    project_cost,
)

MODEL = "claude-sonnet-4-6"
RECIPES = {i: RecipeText(i, f"Recipe {i}", ("1 cup flour",), ("Mix.",)) for i in range(1, 9)}


class MemoryCache:
    """The cache protocol over dictionaries, with the same semantics as the Postgres one."""

    def __init__(self) -> None:
        self.judgments: dict[tuple[int, str, str, str], Judgment] = {}
        self.failures: list[JudgmentFailure] = []
        self.discarded: list[str] = []

    def pending(
        self, judge: str, judge_version: str, pairs: Iterable[tuple[int, str]]
    ) -> list[tuple[int, str]]:
        permanent = {(f.recipe_id, f.question_id) for f in self.failures if f.permanent}
        return [
            p
            for p in dict.fromkeys(pairs)
            if (p[0], p[1], judge, judge_version) not in self.judgments and p not in permanent
        ]

    def store(self, judgments: Sequence[Judgment]) -> int:
        added = 0
        for j in judgments:
            key = (j.recipe_id, j.question_id, j.judge, j.judge_version)
            if key not in self.judgments:
                self.judgments[key] = j
                added += 1
        return added

    def store_failures(self, failures: Sequence[JudgmentFailure]) -> int:
        permanent = 0
        for f in failures:
            earlier_runs = {
                x.run_id
                for x in self.failures
                if (x.recipe_id, x.question_id, x.reason) == (f.recipe_id, f.question_id, f.reason)
            } - {f.run_id}
            is_permanent = f.permanent or (f.reason == "invalid_reply" and len(earlier_runs) + 1 >= 3)
            self.failures.append(replace(f, permanent=is_permanent))
            permanent += int(is_permanent)
        return permanent

    def discard_run(self, run_id: str) -> int:
        self.discarded.append(run_id)
        gone = [k for k, j in self.judgments.items() if j.run_id == run_id]
        for key in gone:
            del self.judgments[key]
        return len(gone)


class FakeBackend:
    name = "claude_code"

    def __init__(
        self, *, delay: float = 0.0, errors: Mapping[int, Exception] | None = None, cost: Decimal = Decimal(0)
    ) -> None:
        self.cost = cost
        self.delay = delay
        self.errors = dict(errors or {})
        self.calls: list[tuple[str, str]] = []
        self.invalid_for: set[str] = set()
        self._lock = threading.Lock()
        self._running = 0
        self.peak = 0

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> LlmReply:
        with self._lock:
            index = len(self.calls)
            self.calls.append((system, user))
            self._running += 1
            self.peak = max(self.peak, self._running)
        try:
            if self.delay:
                time.sleep(self.delay)
            if index in self.errors:
                raise self.errors[index]
            topic = "grade" in schema["properties"]  # type: ignore[operator]
            content: dict[str, object] = {"grade": 2} if topic else {"answer": "yes"}
            if any(marker in user for marker in self.invalid_for):
                content = {"unexpected": 1}
            return LlmReply(
                content=content,
                raw="raw",
                model=MODEL,
                backend=self.name,
                tokens_in=900,
                tokens_out=10,
                latency_ms=5,
                cost_usd=self.cost,
                cost_equivalent_usd=Decimal("0.004"),
            )
        finally:
            with self._lock:
                self._running -= 1


@pytest.fixture
def guide(tmp_path: Path) -> Guide:
    path = tmp_path / "guide.toml"
    path.write_text(_guide_text(), encoding="utf-8")
    return load_guide(path)


def topic_task(recipe_id: int, query_id: str = "dev-feasible-01") -> LlmTask:
    return LlmTask(recipe_id, f"topic:{query_id}", query_id, "topic", search_text="lemon cake")


def constraint_task(
    recipe_id: int, question_id: str = "diet:vegan", query_id: str = "dev-feasible-01"
) -> LlmTask:
    return LlmTask(recipe_id, question_id, query_id, "constraint", question=f"Question for {question_id}?")


def run(
    tasks: Sequence[LlmTask],
    guide: Guide,
    backend: FakeBackend,
    cache: MemoryCache | None = None,
    calls: list[ModelCall] | None = None,
    *,
    concurrency: int = 2,
    run_id: str = "run-1",
    budget_usd: Decimal | None = None,
) -> RunSummary:
    sink = calls if calls is not None else []
    return judge_pairs(
        tasks,
        recipes=RECIPES,
        backend=backend,
        guide=guide,
        cache=cache or MemoryCache(),
        record=sink.append,
        run_id=run_id,
        concurrency=concurrency,
        model=MODEL,
        budget_usd=budget_usd,
    )


def test_a_second_run_makes_zero_model_calls(guide: Guide) -> None:
    cache = MemoryCache()
    tasks = [topic_task(i) for i in range(1, 5)]
    first = FakeBackend()
    run(tasks, guide, first, cache)
    assert len(first.calls) == 4
    second = FakeBackend()
    summary = run(tasks, guide, second, cache, run_id="run-2")
    assert second.calls == []
    assert summary.calls == 0
    assert summary.judged == 0
    assert summary.cached == 4


def test_judgments_are_raw_answers_under_the_judge_version(guide: Guide) -> None:
    cache = MemoryCache()
    run([topic_task(1), constraint_task(2)], guide, FakeBackend(), cache)
    answers = {j.question_id: (j.answer, j.confidence, j.judge) for j in cache.judgments.values()}
    assert answers == {"topic:dev-feasible-01": ("2", None, "llm"), "diet:vegan": ("yes", None, "llm")}
    versions = {j.judge_version for j in cache.judgments.values()}
    assert versions == {"llm|claude-sonnet-4-6|claude_code|p1|guide2"}


def test_every_call_ok_or_failed_is_recorded(guide: Guide) -> None:
    backend = FakeBackend(errors={1: JudgeCallError("timed out", reason="timeout")})
    calls: list[ModelCall] = []
    run([topic_task(1), constraint_task(2), constraint_task(3)], guide, backend, calls=calls, concurrency=1)
    assert len(calls) == 3
    assert {c.variant for c in calls} == {"judge:llm"}
    assert sorted(c.step for c in calls) == ["judge_constraint", "judge_constraint", "judge_topic"]
    assert sorted(c.status for c in calls) == ["error", "ok", "ok"]
    assert all(c.run_id == "run-1" for c in calls)


def test_a_retryable_failure_is_stored_and_the_run_continues(guide: Guide) -> None:
    cache = MemoryCache()
    backend = FakeBackend(errors={0: JudgeCallError("timed out", reason="timeout")})
    summary = run([topic_task(1), topic_task(2)], guide, backend, cache, concurrency=1)
    assert summary.judged == 1
    assert summary.failures == {"timeout": 1}
    assert [f.reason for f in cache.failures] == ["timeout"]
    assert not cache.failures[0].permanent


def test_an_unexpected_call_error_stops_the_run_loudly(guide: Guide) -> None:
    backend = FakeBackend(errors={0: JudgeCallError("the request was rejected")})
    with pytest.raises(JudgeCallError, match="rejected"):
        run([topic_task(1), topic_task(2)], guide, backend, concurrency=1)


def test_a_configuration_error_propagates(guide: Guide) -> None:
    backend = FakeBackend(errors={0: JudgeConfigError("not signed in")})
    with pytest.raises(JudgeConfigError):
        run([topic_task(1)], guide, backend)


def test_an_invalid_reply_is_a_failure_with_the_raw_text_not_a_judgment(guide: Guide) -> None:
    backend = FakeBackend()
    backend.invalid_for = {"Recipe 2"}
    cache = MemoryCache()
    calls: list[ModelCall] = []
    summary = run([topic_task(1), topic_task(2)], guide, backend, cache, calls)
    assert summary.failures == {"invalid_reply": 1}
    assert [f.recipe_id for f in cache.failures] == [2]
    assert cache.failures[0].raw == "raw"
    assert len(cache.judgments) == 1
    assert [c.status for c in calls] == ["ok", "ok"]  # the call itself worked


def test_concurrency_is_bounded(guide: Guide) -> None:
    backend = FakeBackend(delay=0.03)
    run([topic_task(i) for i in range(1, 9)], guide, backend, concurrency=3)
    assert 1 < backend.peak <= 3
    assert len(backend.calls) == 8


def test_usage_limit_keeps_finished_work_and_reports_the_remainder(guide: Guide) -> None:
    backend = FakeBackend(errors={2: UsageLimitError("limit reached")})
    cache = MemoryCache()
    tasks = [topic_task(i) for i in range(1, 9)]
    summary = run(tasks, guide, backend, cache, concurrency=1)
    assert summary.stopped == "usage_limit"
    assert summary.judged == 2
    assert len(cache.judgments) == 2
    assert summary.remaining == 6
    assert len(backend.calls) == 3  # nothing is submitted after the limit
    resumed = run(tasks, guide, FakeBackend(), cache, run_id="run-2", concurrency=1)
    assert resumed.judged == 6
    assert resumed.stopped is None


def test_a_context_leak_discards_the_run_and_stops(guide: Guide) -> None:
    backend = FakeBackend(errors={2: ContextLeakError("too many tokens")})
    cache = MemoryCache()
    older = Judgment(
        99, "topic:dev-feasible-01", "llm", "llm|claude-sonnet-4-6|claude_code|p1|guide2", "run-0", "1", None
    )
    cache.store([older])
    tasks = [topic_task(i) for i in range(1, 6)]
    summary = run(tasks, guide, backend, cache, concurrency=1)
    assert summary.stopped == "context_leak"
    assert cache.discarded == ["run-1"]
    assert summary.discarded == 2
    assert list(cache.judgments.values()) == [older]  # only the leaking run's work is gone
    assert [f.reason for f in cache.failures] == ["context_leak"]
    assert summary.remaining == 5  # every pair of the run is back in the queue


def test_shared_constraint_questions_are_asked_once_and_topics_once_per_query(guide: Guide) -> None:
    backend = FakeBackend()
    tasks = [
        constraint_task(1, "diet:vegan", "dev-feasible-01"),
        constraint_task(1, "diet:vegan", "dev-feasible-02"),  # same recipe, same question, another query
        topic_task(1, "dev-feasible-01"),
        topic_task(1, "dev-feasible-02"),
    ]
    summary = run(tasks, guide, backend)
    assert len(backend.calls) == 3
    assert summary.requested == 3


def test_topic_prompts_carry_the_search_text_and_constraint_prompts_do_not(guide: Guide) -> None:
    backend = FakeBackend()
    run([topic_task(1), constraint_task(2)], guide, backend, concurrency=1)
    by_marker = {("Search request" in user): (system, user) for system, user in backend.calls}
    assert "lemon cake" in by_marker[True][1]
    assert "Search request" not in by_marker[False][1]
    assert "Question for diet:vegan?" in by_marker[False][1]


def test_the_summary_reports_pairs_calls_failures_and_cost(guide: Guide) -> None:
    backend = FakeBackend(errors={0: JudgeCallError("slow", reason="throttled")})
    summary = run([topic_task(i) for i in range(1, 5)], guide, backend, concurrency=1)
    assert summary.requested == 4
    assert summary.judged == 3
    assert summary.calls == 4
    assert summary.failures == {"throttled": 1}
    assert summary.tokens_in == 900 * 3
    assert summary.tokens_out == 10 * 3
    assert summary.cost_usd == Decimal(0)
    assert summary.cost_equivalent_usd == Decimal("0.012")


def test_project_cost_scales_a_measured_query_to_the_whole_pool(guide: Guide) -> None:
    summary = run([topic_task(i) for i in range(1, 5)], guide, FakeBackend())
    projection = project_cost(summary, 1000)
    assert projection.calls == 1000
    assert projection.tokens_in == 900 * 1000
    assert projection.tokens_out == 10 * 1000
    assert projection.cost_equivalent_usd == Decimal("4.000")


def test_project_cost_needs_a_measured_run() -> None:
    empty = RunSummary(run_id="r", requested=0, cached=0, judged=0, calls=0, failures={}, remaining=0)
    with pytest.raises(ValueError, match="measured"):
        project_cost(empty, 10)


class FakeDecider:
    def __init__(self, *, too_long: frozenset[int] = frozenset()) -> None:
        self.too_long = too_long
        self.seen: list[tuple[int, tuple[str, ...]]] = []

    @property
    def version(self) -> str:
        return "decider|repo@2b52a62|base@b1485b2|q1|guide2"

    def judge(self, recipe: RecipeText, questions: Sequence[Question], *, run_id: str) -> JudgeResult:
        self.seen.append((recipe.recipe_id, tuple(q.question_id for q in questions)))
        if recipe.recipe_id in self.too_long:
            return JudgeResult(
                [],
                [
                    JudgmentFailure(
                        recipe.recipe_id,
                        q.question_id,
                        "decider",
                        self.version,
                        run_id,
                        "too_long",
                        None,
                        True,
                    )
                    for q in questions
                ],
            )
        return JudgeResult(
            [
                Judgment(recipe.recipe_id, q.question_id, "decider", self.version, run_id, "yes", 0.9)
                for q in questions
            ],
            [],
        )


def test_the_decider_runner_asks_only_for_pending_questions_one_call_per_recipe() -> None:
    cache = MemoryCache()
    decider = FakeDecider()
    questions = [Question("diet:vegan", "v?"), Question("contains:egg", "e?")]
    items = [(RECIPES[1], questions), (RECIPES[2], questions)]
    first = judge_with_decider(items, judge=decider, cache=cache, run_id="r1")
    assert first.judged == 4
    assert [seen[0] for seen in decider.seen] == [1, 2]
    second_decider = FakeDecider()
    second = judge_with_decider(items, judge=second_decider, cache=cache, run_id="r2")
    assert second_decider.seen == []
    assert second.judged == 0
    assert second.cached == 4


def test_the_decider_runner_records_too_long_as_permanent_failures() -> None:
    cache = MemoryCache()
    questions = [Question("diet:vegan", "v?")]
    summary = judge_with_decider(
        [(RECIPES[1], questions), (RECIPES[2], questions)],
        judge=FakeDecider(too_long=frozenset({1})),
        cache=cache,
        run_id="r1",
    )
    assert summary.judged == 1
    assert summary.failures == {"too_long": 1}
    assert cache.failures[0].permanent


def test_the_run_stops_once_the_recorded_cost_reaches_the_budget(guide: Guide) -> None:
    backend = FakeBackend(cost=Decimal("0.5"))
    cache = MemoryCache()
    summary = run(
        [topic_task(i) for i in range(1, 7)], guide, backend, cache, concurrency=1, budget_usd=Decimal("1.2")
    )
    assert summary.stopped == "budget"
    assert summary.calls == 3  # 3 x 0.5 = 1.5 >= 1.2, so nothing more is submitted
    assert summary.judged == 3
    assert summary.remaining == 3
    assert summary.cost_usd == Decimal("1.5")
    assert len(cache.judgments) == 3  # finished work is kept, a rerun resumes


def test_a_run_below_the_budget_is_not_stopped(guide: Guide) -> None:
    backend = FakeBackend(cost=Decimal("0.1"))
    summary = run([topic_task(i) for i in range(1, 4)], guide, backend, budget_usd=Decimal("5"))
    assert summary.stopped is None
    assert summary.judged == 3


def test_the_summary_carries_the_elapsed_time_and_the_projection_scales_it(guide: Guide) -> None:
    summary = run([topic_task(i) for i in range(1, 5)], guide, FakeBackend(delay=0.02), concurrency=1)
    assert summary.elapsed_s >= 0.05  # sleep granularity on Windows is coarse
    projection = project_cost(summary, 400)
    assert projection.seconds == pytest.approx(summary.elapsed_s * 100)


def test_permanent_failures_are_counted_apart_from_retryable_ones(guide: Guide) -> None:
    cache = MemoryCache()
    backend = FakeBackend()
    backend.invalid_for = {"Recipe 1"}
    first = run([topic_task(1)], guide, backend, cache, run_id="run-1")
    second = run([topic_task(1)], guide, backend, cache, run_id="run-2")
    third = run([topic_task(1)], guide, backend, cache, run_id="run-3")
    assert [first.permanent, second.permanent, third.permanent] == [0, 0, 1]
    assert third.failures == {"invalid_reply": 1}
    fourth = run([topic_task(1)], guide, backend, cache, run_id="run-4")
    assert fourth.calls == 0  # a permanent failure is never queued again
    assert fourth.cached == 1
