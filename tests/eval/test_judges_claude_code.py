"""Claude Code backend tests with a fake runner and recorded replies (research R2, FR-010, FR-022a/b)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from recipes_rag.config import Settings
from recipes_rag.errors import ContextLeakError, JudgeCallError, JudgeConfigError, UsageLimitError
from recipes_rag.eval.judges.base import reply_to_call
from recipes_rag.eval.judges.claude_code import ClaudeCodeBackend, RunResult
from recipes_rag.eval.judges.llm import reply_schema

REPLIES = Path(__file__).parent / "replies"
SYSTEM = "S" * 300
USER = "U" * 300  # 600 prompt characters: allowed tokens = baseline + 200 + 200
SCHEMA = reply_schema("topic")


def _load(name: str) -> dict[str, Any]:
    return json.loads((REPLIES / f"{name}.json").read_text(encoding="utf-8"))


def _result(payload: dict[str, Any], returncode: int = 0) -> RunResult:
    return RunResult(stdout=json.dumps(payload), stderr="", returncode=returncode)


def _tokens(payload: dict[str, Any]) -> int:
    usage = payload["usage"]
    return usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]


def _with_tokens(payload: dict[str, Any], total: int) -> dict[str, Any]:
    usage = {
        **payload["usage"],
        "input_tokens": total,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    return {**payload, "usage": usage}


class FakeRunner:
    """Returns queued outputs in order and remembers every call."""

    def __init__(self, *outputs: RunResult | BaseException) -> None:
        self.outputs = list(outputs)
        self.calls: list[tuple[list[str], Path, int]] = []

    def __call__(self, args: Sequence[str], cwd: Path, timeout: int) -> RunResult:
        self.calls.append((list(args), cwd, timeout))
        out = self.outputs.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


def _backend(runner: FakeRunner, tmp_path: Path, sleeps: list[float] | None = None) -> ClaudeCodeBackend:
    return ClaudeCodeBackend(
        Settings(),
        runner=runner,
        work_root=tmp_path,
        sleep=(sleeps if sleeps is not None else []).append,
    )


def test_argument_list_is_exactly_the_measured_flag_set(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("ok_topic")))
    _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)
    args, _, _ = runner.calls[1]
    assert args == [
        "claude",
        "--model",
        "claude-sonnet-4-6",
        "--system-prompt",
        SYSTEM,
        "--tools",
        "",
        "--no-session-persistence",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--exclude-dynamic-system-prompt-sections",
        "--settings",
        '{"autoMemoryEnabled": false}',
        "--json-schema",
        json.dumps(SCHEMA),
        "--output-format",
        "json",
        "-p",
        USER,
    ]


def test_cwd_is_a_fresh_empty_directory_outside_the_repository(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("ok_topic")))
    _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)
    cwd = runner.calls[1][1]
    assert cwd.is_dir()
    assert list(cwd.iterdir()) == []
    assert tmp_path in cwd.parents
    repo = Path(__file__).resolve().parents[2]
    assert repo not in cwd.resolve().parents
    assert runner.calls[0][1] == cwd  # one directory per backend (per run)


def test_timeout_argument_comes_from_settings(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("ok_topic")))
    _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)
    assert runner.calls[1][2] == Settings().judge_timeout_s


def test_reply_is_read_from_structured_output_with_summed_tokens(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("ok_topic")))
    reply = _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)
    assert reply.content == {"grade": 3}
    recorded = _load("ok_topic")
    assert reply.tokens_in == _tokens(recorded)
    assert reply.tokens_out == recorded["usage"]["output_tokens"]
    assert reply.backend == "claude_code"
    assert reply.model == "claude-sonnet-4-6"
    assert reply.cost_usd == Decimal(0)
    assert reply.cost_equivalent_usd == Decimal(str(_load("ok_topic")["total_cost_usd"]))


def test_calibration_sets_the_baseline_once(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("ok_topic")), _result(_load("ok_topic")))
    backend = _backend(runner, tmp_path)
    assert backend.baseline is None
    backend.complete(SYSTEM, USER, SCHEMA)
    assert backend.baseline == _tokens(_load("calibration"))
    backend.complete(SYSTEM, USER, SCHEMA)
    assert len(runner.calls) == 3  # one calibration call, two judge calls


@pytest.mark.parametrize(("extra", "leaks"), [(0, False), (1, True)])
def test_context_rule_boundary(tmp_path: Path, extra: int, leaks: bool) -> None:
    allowed = _tokens(_load("calibration")) + -(-600 // 3) + 200
    runner = FakeRunner(
        _result(_load("calibration")), _result(_with_tokens(_load("ok_topic"), allowed + extra))
    )
    backend = _backend(runner, tmp_path)
    if leaks:
        with pytest.raises(ContextLeakError):
            backend.complete(SYSTEM, USER, SCHEMA)
    else:
        assert backend.complete(SYSTEM, USER, SCHEMA).tokens_in == allowed


def test_a_large_context_is_a_leak(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_with_tokens(_load("ok_topic"), 33_147)))
    with pytest.raises(ContextLeakError, match="33147"):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_usage_limit_stops_the_run(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("usage_limit")))
    with pytest.raises(UsageLimitError):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_usage_limit_text_without_a_status_code_is_recognised(tmp_path: Path) -> None:
    payload = {**_load("usage_limit"), "api_error_status": None}
    runner = FakeRunner(_result(_load("calibration")), _result(payload))
    with pytest.raises(UsageLimitError):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_not_signed_in_is_a_configuration_error(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("not_signed_in")))
    with pytest.raises(JudgeConfigError, match="login"):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_other_api_errors_are_call_errors(tmp_path: Path) -> None:
    payload = {**_load("usage_limit"), "api_error_status": 500, "result": "Internal server error"}
    runner = FakeRunner(_result(_load("calibration")), _result(payload))
    with pytest.raises(JudgeCallError, match="500"):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_unreadable_output_is_a_call_error(tmp_path: Path) -> None:
    runner = FakeRunner(
        _result(_load("calibration")), RunResult(stdout="not json", stderr="boom", returncode=1)
    )
    with pytest.raises(JudgeCallError):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_a_missing_structured_output_gives_an_empty_content_for_the_invalid_reply_path(
    tmp_path: Path,
) -> None:
    payload = {k: v for k, v in _load("ok_topic").items() if k != "structured_output"}
    payload["result"] = "I think it is a 3."
    runner = FakeRunner(_result(_load("calibration")), _result(payload))
    reply = _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)
    assert reply.content == {}
    assert reply.raw == "I think it is a 3."


def test_timeouts_are_retried_with_capped_backoff_then_raise(tmp_path: Path) -> None:
    settings = Settings()
    timeout = subprocess.TimeoutExpired(cmd="claude", timeout=settings.judge_timeout_s)
    runner = FakeRunner(_result(_load("calibration")), *[timeout] * settings.judge_max_attempts)
    sleeps: list[float] = []
    with pytest.raises(JudgeCallError, match="timed out"):
        _backend(runner, tmp_path, sleeps).complete(SYSTEM, USER, SCHEMA)
    assert len(runner.calls) == 1 + settings.judge_max_attempts
    assert len(sleeps) == settings.judge_max_attempts - 1
    assert sleeps == sorted(sleeps)
    assert max(sleeps) <= settings.judge_backoff_cap_s


def test_a_timeout_followed_by_success_returns_the_reply(tmp_path: Path) -> None:
    timeout = subprocess.TimeoutExpired(cmd="claude", timeout=1)
    runner = FakeRunner(_result(_load("calibration")), timeout, _result(_load("ok_topic")))
    assert _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA).content == {"grade": 3}


def test_a_missing_executable_is_a_configuration_error(tmp_path: Path) -> None:
    runner = FakeRunner(FileNotFoundError("claude"))
    with pytest.raises(JudgeConfigError, match="claude"):
        _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)


def test_the_default_runner_reports_a_missing_executable(tmp_path: Path) -> None:
    backend = ClaudeCodeBackend(
        Settings(claude_code_path="definitely-not-installed-claude"), work_root=tmp_path
    )
    with pytest.raises(JudgeConfigError, match="definitely-not-installed-claude"):
        backend.complete(SYSTEM, USER, SCHEMA)


def test_model_call_is_a_subscription_call_with_equivalent_cost(tmp_path: Path) -> None:
    runner = FakeRunner(_result(_load("calibration")), _result(_load("ok_topic")))
    reply = _backend(runner, tmp_path).complete(SYSTEM, USER, SCHEMA)
    call = reply_to_call(reply, run_id="run-1", query_id="dev-feasible-01", step="judge_topic")
    assert call.backend == "claude_code"
    assert call.cost_usd == Decimal(0)
    assert call.cost_equivalent_usd == Decimal(str(_load("ok_topic")["total_cost_usd"]))
    assert call.variant == "judge:llm"
    assert call.status == "ok"
    assert (call.tokens_in, call.tokens_out) == (
        _tokens(_load("ok_topic")),
        _load("ok_topic")["usage"]["output_tokens"],
    )
