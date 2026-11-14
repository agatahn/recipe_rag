"""LLM judge backend that runs `claude -p` on the author's subscription (research R2).

One subprocess per pair, with the measured flag set that strips every user-level instruction, rule,
skill, MCP server and memory from the context. A calibration call at the start measures the fixed
harness baseline B; every later call must stay within `B + ceil(prompt_chars / 3) + 200` input tokens
or the run stops with `ContextLeakError` (FR-022a). The subscription's usage limit stops the run too
(FR-022b).
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from recipes_rag.config import Settings
from recipes_rag.errors import ContextLeakError, JudgeCallError, JudgeConfigError, UsageLimitError
from recipes_rag.eval.judges.base import LlmReply
from recipes_rag.eval.judges.llm import reply_schema

log = logging.getLogger(__name__)

BACKEND_NAME = "claude_code"
SLACK_TOKENS = 200
CHARS_PER_TOKEN = 3
CALIBRATION_SYSTEM = "Reply with JSON only."
CALIBRATION_USER = 'Question: Is water wet? Reply with {"answer": "yes"}.'
SETTINGS_JSON = '{"autoMemoryEnabled": false}'
USAGE_LIMIT_MARKERS = ("usage limit", "limit reached", "rate limit")
LOGIN_MARKERS = ("/login", "not logged in", "not signed in")


@dataclass(frozen=True)
class RunResult:
    stdout: str
    stderr: str
    returncode: int


Runner = Callable[[Sequence[str], Path, int], RunResult]


def subprocess_runner(args: Sequence[str], cwd: Path, timeout: int) -> RunResult:
    """Run the CLI; raises FileNotFoundError for a missing executable and TimeoutExpired on a timeout."""
    executable = shutil.which(args[0])
    if executable is None:
        raise FileNotFoundError(args[0])
    done = subprocess.run(  # fixed argument list, no shell
        [executable, *args[1:]],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    return RunResult(done.stdout, done.stderr, done.returncode)


class ClaudeCodeBackend:
    """`LlmBackend` over the Claude Code CLI."""

    name = BACKEND_NAME

    def __init__(
        self,
        settings: Settings,
        *,
        runner: Runner | None = None,
        work_root: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._runner = runner or subprocess_runner
        self._work_root = work_root
        self._sleep = sleep
        self._lock = threading.Lock()
        self._dir_lock = threading.Lock()
        self._baseline: int | None = None
        self._workdir: Path | None = None

    @property
    def baseline(self) -> int | None:
        """Input tokens of the calibration call; None until the first call."""
        return self._baseline

    def close(self) -> None:
        """Remove the empty working directory."""
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None

    def complete(self, system: str, user: str, schema: Mapping[str, object]) -> LlmReply:
        baseline = self.calibrate()
        reply = self._call(system, user, schema)
        allowed = baseline + math.ceil((len(system) + len(user)) / CHARS_PER_TOKEN) + SLACK_TOKENS
        used = reply.tokens_in or 0
        if used > allowed:
            raise ContextLeakError(
                f"a judge call used {used} input tokens, more than the {allowed} allowed "
                f"(baseline {baseline}); something besides the prompt reached the model"
            )
        return reply

    def calibrate(self) -> int:
        """Measure the harness baseline once (a fixed one-line call) and return it in input tokens."""
        with self._lock:
            if self._baseline is None:
                reply = self._call(CALIBRATION_SYSTEM, CALIBRATION_USER, reply_schema("constraint"))
                self._baseline = reply.tokens_in or 0
                log.info("Claude Code baseline: %s input tokens", self._baseline)
            return self._baseline

    def _directory(self) -> Path:
        """The per-run empty working directory, created on first use."""
        with self._dir_lock:
            if self._workdir is None:
                root = str(self._work_root) if self._work_root else None
                self._workdir = Path(tempfile.mkdtemp(prefix="recipes-rag-judge-", dir=root))
            return self._workdir

    def _arguments(self, system: str, user: str, schema: Mapping[str, object]) -> list[str]:
        return [
            self._settings.claude_code_path,
            "--model",
            self._settings.llm_judge_model,
            "--system-prompt",
            system,
            "--tools",
            "",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--exclude-dynamic-system-prompt-sections",
            "--settings",
            SETTINGS_JSON,
            "--json-schema",
            json.dumps(schema),
            "--output-format",
            "json",
            "-p",
            user,
        ]

    def _run(self, args: Sequence[str]) -> RunResult:
        cwd = self._directory()
        attempts = self._settings.judge_max_attempts
        timeout = self._settings.judge_timeout_s
        for attempt in range(1, attempts + 1):
            try:
                return self._runner(args, cwd, timeout)
            except FileNotFoundError as exc:
                raise JudgeConfigError(
                    f"cannot run the Claude Code CLI {self._settings.claude_code_path!r}: "
                    "install it or set RECIPES_RAG_CLAUDE_CODE_PATH"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                if attempt == attempts:
                    raise JudgeCallError(
                        f"claude timed out {attempts} times ({timeout} s each)", reason="timeout"
                    ) from exc
                delay = min(float(self._settings.judge_backoff_cap_s), float(2 ** (attempt - 1)))
                log.warning(
                    "claude timed out (attempt %s of %s); retrying in %.0f s", attempt, attempts, delay
                )
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _call(self, system: str, user: str, schema: Mapping[str, object]) -> LlmReply:
        started = time.monotonic()
        result = self._run(self._arguments(system, user, schema))
        latency_ms = round((time.monotonic() - started) * 1000)
        payload = self._payload(result)
        self._raise_for_error(payload)
        if result.returncode != 0:
            raise JudgeCallError(f"claude exited with status {result.returncode}: {result.stderr[:200]}")
        usage: Mapping[str, Any] = payload.get("usage") or {}
        tokens_in = sum(
            int(usage.get(key) or 0)
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        structured = payload.get("structured_output")
        content: dict[str, object] = structured if isinstance(structured, dict) else {}
        text = str(payload.get("result") or "")
        return LlmReply(
            content=content,
            raw=text or json.dumps(structured),
            model=self._settings.llm_judge_model,
            backend=BACKEND_NAME,
            tokens_in=tokens_in,
            tokens_out=int(usage.get("output_tokens") or 0),
            latency_ms=latency_ms,
            cost_usd=Decimal(0),
            cost_equivalent_usd=Decimal(str(payload.get("total_cost_usd") or 0)),
        )

    @staticmethod
    def _payload(result: RunResult) -> dict[str, Any]:
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            detail = result.stderr[:200] or result.stdout[:200]
            raise JudgeCallError(f"unreadable claude output (exit {result.returncode}): {detail}") from exc
        if not isinstance(payload, dict):
            raise JudgeCallError(f"unexpected claude output: {result.stdout[:200]}")
        return payload

    @staticmethod
    def _raise_for_error(payload: Mapping[str, Any]) -> None:
        if not payload.get("is_error"):
            return
        text = str(payload.get("result") or "")
        lower = text.lower()
        status = payload.get("api_error_status")
        if status == 429 or any(marker in lower for marker in USAGE_LIMIT_MARKERS):
            raise UsageLimitError(f"the Claude Code usage limit was reached: {text}")
        if status == 401 or any(marker in lower for marker in LOGIN_MARKERS):
            raise JudgeConfigError(f"Claude Code is not signed in (run `claude`, then /login): {text}")
        raise JudgeCallError(f"Claude Code reported an error (status {status}): {text}")
