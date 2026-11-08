"""Run records (one JSON line per job invocation) and the per-model summary in `embeddings.md`.

Both live in the untracked `data/stats/`; they hold aggregates and recipe ids only (FR-020).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from recipes_rag.core.embeddings import MODELS, EmbeddingFailure
from recipes_rag.index.job import EmbeddingRun

RUNS_FILE = "embedding_runs.jsonl"
SUMMARY_FILE = "embeddings.md"


@dataclass(frozen=True)
class Coverage:
    present: int
    total: int


def _stats_dir(data_dir: Path) -> Path:
    path = data_dir / "stats"
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_run(run: EmbeddingRun, data_dir: Path) -> Path:
    path = _stats_dir(data_dir) / RUNS_FILE
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dataclasses.asdict(run), ensure_ascii=False) + "\n")
    return path


def _run_from_dict(raw: dict[str, object]) -> EmbeddingRun:
    failures = raw.get("failures") or []
    assert isinstance(failures, list)
    fields = {**raw, "failures": tuple(EmbeddingFailure(**f) for f in failures)}
    return EmbeddingRun(**fields)  # type: ignore[arg-type]


def load_runs(data_dir: Path) -> tuple[EmbeddingRun, ...]:
    path = data_dir / "stats" / RUNS_FILE
    if not path.is_file():
        return ()
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(_run_from_dict(json.loads(line)) for line in lines if line.strip())


def _n(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _price(value: float) -> str:
    """At least two decimals, more when the price has them (0.20, 0.021, 0.0105)."""
    text = f"{value:.4f}".rstrip("0")
    decimals = len(text.split(".")[1])
    return f"{value:.{max(2, decimals)}f}"


def _model_lines(key: str, runs: Sequence[EmbeddingRun]) -> list[str]:
    notes: list[str] = []
    benchmarks = [r for r in runs if r.mode == "benchmark"]
    if benchmarks:
        last = benchmarks[-1]
        notes.append(
            f"- benchmark: {last.embedded} recipes at {last.recipes_per_s:.2f} recipes/s, "
            f"projected full run: {last.projected_full_s:.0f} s"
        )
    priced = [r for r in runs if r.input_tokens is not None]
    if priced:
        last = priced[-1]
        notes.append(
            f"- input tokens in the table: {_n(last.input_tokens or 0)}, "
            f"cost {last.cost_usd or 0:.2f} USD at {_price(last.price_per_million_usd or 0)} USD "
            f"per million tokens ({last.price_source})"
        )
    truncated = [r for r in runs if r.truncated is not None]
    if truncated:
        last = truncated[-1]
        notes.append(
            f"- over {MODELS[key].max_input_tokens} tokens (truncated): "
            f"{_n(last.truncated or 0)} recipes ({(last.truncated_share or 0) * 100:.2f}%)"
        )
    failed = sum(r.failed for r in runs if r.mode != "benchmark")
    if failed:
        notes.append(f"- permanent failures over all runs: {failed}")
    return notes


def write_summary(runs: Sequence[EmbeddingRun], coverage: Mapping[str, Coverage], data_dir: Path) -> Path:
    lines = [
        "# Embedding runs",
        "",
        "| model | vectors | runs | elapsed (s) | last recipes/s |",
        "|---|---|---|---|---|",
    ]
    details: list[str] = []
    for key in MODELS:
        model_runs = [r for r in runs if r.model_key == key]
        embedding_runs = [r for r in model_runs if r.mode != "benchmark"]
        cov = coverage.get(key, Coverage(0, 0))
        elapsed = sum(r.elapsed_s for r in embedding_runs)
        last_rate = f"{embedding_runs[-1].recipes_per_s:.1f}" if embedding_runs else "-"
        vectors = f"{_n(cov.present)} / {_n(cov.total)}"
        lines.append(f"| {key} | {vectors} | {len(embedding_runs)} | {elapsed:.1f} | {last_rate} |")
        notes = _model_lines(key, model_runs)
        if notes:
            details += ["", f"## {key} ({MODELS[key].model_id})", "", *notes]
    path = _stats_dir(data_dir) / SUMMARY_FILE
    path.write_text("\n".join([*lines, *details, ""]), encoding="utf-8")
    return path
