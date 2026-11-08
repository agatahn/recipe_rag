from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from recipes_rag.core.embeddings import EmbeddingFailure
from recipes_rag.index.job import EmbeddingRun
from recipes_rag.index.runs import Coverage, append_run, load_runs, write_summary


def make_run(model_key: str, **changes: object) -> EmbeddingRun:
    base = EmbeddingRun(
        run_id=f"20261103T120000Z-{model_key}",
        model_key=model_key,
        model_id=f"id-{model_key}",
        model_revision=None,
        mode="full",
        started_at="2026-11-03T12:00:00+00:00",
        elapsed_s=100.0,
        embedded=1000,
        failed=1,
        skipped_stale=0,
        failures=(EmbeddingFailure(7, "ValidationException: bad"),),
        recipes_per_s=10.0,
        projected_full_s=None,
    )
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def test_append_run_writes_one_json_line_per_run(tmp_path: Path) -> None:
    path = append_run(make_run("bge"), tmp_path)
    append_run(make_run("qwen"), tmp_path)
    assert path == tmp_path / "stats" / "embedding_runs.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["model_key"] == "bge"
    assert first["failures"] == [{"recipe_id": 7, "reason": "ValidationException: bad"}]


def test_runs_round_trip(tmp_path: Path) -> None:
    run = make_run("titan", input_tokens=1234, cost_usd=0.000247, price_per_million_usd=0.2, price_source="x")
    append_run(run, tmp_path)
    assert load_runs(tmp_path) == (run,)


def test_load_runs_without_file_is_empty(tmp_path: Path) -> None:
    assert load_runs(tmp_path) == ()


def test_summary_per_model(tmp_path: Path) -> None:
    runs = (
        make_run("bge", elapsed_s=60.0, truncated=1500, truncated_share=0.03),
        make_run("bge", elapsed_s=40.0, recipes_per_s=12.5, truncated=1500, truncated_share=0.03),
        make_run("qwen", mode="benchmark", elapsed_s=50.0, projected_full_s=2500.0),
        make_run(
            "titan",
            input_tokens=12_000_000,
            cost_usd=2.4,
            price_per_million_usd=0.2,
            price_source="AWS Price List 2026-11-02, eu-central-1 on-demand",
        ),
    )
    coverage = {
        "bge": Coverage(present=50_000, total=50_000),
        "qwen": Coverage(present=0, total=50_000),
        "titan": Coverage(present=49_990, total=50_000),
    }
    path = write_summary(runs, coverage, tmp_path)
    assert path == tmp_path / "stats" / "embeddings.md"
    text = path.read_text(encoding="utf-8")

    assert "| bge | 50 000 / 50 000 | 2 | 100.0 | 12.5 |" in text  # elapsed summed, last throughput
    assert "| qwen | 0 / 50 000 | 0 |" in text  # benchmark runs do not count as embedding runs
    assert "projected full run: 2500 s" in text
    assert "12 000 000" in text
    assert "2.40 USD" in text
    assert "0.20 USD per million tokens (AWS Price List 2026-11-02, eu-central-1 on-demand)" in text
    assert "1 500 recipes (3.00%)" in text


def test_summary_keeps_sub_cent_price_precision(tmp_path: Path) -> None:
    run = make_run(
        "titan",
        input_tokens=9_804_149,
        cost_usd=0.2059,
        price_per_million_usd=0.021,
        price_source="AWS Price List 2026-11-07, eu-north-1 on-demand",
    )
    text = write_summary((run,), {"titan": Coverage(50_000, 50_000)}, tmp_path).read_text(encoding="utf-8")
    assert "cost 0.21 USD at 0.021 USD per million tokens" in text
