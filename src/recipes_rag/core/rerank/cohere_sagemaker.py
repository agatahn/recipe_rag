"""Cohere Rerank 3.5 on a SageMaker real-time endpoint (DP-023, R5).

The endpoint exists only for a measurement session (see `endpoint.py`); this class just calls one.
The request and response follow Cohere's rerank container: `query`, `documents`, `top_n` in, and
`results[*].index` with `relevance_score` out, already ordered by relevance.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from tenacity.wait import wait_base

from recipes_rag.config import Settings
from recipes_rag.core.bedrock import call_with_retries, make_client
from recipes_rag.core.llm_calls import CallRecorder, ModelCall
from recipes_rag.core.rerank.base import RerankResult
from recipes_rag.errors import ConfigError, ModelCallError, RerankerError

READ_TIMEOUT_S = 60


class CohereSageMakerReranker:
    def __init__(
        self,
        settings: Settings,
        endpoint_name: str,
        *,
        client: Any | None = None,
        recorder: CallRecorder,
        wait: wait_base | None = None,
    ) -> None:
        self._endpoint = endpoint_name
        self._client = (
            client
            if client is not None
            else make_client(settings, "sagemaker-runtime", read_timeout_s=READ_TIMEOUT_S)
        )
        self._recorder = recorder
        self._wait = wait
        self._model = f"cohere-rerank-3.5@{endpoint_name}"

    def rerank(
        self,
        query: str,
        docs: Sequence[tuple[int, str]],
        top_n: int,
        *,
        run_id: str,
        query_id: str,
        variant: str,
    ) -> list[RerankResult]:
        if not docs:
            return []
        body = json.dumps(
            {"query": query, "documents": [text for _, text in docs], "top_n": min(top_n, len(docs))}
        )
        started = time.perf_counter()
        try:
            outcome = call_with_retries(
                lambda: self._client.invoke_endpoint(
                    EndpointName=self._endpoint, ContentType="application/json", Body=body
                ),
                what="reranker",
                wait=self._wait,
            )
        except (ModelCallError, ConfigError) as exc:
            self._record(run_id, query_id, variant, started, ok=False)
            raise RerankerError(str(exc)) from exc
        try:
            payload = json.loads(outcome.value["Body"].read())
            results = [
                RerankResult(recipe_id=docs[int(r["index"])][0], score=float(r["relevance_score"]))
                for r in payload["results"]
            ]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self._record(run_id, query_id, variant, started, ok=False)
            raise RerankerError(f"reranker: unexpected response from {self._endpoint}: {exc!r}") from exc
        self._record(run_id, query_id, variant, started, ok=True)
        return results

    def _record(self, run_id: str, query_id: str, variant: str, started: float, *, ok: bool) -> None:
        # The endpoint is billed by the hour, so a call costs nothing on its own; the session
        # record carries the cost (DP-026).
        self._recorder(
            ModelCall(
                run_id=run_id,
                query_id=query_id,
                variant=variant,
                step="rerank",
                model=self._model,
                backend="sagemaker",
                tokens_in=None,
                tokens_out=None,
                latency_ms=round((time.perf_counter() - started) * 1000),
                cost_usd=Decimal(0),
                cost_equivalent_usd=None,
                status="ok" if ok else "error",
            )
        )
