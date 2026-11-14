"""The Cohere reranker on SageMaker (T032): request shape, index mapping, retries, call records."""

from __future__ import annotations

import io
import json

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from tenacity import wait_none

from recipes_rag.config import get_settings
from recipes_rag.core.llm_calls import ModelCall
from recipes_rag.core.rerank import CohereSageMakerReranker, RerankResult
from recipes_rag.errors import RerankerError

ENDPOINT = "recipes-rag-rerank-test"
DOCS = [(11, "Tea recipe"), (22, "Curry recipe"), (33, "Soup recipe")]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return get_settings(env_file=None)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    return boto3.client("sagemaker-runtime", region_name="eu-north-1")


def body(results: list[dict[str, object]]) -> dict[str, object]:
    raw = json.dumps({"results": results}).encode()
    return {"Body": StreamingBody(io.BytesIO(raw), len(raw)), "ContentType": "application/json"}


def make(settings, client, calls: list[ModelCall]) -> CohereSageMakerReranker:
    return CohereSageMakerReranker(settings, ENDPOINT, client=client, recorder=calls.append, wait=wait_none())


def expected_request(top_n: int = 3) -> dict[str, object]:
    return {
        "EndpointName": ENDPOINT,
        "ContentType": "application/json",
        "Body": json.dumps({"query": "spicy curry", "documents": [t for _, t in DOCS], "top_n": top_n}),
    }


def rerank(reranker: CohereSageMakerReranker, top_n: int = 3) -> list[RerankResult]:
    return reranker.rerank("spicy curry", DOCS, top_n, run_id="r", query_id="q", variant="v1")


def test_indices_map_back_to_recipe_ids_in_reranker_order(settings, client) -> None:
    results = [{"index": 1, "relevance_score": 0.9}, {"index": 2, "relevance_score": 0.4}]
    with Stubber(client) as stub:
        stub.add_response("invoke_endpoint", body(results), expected_request(top_n=2))
        assert rerank(make(settings, client, []), top_n=2) == [
            RerankResult(22, 0.9),
            RerankResult(33, 0.4),
        ]


def test_top_n_is_capped_by_the_number_of_documents(settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_response("invoke_endpoint", body([]), expected_request(top_n=3))
        assert rerank(make(settings, client, []), top_n=10) == []


def test_each_call_is_recorded_without_cost(settings, client) -> None:
    calls: list[ModelCall] = []
    with Stubber(client) as stub:
        stub.add_response("invoke_endpoint", body([{"index": 0, "relevance_score": 0.5}]), expected_request())
        rerank(make(settings, client, calls))
    (call,) = calls
    assert (call.step, call.backend, call.status) == ("rerank", "sagemaker", "ok")
    assert call.cost_usd == 0
    assert call.latency_ms is not None


def test_transient_errors_are_retried(settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error(
            "invoke_endpoint", service_error_code="ServiceUnavailable", http_status_code=503
        )
        stub.add_response("invoke_endpoint", body([{"index": 0, "relevance_score": 0.5}]), expected_request())
        assert [r.recipe_id for r in rerank(make(settings, client, []))] == [11]
        stub.assert_no_pending_responses()


def test_retries_end_in_a_reranker_error(settings, client) -> None:
    calls: list[ModelCall] = []
    with Stubber(client) as stub:
        for _ in range(5):
            stub.add_client_error(
                "invoke_endpoint", service_error_code="ServiceUnavailable", http_status_code=503
            )
        with pytest.raises(RerankerError, match="5 attempts"):
            rerank(make(settings, client, calls))
    assert [c.status for c in calls] == ["error"]


def test_a_permanent_error_is_not_retried(settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_client_error("invoke_endpoint", service_error_code="ValidationError", http_status_code=400)
        with pytest.raises(RerankerError, match="ValidationError"):
            rerank(make(settings, client, []))
        stub.assert_no_pending_responses()


def test_a_malformed_response_is_a_reranker_error(settings, client) -> None:
    with Stubber(client) as stub:
        stub.add_response("invoke_endpoint", body([{"index": 9, "relevance_score": 0.5}]), expected_request())
        with pytest.raises(RerankerError, match="unexpected response"):
            rerank(make(settings, client, []))


def test_no_documents_make_no_call(settings, client) -> None:
    with Stubber(client) as stub:
        assert make(settings, client, []).rerank("q", [], 10, run_id="r", query_id="q", variant="v1") == []
        stub.assert_no_pending_responses()
