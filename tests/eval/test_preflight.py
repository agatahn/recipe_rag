"""Pre-flight (T049): checks that need no model call and name the item that failed."""

from __future__ import annotations

import boto3
import pytest
from botocore.stub import Stubber

from recipes_rag.config import get_settings
from recipes_rag.errors import DatabaseError, PreflightError
from recipes_rag.eval.runs.preflight import foundation_model_id, preflight, required_models

HAIKU = "anthropic.claude-haiku-4-5-20251001-v1:0"
TITAN = "amazon.titan-embed-text-v2:0"
IDENTITY = {"UserId": "u", "Account": "123456789012", "Arn": "arn:aws:iam::123456789012:user/x"}
AVAILABLE = {
    "modelId": HAIKU,
    "agreementAvailability": {"status": "AVAILABLE"},
    "authorizationStatus": "AUTHORIZED",
    "entitlementAvailability": "AVAILABLE",
    "regionAvailability": "AVAILABLE",
}


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return get_settings(env_file=None)


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    return (
        boto3.client("sts", region_name="eu-north-1"),
        boto3.client("bedrock", region_name="eu-north-1"),
    )


def ok_database() -> None:
    return None


def test_inference_profile_ids_are_mapped_to_the_foundation_model() -> None:
    assert foundation_model_id("eu.anthropic.claude-haiku-4-5-20251001-v1:0") == HAIKU
    assert foundation_model_id(TITAN) == TITAN


def test_required_models_follow_the_selected_variants(settings) -> None:
    assert required_models(settings, parser=True, answer=True, titan=True) == [HAIKU, TITAN]
    assert required_models(settings, parser=False, answer=True, titan=False) == [HAIKU]


def test_all_checks_pass(settings, clients) -> None:
    sts, bedrock = clients
    with Stubber(sts) as s, Stubber(bedrock) as b:
        s.add_response("get_caller_identity", IDENTITY)
        b.add_response("get_foundation_model_availability", AVAILABLE, {"modelId": HAIKU})
        b.add_response(
            "get_foundation_model_availability", {**AVAILABLE, "modelId": TITAN}, {"modelId": TITAN}
        )
        done = preflight(settings, [HAIKU, TITAN], sts=sts, bedrock=bedrock, database_ping=ok_database)
    assert done == ["AWS credentials", f"model {HAIKU}", f"model {TITAN}", "database"]


def test_bad_credentials_name_the_item_and_the_login(settings, clients) -> None:
    sts, bedrock = clients
    with Stubber(sts) as s:
        s.add_client_error("get_caller_identity", service_error_code="ExpiredToken", http_status_code=403)
        with pytest.raises(PreflightError, match=r"credentials.*aws login"):
            preflight(settings, [HAIKU], sts=sts, bedrock=bedrock, database_ping=ok_database)


def test_an_unavailable_model_names_the_model(settings, clients) -> None:
    sts, bedrock = clients
    unavailable = {**AVAILABLE, "agreementAvailability": {"status": "PENDING"}}
    with Stubber(sts) as s, Stubber(bedrock) as b:
        s.add_response("get_caller_identity", IDENTITY)
        b.add_response("get_foundation_model_availability", unavailable, {"modelId": HAIKU})
        with pytest.raises(PreflightError, match=HAIKU):
            preflight(settings, [HAIKU], sts=sts, bedrock=bedrock, database_ping=ok_database)


def test_a_database_failure_names_the_database(settings) -> None:
    def broken() -> None:
        raise DatabaseError("cannot connect")

    with pytest.raises(PreflightError, match="database"):
        preflight(settings, [], database_ping=broken)


def test_no_models_means_no_aws_call(settings) -> None:
    assert preflight(settings, [], database_ping=ok_database) == ["database"]
