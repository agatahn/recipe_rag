"""Checks before a run makes any paid call (FR-023a): credentials, model availability, database."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from recipes_rag.config import Settings
from recipes_rag.errors import ConfigError, PreflightError, RecipesRagError

log = logging.getLogger(__name__)

LOGIN_HINT = "sign in with `aws login`"


def foundation_model_id(model_id: str) -> str:
    """The foundation model behind an inference profile id (`eu.anthropic.x` -> `anthropic.x`)."""
    head, _, rest = model_id.partition(".")
    return rest if head in {"eu", "us", "apac", "global"} and rest else model_id


def required_models(settings: Settings, *, parser: bool, answer: bool, titan: bool) -> list[str]:
    models: list[str] = []
    if parser:
        models.append(settings.parser_model_id)
    if answer:
        models.append(settings.answer_model_id)
    if titan:
        models.append(settings.titan_model_id)
    return list(dict.fromkeys(foundation_model_id(m) for m in models))


def _check_identity(sts: Any) -> None:
    try:
        sts.get_caller_identity()
    except (ClientError, BotoCoreError) as exc:
        raise PreflightError(f"pre-flight: AWS credentials do not work ({exc}); {LOGIN_HINT}") from exc


def _check_model(bedrock: Any, model_id: str) -> None:
    try:
        response = bedrock.get_foundation_model_availability(modelId=model_id)
    except (ClientError, BotoCoreError) as exc:
        raise PreflightError(f"pre-flight: availability of {model_id} cannot be read ({exc})") from exc
    problems = [
        f"{field}={value}"
        for field, value in (
            ("agreement", response.get("agreementAvailability", {}).get("status")),
            ("authorization", response.get("authorizationStatus")),
            ("region", response.get("regionAvailability")),
        )
        if value not in {"AVAILABLE", "AUTHORIZED"}
    ]
    if problems:
        raise PreflightError(
            f"pre-flight: model {model_id} is not available in the project Region ({', '.join(problems)}); "
            "for Anthropic models submit the use-case form in the Bedrock console (DP-025)"
        )


def _check_database(ping: Callable[[], None]) -> None:
    try:
        ping()
    except RecipesRagError as exc:
        raise PreflightError(f"pre-flight: the database does not answer: {exc}") from exc
    except Exception as exc:  # a driver error of any kind means the database is not usable
        raise PreflightError(f"pre-flight: the database does not answer: {exc}") from exc


def preflight(
    settings: Settings,
    models: Sequence[str],
    *,
    sts: Any | None = None,
    bedrock: Any | None = None,
    database_ping: Callable[[], None] | None = None,
) -> list[str]:
    """Run every check; raises `PreflightError` naming the first item that fails. No model is invoked."""
    done: list[str] = []
    if models:
        from recipes_rag.core.bedrock import make_client, make_session

        try:
            session = make_session(settings) if sts is None or bedrock is None else None
        except ConfigError as exc:
            raise PreflightError(f"pre-flight: {exc}") from exc
        sts = sts or make_client(settings, "sts", session=session)
        bedrock = bedrock or make_client(settings, "bedrock", session=session)
        _check_identity(sts)
        done.append("AWS credentials")
        for model in models:
            _check_model(bedrock, model)
            done.append(f"model {model}")
    ping = database_ping or _default_ping(settings)
    _check_database(ping)
    done.append("database")
    log.info("pre-flight passed: %s", "; ".join(done))
    return done


def _default_ping(settings: Settings) -> Callable[[], None]:
    def ping() -> None:
        from recipes_rag.db import connect

        with connect(settings) as conn:
            conn.execute("SELECT 1")

    return ping
