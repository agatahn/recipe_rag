"""AWS clients and call retries for the system (research R1, FR-005).

Every client is created in the project Region from `Settings.aws_region` (validated to be
eu-north-1), with explicit timeouts and botocore's adaptive client-side rate limiting. On top of
that, `call_with_retries` retries transient failures (throttling, timeouts, 5xx, dropped
connections) with jittered exponential backoff, at most `MAX_ATTEMPTS` attempts with waits capped
at `BACKOFF_CAP_S`. Everything else is classified once:

- access errors (no model agreement, missing use-case form) become `ConfigError`: a run cannot
  succeed until the author fixes the account (DP-025);
- an expired or invalid login becomes `CredentialsExpiredError`: the run stops and can be resumed
  after `aws login` (FR-023a);
- any other failure, and transient failures after the last attempt, become `ModelCallError`, which
  fails only the query at hand.

The eval-side judge has its own client (`eval/judges/bedrock.py`); system code must not import it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, TypeVar

from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    CredentialRetrievalError,
    HTTPClientError,
    NoCredentialsError,
    ProfileNotFound,
    TokenRetrievalError,
)
from botocore.exceptions import ConnectionError as BotocoreConnectionError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_random_exponential
from tenacity.wait import wait_base

from recipes_rag.config import Settings
from recipes_rag.errors import ConfigError, CredentialsExpiredError, ModelCallError

CONNECT_TIMEOUT_S = 5
DEFAULT_READ_TIMEOUT_S = 60
SDK_RETRIES = {"mode": "adaptive", "max_attempts": 3}
MAX_ATTEMPTS = 5
BACKOFF_CAP_S = 30
MILLION = Decimal(1_000_000)

RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "ModelNotReadyException",
        "InternalServerException",
        "InternalFailure",
        "ServiceUnavailable",  # SageMaker runtime
    }
)
# the account cannot use the model yet: no agreement, or the Anthropic use-case form is missing
ACCESS_CODES = frozenset({"AccessDeniedException", "ResourceNotFoundException"})
EXPIRED_CODES = frozenset(
    {"ExpiredTokenException", "ExpiredToken", "UnrecognizedClientException", "InvalidClientTokenId"}
)
NETWORK_ERRORS = (HTTPClientError, BotocoreConnectionError)
CREDENTIAL_ERRORS = (TokenRetrievalError, CredentialRetrievalError, NoCredentialsError)
SIGN_IN_HINT = "sign in again with `aws login` and resume the run"

T = TypeVar("T")

log = logging.getLogger(__name__)


class _TransientError(Exception):
    """A failure worth retrying; carries the reason reported if the retries run out."""


@dataclass(frozen=True)
class CallOutcome[T]:
    value: T
    retries: int  # attempts after the first one, for the trace's retried-call count (FR-032)


def make_session(settings: Settings) -> Any:
    """A boto3 session for the configured profile in the project Region; credentials must resolve."""
    import boto3

    try:
        session = boto3.Session(profile_name=settings.aws_profile, region_name=settings.aws_region)
    except ProfileNotFound as exc:
        raise ConfigError(f"AWS profile {settings.aws_profile!r} not found: {exc}") from exc
    if session.get_credentials() is None:
        raise ConfigError("no AWS credentials found: sign in with `aws login` (profile from AWS_PROFILE)")
    return session


def make_client(
    settings: Settings,
    service: str,
    *,
    read_timeout_s: int = DEFAULT_READ_TIMEOUT_S,
    session: Any | None = None,
    max_pool_connections: int = 10,
) -> Any:
    """A client for `service` in the project Region with explicit timeouts and adaptive retries."""
    config = Config(
        connect_timeout=CONNECT_TIMEOUT_S,
        read_timeout=read_timeout_s,
        retries=SDK_RETRIES,  # pyright: ignore[reportArgumentType]
        max_pool_connections=max_pool_connections,
    )
    return (session or make_session(settings)).client(service, region_name=settings.aws_region, config=config)


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def _error_text(exc: ClientError) -> str:
    error = exc.response.get("Error", {})
    return f"{error.get('Code', 'ClientError')}: {error.get('Message', '')}".rstrip(": ")


def _classified[T](fn: Callable[[], T], what: str) -> Callable[[], T]:
    def attempt() -> T:
        try:
            return fn()
        except ClientError as exc:
            code = _error_code(exc)
            if code in RETRYABLE_CODES:
                raise _TransientError(_error_text(exc)) from exc
            if code in ACCESS_CODES:
                raise ConfigError(
                    f"{what}: the account cannot use this model in the project Region "
                    f"({_error_text(exc)}); for Anthropic models submit the use-case form in the "
                    "Bedrock console and wait up to 15 minutes (DP-025)"
                ) from exc
            if code in EXPIRED_CODES:
                raise CredentialsExpiredError(f"{what}: {_error_text(exc)}; {SIGN_IN_HINT}") from exc
            raise ModelCallError(f"{what}: {_error_text(exc)}") from exc
        except NETWORK_ERRORS as exc:
            raise _TransientError(f"{type(exc).__name__}: {exc}") from exc
        except CREDENTIAL_ERRORS as exc:
            raise CredentialsExpiredError(f"{what}: {exc}; {SIGN_IN_HINT}") from exc

    return attempt


def call_with_retries[T](
    fn: Callable[[], T],
    *,
    what: str,
    wait: wait_base | None = None,
    attempts: int = MAX_ATTEMPTS,
) -> CallOutcome[T]:
    """Run `fn`, retrying transient failures; returns the value and how many retries it took."""
    retrying = Retrying(
        retry=retry_if_exception_type(_TransientError),
        wait=wait or wait_random_exponential(multiplier=0.5, max=BACKOFF_CAP_S),
        stop=stop_after_attempt(attempts),
        reraise=True,
    )
    try:
        value = retrying(_classified(fn, what))
    except _TransientError as exc:
        raise ModelCallError(f"{what}: {exc} (after {attempts} attempts)") from exc
    attempt_number = int(retrying.statistics.get("attempt_number", 1))
    if attempt_number > 1:
        log.info("%s succeeded after %s attempts", what, attempt_number)
    return CallOutcome(value=value, retries=attempt_number - 1)


def llm_cost_usd(settings: Settings, tokens_in: int, tokens_out: int) -> Decimal:
    """Cost of one Claude call from the configured per-million-token prices, rounded to 1e-6 USD."""
    cost = (
        Decimal(tokens_in) * Decimal(str(settings.llm_price_in_per_m_usd))
        + Decimal(tokens_out) * Decimal(str(settings.llm_price_out_per_m_usd))
    ) / MILLION
    return cost.quantize(Decimal("0.000001"))
