"""Exception hierarchy: entry points catch `RecipesRagError` and let anything else surface as a bug."""

from typing import Literal


class RecipesRagError(Exception):
    """Base class for expected, user-facing failures."""


class DownloadError(RecipesRagError):
    """The dataset could not be downloaded or the download is incomplete."""


class DatasetFormatError(RecipesRagError):
    """Input data does not match the expected RecipeNLG layout."""


class DictionaryError(RecipesRagError):
    """The ingredient dictionary file is missing, unreadable or violates a validation rule."""


class ConfigError(RecipesRagError):
    """A setting is missing or invalid, or no AWS credentials resolve for a job that needs them."""


class IndexLoadError(RecipesRagError):
    """The sample and the tags cannot be loaded together (id mismatch, duplicate ids, blank title)."""


class DatabaseError(RecipesRagError):
    """The database is unreachable or the schema cannot be applied."""


class EmbeddingError(RecipesRagError):
    """An embedding model cannot be loaded or fails systemically (every recipe of a chunk)."""


class TopicListError(RecipesRagError):
    """The topic list is missing or violates a validation rule."""


class EvalInputError(RecipesRagError):
    """An evaluation sheet or file is invalid, or the sample and the database disagree on ids."""


class ResultError(RecipesRagError):
    """A variant output violates the contract, or a result for (run, query, variant) already exists."""


class JudgeConfigError(RecipesRagError):
    """A judge model or backend is unavailable or misconfigured (missing package, sign-in, access)."""


class UsageLimitError(RecipesRagError):
    """The judging backend reports a usage or rate limit; the run stops and can be resumed."""


class ContextLeakError(RecipesRagError):
    """A judging call carried more input tokens than the judge prompt explains (FR-022a)."""


class JudgeCallError(RecipesRagError):
    """A judging call failed. With a `reason` (`timeout`, `throttled`) it kept failing after the allowed
    retries and is recorded as a retryable failure; without one it is unexpected and stops the run."""

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


class FreezeError(RecipesRagError):
    """An input of the frozen evaluation set changed after the freeze, or a freeze is not allowed."""


class ParserError(RecipesRagError):
    """The query parser's reply is invalid after the allowed retry; the query fails for that variant."""


class ModelCallError(RecipesRagError):
    """A model call failed permanently or kept failing after the allowed retries; the query fails."""


class RerankerError(RecipesRagError):
    """A rerank call failed after the allowed retries."""


RerankerUnavailableReason = Literal[
    "not_cached", "revision_mismatch", "no_device", "not_installed", "load_failed"
]


class RerankerUnavailableError(RerankerError):
    """The reranker cannot be used: it is not configured, not ready, or it failed or timed out.

    `reason` (when known) says which: `not_cached`, `revision_mismatch`, `no_device`, `not_installed`
    or `load_failed`; callers branch on it instead of reading the message."""

    def __init__(self, message: str, *, reason: RerankerUnavailableReason | None = None) -> None:
        super().__init__(message)
        self.reason: RerankerUnavailableReason | None = reason


class VariantConfigError(RecipesRagError):
    """The test-run gate failed or the variant freeze record does not match the configuration."""


class PreflightError(RecipesRagError):
    """A pre-flight item failed before a run (credentials, model availability, database); names it."""


class CredentialsExpiredError(RecipesRagError):
    """The AWS login expired during a run; the run stops cleanly and can be resumed (FR-023a)."""


class EmptyRankingTextError(RecipesRagError):
    """The ranking text is empty once hard constraints are stripped: a dish description is needed."""
