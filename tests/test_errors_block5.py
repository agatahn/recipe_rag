"""Block 5 exceptions (T001): one hierarchy under RecipesRagError, reranker errors nested."""

from __future__ import annotations

import pytest

from recipes_rag import errors

NEW_ERRORS = (
    "ParserError",
    "ModelCallError",
    "RerankerError",
    "RerankerUnavailableError",
    "VariantConfigError",
    "PreflightError",
    "CredentialsExpiredError",
)


@pytest.mark.parametrize("name", NEW_ERRORS)
def test_new_errors_derive_from_the_project_base(name: str) -> None:
    error_type = getattr(errors, name)
    assert issubclass(error_type, errors.RecipesRagError)


def test_unavailable_reranker_is_a_reranker_error() -> None:
    assert issubclass(errors.RerankerUnavailableError, errors.RerankerError)


def test_errors_keep_their_message() -> None:
    with pytest.raises(errors.PreflightError, match="titan"):
        raise errors.PreflightError("model availability: titan is NOT_AVAILABLE")
