from __future__ import annotations

import pytest

from recipes_rag.dictionary import Dictionary, load_dictionary


@pytest.fixture(scope="session")
def dictionary() -> Dictionary:
    """Same session fixture as tests/core/conftest.py (conftest modules are not importable as packages)."""
    return load_dictionary()
