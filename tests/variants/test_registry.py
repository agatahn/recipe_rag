"""The eight variants as switch sets over one pipeline (T012, constitution IV, FR-025)."""

from __future__ import annotations

import pytest

from recipes_rag.core.embeddings.models import BGE, QWEN, TITAN
from recipes_rag.variants.registry import VARIANTS, VariantSpec

NAMES = ("v0_bge", "v0_titan", "v0_qwen", "v1", "v1_no_rerank", "v1_no_fts", "v1_no_filter", "v1_oracle")

# name: (family, embedding, parse, filter, fts, rerank, needs_override)  -- data-model.md
TABLE = {
    "v0_bge": ("v0", BGE, False, False, False, False, False),
    "v0_titan": ("v0", TITAN, False, False, False, False, False),
    "v0_qwen": ("v0", QWEN, False, False, False, False, False),
    "v1": ("v1", TITAN, True, True, True, True, False),
    "v1_no_rerank": ("v1", TITAN, True, True, True, False, False),
    "v1_no_fts": ("v1", TITAN, True, True, False, True, False),
    "v1_no_filter": ("v1", TITAN, True, False, True, True, False),
    "v1_oracle": ("v1", TITAN, False, True, True, True, True),
}


def test_exactly_the_eight_fixed_names() -> None:
    assert tuple(VARIANTS) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_switches_match_the_data_model(name: str) -> None:
    spec = VARIANTS[name]
    assert spec.name == name
    assert (
        spec.family,
        spec.embedding,
        spec.parse,
        spec.filter,
        spec.fts,
        spec.rerank,
        spec.needs_override,
    ) == TABLE[name]


@pytest.mark.parametrize("name", NAMES)
def test_override_iff_v1_without_parser(name: str) -> None:
    spec = VARIANTS[name]
    assert spec.needs_override == (spec.family == "v1" and not spec.parse)
    assert spec.requires_reranker == spec.rerank


def test_every_v1_variant_uses_titan() -> None:
    """G1 compares pipelines on the same embedding (FR-017)."""
    assert all(spec.embedding is TITAN for spec in VARIANTS.values() if spec.family == "v1")


def test_registry_is_read_only() -> None:
    with pytest.raises(TypeError):
        VARIANTS["v2"] = VARIANTS["v1"]  # pyright: ignore[reportIndexIssue]


def test_inconsistent_specs_are_rejected() -> None:
    with pytest.raises(ValueError, match="V0"):
        VariantSpec(
            "v0_bad", "v0", BGE, parse=True, filter=False, fts=False, rerank=False, needs_override=False
        )
    with pytest.raises(ValueError, match="override"):
        VariantSpec(
            "v1_bad", "v1", TITAN, parse=False, filter=True, fts=True, rerank=True, needs_override=False
        )
