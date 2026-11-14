"""The eight fixed variants (FR-025, data-model.md).

A variant is not code: it is a selection of switches that `core.pipeline.run_query` reads. V0 embeds
the raw query and ranks by cosine; V1 parses, filters, ranks with both channels and reranks; each
control variant switches off or replaces exactly one V1 step, so its difference to V1 isolates that
step. Every V1 variant uses the Titan embeddings, so G1 compares pipelines on the same embedding.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from recipes_rag.core.embeddings.models import BGE, QWEN, TITAN, EmbeddingModel

Family = Literal["v0", "v1"]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    family: Family
    embedding: EmbeddingModel
    parse: bool  # the LLM parser runs (False for V0 and for v1_oracle, which gets an override)
    filter: bool  # hard constraints in the search's WHERE clause
    fts: bool  # the full-text channel takes part in the fusion
    rerank: bool  # the reranker orders the fused candidates
    needs_override: bool  # ideal constraints are passed in by the evaluation runner (v1_oracle)

    def __post_init__(self) -> None:
        if self.family == "v0" and (
            self.parse or self.filter or self.fts or self.rerank or self.needs_override
        ):
            raise ValueError(f"{self.name}: a V0 variant has no parser, filter, full text or reranker")
        if self.family == "v1" and self.needs_override == self.parse:
            raise ValueError(f"{self.name}: a V1 variant needs either the parser or an override, not both")

    @property
    def requires_reranker(self) -> bool:
        return self.rerank


def _v0(name: str, embedding: EmbeddingModel) -> VariantSpec:
    return VariantSpec(
        name, "v0", embedding, parse=False, filter=False, fts=False, rerank=False, needs_override=False
    )


def _v1(
    name: str, *, parse: bool = True, filter: bool = True, fts: bool = True, rerank: bool = True
) -> VariantSpec:
    return VariantSpec(
        name, "v1", TITAN, parse=parse, filter=filter, fts=fts, rerank=rerank, needs_override=not parse
    )


VARIANTS: Mapping[str, VariantSpec] = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            _v0("v0_bge", BGE),
            _v0("v0_titan", TITAN),
            _v0("v0_qwen", QWEN),
            _v1("v1"),
            _v1("v1_no_rerank", rerank=False),
            _v1("v1_no_fts", fts=False),
            _v1("v1_no_filter", filter=False),
            _v1("v1_oracle", parse=False),
        )
    }
)
