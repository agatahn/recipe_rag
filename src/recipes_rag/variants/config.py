"""The effective configuration of a run and its fingerprint (data-model.md, FR-028).

The fingerprint is the SHA-256 of the canonical JSON of everything that can change a variant's
output: model ids and revisions, prompt versions and file hashes, search parameters and the
reranker's package and instance type. System code, so it does not import the evaluation side.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from recipes_rag.config import Settings
from recipes_rag.core.embeddings.local import cached_revision
from recipes_rag.core.embeddings.models import BGE, QWEN, TITAN
from recipes_rag.core.prompts import load_prompt

PROMPT_NAMES = ("answer",)  # the parser prompt joins this list with the V1 parser


@dataclass(frozen=True)
class VariantConfig:
    embeddings: dict[str, dict[str, str | None]]  # key -> model id and revision
    parser_model_id: str
    answer_model_id: str
    answer_max_tokens: int
    answer_directions_chars: int
    prompts: dict[str, dict[str, str | int]]  # name -> version and sha256
    rrf_k: int
    channel_depth: int
    fused_depth: int
    final_k: int
    reranker_backend: str
    reranker_model_package_arn: str | None
    reranker_instance_type: str

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def variant_config(settings: Settings) -> VariantConfig:
    prompts: dict[str, dict[str, str | int]] = {}
    for name in PROMPT_NAMES:
        prompt = load_prompt(name)
        prompts[name] = {"version": prompt.version, "sha256": prompt.sha256}
    embeddings: dict[str, dict[str, str | None]] = {
        BGE.key: {"model_id": BGE.model_id, "revision": cached_revision(BGE.model_id)},
        QWEN.key: {"model_id": QWEN.model_id, "revision": cached_revision(QWEN.model_id)},
        TITAN.key: {"model_id": settings.titan_model_id, "revision": None},
    }
    return VariantConfig(
        embeddings=embeddings,
        parser_model_id=settings.parser_model_id,
        answer_model_id=settings.answer_model_id,
        answer_max_tokens=settings.answer_max_tokens,
        answer_directions_chars=settings.answer_directions_chars,
        prompts=prompts,
        rrf_k=settings.rrf_k,
        channel_depth=settings.channel_depth,
        fused_depth=settings.fused_depth,
        final_k=settings.final_k,
        reranker_backend=settings.reranker_backend,
        reranker_model_package_arn=settings.reranker_model_package_arn,
        reranker_instance_type=settings.reranker_instance_type,
    )


def config_fingerprint(config: VariantConfig) -> str:
    return hashlib.sha256(config.canonical_json().encode("utf-8")).hexdigest()


def config_as_dict(config: VariantConfig) -> dict[str, Any]:
    return json.loads(config.canonical_json())
