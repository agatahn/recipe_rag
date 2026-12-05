"""The effective configuration of a run and its fingerprint (data-model.md, FR-028).

The fingerprint is the SHA-256 of the canonical JSON of everything that can change a variant's
output: model ids and revisions, prompt versions and file hashes, search parameters and the
reranker's model, revision, device, dtype, length, batch size and instruction.
System code, so it does not import the evaluation side.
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
from recipes_rag.variants.registry import VariantSpec

PROMPT_NAMES = ("answer", "parser")
INSTRUCTION_MODELS = frozenset({"Qwen/Qwen3-Reranker-0.6B"})  # rerankers that take an instruction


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
    reranker_model_id: str
    reranker_revision: str | None
    reranker_device: str
    reranker_dtype: str
    reranker_max_length: int
    reranker_batch_size: int
    reranker_instruction: dict[str, str | int] | None  # version and sha256, only for INSTRUCTION_MODELS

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
    instruction: dict[str, str | int] | None = None
    if settings.reranker_model_id in INSTRUCTION_MODELS:
        rerank_prompt = load_prompt("rerank_instruction")
        instruction = {"version": rerank_prompt.version, "sha256": rerank_prompt.sha256}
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
        reranker_model_id=settings.reranker_model_id,
        reranker_revision=settings.reranker_revision or cached_revision(settings.reranker_model_id),
        reranker_device=settings.reranker_device,
        reranker_dtype=settings.reranker_dtype,
        reranker_max_length=settings.reranker_max_length,
        reranker_batch_size=settings.reranker_batch_size,
        reranker_instruction=instruction,
    )


def config_fingerprint(config: VariantConfig) -> str:
    return hashlib.sha256(config.canonical_json().encode("utf-8")).hexdigest()


def variant_config_part(config: VariantConfig, spec: VariantSpec) -> dict[str, Any]:
    """The part of the configuration that can change what this variant returns.

    V0 reads one embedding, the answer model and prompt and the final k. A V1 variant adds the fusion
    constants, and the parser model and prompt only when it parses (the oracle does not). The reranker
    settings count only for a variant that reranks.
    """
    part: dict[str, Any] = {
        "variant": spec.name,
        "embedding": config.embeddings[spec.embedding.key],
        "answer_model_id": config.answer_model_id,
        "answer_max_tokens": config.answer_max_tokens,
        "answer_directions_chars": config.answer_directions_chars,
        "answer_prompt": config.prompts["answer"],
        "final_k": config.final_k,
    }
    if spec.family == "v1":
        part.update(rrf_k=config.rrf_k, channel_depth=config.channel_depth, fused_depth=config.fused_depth)
    if spec.parse:
        part.update(parser_model_id=config.parser_model_id, parser_prompt=config.prompts["parser"])
    if spec.rerank:
        part.update(
            reranker_backend=config.reranker_backend,
            reranker_model_id=config.reranker_model_id,
            reranker_revision=config.reranker_revision,
            reranker_device=config.reranker_device,
            reranker_dtype=config.reranker_dtype,
            reranker_max_length=config.reranker_max_length,
            reranker_batch_size=config.reranker_batch_size,
            reranker_instruction=config.reranker_instruction,
        )
    return part


def variant_fingerprint(config: VariantConfig, spec: VariantSpec) -> str:
    """SHA-256 of the canonical JSON of `variant_config_part`: a dev run of a variant stays valid while
    only settings the variant never reads change (DP-027)."""
    canonical = json.dumps(variant_config_part(config, spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def config_as_dict(config: VariantConfig) -> dict[str, Any]:
    return json.loads(config.canonical_json())
