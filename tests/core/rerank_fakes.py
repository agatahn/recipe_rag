"""Fakes for the local reranker tests: a CrossEncoder factory, and fake torch / huggingface_hub modules."""

from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest


class FakeTokenizer:
    """One token per word; accepts a string or a list of strings, like a Hugging Face tokenizer."""

    def __call__(self, texts: str | list[str], **kwargs: Any) -> dict[str, Any]:
        if isinstance(texts, str):
            return {"input_ids": [0] * len(texts.split())}
        return {"input_ids": [[0] * len(t.split()) for t in texts]}


class FakeCrossEncoder:
    """Scores a pair from a text -> score table (default: -len(doc), so shorter docs rank higher)."""

    def __init__(self, scores: dict[str, float] | None = None, fail: Exception | None = None) -> None:
        self.scores = scores or {}
        self.fail = fail
        self.tokenizer = FakeTokenizer()
        self.factory_calls: list[tuple[str, dict[str, Any]]] = []
        self.pairs: list[tuple[str, str]] = []
        self.prompts: list[str | None] = []
        self.delay_s = 0.0
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def factory(self, model_id: str, **kwargs: Any) -> FakeCrossEncoder:
        self.factory_calls.append((model_id, kwargs))
        return self

    def predict(self, inputs: Sequence[tuple[str, str]], **kwargs: Any) -> np.ndarray:
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            if self.fail is not None:
                raise self.fail
            self.pairs.extend((q, d) for q, d in inputs)
            self.prompts.append(kwargs.get("prompt"))
            return np.array([self.scores.get(d, -float(len(d))) for _, d in inputs], dtype=np.float32)
        finally:
            with self._guard:
                self.active -= 1


def fake_hub(monkeypatch: pytest.MonkeyPatch, revision: str | None) -> types.ModuleType:
    """A `huggingface_hub` whose cache holds `revision` (None: not cached) and that cannot download."""
    hub = types.ModuleType("huggingface_hub")

    def try_to_load_from_cache(repo_id: str, filename: str, **kwargs: Any) -> str | None:
        if revision is None:
            return None
        return f"/cache/models--x/snapshots/{revision}/{filename}"

    def download(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("the pre-flight check must never download")

    hub.try_to_load_from_cache = try_to_load_from_cache  # pyright: ignore[reportAttributeAccessIssue]
    hub.snapshot_download = download  # pyright: ignore[reportAttributeAccessIssue]
    hub.hf_hub_download = download  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return hub


def fake_torch(monkeypatch: pytest.MonkeyPatch, *, cuda: bool) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(  # pyright: ignore[reportAttributeAccessIssue]
        is_available=lambda: cuda,
        get_device_name=lambda index=0: "Fake GPU",
    )
    torch.float16 = "float16"  # pyright: ignore[reportAttributeAccessIssue]
    torch.float32 = "float32"  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch
