"""Fake `torch` and `huggingface_hub` modules, so tests choose whether the local reranker check passes."""

from __future__ import annotations

import sys
import types

import pytest


def fake_reranker_env(monkeypatch: pytest.MonkeyPatch, *, usable: bool = True) -> None:
    """The model is cached at revision `abc`; `usable=False` takes the GPU away (the check fails)."""
    hub = types.ModuleType("huggingface_hub")
    hub.try_to_load_from_cache = lambda repo, name, **kwargs: f"/cache/m/snapshots/abc/{name}"  # pyright: ignore[reportAttributeAccessIssue]
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(  # pyright: ignore[reportAttributeAccessIssue]
        is_available=lambda: usable, get_device_name=lambda index=0: "Fake GPU"
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "torch", torch)
