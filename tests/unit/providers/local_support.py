"""Shared helpers of the local-provider tests (configs, fake model-SDK modules, cache probes)."""

from __future__ import annotations

import sys
import types
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import pytest

from robosearch.settings import ProviderTaskConfig, Tier

SHA = "0123456789abcdef0123456789abcdef01234567"


def local_cfg(
    provider: str,
    model: str = "org/model",
    *,
    revision: str | None = SHA,
    dims: int | None = None,
    extra: dict[str, Any] | None = None,
) -> ProviderTaskConfig:
    return ProviderTaskConfig(
        tier=Tier.LOCAL,
        provider=provider,
        model=model,
        revision=revision,
        dims=dims,
        extra=extra or {},
    )


def install_fake_module(
    monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object
) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def no_context() -> AbstractContextManager[None]:
    return nullcontext()


def patch_resolver(monkeypatch: pytest.MonkeyPatch, module: types.ModuleType | Any) -> None:
    """Replace ``resolve_local_snapshot`` of a provider module by ``/snap/<model>`` (no cache)."""

    def resolve(model: str, revision: str | None, *, allow_download: bool = False) -> str:
        del revision, allow_download
        return f"/snap/{model}"

    monkeypatch.setattr(module, "resolve_local_snapshot", resolve)


def cached_snapshot(model: str, revision: str | None) -> str | None:
    """Local snapshot dir of ``model@revision`` or ``None`` (the real-model tests skip then)."""
    from huggingface_hub import try_to_load_from_cache

    found: object = try_to_load_from_cache(repo_id=model, filename="config.json", revision=revision)
    if isinstance(found, str):
        from pathlib import Path

        return str(Path(found).parent)
    return None


def require_cached(model: str, revision: str | None) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        cached_snapshot(model, revision) is None,
        reason=f"{model}@{revision} is not in the local Hugging Face cache",
    )
