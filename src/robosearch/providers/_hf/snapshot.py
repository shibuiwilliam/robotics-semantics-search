"""Resolve a pinned Hugging Face model to a local snapshot directory WITHOUT touching the network.

Invariants 11-13: local providers are offline by default. ``resolve_local_snapshot`` looks the
``model@revision`` up in the local cache (``local_files_only=True``) and raises a
``ProviderUnavailableError`` naming the missing model and revision when it is absent, instead of
letting a library attempt a download. ``allow_download=True`` (config ``extra.allow_download``)
is an explicit opt-in used by nobody in the default configs.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from robosearch.schemas.errors import ProviderUnavailableError

__all__ = ["resolve_local_snapshot"]


def resolve_local_snapshot(
    model: str, revision: str | None, *, allow_download: bool = False
) -> str:
    """Local directory holding ``model`` at ``revision`` (``None`` = the cached ``main`` ref).

    An existing directory ``model`` (a locally trained checkpoint) is returned as-is.
    """
    if Path(model).is_dir():
        return str(Path(model))
    hub: Any = importlib.import_module("huggingface_hub")
    cached: object = hub.try_to_load_from_cache(
        repo_id=model, filename="config.json", revision=revision
    )
    if isinstance(cached, str):
        # every model repo has config.json; its parent is the snapshot directory of ``revision``.
        # (``snapshot_download(local_files_only=True)`` would reject partially cached repos.)
        return str(Path(cached).parent)
    if not allow_download:
        pin = f"{model}@{revision}" if revision else model
        raise ProviderUnavailableError(
            f"model {pin} is not in the local Hugging Face cache and downloads are disabled "
            "(offline-first, CLAUDE.md 2.2/inv. 13); download it explicitly "
            "(`huggingface-cli download`) with the pinned revision, or set extra.allow_download"
        )
    try:
        path: object = hub.snapshot_download(repo_id=model, revision=revision)
    except Exception as exc:  # network / auth / revision errors
        pin = f"{model}@{revision}" if revision else model
        raise ProviderUnavailableError(f"download of {pin} failed: {exc}") from exc
    if not isinstance(path, str):
        raise ProviderUnavailableError(f"unexpected snapshot path {path!r} for {model}")
    return path
