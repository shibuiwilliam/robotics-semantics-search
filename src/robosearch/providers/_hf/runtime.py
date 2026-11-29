"""Lazy, typed access to torch for the Hugging Face providers (private).

Torch/transformers are imported through ``importlib`` and returned as ``Any`` so pyright strict
stays meaningful on our own code while the (partially typed) SDKs stay confined here. Nothing in
this module imports torch at import time.
"""

from __future__ import annotations

import gc
import importlib
from typing import Any

from robosearch.providers.device import configure_torch_env, resolve_device
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import DeviceChoice

__all__ = ["clear_device_cache", "import_module", "import_torch", "resolve_torch_device"]


def import_module(name: str) -> Any:
    """Import an optional heavy module; a missing one is a clear ``ProviderUnavailableError``."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ProviderUnavailableError(
            f"module {name!r} is required by this provider but is not installed "
            "(install the `ml-local` extra: `uv sync --extra ml-local`)"
        ) from exc


def import_torch() -> Any:
    """Import torch after enabling the MPS CPU fallback (must precede the first torch import)."""
    configure_torch_env()
    return import_module("torch")


def resolve_torch_device(choice: DeviceChoice) -> str:
    configure_torch_env()
    return resolve_device(choice)


def clear_device_cache(device: str) -> None:
    """Free cached accelerator memory after a model was dropped (best effort)."""
    gc.collect()
    torch: Any = import_torch()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
