"""ML device resolution (CLAUDE.md sections 2.3, 4.5): ``mps`` / ``cuda`` / ``cpu``.

Importing this module has no side effects and never imports torch; torch is imported lazily
inside :func:`resolve_device`. Environment tweaks live in :func:`configure_torch_env`, which
callers invoke explicitly (before the first torch import that matters).
"""

from __future__ import annotations

import os

from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import DeviceChoice

__all__ = ["configure_torch_env", "resolve_device"]


def configure_torch_env() -> None:
    """Enable the MPS CPU-fallback for unsupported ops; never overrides a value already set."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def resolve_device(choice: DeviceChoice) -> str:
    """Resolve ``choice`` to ``"mps"``, ``"cuda"`` or ``"cpu"``.

    ``auto`` picks cuda > mps > cpu among what is available (cpu when torch is not installed).
    ``cpu`` never imports torch. An explicit ``mps``/``cuda`` that is unavailable (or torch
    missing) raises :class:`ProviderUnavailableError` instead of silently degrading.
    """
    choice = DeviceChoice(choice)
    if choice is DeviceChoice.CPU:
        return "cpu"
    try:
        import torch  # lazy: heavy and optional (CLAUDE.md section 2.3)
    except (ImportError, OSError):
        if choice is DeviceChoice.AUTO:
            return "cpu"
        raise ProviderUnavailableError(
            f"device {choice.value!r} requested but torch is not installed"
        ) from None
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(torch.backends.mps.is_available())
    if choice is DeviceChoice.AUTO:
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if choice is DeviceChoice.CUDA and not cuda_ok:
        raise ProviderUnavailableError("device 'cuda' requested but CUDA is not available")
    if choice is DeviceChoice.MPS and not mps_ok:
        raise ProviderUnavailableError("device 'mps' requested but MPS is not available")
    return choice.value
