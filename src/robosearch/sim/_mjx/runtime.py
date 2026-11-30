"""Lazy, typed-as-``Any`` access to ``jax`` and ``mujoco.mjx`` (ADR-0018).

The only module of the project that imports them, and only when a function here is called, so a
reference run never loads JAX. float32 only: the backend refuses a process with
``jax_enable_x64`` on instead of silently computing (and recording) something else.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from robosearch.schemas.errors import UnsupportedPhysicsError
from robosearch.sim import import_mujoco

__all__ = ["PRECISION", "MjxRuntime", "configure_compilation_cache", "engine_identity", "load"]

PRECISION: Final[Literal["float32"]] = "float32"

_MISSING: Final[str] = (
    "the 'mjx' physics backend needs the mjx extra (uv sync --extra mjx): jax and mujoco-mjx"
)


@dataclass(frozen=True)
class MjxRuntime:
    """The imported modules and the process-wide jitted kernels."""

    jax: Any
    jnp: Any
    mjx: Any
    mjx_types: Any
    collision_driver: Any
    step: Callable[[Any, Any], Any]  # jit(mjx.step)
    forward: Callable[[Any, Any], Any]  # jit(mjx.forward)


@functools.cache
def load() -> MjxRuntime:
    """Import the MJX stack once per process; the kernels are compiled once per model shape.

    Raises:
        ImportError: the ``mjx`` extra is not installed.
    """
    import_mujoco()  # MUJOCO_GL is configured before anything imports mujoco
    try:
        jax: Any = importlib.import_module("jax")
        jnp: Any = importlib.import_module("jax.numpy")
        mjx: Any = importlib.import_module("mujoco.mjx")
        types: Any = importlib.import_module("mujoco.mjx._src.types")
        collision_driver: Any = importlib.import_module("mujoco.mjx._src.collision_driver")
    except ModuleNotFoundError as exc:
        raise ImportError(f"{_MISSING} ({exc.name} is missing)") from exc
    return MjxRuntime(
        jax=jax,
        jnp=jnp,
        mjx=mjx,
        mjx_types=types,
        collision_driver=collision_driver,
        step=jax.jit(mjx.step),
        forward=jax.jit(mjx.forward),
    )


def _device(jax: Any) -> Literal["cpu", "cuda"]:
    backend = str(jax.default_backend())
    if backend == "cpu":
        return "cpu"
    version = str(jax.devices()[0].client.platform_version).lower()
    if backend == "gpu" and "cuda" in version:
        return "cuda"
    raise UnsupportedPhysicsError(
        "the mjx backend runs on CPU or CUDA only",
        [f"option: JAX default backend is {backend!r}; set JAX_PLATFORMS=cpu"],
    )


def engine_identity() -> dict[str, str]:
    """``engine_version``, ``device`` and ``precision`` of MJX episodes made by this process.

    Raises:
        ImportError: the ``mjx`` extra is not installed.
        UnsupportedPhysicsError: another JAX device, or ``jax_enable_x64`` is on.
    """
    jax = load().jax
    if bool(jax.config.jax_enable_x64):
        raise UnsupportedPhysicsError(
            "the mjx backend is verified in float32 only",
            ["option: jax_enable_x64 is on (unset JAX_ENABLE_X64)"],
        )
    mjx_version = importlib.metadata.version("mujoco-mjx")
    return {
        "engine_version": f"mujoco-mjx {mjx_version} / jax {jax.__version__}",
        "device": _device(jax),
        "precision": PRECISION,
    }


def configure_compilation_cache(directory: Path) -> None:
    """Point JAX's persistent XLA cache at ``directory`` unless one is already configured.

    Called before the first kernel is compiled. JAX decides once per process whether a cache
    exists (possibly before this call, for a trivial compilation), so the decision is reset.
    """
    jax = load().jax
    if jax.config.jax_compilation_cache_dir:
        return
    cache: Any = importlib.import_module("jax.experimental.compilation_cache.compilation_cache")
    jax.config.update("jax_compilation_cache_dir", str(directory))
    cache.reset_cache()
