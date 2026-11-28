"""L2 infrastructure: MJCF builder, sampler, Pass 1/2, canonical channels.

Importing this package configures ``MUJOCO_GL`` (CLAUDE.md invariant 4) but never imports
``mujoco`` itself: the OpenGL backend must be chosen *before* the first ``import mujoco`` in a
process, and cheap importers (schemas, search, API) must not pay for -- or be coupled to -- the
physics engine. Code that needs MuJoCo obtains it through :func:`import_mujoco`, the single
sanctioned entry point.

Platform matrix (CLAUDE.md 2.3):

* macOS (darwin): ``glfw`` is the default and the only value chosen automatically. ``cgl``
  (MuJoCo's windowless Apple CGL backend) is accepted **only when ``MUJOCO_GL=cgl`` is set
  explicitly** (ADR-0007: same fps as glfw, 2x faster worker start-up, no window or
  LaunchServices registration; opt-in because it is a MuJoCo build option). There is no EGL on
  macOS and the project does not use OSMesa there; any other pre-set value is a configuration
  error.
* Windows: ``glfw``.
* Linux: ``egl`` when a GPU is detected (NVIDIA driver node or a DRI render node), else
  ``osmesa`` (software rendering, CI).

An explicit, valid ``MUJOCO_GL`` always wins (except on macOS, see above); ``cgl`` exists only
on macOS and is rejected elsewhere. An empty value is treated as unset.
"""

from __future__ import annotations

import glob
import importlib
import os
import sys
from collections.abc import MutableMapping
from types import ModuleType
from typing import Final

__all__ = ["VALID_GL_BACKENDS", "configure_mujoco_gl", "detect_gpu", "import_mujoco"]

VALID_GL_BACKENDS: Final[frozenset[str]] = frozenset({"glfw", "egl", "osmesa", "cgl"})
"""Values of ``MUJOCO_GL`` the project accepts. ``cgl`` is macOS-only and explicit opt-in."""

_DARWIN_BACKENDS: Final[frozenset[str]] = frozenset({"glfw", "cgl"})

_ENV_VAR: Final[str] = "MUJOCO_GL"


def detect_gpu() -> bool:
    """True when a Linux GPU is visible: NVIDIA control node / proc entry or a DRI render node."""
    return (
        os.path.exists("/dev/nvidiactl")
        or os.path.exists("/proc/driver/nvidia")
        or bool(glob.glob("/dev/dri/renderD*"))
    )


def configure_mujoco_gl(
    env: MutableMapping[str, str] | None = None,
    platform: str | None = None,
    has_gpu: bool | None = None,
) -> str:
    """Choose and export the ``MUJOCO_GL`` backend; returns the chosen value.

    Args:
        env: mapping to read and write (default ``os.environ``); inject a ``dict`` in tests so
            the real environment is untouched.
        platform: ``sys.platform`` override (``darwin``, ``win32``, ``linux``...).
        has_gpu: GPU presence override for Linux (default: :func:`detect_gpu`; only consulted
            when needed).

    Raises:
        ValueError: unknown ``MUJOCO_GL`` value, a value other than ``glfw``/``cgl`` on macOS,
            ``cgl`` on a non-macOS platform, or an unsupported platform with nothing pre-set.
    """
    target: MutableMapping[str, str] = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    preset = target.get(_ENV_VAR, "")

    if preset:
        if preset not in VALID_GL_BACKENDS:
            raise ValueError(
                f"unsupported {_ENV_VAR}={preset!r}; expected one of {sorted(VALID_GL_BACKENDS)}"
            )
        if plat.startswith("darwin") and preset not in _DARWIN_BACKENDS:
            raise ValueError(
                f"{_ENV_VAR}={preset!r} is invalid on macOS: EGL does not exist on macOS and "
                "this project does not use OSMesa there. Unset it or set MUJOCO_GL=glfw "
                "(default) or MUJOCO_GL=cgl (explicit opt-in)."
            )
        if preset == "cgl" and not plat.startswith("darwin"):
            raise ValueError(
                f"{_ENV_VAR}='cgl' is the macOS CGL backend and is invalid on {plat!r}; "
                "use glfw, egl or osmesa."
            )
        return preset

    if plat.startswith("darwin") or plat.startswith("win"):
        choice = "glfw"
    elif plat.startswith("linux"):
        gpu = detect_gpu() if has_gpu is None else has_gpu
        choice = "egl" if gpu else "osmesa"
    else:
        raise ValueError(
            f"cannot choose a {_ENV_VAR} backend for platform {plat!r}; set it explicitly"
        )
    target[_ENV_VAR] = choice
    return choice


def import_mujoco() -> ModuleType:
    """Configure ``MUJOCO_GL`` and import ``mujoco``: the only sanctioned way to obtain it."""
    configure_mujoco_gl()
    return importlib.import_module("mujoco")


configure_mujoco_gl()
