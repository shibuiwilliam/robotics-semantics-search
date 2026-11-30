"""Pass 1 physics engines: the factory behind ``Pass1Config.physics_backend`` (ADR-0018).

Importing this package imports neither ``jax`` nor ``mujoco.mjx``: the MJX engine module is
loaded only when that backend is asked for.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from robosearch.schemas.physics import PhysicsBackend
from robosearch.sim.base import PhysicsEngine

__all__ = ["create_engine"]


def create_engine(backend: PhysicsBackend, *, jax_cache_dir: Path | None = None) -> PhysicsEngine:
    """The engine of ``backend`` for this process.

    Args:
        backend: which stepping engine.
        jax_cache_dir: persistent XLA compilation cache of the MJX backend (ignored by the
            reference); ``None`` leaves JAX's own configuration untouched.

    Raises:
        ImportError: the ``mjx`` backend without the ``mjx`` extra installed.
    """
    if backend is PhysicsBackend.mujoco:
        reference = importlib.import_module("robosearch.sim._engine.reference")
        return reference.MujocoEngine()
    mjx_backend = importlib.import_module("robosearch.sim.pass1_mjx")
    return mjx_backend.MjxEngine(jax_cache_dir=jax_cache_dir)
