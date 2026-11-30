"""The MJX Pass 1 backend (MuJoCo XLA, JAX implementation; CLAUDE.md 4.2 step 6, ADR-0018).

L2 (``sim``). Importing this module imports neither ``jax`` nor ``mujoco.mjx``: they are loaded
when :func:`engine_identity` or :class:`MjxEngine` is first used (``sim/_mjx/runtime.py``).
Select it with ``Pass1Config.physics_backend: mjx``; the shared Pass 1 loop, controller, outcome
monitor, canonical recorder and storage are those of the reference.

What is verified, and only on CPU JAX: ``franka_panda`` with ``target_object: box``, float32, one
episode at a time. Everything MJX cannot simulate faithfully is refused before anything is
written (:meth:`MjxEngine.unsupported`); with MJX 4.0.1 that includes the UR5e scenes and
cylinder objects. It is a correctness backend: on the reference machine's CPU a kernel
compilation takes about 70 s per process and a closed-loop step 50-70 ms under load (one
complete 8.4 s episode took 293 s). CUDA has not been exercised.

Quantities computed on the host, recorded in every episode's provenance
(:data:`HOST_COMPUTED`): the float64 ``time``, ``efc_vel`` (from the constraint Jacobian), the
``wrist_range`` rangefinder (``mj_ray``) and the bad-state ``warning`` counters (MJX has none;
the host raises ``mj_step``'s, so divergence is declared as on the reference).

Agreement with the reference is statistical (CLAUDE.md 1.3: never bit-wise across backends).
The two use different collision code: at some poses their contact manifolds, and hence contact
forces, differ visibly (``test_pass1_mjx.py`` measures how often).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from robosearch.schemas.errors import UnsupportedPhysicsError
from robosearch.schemas.physics import PhysicsBackend, PhysicsProvenance
from robosearch.sim._mjx import runtime as mjx_runtime
from robosearch.sim.base import EpisodeEngine, UnsupportedFeature

__all__ = ["HOST_COMPUTED", "MjxEngine", "engine_identity"]

HOST_COMPUTED: Final[tuple[str, ...]] = ("time", "efc_vel", "sensor:wrist_range", "warning")
"""``PhysicsProvenance.host_computed`` of every MJX episode."""


def engine_identity() -> dict[str, str]:
    """``engine_version``, ``device`` and ``precision``: part of an MJX run's identity.

    Raises:
        ImportError: the ``mjx`` extra is not installed.
        UnsupportedPhysicsError: a JAX device other than CPU / CUDA, or float64 enabled.
    """
    return mjx_runtime.engine_identity()


class MjxEngine:
    """:class:`~robosearch.sim.base.PhysicsEngine` on MJX. Kernels are compiled once per process
    and model shape (other masses, frictions, gravity, gains reuse them)."""

    def __init__(self, *, jax_cache_dir: Path | None = None) -> None:
        """``jax_cache_dir``: persistent XLA cache (``Settings.jax_cache_dir``), set up before
        the first episode unless JAX already has one configured.

        Raises:
            ImportError: the ``mjx`` extra is not installed.
            UnsupportedPhysicsError: a JAX device other than CPU / CUDA, or float64 enabled.
        """
        identity = engine_identity()
        self._provenance = PhysicsProvenance.model_validate(
            {"backend": PhysicsBackend.mjx, **identity, "host_computed": HOST_COMPUTED}
        )
        self._jax_cache_dir = jax_cache_dir

    @property
    def backend(self) -> PhysicsBackend:
        return PhysicsBackend.mjx

    def provenance(self) -> PhysicsProvenance:
        return self._provenance

    def unsupported(self, model: Any) -> Sequence[UnsupportedFeature]:
        """Every reason this backend refuses ``model``; never simulates or compiles a kernel."""
        support, runtime = _support(), mjx_runtime.load()
        reasons, _ = support.check_model(runtime, model)
        return reasons

    def open_episode(self, model: Any) -> EpisodeEngine:
        """A new episode (``sim._mjx.episode.MjxEpisodeEngine``).

        Raises:
            UnsupportedPhysicsError: exactly when :meth:`unsupported` is non-empty.
        """
        support, runtime = _support(), mjx_runtime.load()
        reasons, mjx_model = support.check_model(runtime, model)
        if reasons:
            raise UnsupportedPhysicsError(
                "the mjx backend cannot simulate this model", [str(r) for r in reasons]
            )
        if self._jax_cache_dir is not None:
            mjx_runtime.configure_compilation_cache(self._jax_cache_dir)
        from robosearch.sim._mjx.episode import MjxEpisodeEngine

        return MjxEpisodeEngine(runtime, model, mjx_model, support.HOST_RANGEFINDER)


def _support() -> Any:
    """``sim._mjx.support`` (imported late: it imports ``mujoco``)."""
    from robosearch.sim._mjx import support

    return support
