"""Pass 1 physics-engine Protocols (CLAUDE.md 4.2 Pass 1 step 6; ADR-0018).

L2 (``sim``). Imports only ``robosearch.schemas``; no ``mujoco`` and no ``jax``.

The Pass 1 episode loop, the scripted controllers, the outcome monitor, the canonical recorder
and the stability score are shared by every backend. What varies is who advances the state. An
engine exposes one **host view** per episode, an object that behaves like ``mujoco.MjData`` for
the fields below, so that the shared code reads and writes it unchanged.

Time convention (the one of ``mj_step``, relied on by the recorder): after ``step``, ``qpos``,
``qvel``, ``act`` and ``time`` hold the integrated state, while derived quantities (kinematics,
body velocities, contacts, constraint forces and velocities, actuator forces, accelerations,
sensor data) describe the state at the START of that step.

Loop order::

    engine.reset(keyframe_id)          # view = initial state with derived quantities (row 0)
    store(view); record(view)
    controller.reset(model, view, rng) # may call mj_forward(model, view): the view only
    for each step:
        controller.control(model, view)    # writes ENGINE_INPUT_FIELDS
        engine.step()                      # reads them, advances, rewrites the view
        store(view); record(view); divergence checks

The engine owns the simulation state: nothing written into the view outside
:data:`ENGINE_INPUT_FIELDS` may influence the next step.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, Protocol, Self, runtime_checkable

from robosearch.schemas import PhysicsBackend, PhysicsProvenance

__all__ = [
    "CONSUMED_VIEW_FIELDS",
    "ENGINE_INPUT_FIELDS",
    "EpisodeEngine",
    "PhysicsEngine",
    "UnsupportedFeature",
]

ENGINE_INPUT_FIELDS: Final[tuple[str, ...]] = ("ctrl", "xfrc_applied", "mocap_pos", "mocap_quat")
"""View fields the caller writes and :meth:`EpisodeEngine.step` reads."""

CONSUMED_VIEW_FIELDS: Final[tuple[str, ...]] = (
    # state, inputs and stored arrays
    "time",
    "qpos",
    "qvel",
    "qacc",
    "act",
    "ctrl",
    "xfrc_applied",
    "mocap_pos",
    "mocap_quat",
    "actuator_force",
    "sensordata",
    # kinematics (controllers incl. mj_jacSite, outcomes incl. the scenario tilt checks,
    # canonical channels)
    "xpos",
    "xipos",
    "xmat",
    "site_xpos",
    "site_xmat",
    "cvel",
    "cdof",
    "subtree_com",
    # contacts and constraints (the first ncon contacts; efc rows indexed by efc_address)
    "ncon",
    "contact.geom",
    "contact.geom1",
    "contact.geom2",
    "contact.dist",
    "contact.dim",
    "contact.frame",
    "contact.exclude",
    "contact.efc_address",
    "efc_force",
    "efc_vel",
    # solver health and engine warnings (stability score, reset detection)
    "nisland",
    "solver_niter",
    "warning",
)
"""Every ``MjData`` attribute the shared Pass 1 code reads. For each of them a non-reference
engine MUST either copy its own result or compute it by a documented host rule listed in
``PhysicsProvenance.host_computed``; none may keep an unset, stale or placeholder value (the
differential test of ADR-0018 iterates this tuple). Adding a read of another attribute to the
shared code requires adding it here; ``tests/unit/sim/test_pass1_view_contract.py`` runs whole
episodes behind a recording view and fails on a read that is not listed."""


@dataclass(frozen=True, slots=True)
class UnsupportedFeature:
    """One reason an engine cannot simulate a compiled model faithfully.

    ``code`` is ``collision_pair``, ``sensor``, ``option``, ``contact_limit`` or ``model``.
    """

    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


@runtime_checkable
class EpisodeEngine(Protocol):
    """The state of one episode of one compiled model. Not thread-safe. Context-managed."""

    @property
    def view(self) -> Any:
        """The host ``MjData``-compatible view (:data:`CONSUMED_VIEW_FIELDS`); the same object
        for the whole episode."""
        ...

    def reset(self, keyframe_id: int | None) -> None:
        """Set the initial state (the keyframe, or the model default when ``None``) and fill the
        view, derived quantities included, as ``mj_forward`` of that state would."""
        ...

    def step(self) -> None:
        """Advance one ``model.opt.timestep`` using :data:`ENGINE_INPUT_FIELDS` of the view,
        then rewrite the view. ``view.time`` is a float64 that increases by exactly one timestep
        per call (invariant 2), whatever precision the engine computes in."""
        ...

    def close(self) -> None:
        """Release resources; idempotent."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


@runtime_checkable
class PhysicsEngine(Protocol):
    """A Pass 1 stepping backend. One instance per process (it may hold compiled kernels)."""

    @property
    def backend(self) -> PhysicsBackend: ...

    def provenance(self) -> PhysicsProvenance | None:
        """What every episode of this engine records; ``None`` only for the reference."""
        ...

    def unsupported(self, model: Any) -> Sequence[UnsupportedFeature]:
        """Every reason this engine cannot simulate ``model``; empty means supported.

        Checks the compiled model only (collision pairs, sensor types, options, contact
        capacity) and never simulates.
        """
        ...

    def open_episode(self, model: Any) -> EpisodeEngine:
        """Start an episode on ``model``.

        Raises :class:`~robosearch.schemas.errors.UnsupportedPhysicsError` exactly when
        :meth:`unsupported` is non-empty. An engine never drops, approximates away or zeroes a
        feature of the model to make it run.
        """
        ...
