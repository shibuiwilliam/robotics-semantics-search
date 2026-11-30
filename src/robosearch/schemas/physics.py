"""Pass 1 physics-backend identity and provenance (CLAUDE.md 4.2 step 6; ADR-0018).

The reference backend is CPU MuJoCo. An episode produced by it carries NO provenance entry, so
reference episodes, catalogs and run identities are byte-identical to what they were before
Phase 5. Every other backend writes one :class:`PhysicsProvenance` object under
:data:`PHYSICS_BACKEND_KEY` into ``EpisodeRecord.controller_params`` (hence the catalog), the
``ground_truth.json`` top level and the root attributes of ``telemetry.zarr``. ``EpisodeRecord``
itself is unchanged (no catalog migration).

Reproducibility (CLAUDE.md 1.3) holds per ``(platform, backend, device, precision)``. Episodes
that differ in any of the four are compared statistically, never bit-wise.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from .episode import NonEmptyStr


class PhysicsBackend(StrEnum):
    """Pass 1 stepping engine."""

    mujoco = "mujoco"  # reference: CPU MuJoCo (``mj_step``)
    mjx = "mjx"  # MuJoCo XLA, JAX implementation (CPU for tests; CUDA is the scale-out target)


PHYSICS_BACKEND_KEY: Final[str] = "physics_backend"
"""Key of the provenance object in ``controller_params``, ``ground_truth.json`` and Zarr attrs."""

MJX_EPISODE_EPOCH_OFFSET_MS: Final[int] = 1 << 46
"""Added to ``episode_epoch_ms`` when the backend is :attr:`PhysicsBackend.mjx`, so that an MJX
run never derives the ``episode_id`` of a reference episode with the same seed and index."""


class PhysicsProvenance(BaseModel):
    """How a non-reference episode was simulated.

    ``host_computed`` lists every recorded quantity that was NOT produced by the engine itself
    and was computed on the host by a documented rule (for example ``"time"`` or
    ``"sensor:wrist_range"``). A quantity is either engine output or listed here; it is never
    silently zero or missing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: PhysicsBackend
    engine_version: NonEmptyStr  # e.g. "mujoco-mjx 4.0.1 / jax 0.12.1"
    device: Literal["cpu", "cuda"]
    precision: Literal["float32", "float64"]
    host_computed: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _not_the_reference(self) -> PhysicsProvenance:
        if self.backend is PhysicsBackend.mujoco:
            raise ValueError("the reference backend records no provenance")
        if len(set(self.host_computed)) != len(self.host_computed):
            raise ValueError("host_computed entries must be unique")
        return self

    def to_json(self) -> dict[str, JsonValue]:
        """The JSON object stored under :data:`PHYSICS_BACKEND_KEY`."""
        return self.model_dump(mode="json")


def physics_provenance_of(
    controller_params: Mapping[str, JsonValue],
) -> PhysicsProvenance | None:
    """The provenance of an episode, ``None`` for the reference backend.

    A present but malformed entry raises ``pydantic.ValidationError``: it is never read as
    "reference".
    """
    if PHYSICS_BACKEND_KEY not in controller_params:
        return None
    return PhysicsProvenance.model_validate(controller_params[PHYSICS_BACKEND_KEY])


def physics_backend_of(controller_params: Mapping[str, JsonValue]) -> PhysicsBackend:
    """The backend that simulated an episode (see :func:`physics_provenance_of`)."""
    found = physics_provenance_of(controller_params)
    return PhysicsBackend.mujoco if found is None else found.backend
