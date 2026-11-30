"""The reference Pass 1 engine: CPU MuJoCo (CLAUDE.md 4.2 Pass 1 step 4; ADR-0018).

The host view IS the ``mujoco.MjData`` that MuJoCo itself integrates, so every
:data:`~robosearch.sim.base.CONSUMED_VIEW_FIELDS` entry is engine output by construction and the
engine adds nothing between the shared episode loop and ``mj_step``: stored bytes are those of a
plain ``mj_resetData(Keyframe)`` -> ``mj_forward`` -> ``mj_step`` loop.

It records no provenance (``schemas.physics``): reference episodes, catalogs and run identities
are unchanged by the seam. L2 (``sim``); MuJoCo only through
:func:`robosearch.sim.import_mujoco`.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self

from robosearch.schemas.physics import PhysicsBackend, PhysicsProvenance
from robosearch.sim import import_mujoco
from robosearch.sim.base import UnsupportedFeature

__all__ = ["MujocoEngine", "MujocoEpisodeEngine"]

mj: Any = import_mujoco()


class MujocoEpisodeEngine:
    """One episode on CPU MuJoCo. Not thread-safe."""

    def __init__(self, model: Any) -> None:
        self._model: Any = model
        self._data: Any = mj.MjData(model)

    @property
    def view(self) -> Any:
        """The ``mujoco.MjData`` of the episode (the same object for its whole life)."""
        return self._data

    def reset(self, keyframe_id: int | None) -> None:
        """``mj_resetDataKeyframe`` (or ``mj_resetData``) followed by ``mj_forward``."""
        if keyframe_id is None:
            mj.mj_resetData(self._model, self._data)
        else:
            mj.mj_resetDataKeyframe(self._model, self._data, keyframe_id)
        mj.mj_forward(self._model, self._data)

    def step(self) -> None:
        """One ``mj_step`` (the view is the simulation state itself)."""
        mj.mj_step(self._model, self._data)

    def close(self) -> None:
        """Nothing to release: the ``MjData`` is freed with the object; idempotent."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class MujocoEngine:
    """The reference backend; supports every model MuJoCo compiles."""

    @property
    def backend(self) -> PhysicsBackend:
        return PhysicsBackend.mujoco

    def provenance(self) -> PhysicsProvenance | None:
        return None

    def unsupported(self, model: Any) -> Sequence[UnsupportedFeature]:
        return ()

    def open_episode(self, model: Any) -> MujocoEpisodeEngine:
        return MujocoEpisodeEngine(model)
