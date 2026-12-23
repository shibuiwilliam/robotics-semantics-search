"""Adapter from the sim attempt client to the agentic Protocols (ADR-0023 addendum A-18, A-21).

``sim`` never imports ``providers`` or ``agentic`` (contract C2), so the sim-owned types
(``AttemptFrame``, ``AttemptResult``, ``AttemptRunError``) are converted here:

* ``AttemptFrame`` -> ``providers.base.ERFrame`` (same pixels, so the same ``image_sha256``);
* ``AttemptResult`` -> ``AttemptObservation`` (frames and key, never an outcome);
* ``AttemptRunError`` (worker crash, deadline, unreadable result) -> ``AttemptInfrastructureError``.

This module imports ``robosearch.sim.attempt`` only (the public client, no ``mujoco`` import, A-18
rule 1) and never ``storage.agent_store`` (the module that can open a sealed outcome).

**The initial frame ``I0``** is rendered by ``client.render_initial(task)`` (the scene before any
motion: no rollout, no sealed outcome, stored per scene), already labelled ``I0``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from robosearch.agentic.base import AgentTask, AttemptInfrastructureError, AttemptObservation
from robosearch.agentic.loop import INITIAL_LABEL
from robosearch.providers.base import ERFrame
from robosearch.schemas.er import RunAttemptArgs
from robosearch.sim.attempt import AttemptFrame, AttemptResult, AttemptRunError

__all__ = ["SimAttemptAdapter", "SimClient", "to_er_frame", "to_observation"]


def to_er_frame(frame: AttemptFrame) -> ERFrame:
    """The same pixels, time, camera and label as an ``ERFrame``."""
    return ERFrame(image=frame.image, t_sec=frame.t_sec, camera=frame.camera, label=frame.label)


def to_observation(result: AttemptResult) -> AttemptObservation:
    """Frames and attempt key of ``result`` as an ``AttemptObservation``."""
    return AttemptObservation(
        frames=tuple(to_er_frame(f) for f in result.frames), attempt_key=result.attempt_key
    )


class _TaskLike(Protocol):
    @property
    def scene(self) -> Mapping[str, JsonValue]: ...

    @property
    def params_sha256(self) -> str: ...


@runtime_checkable
class SimClient(Protocol):
    """The part of ``sim.attempt.SpawnedAttemptRunner`` the adapter uses."""

    def run(
        self, task: _TaskLike, args: RunAttemptArgs, *, attempt_index: int = 1
    ) -> AttemptResult: ...

    def run_reference(self, task: _TaskLike) -> str: ...

    def render_initial(self, task: _TaskLike) -> AttemptFrame: ...


class SimAttemptAdapter:
    """``AttemptRunner``, reference runner and initial-frame source over a sim attempt client."""

    def __init__(self, client: SimClient) -> None:
        self._client = client

    def run(self, task: AgentTask, args: RunAttemptArgs) -> AttemptObservation:
        try:
            return to_observation(self._client.run(task, args))
        except AttemptRunError as exc:
            raise AttemptInfrastructureError(str(exc)) from None

    def run_reference(self, task: AgentTask) -> str:
        """Arm S: the scene's own scripted controller, physics only; returns the attempt key."""
        try:
            return self._client.run_reference(task)
        except AttemptRunError as exc:
            raise AttemptInfrastructureError(str(exc)) from None

    def initial_frame(self, task: AgentTask) -> ERFrame:
        """``I0``: the scene before any motion (``client.render_initial``, no rollout)."""
        try:
            frame = self._client.render_initial(task)
        except AttemptRunError as exc:
            raise AttemptInfrastructureError(str(exc)) from None
        return ERFrame(
            image=frame.image, t_sec=frame.t_sec, camera=frame.camera, label=INITIAL_LABEL
        )
