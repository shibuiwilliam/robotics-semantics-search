"""Protocols of the simulation-only ER agent loop (ADR-0023 addendum A-18, A-20, A-21).

L6 module (sibling of ``api``): imports only ``robosearch.schemas`` and
``robosearch.providers.base`` (typing). It implements nothing: the loop, the tools and the
harness (``dev-api``), the attempt client (``sim.attempt``, ``dev-sim``) and the sealed outcome
files are separate modules that meet at these Protocols.

* :class:`AgentToolbox` offers the read-only RoboSearch tools (arm ``t``; an empty toolbox is arm
  ``n``). ``run_attempt`` and ``finish`` are handled by the loop itself.
* :class:`AttemptRunner` runs one attempt in a spawned worker process and returns what the model may
  see: labelled frames, their times and the ``attempt_key``. **Never an outcome.**
* :class:`OutcomeVault` opens the sealed physics outcome of an attempt. It is constructed by the
  experiment harness only and is never passed to the loop or to a toolbox (A-18 rule 2).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from robosearch.providers.base import ERFrame, ERToolCall, ERToolDeclaration, ERToolResult
from robosearch.schemas.episode import NonEmptyStr, Sha256Hex
from robosearch.schemas.er import AgentObjectShape, ERAttemptOutcome, MediaTaskType, RunAttemptArgs

__all__ = [
    "AgentRunState",
    "AgentTask",
    "AgentToolbox",
    "AttemptInfrastructureError",
    "AttemptObservation",
    "AttemptOutcome",
    "AttemptRunner",
    "OutcomeVault",
]

AttemptOutcome = ERAttemptOutcome
"""The sealed physics outcome of an attempt (``schemas.er.ERAttemptOutcome``)."""


class AttemptInfrastructureError(RuntimeError):
    """Worker crash, deadline or other infrastructure failure of an attempt.

    Not a model failure (A-21): the harness re-runs the pair once. A bad argument is rejected by
    ``RunAttemptArgs`` before the runner is called and never raises this.
    """


class AgentTask(BaseModel):
    """One task instance (a line of ``tasks.jsonl``): what the prompt may name, and the scene.

    ``robot_model``, ``task_type``, ``target_shape`` and ``goal_sentence`` are the only scene
    facts the prompt names (never material, mass, friction or controller style). ``scene`` is the
    scene specification, opaque to the loop and the toolbox and consumed by the attempt worker;
    ``params_sha256`` is its digest (leakage guard 1 of A-21).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    instance_index: int = Field(ge=0)
    robot_model: NonEmptyStr
    task_type: MediaTaskType
    target_shape: AgentObjectShape
    goal_sentence: NonEmptyStr
    params_sha256: Sha256Hex
    scene: dict[str, JsonValue]


@dataclass(slots=True)
class AgentRunState:
    """Mutable per-episode state shared by the loop and the toolbox.

    The toolbox increments ``tool_calls_used`` for every call it executes (an erroring call
    included) and adds every ``case_id`` and ``episode_id`` it returns to ``returned_ids``, which
    is what makes ``reference`` and ``episode_id`` arguments closed references (A-21 guard 3).
    """

    task_id: str
    tool_calls_used: int = 0
    returned_ids: set[str] = field(default_factory=lambda: set[str]())


@dataclass(frozen=True, slots=True, eq=False)
class AttemptObservation:
    """What an attempt shows the model: labelled frames (``A<k>F0`` .. ``A<k>F3``) and a key.

    Every frame time is a stored value of the attempt's ``time`` array (invariant 2).
    ``attempt_key = sha256(canonical({scene params_sha256, knobs}))``: the same knobs on the same
    scene (two arms, a re-run) share one physics result. There is no outcome field by design.
    """

    frames: tuple[ERFrame, ...]
    attempt_key: Sha256Hex

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("an observation has at least one frame")
        times = [f.t_sec for f in self.frames]
        if any(b < a for a, b in itertools.pairwise(times)):
            raise ValueError("frame times must not decrease")

    @property
    def frame_times_sec(self) -> tuple[float, ...]:
        return tuple(f.t_sec for f in self.frames)

    @property
    def frame_sha256s(self) -> tuple[str, ...]:
        return tuple(f.image_sha256 for f in self.frames)


@runtime_checkable
class AgentToolbox(Protocol):
    """The read-only RoboSearch tools offered to the model (ADR-0023 A-21 tool table)."""

    @property
    def declarations(self) -> tuple[ERToolDeclaration, ...]:
        """Declarations of the tools of this toolbox (empty for arm ``n``)."""
        ...

    def execute(self, call: ERToolCall, run_state: AgentRunState) -> ERToolResult:
        """Run one call and answer it. Never raises for a model mistake (unknown tool, invalid
        arguments, an unreturned reference, an exhausted budget): those are ``is_error`` results.
        Results are plain text of at most 600 tokens built from whitelisted fields only."""
        ...


@runtime_checkable
class AttemptRunner(Protocol):
    """Runs an attempt in a spawned worker process (ADR-0007); the client holds no ``mujoco``."""

    def run(self, task: AgentTask, args: RunAttemptArgs) -> AttemptObservation:
        """Physics plus the four-frame render of the whole scripted controller with ``args``.

        Writes the sealed outcome file as a side effect and returns frames only. Raises
        :class:`AttemptInfrastructureError` on a worker failure.
        """
        ...


@runtime_checkable
class OutcomeVault(Protocol):
    """Opens sealed outcomes. Built by the harness only; never handed to the loop or a toolbox."""

    def reveal(self, attempt_key: str) -> AttemptOutcome:
        """The sealed outcome of ``attempt_key``; ``KeyError`` if no attempt wrote one."""
        ...
