"""In-memory stand-ins for the paths that render or search, used by ``er agent run --mock``.

The mock run of the E1 experiment (tier ``mock`` of the task ``er_agent``) exercises the whole
harness (tasks, arms, journal, trace records, reveal, audit, report) without a renderer, an index
or a model. Nothing here touches ``mujoco``, a GPU, a socket or a file:

* :class:`FakePhysics` decides the outcome of an attempt from its key only (deterministic) and keeps
  it in a dict that only :class:`FakeVault` reads (the sealed file of the real run);
* :class:`FakeSim` is the attempt runner, the reference runner and the ``I0`` source over it
  (small deterministic frames);
* :class:`FakeToolbox` answers the four RoboSearch tools with canned rows that follow the closed
  reference rule (a ``case_id`` or ``episode_id`` is usable only after a result returned it).

The unit tests of the package use the same classes (``tests/unit/agentic/_fakes.py`` re-exports
them).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from robosearch.agentic.base import (
    AgentRunState,
    AgentTask,
    AttemptInfrastructureError,
    AttemptObservation,
)
from robosearch.providers.base import ERFrame, ERToolCall, ERToolDeclaration, ERToolResult
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome, RunAttemptArgs

__all__ = ["FakePhysics", "FakeSim", "FakeToolbox", "FakeVault"]

_MODES: tuple[FailureMode, ...] = (FailureMode.slip, FailureMode.drop, FailureMode.collision)
_FAKE_EPISODE: str = "01JD8Z3X6QK4M7N9P2R5T8V0WA"
_FAKE_CASE: str = f"{_FAKE_EPISODE}:sliding_2s:0000"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class FakePhysics:
    """The sealed outcomes: written by the fake runner, read only by :class:`FakeVault`."""

    outcomes: dict[str, ERAttemptOutcome] = field(default_factory=lambda: {})
    runs: int = 0
    crash_next: int = 0  # raise an infrastructure error for this many calls
    always: ERAttemptOutcome | None = None  # force one outcome for every attempt

    def seal(self, key: str) -> None:
        if self.always is not None:
            self.outcomes[key] = self.always
            return
        h = int(key[:8], 16)
        ok = h % 3 != 0
        mode = FailureMode.none if ok else _MODES[(h // 3) % 3]
        self.outcomes[key] = ERAttemptOutcome(
            task_success=ok, failure_mode=mode, duration_sec=6.0 + h % 5
        )


class FakeVault:
    """The reveal side of :class:`FakePhysics` (the harness is the only caller)."""

    def __init__(self, physics: FakePhysics) -> None:
        self._physics = physics
        self.revealed: list[str] = []

    def reveal(self, attempt_key: str) -> ERAttemptOutcome:
        self.revealed.append(attempt_key)
        return self._physics.outcomes[attempt_key]


def _frame(key: str, j: int, t: float) -> ERFrame:
    rng = np.random.default_rng(int(key[:8], 16) + j)
    image = rng.integers(0, 255, size=(4, 4, 3), dtype=np.uint8)
    return ERFrame(image=image, t_sec=t, camera="third_person_cam", label=f"A1F{j}")


class FakeSim:
    """AttemptRunner, reference runner and initial-frame source over :class:`FakePhysics`."""

    def __init__(self, physics: FakePhysics) -> None:
        self.physics = physics
        self.calls: list[tuple[str, RunAttemptArgs]] = []
        self.keys_by_task: dict[str, set[str]] = {}

    def _maybe_crash(self) -> None:
        if self.physics.crash_next > 0:
            self.physics.crash_next -= 1
            raise AttemptInfrastructureError("worker crashed")

    def run(self, task: AgentTask, args: RunAttemptArgs) -> AttemptObservation:
        self._maybe_crash()
        key = _sha(f"{task.params_sha256}|{args.model_dump_json()}")
        self.calls.append((task.task_id, args))
        self.keys_by_task.setdefault(task.task_id, set()).add(key)
        self.physics.runs += 1
        self.physics.seal(key)
        duration = self.physics.outcomes[key].duration_sec
        times = [0.0, duration / 3, 2 * duration / 3, duration]
        frames = tuple(_frame(key, j, t) for j, t in enumerate(times))
        return AttemptObservation(frames=frames, attempt_key=key)

    def run_reference(self, task: AgentTask) -> str:
        self._maybe_crash()
        key = _sha(f"{task.params_sha256}|reference")
        self.physics.seal(key)
        return key

    def initial_frame(self, task: AgentTask) -> ERFrame:
        return _frame(_sha(task.params_sha256), 0, 0.0)


class FakeToolbox:
    """Arm ``t`` of a mock run: canned, whitelisted-looking rows, closed references enforced.

    One fake case exists. A search returns it (and records its ids in ``returned_ids``);
    ``similar_to_current`` and ``get_episode_facts`` accept only an id that an earlier result
    returned; ``outcome_stats`` answers "too few cases". Every call counts against the tool budget
    like the real toolbox.
    """

    def __init__(self, declarations: Sequence[ERToolDeclaration]) -> None:
        self._declarations = tuple(declarations)

    @property
    def declarations(self) -> tuple[ERToolDeclaration, ...]:
        return self._declarations

    def execute(self, call: ERToolCall, run_state: AgentRunState) -> ERToolResult:
        run_state.tool_calls_used += 1
        row = (
            f"case_id={_FAKE_CASE} | episode_id={_FAKE_EPISODE} | scenario=pick_and_place | "
            "robot=franka_panda | shape=box | outcome=failure | failure_mode=slip | "
            "grasp_strength=0.5 | caption=mock case"
        )
        error = False
        if call.name == "search_past_cases":
            run_state.returned_ids.update((_FAKE_CASE, _FAKE_EPISODE))
            text = f"1 cases:\n1) {row}"
        elif call.name == "similar_to_current":
            reference = str(call.arguments.get("reference"))
            if reference not in run_state.returned_ids:
                text, error = "Error: reference must be an id returned by an earlier result", True
            else:
                text = f"1 similar cases:\n1) {row}"
        elif call.name == "get_episode_facts":
            episode_id = str(call.arguments.get("episode_id"))
            if episode_id not in run_state.returned_ids:
                text, error = "Error: episode_id must be an id returned by an earlier result", True
            else:
                text = f"Episode facts:\nepisode_id={_FAKE_EPISODE} | outcome=failure"
        elif call.name == "outcome_stats":
            text = "too few cases"
        else:
            text, error = f"Error: unknown tool {call.name!r}.", True
        return ERToolResult(call_id=call.call_id, name=call.name, text=text, is_error=error)
