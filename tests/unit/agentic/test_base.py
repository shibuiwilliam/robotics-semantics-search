"""``agentic/base.py`` contracts and the tie between ``RunAttemptArgs`` and ``ControllerParams``
(ADR-0023 addendum A-18, A-20, A-21; row P7-E0b)."""

from __future__ import annotations

import subprocess
import sys
from typing import Any, cast

import annotated_types
import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.agentic.base import (
    AgentRunState,
    AgentTask,
    AgentToolbox,
    AttemptInfrastructureError,
    AttemptObservation,
    AttemptOutcome,
    AttemptRunner,
    OutcomeVault,
)
from robosearch.providers.base import ERFrame, ERToolCall, ERToolDeclaration, ERToolResult
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome, RunAttemptArgs, gemini_response_schema
from robosearch.sim.controllers.base import ControllerParams

pytestmark = pytest.mark.unit

SHA = "ab" * 32


def _bounds(model: Any, name: str) -> tuple[float, float]:
    """``(ge, le)`` of a pydantic field, read from its constraint metadata."""
    lo = hi = None
    for item in model.model_fields[name].metadata:
        if isinstance(item, annotated_types.Ge):
            lo = float(item.ge)  # pyright: ignore[reportArgumentType]
        elif isinstance(item, annotated_types.Le):
            hi = float(item.le)  # pyright: ignore[reportArgumentType]
    assert lo is not None and hi is not None, f"{name} has no ge/le bounds"
    return lo, hi


@pytest.mark.parametrize("knob", list(RunAttemptArgs.model_fields))
def test_run_attempt_bounds_equal_the_controller_params_bounds(knob: str) -> None:
    assert knob in ControllerParams.model_fields, f"{knob} is not a ControllerParams field"
    assert _bounds(RunAttemptArgs, knob) == _bounds(ControllerParams, knob)
    schema = cast("dict[str, Any]", gemini_response_schema(RunAttemptArgs))
    prop = schema["properties"][knob]
    assert (prop["minimum"], prop["maximum"]) == _bounds(ControllerParams, knob)


def test_run_attempt_is_exactly_the_four_knobs_of_the_action_space() -> None:
    assert set(RunAttemptArgs.model_fields) == {
        "grasp_strength",
        "approach_speed_mps",
        "lift_speed_mps",
        "ik_gain_per_sec",
    }
    # the extreme legal values of the action space build a valid ControllerParams
    low = {k: _bounds(ControllerParams, k)[0] for k in RunAttemptArgs.model_fields}
    high = {k: _bounds(ControllerParams, k)[1] for k in RunAttemptArgs.model_fields}
    for values in (low, high):
        args = RunAttemptArgs(**values)
        params = ControllerParams(**args.model_dump()).model_dump()
        assert {k: params[k] for k in values} == values


def _frame(label: str, t_sec: float) -> ERFrame:
    return ERFrame(
        image=np.zeros((4, 6, 3), dtype=np.uint8),
        t_sec=t_sec,
        camera="third_person_cam",
        label=label,
    )


def _task() -> AgentTask:
    return AgentTask(
        task_id="e1-007",
        instance_index=7,
        robot_model="franka_panda",
        task_type="pick_and_place",
        target_shape="cylinder",
        goal_sentence="Lift the cylinder and place it on the marked spot.",
        params_sha256=SHA,
        scene={"seed": 1, "nested": {"a": [1, 2.5, None]}},
    )


def test_agent_task_is_closed_and_frozen() -> None:
    task = _task()
    with pytest.raises(ValidationError):
        AgentTask.model_validate({**task.model_dump(), "material": "steel"})
    with pytest.raises(ValidationError):
        AgentTask.model_validate({**task.model_dump(), "target_shape": "torus"})
    with pytest.raises(ValidationError):
        AgentTask.model_validate({**task.model_dump(), "params_sha256": "xyz"})
    with pytest.raises(ValidationError):
        task.task_id = "other"  # pyright: ignore[reportAttributeAccessIssue]


def test_attempt_observation_has_frames_and_a_key_and_never_an_outcome() -> None:
    frames = tuple(_frame(f"A1F{j}", t) for j, t in enumerate((0.0, 3.34, 6.68, 10.0)))
    obs = AttemptObservation(frames=frames, attempt_key=SHA)
    assert obs.frame_times_sec == (0.0, 3.34, 6.68, 10.0)
    assert obs.frame_sha256s == tuple(f.image_sha256 for f in frames)
    assert not {"outcome", "task_success", "failure_mode"} & set(dir(obs))
    with pytest.raises(ValueError, match="at least one"):
        AttemptObservation(frames=(), attempt_key=SHA)
    with pytest.raises(ValueError, match="decrease"):
        AttemptObservation(frames=(frames[1], frames[0]), attempt_key=SHA)


def test_run_state_defaults_are_per_instance() -> None:
    a, b = AgentRunState(task_id="t1"), AgentRunState(task_id="t2")
    a.returned_ids.add("case-1")
    a.tool_calls_used += 1
    assert b.returned_ids == set() and b.tool_calls_used == 0


class _Toolbox:
    @property
    def declarations(self) -> tuple[ERToolDeclaration, ...]:
        return ()

    def execute(self, call: ERToolCall, run_state: AgentRunState) -> ERToolResult:
        run_state.tool_calls_used += 1
        return ERToolResult(call_id=call.call_id, name=call.name, text="ok")


class _Runner:
    def run(self, task: AgentTask, args: RunAttemptArgs) -> AttemptObservation:
        return AttemptObservation(frames=(_frame("A1F0", 0.0),), attempt_key=SHA)


class _Vault:
    def reveal(self, attempt_key: str) -> AttemptOutcome:
        return AttemptOutcome(task_success=True, failure_mode=FailureMode.none, duration_sec=9.5)


def test_protocols_are_runtime_checkable() -> None:
    assert isinstance(_Toolbox(), AgentToolbox)
    assert isinstance(_Runner(), AttemptRunner)
    assert isinstance(_Vault(), OutcomeVault)
    assert not isinstance(_Runner(), OutcomeVault)  # the runner cannot open sealed outcomes
    assert not isinstance(_Vault(), AttemptRunner)
    assert AttemptOutcome is ERAttemptOutcome
    state = AgentRunState(task_id="t")
    result = _Toolbox().execute(ERToolCall(call_id="c", name="outcome_stats"), state)
    assert result.text == "ok" and state.tool_calls_used == 1
    assert issubclass(AttemptInfrastructureError, RuntimeError)


def test_importing_agentic_base_keeps_mujoco_and_glfw_out() -> None:
    code = (
        "import sys; import robosearch.agentic.base; "
        "bad = [m for m in ('mujoco', 'glfw') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
