"""The adapter from the sim attempt client to the agentic Protocols."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from robosearch.agentic.adapter import SimAttemptAdapter, to_er_frame, to_observation
from robosearch.agentic.base import AttemptInfrastructureError, AttemptRunner
from robosearch.agentic.loop import InitialFrameSource
from robosearch.schemas.er import RunAttemptArgs
from robosearch.sim.attempt import AttemptFrame, AttemptResult, AttemptRunError
from tests.unit.agentic._fakes import GOOD_KNOBS, make_task

pytestmark = pytest.mark.unit

KNOBS = RunAttemptArgs.model_validate(GOOD_KNOBS)


class Client:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, RunAttemptArgs | None]] = []

    def run(self, task: Any, args: RunAttemptArgs, *, attempt_index: int = 1) -> AttemptResult:
        del task
        if self.error:
            raise self.error
        self.calls.append(("run", args))
        frames = tuple(
            AttemptFrame(
                np.full((6, 8, 3), 10 * j, dtype=np.uint8),
                t,
                "third_person_cam",
                f"A{attempt_index}F{j}",
            )
            for j, t in enumerate([0.0, 1.0, 2.0, 3.0])
        )
        return AttemptResult(frames=frames, attempt_key="ab" * 32)

    def run_reference(self, task: Any) -> str:
        del task
        if self.error:
            raise self.error
        self.calls.append(("reference", None))
        return "cd" * 32

    def render_initial(self, task: Any) -> AttemptFrame:
        del task
        if self.error:
            raise self.error
        self.calls.append(("initial", None))
        return AttemptFrame(np.full((6, 8, 3), 7, dtype=np.uint8), 0.0, "third_person_cam", "I0")


def test_frames_keep_pixels_times_labels_and_digests() -> None:
    result = Client().run(make_task(), KNOBS)
    observation = to_observation(result)
    assert observation.attempt_key == "ab" * 32
    assert observation.frame_times_sec == (0.0, 1.0, 2.0, 3.0)
    for frame, converted in zip(result.frames, observation.frames, strict=True):
        assert converted.label == frame.label and converted.camera == frame.camera
        assert converted.image_sha256 == frame.image_sha256  # the same pixels, the same digest
    assert to_er_frame(result.frames[1]).text == "A1F1 t=1.000s"


def test_the_adapter_satisfies_the_protocols_and_maps_worker_errors() -> None:
    adapter = SimAttemptAdapter(Client())
    assert isinstance(adapter, AttemptRunner) and isinstance(adapter, InitialFrameSource)
    assert adapter.run(make_task(), KNOBS).attempt_key == "ab" * 32
    assert adapter.run_reference(make_task()) == "cd" * 32
    broken = SimAttemptAdapter(Client(AttemptRunError("deadline")))
    with pytest.raises(AttemptInfrastructureError, match="deadline"):
        broken.run(make_task(), KNOBS)
    with pytest.raises(AttemptInfrastructureError, match="deadline"):
        broken.run_reference(make_task())
    with pytest.raises(AttemptInfrastructureError):
        broken.initial_frame(make_task())


def test_the_initial_frame_is_the_dedicated_t0_render_not_an_attempt() -> None:
    client = Client()
    frame = SimAttemptAdapter(client).initial_frame(make_task())
    assert frame.label == "I0-initial-scene" and frame.t_sec == 0.0
    assert frame.camera == "third_person_cam"
    assert client.calls == [("initial", None)]  # no attempt ran, so no sealed outcome was written
