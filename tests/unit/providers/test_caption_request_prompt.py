"""``CaptionRequest.prompt`` override field (ADR-0004): default, carried value, validation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from robosearch.providers.base import CaptionRequest, PhysicsFacts


def _facts() -> PhysicsFacts:
    return PhysicsFacts(
        robot_model="franka_panda",
        mjcf_entities=("object_box", "table_top"),
        event_sequence_tokens="CONTACT_START GRASP_ACQUIRED",
        peak_contact_force_n=12.5,
        task_success=True,
    )


def _frame() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_prompt_defaults_to_none() -> None:
    request = CaptionRequest(frames=(_frame(),), timestamps_sec=(0.5,), facts=_facts())
    assert request.prompt is None
    assert request.language == "en"  # existing defaults are unchanged


def test_prompt_is_carried_verbatim() -> None:
    text = "Describe the segment. Robot: Franka Panda.\nOutput only the caption text."
    request = CaptionRequest(frames=(_frame(),), timestamps_sec=(0.5,), facts=_facts(), prompt=text)
    assert request.prompt == text  # no stripping or rewriting


@pytest.mark.parametrize("blank", ["", " ", "\n\t "])
def test_blank_prompt_is_rejected(blank: str) -> None:
    with pytest.raises(ValueError, match="prompt must be non-empty"):
        CaptionRequest(frames=(_frame(),), timestamps_sec=(0.5,), facts=_facts(), prompt=blank)


def test_prompt_field_is_frozen() -> None:
    request = CaptionRequest(frames=(_frame(),), timestamps_sec=(0.5,), facts=_facts(), prompt="p")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.prompt = "other"  # type: ignore[misc]
