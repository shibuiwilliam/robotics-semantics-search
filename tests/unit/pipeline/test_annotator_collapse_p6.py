"""Stack collapse vs dropped target in the annotator's captions (review P6-RV finding 2).

For ``stack`` the failure mode ``drop`` covers two physically different failures of the outcome
monitor (``sim.controllers.outcomes``): a base collapse (``collapse_onset_sec``) and the target
falling from the gripper (``drop_onset_sec``). The annotator reads the monitor's metrics from the
episode's ``ground_truth.json`` (catalog-free) and narrates "the stack collapsing" only for a
collapse; without the metrics it falls back to the episode's events (no ``GRASP_LOSS`` and no
``OBJECT_DROP`` = the gripper never lost the object). ``push_slide`` needs no such fact: its
monitor tracks no grasp, so its ``drop`` is always a topple.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.pipeline._annotate.config import (
    annotation_identity,
    identity_sha256,
    load_annotator_config,
)
from robosearch.pipeline._vlm.config import default_vlm_config
from robosearch.pipeline.annotator import (
    AnnotationContext,
    annotate_episode,
    needs_scene_collapse,
    read_outcome_metrics,
    scene_collapse_from,
)
from robosearch.pipeline.captioner_template import default_caption_templates
from robosearch.pipeline.physics_events import default_physics_event_config
from robosearch.pipeline.sax_encoder import DEFAULT_SAX_CONFIG
from robosearch.pipeline.segmenter import DEFAULT_WINDOWING_CONFIG
from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from tests.p6_fixtures import entities_for
from tests.unit.pipeline.test_annotator_entities_p6 import scenario_xml
from tests.unit.pipeline.test_annotator_support import RUN_ID, make_lake

pytestmark = pytest.mark.unit

TEMPLATES = default_caption_templates()
Tok = PhysicsEventType
COLLAPSE_EN = "The episode fails due to the stack collapsing."
COLLAPSE_JA = "エピソードは積み上げの崩れにより失敗した。"
DROP_EN = "The episode fails due to an object drop."
DROP_JA = "エピソードは物体の落下により失敗した。"


def _context() -> AnnotationContext:
    cfg = load_annotator_config()
    vlm = default_vlm_config().model_copy(update={"enabled": False})
    events = default_physics_event_config()
    identity = annotation_identity(
        config=cfg, windowing=DEFAULT_WINDOWING_CONFIG, events=events, sax=DEFAULT_SAX_CONFIG,
        templates=TEMPLATES, vlm=vlm, captioner_identity=None,
    )  # fmt: skip
    return AnnotationContext(
        config=cfg, windowing=DEFAULT_WINDOWING_CONFIG, events=events, sax=DEFAULT_SAX_CONFIG,
        templates=TEMPLATES, vlm=vlm, config_sha256=identity_sha256(identity),
    )  # fmt: skip


def _episode(lake: LakePaths) -> EpisodeRecord:
    (ep,) = Catalog(lake).query_episodes(run_id=RUN_ID)
    return ep


def ev(token: PhysicsEventType, t: float = 1.0) -> TimedPhysicsEvent:
    return TimedPhysicsEvent(t_sec=t, token=token, magnitude=1.0)


GRIPPER_KEPT = [ev(Tok.CONTACT_START), ev(Tok.GRASP_ACQUIRED, 1.1), ev(Tok.CONTACT_END, 3.0)]
GRIPPER_LOST = [*GRIPPER_KEPT, ev(Tok.GRASP_LOSS, 3.0)]


# ------------------------------------------------------------------------------ pure rule
@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        # the real probe stack drop episode: a free fall, no base displaced -> not a collapse
        ({"drop_onset_sec": 3.51, "max_base_displacement_m": 0.0012, "max_base_tilt_deg": 0.16},
         False),
        ({"collapse_onset_sec": 4.2, "max_base_displacement_m": 0.05}, True),
        # both: the earliest onset is the classified cause; a tie goes to the grasp loss
        ({"collapse_onset_sec": 4.2, "drop_onset_sec": 5.0, "max_base_displacement_m": 0.05}, True),
        ({"collapse_onset_sec": 4.2, "drop_onset_sec": 3.0, "max_base_displacement_m": 0.05},
         False),
        ({"collapse_onset_sec": 4.2, "drop_onset_sec": 4.2, "max_base_displacement_m": 0.05},
         False),
        ({"collapse_onset_sec": 4.2, "slip_onset_sec": 2.0, "drop_onset_sec": 4.5,
          "max_base_displacement_m": 0.05}, False),
        ({"collapse_onset_sec": None, "max_base_displacement_m": 0.0}, False),
    ],
)  # fmt: skip
def test_collapse_from_the_outcome_metrics(metrics: dict[str, Any], expected: bool) -> None:
    # the metrics decide, whatever the gripper events say
    assert scene_collapse_from(metrics, GRIPPER_KEPT) is expected
    assert scene_collapse_from(metrics, GRIPPER_LOST) is expected


@pytest.mark.parametrize("metrics", [None, {}, {"final_xy_error_m": 0.01, "n_steps": 3}])
def test_fallback_without_collapse_metrics_reads_the_events(
    metrics: dict[str, Any] | None,
) -> None:
    assert scene_collapse_from(metrics, GRIPPER_KEPT) is True
    assert scene_collapse_from(metrics, GRIPPER_LOST) is False
    assert scene_collapse_from(metrics, [*GRIPPER_KEPT, ev(Tok.OBJECT_DROP, 3.0)]) is False
    assert scene_collapse_from(metrics, []) is True


def _ep(task: str, mode: FailureMode) -> EpisodeRecord:
    return EpisodeRecord.model_construct(task_type=task, failure_mode=mode)


def test_only_a_conditional_task_failure_needs_the_fact() -> None:
    assert needs_scene_collapse(_ep("stack", FailureMode.drop), TEMPLATES)
    for task, mode in (
        ("stack", FailureMode.slip),
        ("stack", FailureMode.none),
        ("push_slide", FailureMode.drop),  # unconditional topple wording
        ("bin_place", FailureMode.drop),
        ("pick_and_place", FailureMode.drop),
        ("lift_and_hold_with_disturbance", FailureMode.drop),
    ):
        assert not needs_scene_collapse(_ep(task, mode), TEMPLATES), (task, mode)


# ------------------------------------------------------------------------- annotator wiring
def _stack_episode(tmp_path: Path, mode: FailureMode = FailureMode.drop) -> tuple[Any, Any]:
    tiny = make_lake(tmp_path, 1, rendered=())
    ep = _episode(tiny.lake)
    entities = entities_for("stack", "box", n_stack_base=2)
    write_bytes(str(tiny.lake.mjcf(ep.episode_id)), scenario_xml(entities).encode("utf-8"))
    stack = ep.model_copy(
        update={
            "task_type": "stack",
            "task_success": False,
            "failure_mode": mode,
            "controller_params": {"material_class": "wood", "controller_style": "nominal"},
        }
    )
    return tiny, stack


def _write_ground_truth(lake: LakePaths, eid: str, metrics: dict[str, Any] | str) -> None:
    body = metrics if isinstance(metrics, str) else json.dumps(
        {"outcome": {"failure_mode": "drop", "metrics": metrics, "task_success": False}}
    )  # fmt: skip
    write_bytes(str(lake.ground_truth(eid)), body.encode("utf-8"))


@pytest.mark.parametrize(
    ("metrics", "en_end", "ja_end"),
    [
        ({"collapse_onset_sec": 3.9, "max_base_displacement_m": 0.04}, COLLAPSE_EN, COLLAPSE_JA),
        ({"drop_onset_sec": 1.9, "max_base_displacement_m": 0.001}, DROP_EN, DROP_JA),
    ],
)
def test_annotator_narrates_a_collapse_only_for_a_collapse(
    tmp_path: Path, metrics: dict[str, Any], en_end: str, ja_end: str
) -> None:
    tiny, stack = _stack_episode(tmp_path)
    _write_ground_truth(tiny.lake, stack.episode_id, metrics)
    result = annotate_episode(stack, tiny.lake, _context())
    assert result.record.segments
    for seg in result.record.segments:
        assert seg.auto_caption_en.endswith(en_end), seg.auto_caption_en
        assert seg.auto_caption_ja.endswith(ja_end), seg.auto_caption_ja
    assert "outcome_metrics_unavailable" not in result.notes


@pytest.mark.parametrize("body", [None, "{not json", json.dumps({"outcome": "x"})])
def test_unreadable_ground_truth_falls_back_to_the_events(tmp_path: Path, body: str | None) -> None:
    """The tiny lake's rollout slips out of the gripper (GRASP_LOSS): with no usable metrics the
    fallback says "not a collapse" and the generic drop wording is used; the note is recorded."""
    tiny, stack = _stack_episode(tmp_path)
    if body is not None:
        _write_ground_truth(tiny.lake, stack.episode_id, body)
    result = annotate_episode(stack, tiny.lake, _context())
    tokens = " ".join(s.event_sequence_tokens for s in result.record.segments)
    assert "GRASP_LOSS" in tokens  # the precondition of the fallback verdict
    for seg in result.record.segments:
        assert seg.auto_caption_en.endswith(DROP_EN)
        assert seg.auto_caption_ja.endswith(DROP_JA)
    assert "outcome_metrics_unavailable" in result.notes


def test_metrics_are_read_only_when_the_wording_depends_on_them(tmp_path: Path) -> None:
    """A stack slip failure, a push_slide drop and every legacy episode never read
    ``ground_truth.json`` (a corrupt one changes nothing and adds no note)."""
    tiny, stack = _stack_episode(tmp_path, FailureMode.slip)
    eid = stack.episode_id
    before = annotate_episode(stack, tiny.lake, _context())
    _write_ground_truth(tiny.lake, eid, "{corrupt")
    after = annotate_episode(stack, tiny.lake, _context())
    assert after.record.segments == before.record.segments
    assert "outcome_metrics_unavailable" not in after.notes
    push = stack.model_copy(update={"task_type": "push_slide", "failure_mode": FailureMode.drop})
    res = annotate_episode(push, tiny.lake, _context())
    assert all(
        s.auto_caption_en.endswith("The episode fails due to the object toppling.")
        for s in res.record.segments
    )
    assert "outcome_metrics_unavailable" not in res.notes
    legacy = _episode(tiny.lake)  # pick_and_place, legacy controller_params
    assert (
        "outcome_metrics_unavailable" not in annotate_episode(legacy, tiny.lake, _context()).notes
    )


def test_read_outcome_metrics(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 1, rendered=())
    eid = tiny.ids[0]
    notes: list[str] = []
    assert read_outcome_metrics(tiny.lake, eid, notes) is None
    assert notes == ["outcome_metrics_unavailable"]
    _write_ground_truth(tiny.lake, eid, {"collapse_onset_sec": 1.5, "n_steps": 10})
    assert read_outcome_metrics(tiny.lake, eid) == {"collapse_onset_sec": 1.5, "n_steps": 10}
