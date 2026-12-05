"""VLM captioner stage (CLAUDE.md 2.2, 4.4 item 3, ADR-0004): eligibility, keyframes, prompt A2,
post-check wiring, template fallback and the batch driver. Hermetic: a fake captioner only.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from robosearch.pipeline._vlm.config import (
    DEFAULT_VLM_CONFIG_PATH,
    VlmCaptionerConfig,
    default_vlm_config,
    load_vlm_config,
)
from robosearch.pipeline._vlm.keyframes import select_keyframes
from robosearch.pipeline._vlm.prompt import build_prompt
from robosearch.pipeline.captioner_template import (
    CaptionFacts,
    caption_segment,
    default_caption_templates,
)
from robosearch.pipeline.vlm_captioner import (
    LakeKeyframeMedia,
    VlmCaptionResult,
    VlmJob,
    apply_result,
    caption_segment_with_vlm,
    caption_segments_with_vlm,
    ineligibility_reason,
    is_eligible,
)
from robosearch.providers.base import (
    CaptionRequest,
    CaptionResult,
    ClosableProviderMixin,
    ProviderInfo,
)
from robosearch.providers.mock import MockCaptioner
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import CaptionSource, SegmentDocument
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Tier
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import VideoWriter
from robosearch.storage.zarr_store import (
    EpisodeArrays,
    open_telemetry,
    write_episode,
    write_frame_timestamps,
)
from tests.unit.schemas._examples import segment_data

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

FIXTURE: Final = Path(__file__).resolve().parents[2] / "fixtures" / "vlm" / "p2s3_bakeoff.json"
CFG_ON: Final = default_vlm_config().model_copy(update={"enabled": True})
FPS: Final = 30.0
THIRD: Final = "file:///data/lake/video/third.mp4"  # never opened: the fake media ignores URIs


# ------------------------------------------------------------------------------------ fakes
class FakeStream:
    def __init__(self, timestamps: F64) -> None:
        self._ts = timestamps
        self.read: list[tuple[int, ...]] = []

    @property
    def timestamps_sec(self) -> F64:
        return self._ts

    def read_frames(self, indices: Sequence[int]) -> U8:
        self.read.append(tuple(int(i) for i in indices))
        out = np.zeros((len(indices), 24, 32, 3), dtype=np.uint8)
        for n, i in enumerate(indices):
            out[n] = i % 256
        return out


class FakeMedia:
    def __init__(self, timestamps: F64 | None, *, error: Exception | None = None) -> None:
        self.stream = None if timestamps is None else FakeStream(timestamps)
        self.error = error
        self.opened: list[tuple[str, str]] = []

    def open_stream(self, episode_id: str, camera: str) -> FakeStream | None:
        self.opened.append((episode_id, camera))
        if self.error is not None:
            raise self.error
        return self.stream


def _info() -> ProviderInfo:
    return ProviderInfo(provider="mock", model="fake-vlm", tier=Tier.MOCK, task="captioner")


class FakeCaptioner(ClosableProviderMixin):
    """Prompt-aware fake VLM: ``respond(request)`` returns the caption text (or raises)."""

    def __init__(self, respond: Callable[[CaptionRequest], str]) -> None:
        self._respond = respond
        self.requests: list[CaptionRequest] = []
        self.timeouts: list[float | None] = []

    @property
    def info(self) -> ProviderInfo:
        return _info()

    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        self.requests.append(request)
        self.timeouts.append(timeout_sec)
        return CaptionResult(text=self._respond(request), language="en", model=_info())


def _forbidden(request: CaptionRequest) -> str:
    pytest.fail("the VLM must not be called for this segment")  # BaseException: not swallowed


def faithful(request: CaptionRequest) -> str:
    """A caption built from the facts the PROMPT carries (proves the prompt injects them)."""
    assert request.prompt is not None
    lines = dict(re.findall(r"^- ([a-z ]+): (.*)$", request.prompt, flags=re.M))
    events = lines["physics events in time order"]
    sentence = "No physics events occur." if events == "none" else events.capitalize() + "."
    return (
        f"The {lines['robot']} works near the {lines['scene entities'].split(',')[0]}. "
        f"{sentence} The peak contact force is {lines['peak contact force']}."
    )


# ---------------------------------------------------------------------------------- builders
_SEGMENT_DEFAULTS: Final[dict[str, Any]] = {
    "segment_type": "event_phase",
    "phase": "CONTACT",
    "tokens": "CONTACT_START FORCE_SPIKE_Z",
    "success": True,
    "failure_mode": "none",
    "robot": "franka_panda",
    "entities": ("object_box", "table_top"),
    "rendered": True,
    "start": 1.0,
    "end": 3.0,
    "peak": 31.2,
}


def make_segment(**overrides: Any) -> SegmentDocument:
    """A valid ``SegmentDocument``; keywords override ``_SEGMENT_DEFAULTS``."""
    o = {**_SEGMENT_DEFAULTS, **overrides}
    data: dict[str, Any] = copy.deepcopy(segment_data())
    data["segment_type"] = o["segment_type"]
    data["phase_label"] = o["phase"] if o["segment_type"] == "event_phase" else None
    data["start_sec"], data["end_sec"] = o["start"], o["end"]
    data["event_sequence_tokens"] = o["tokens"]
    data["mjcf_entities"] = list(o["entities"])
    data["params"].update(
        robot_model=o["robot"], task_success=o["success"], failure_mode=o["failure_mode"]
    )
    data["sensor_stats"]["peak_contact_force_n"] = o["peak"]
    data["sensor_stats"]["peak_slip_velocity_mps"] = 0.0
    if o["rendered"]:
        data["uris"]["video_third_person_uri"] = THIRD
    return SegmentDocument.model_validate(data)


def timed(*pairs: tuple[float, str]) -> list[TimedPhysicsEvent]:
    return [
        TimedPhysicsEvent(t_sec=t, token=PhysicsEventType(tok), magnitude=1.5) for t, tok in pairs
    ]


def timestamps(n: int = 150) -> F64:
    return np.arange(n, dtype=np.float64) / FPS


def template_en(segment: SegmentDocument, events: Sequence[TimedPhysicsEvent] = ()) -> str:
    facts = CaptionFacts.from_segment(segment, list(events) if events else None)
    return caption_segment(facts, language="en")


# --------------------------------------------------------------------------------- config
def test_shipped_config_is_off_by_default_and_matches_the_adr() -> None:
    cfg = load_vlm_config(DEFAULT_VLM_CONFIG_PATH)
    assert cfg.enabled is False
    assert cfg.event_phase_only is True
    assert (cfg.camera, cfg.keyframes, cfg.timeout_sec, cfg.max_new_tokens) == (
        "third_person_cam", 6, 30.0, 96,
    )  # fmt: skip
    assert cfg.check.max_words == 66 and cfg.prompt.max_words == 60


def test_config_rejects_unknown_keys_bad_placeholders_and_bad_bounds(tmp_path: Path) -> None:
    raw: dict[str, Any] = yaml.safe_load(DEFAULT_VLM_CONFIG_PATH.read_text(encoding="utf-8"))

    def write(**patch: Any) -> Path:
        merged = {**copy.deepcopy(raw), **patch}
        path = tmp_path / "cfg.yaml"
        path.write_text(json.dumps(merged), encoding="utf-8")  # JSON is YAML
        return path

    with pytest.raises(ValueError, match="extra"):
        load_vlm_config(write(surprise=1))
    bad_prompt = {**raw["prompt"], "template": raw["prompt"]["template"] + " {unknown}"}
    with pytest.raises(ValueError, match="unknown placeholder"):
        load_vlm_config(write(prompt=bad_prompt))
    missing = {**raw["prompt"], "template": "no facts here"}
    with pytest.raises(ValueError, match="missing placeholders"):
        load_vlm_config(write(prompt=missing))
    with pytest.raises(ValueError, match="keyframes"):
        load_vlm_config(write(keyframes=12))
    with pytest.raises(ValueError, match="event_frames"):
        load_vlm_config(write(event_frames=7))


# -------------------------------------------------------------------------- eligibility
@pytest.mark.parametrize(
    ("segment_type", "with_events", "rendered", "enabled", "phase_only", "reason"),
    [
        ("event_phase", False, True, True, True, None),
        ("event_phase", True, True, True, True, None),
        ("event_phase", False, True, True, False, None),  # event_phase needs no event
        ("sliding_2s", True, True, True, False, None),
        ("sliding_6s", True, True, True, False, None),
        ("sliding_2s", True, True, True, True, "not_event_phase"),
        ("sliding_2s", False, True, True, False, "no_events"),
        ("event_phase", True, False, True, True, "not_rendered"),
        ("sliding_2s", True, False, True, False, "not_rendered"),
        ("event_phase", True, True, False, True, "disabled"),
    ],
)
def test_eligibility_truth_table(
    segment_type: str,
    with_events: bool,
    rendered: bool,
    enabled: bool,
    phase_only: bool,
    reason: str | None,
) -> None:
    seg = make_segment(
        segment_type=segment_type,
        phase="CONTACT",
        tokens="CONTACT_START" if with_events else "",
    )
    events = timed((1.2, "CONTACT_START")) if with_events else []
    cfg = default_vlm_config().model_copy(
        update={"enabled": enabled, "event_phase_only": phase_only}
    )
    assert ineligibility_reason(seg, events, rendered, config=cfg) == reason
    assert is_eligible(seg, events, rendered, config=cfg) is (reason is None)


def test_events_given_only_as_timed_events_make_a_sliding_segment_eligible() -> None:
    seg = make_segment(segment_type="sliding_2s", tokens="")
    cfg = CFG_ON.model_copy(update={"event_phase_only": False})
    assert is_eligible(seg, timed((1.5, "FORCE_SPIKE_Z")), True, config=cfg)
    assert not is_eligible(seg, [], True, config=cfg)


def test_default_config_makes_nothing_eligible() -> None:
    assert not is_eligible(make_segment(), timed((1.2, "CONTACT_START")), True)


def test_non_rendered_segments_never_reach_the_vlm() -> None:
    seg = make_segment(rendered=False)
    cap = FakeCaptioner(_forbidden)
    media = FakeMedia(timestamps())
    res = caption_segment_with_vlm(seg, timed((1.2, "CONTACT_START")), cap, media, config=CFG_ON)
    assert res.status == "skipped" and res.reasons == ("not_rendered",) and not res.called
    assert cap.requests == [] and media.opened == []  # not even the video was opened
    assert res.caption_en == seg.auto_caption_en and res.caption_source is seg.caption_source
    assert apply_result(seg, res) is seg


def test_ineligible_sliding_segment_never_reaches_the_vlm() -> None:
    seg = make_segment(segment_type="sliding_2s", tokens="")
    cap = FakeCaptioner(_forbidden)
    res = caption_segment_with_vlm(
        seg, [], cap, FakeMedia(timestamps()),
        config=CFG_ON.model_copy(update={"event_phase_only": False}),
    )  # fmt: skip
    assert res.status == "skipped" and res.reasons == ("no_events",)


def test_disabled_config_never_calls_the_vlm_even_for_event_phase() -> None:
    cap = FakeCaptioner(_forbidden)
    res = caption_segment_with_vlm(
        make_segment(), [], cap, FakeMedia(timestamps()), config=default_vlm_config()
    )
    assert res.status == "skipped" and res.reasons == ("disabled",)


# ---------------------------------------------------------------------------------- keyframes
def _window(ts: F64, start: float, end: float) -> F64:
    return ts[(ts >= start) & (ts <= end)]


def test_keyframes_event_times_first_then_uniform_fill() -> None:
    ts = timestamps()
    plan = select_keyframes(ts, 1.0, 3.0, [1.5, 2.2], 6)
    assert plan.times_sec[0] == pytest.approx(1.0) and plan.times_sec[-1] == pytest.approx(3.0)
    for t in (1.5, 2.2):  # the nearest persisted frame of each event is chosen
        assert min(abs(np.array(plan.times_sec) - t)) <= 0.5 / FPS + 1e-9
    assert len(plan.indices) == 6
    assert all(plan.times_sec[i] < plan.times_sec[i + 1] for i in range(5))
    assert plan.times_sec == tuple(float(ts[i]) for i in plan.indices)  # persisted values


def test_keyframes_no_events_is_uniform_with_first_and_last() -> None:
    plan = select_keyframes(timestamps(), 1.0, 3.0, [], 6)
    idx = np.array(plan.indices)
    assert idx[0] == 30 and idx[-1] == 90
    assert np.ptp(np.diff(idx)) <= 1  # uniform up to rounding


def test_keyframes_event_cap_keeps_the_earliest_events() -> None:
    ts = timestamps()
    events = [1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]
    plan = select_keyframes(ts, 1.0, 3.0, events, 6)
    chosen = np.array(plan.times_sec)
    for t in events[:4]:
        assert min(abs(chosen - t)) <= 0.5 / FPS + 1e-9
    assert plan.times_sec[0] == pytest.approx(1.0) and plan.times_sec[-1] == pytest.approx(3.0)


def test_keyframes_small_windows_and_empty_windows() -> None:
    ts = timestamps()
    few = select_keyframes(ts, 1.0, 1.0 + 3.5 / FPS, [1.02], 6)
    assert len(few.indices) == 4 and few.indices == (30, 31, 32, 33)
    assert select_keyframes(ts, 10.0, 11.0, [10.5], 6).indices == ()
    assert select_keyframes(ts[:0], 0.0, 1.0, [], 6).indices == ()
    with pytest.raises(ValueError, match="count"):
        select_keyframes(ts, 0.0, 1.0, [], 0)
    with pytest.raises(ValueError, match="max_event_frames"):
        select_keyframes(ts, 0.0, 1.0, [], 4, max_event_frames=5)


def test_keyframes_ignore_events_outside_the_window_and_non_finite_times() -> None:
    ts = timestamps()
    plan = select_keyframes(ts, 1.0, 3.0, [0.2, 4.0, float("nan"), float("inf")], 6)
    assert len(plan.indices) == 6
    assert plan == select_keyframes(ts, 1.0, 3.0, [], 6)


@st.composite
def _scenes(draw: st.DrawFn) -> tuple[F64, float, float, list[float], int, int]:
    gaps = draw(st.lists(st.floats(0.005, 0.2), min_size=1, max_size=160))
    ts = np.cumsum(np.array(gaps, dtype=np.float64))
    lo, hi = float(ts[0]) - 0.1, float(ts[-1]) + 0.1
    start = draw(st.floats(lo, hi))
    end = draw(st.floats(start, hi))
    events = draw(st.lists(st.floats(lo, hi), max_size=10))
    count = draw(st.integers(4, 8))
    cap = draw(st.integers(0, count))
    return ts, start, end, events, count, cap


@settings(max_examples=250, deadline=None)
@given(_scenes())
def test_keyframe_properties(scene: tuple[F64, float, float, list[float], int, int]) -> None:
    ts, start, end, events, count, cap = scene
    plan = select_keyframes(ts, start, end, events, count, max_event_frames=cap)
    window = _window(ts, start, end)
    # persisted timestamps inside the window, unique, strictly time ordered, at most `count`
    assert len(plan.indices) == len(set(plan.indices)) <= count
    assert len(plan.indices) == min(count, window.shape[0])
    assert all(float(ts[i]) == t for i, t in zip(plan.indices, plan.times_sec, strict=True))
    assert all(start <= t <= end for t in plan.times_sec)
    assert list(plan.indices) == sorted(plan.indices)
    assert all(t in set(ts.tolist()) for t in plan.times_sec)
    # events are covered first: the nearest frame of each of the first `cap` distinct events
    inside = sorted(t for t in events if start <= t <= end) if window.shape[0] else []
    wanted: list[int] = []
    for t in inside:
        j = int(np.argmin(np.abs(window - t)))  # argmin: earliest on ties
        if j not in wanted:
            wanted.append(j)
        if len(wanted) >= cap:
            break
    if window.shape[0] > count:
        picked = {float(window[j]) for j in wanted[:cap]}
        assert picked <= set(plan.times_sec)
        if count - len(wanted) >= 2:  # room for the uniform part: first and last frame stay
            assert float(window[0]) in plan.times_sec and float(window[-1]) in plan.times_sec


@settings(max_examples=100, deadline=None)
@given(_scenes())
def test_keyframe_selection_is_deterministic(
    scene: tuple[F64, float, float, list[float], int, int],
) -> None:
    ts, start, end, events, count, cap = scene
    a = select_keyframes(ts, start, end, events, count, max_event_frames=cap)
    b = select_keyframes(ts.copy(), start, end, list(reversed(events)), count, max_event_frames=cap)
    assert a == b  # event order does not matter


# -------------------------------------------------------------------------------- prompt A2
def test_prompt_equals_the_bakeoff_prompt_a2_on_real_segments() -> None:
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert len(doc["expected_a2_prompts"]) == 12
    for sid, expected in doc["expected_a2_prompts"].items():
        s = doc["samples"][sid]
        got = build_prompt(
            robot_model=s["robot_model"],
            mjcf_entities=s["mjcf_entities"],
            event_sequence_tokens=s["event_sequence_tokens"],
            peak_contact_force_n=s["peak_contact_force_n"],
            task_success=s["task_success"],
            keyframe_times_sec=s["keyframe_times_sec"],
            config=default_vlm_config().prompt,
        )
        assert got == expected, sid


def test_prompt_uses_readable_names_and_a_positive_instruction_only() -> None:
    p = build_prompt(
        robot_model="ur5e_2f85",
        mjcf_entities=("object_cylinder", "table_top", "ur5e_link3"),
        event_sequence_tokens="CONTACT_START TANGENTIAL_SLIP OBJECT_DROP",
        peak_contact_force_n=41.34,
        task_success=False,
        keyframe_times_sec=(0.0, 0.5, 1.0),
        config=default_vlm_config().prompt,
    )
    assert "- robot: UR5e" in p
    assert "- scene entities: cylinder, table" in p
    assert "contact starts; the object slips; the object is dropped" in p
    assert "- peak contact force: 41.3 N" in p and "- task success: no" in p
    assert "3 images" in p and "0.00s, 0.50s, 1.00s" in p
    assert "at most 60 words" in p and p.rstrip().endswith("Output only the caption text.")
    assert not re.search(r"[A-Za-z0-9]_[A-Za-z0-9]", p)  # no snake_case id
    assert not re.search(r"\b[A-Z]{3,}(?:_[A-Z]+)+\b", p)  # no event token
    assert not re.search(r"do not mention|mention only|not listed|must not mention", p, flags=re.I)


def test_prompt_with_unknown_robot_and_no_events_stays_readable() -> None:
    p = build_prompt(
        robot_model="acme_arm_7",
        mjcf_entities=(),
        event_sequence_tokens="",
        peak_contact_force_n=0.0,
        task_success=True,
        keyframe_times_sec=(0.0,),
        config=default_vlm_config().prompt,
    )
    assert "- robot: acme arm 7" in p
    assert "- scene entities: none listed" in p
    assert "- physics events in time order: none" in p


# ------------------------------------------------------------------- the accepted VLM path
def test_accepted_caption_is_appended_to_the_template_and_marked_vlm() -> None:
    seg = make_segment()
    events = timed((1.3, "CONTACT_START"), (2.1, "FORCE_SPIKE_Z"))
    cap = FakeCaptioner(faithful)
    media = FakeMedia(timestamps())
    res = caption_segment_with_vlm(seg, events, cap, media, config=CFG_ON)
    assert res.status == "accepted" and res.reasons == () and res.called
    tmpl = template_en(seg, events)
    assert res.vlm_text is not None
    assert res.caption_en == f"{tmpl} {res.vlm_text}"
    assert res.caption_source is CaptionSource.vlm
    out = apply_result(seg, res)
    assert out.auto_caption_en == res.caption_en and out.caption_source is CaptionSource.vlm
    assert out.auto_caption_ja == seg.auto_caption_ja  # the Japanese caption stays the template
    # the request: persisted keyframes, the prompt override, the configured timeout
    (req,) = cap.requests
    assert cap.timeouts == [30.0]
    assert media.opened == [(seg.episode_id, "third_person_cam")]
    assert len(req.frames) == 6 and req.timestamps_sec == res.keyframe_times_sec
    ts = set(timestamps().tolist())
    assert all(t in ts and 1.0 <= t <= 3.0 for t in req.timestamps_sec)
    assert req.prompt is not None and req.language == "en"
    assert "contact starts; a vertical (Z) force spike occurs" in req.prompt
    assert "- task success: yes" in req.prompt and "- robot: Franka Panda" in req.prompt
    assert req.facts.event_sequence_tokens == "CONTACT_START FORCE_SPIKE_Z"
    for t in (1.3, 2.1):  # event times are among the keyframes (nearest persisted frame)
        assert min(abs(np.array(req.timestamps_sec) - t)) <= 0.5 / FPS + 1e-9


def test_result_is_deterministic_and_idempotent_on_a_second_run() -> None:
    seg = make_segment()
    events = timed((1.3, "CONTACT_START"))
    first = caption_segment_with_vlm(
        seg, events, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
    )
    again = apply_result(seg, first)
    # re-running on the already-updated document must not append twice
    second = caption_segment_with_vlm(
        again, events, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
    )
    assert second.caption_en == first.caption_en and second.vlm_text == first.vlm_text
    assert apply_result(again, second) == again


def test_stale_vlm_caption_is_restored_when_a_rerun_is_rejected() -> None:
    seg = make_segment()
    ok = caption_segment_with_vlm(
        seg, [], FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
    )
    stale = apply_result(seg, ok)
    assert stale.caption_source is CaptionSource.vlm
    bad = caption_segment_with_vlm(
        stale, [], FakeCaptioner(lambda r: "The robot failed to lift the box."),
        FakeMedia(timestamps()), config=CFG_ON,
    )  # fmt: skip
    healed = apply_result(stale, bad)
    assert (
        healed.auto_caption_en == template_en(seg)
        and healed.caption_source is CaptionSource.template
    )


def test_mock_tier_captioner_output_passes_through_the_check() -> None:
    """ADR-0004: mock captioner text restates raw ids (franka_panda) -> rejected by Q4."""
    seg = make_segment()
    res = caption_segment_with_vlm(seg, [], MockCaptioner(), FakeMedia(timestamps()), config=CFG_ON)
    assert res.status == "rejected" and "Q4_raw_id" in res.reasons
    assert res.caption_en == template_en(seg) and res.caption_source is CaptionSource.template


# ----------------------------------------------------------- contradictions -> the template
_TOK = "CONTACT_START FORCE_SPIKE_Z"
_REJECTIONS: Final[list[tuple[str, str, dict[str, Any]]]] = [
    ("R1_fail_claim", "The robot fails to lift the box.", {}),
    (
        "R2_success_claim",
        "The robot successfully lifts the box.",
        {"success": False, "failure_mode": "collision"},
    ),
    (
        "R3_wrong_timeout",
        "The episode ends in a timeout.",
        {"success": False, "failure_mode": "collision"},
    ),
    ("R4_slip", "The box slips from the gripper.", {}),
    ("R4_drop", "The box is dropped on the table.", {}),
    ("R4_collision", "The arm collides with the table.", {}),
    ("R4_token", "OBJECT_DROP happens in the scene.", {}),
    ("R6_negated_present", "No slip occurs.", {"tokens": "CONTACT_START TANGENTIAL_SLIP"}),
    ("R7_wrong_robot", "A UR5e arm lifts the box.", {}),
    ("R8_wrong_object", "The robot lifts a red bottle.", {}),
    ("R9_number", "A force of 99 N acts on the box.", {}),
    ("Q1_repeat", "The robot lifts the box. The robot lifts the box.", {}),
    ("Q2_long", " ".join(f"{chr(97 + i % 26)}{chr(97 + i // 26)}x" for i in range(70)) + ".", {}),
    ("Q3_truncated", "The robot reaches toward the box and then", {}),
    ("Q4_raw_id", "The franka_panda reaches the box.", {}),
    ("Q5_non_english", "The robot reaches the box. ロボットが箱に届く。", {}),
]


@pytest.mark.parametrize(
    ("rule", "text", "overrides"), _REJECTIONS, ids=[r[0] for r in _REJECTIONS]
)
def test_contradicting_caption_is_rejected_and_replaced_by_the_template(
    rule: str, text: str, overrides: dict[str, Any]
) -> None:
    seg = make_segment(**{"tokens": _TOK, **overrides})
    cap = FakeCaptioner(lambda _r: text)
    res = caption_segment_with_vlm(seg, [], cap, FakeMedia(timestamps()), config=CFG_ON)
    assert len(cap.requests) == 1 and res.called  # the VLM did run; the check vetoed it
    assert res.status == "rejected" and rule in res.reasons
    assert res.vlm_text == text
    assert res.caption_en == template_en(seg) and text not in res.caption_en
    assert res.caption_source is CaptionSource.template
    out = apply_result(seg, res)
    assert out.auto_caption_en == template_en(seg) and out.caption_source is CaptionSource.template


# -------------------------------------------------------------------------- error handling
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ProviderUnavailableError("timed out after 30 s"), "error:ProviderUnavailableError"),
        (RuntimeError("model crashed"), "error:RuntimeError"),
        (ValueError("bad frames"), "error:ValueError"),
        (TimeoutError("slow"), "error:TimeoutError"),
    ],
)
def test_provider_errors_and_timeouts_fall_back_to_the_template(
    error: Exception, code: str
) -> None:
    seg = make_segment()

    def boom(_r: CaptionRequest) -> str:
        raise error

    res = caption_segment_with_vlm(
        seg, [], FakeCaptioner(boom), FakeMedia(timestamps()), config=CFG_ON
    )
    assert res.status == "error" and res.reasons == (code,) and res.called
    assert "timed out" not in repr(res.to_record())  # only the class name is recorded
    assert res.caption_en == template_en(seg) and res.caption_source is CaptionSource.template
    assert res.vlm_text is None


def test_empty_output_falls_back_to_the_template() -> None:
    class Blank(FakeCaptioner):
        def caption(self, request: CaptionRequest, *, timeout_sec: float | None = None) -> Any:
            return SimpleNamespace(text="  \n ", language="en")

    seg = make_segment()
    res = caption_segment_with_vlm(seg, [], Blank(faithful), FakeMedia(timestamps()), config=CFG_ON)
    assert res.status == "error" and res.reasons == ("empty_output",)
    assert res.caption_en == template_en(seg)


def test_missing_video_or_frames_and_media_errors_fall_back_without_calling_the_vlm() -> None:
    seg = make_segment()
    cap = FakeCaptioner(_forbidden)
    none = caption_segment_with_vlm(seg, [], cap, FakeMedia(None), config=CFG_ON)
    assert none.status == "error" and none.reasons == ("no_video",) and not none.called
    outside = caption_segment_with_vlm(
        seg, [], cap, FakeMedia(timestamps(20)), config=CFG_ON
    )  # the video ends at 0.63 s, the window starts at 1.0 s
    assert outside.reasons == ("no_frames",) and outside.caption_en == template_en(seg)
    failing = caption_segment_with_vlm(
        seg, [], cap, FakeMedia(timestamps(), error=OSError("disk gone")), config=CFG_ON
    )
    assert failing.reasons == ("error:OSError",) and failing.caption_en == template_en(seg)
    assert cap.requests == []


def test_a_bug_in_the_template_path_does_not_break_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import robosearch.pipeline.vlm_captioner as mod

    def broken(*_a: Any, **_k: Any) -> str:
        raise RuntimeError("template bug")

    monkeypatch.setattr(mod, "caption_segment", broken)
    seg = make_segment()
    res = caption_segment_with_vlm(
        seg,
        [],
        FakeCaptioner(lambda _r: "The robot fails."),
        FakeMedia(timestamps()),
        config=CFG_ON,
    )
    assert res.status == "rejected" and res.caption_en == seg.auto_caption_en


# ----------------------------------------------------------------------------------- batch
def _jobs() -> list[VlmJob]:
    ev = timed((1.3, "CONTACT_START"))
    return [
        VlmJob(
            make_segment(segment_type="sliding_2s", tokens="CONTACT_START"), ev
        ),  # not_event_phase
        VlmJob(make_segment(), ev),  # accepted
        VlmJob(make_segment(rendered=False), ev),  # not_rendered
        VlmJob(
            make_segment(tokens="CONTACT_START", start=0.5, end=2.5), ev
        ),  # rejected (see responder)
        VlmJob(make_segment(), ev, rendered=True),  # raises in the provider
        VlmJob(make_segment(start=40.0, end=42.0), ev),  # no frames (video is 5 s long)
    ]


def test_batch_counters_isolation_and_callbacks() -> None:
    calls = {"n": 0}

    def respond(request: CaptionRequest) -> str:
        calls["n"] += 1
        assert request.prompt is not None
        if calls["n"] == 2:
            return "The arm collides with the table."  # rejected by R4_collision
        if calls["n"] == 3:
            raise RuntimeError("provider exploded")
        return faithful(request)

    cap = FakeCaptioner(respond)
    seen: list[tuple[str, str]] = []
    report = caption_segments_with_vlm(
        _jobs(), cap, FakeMedia(timestamps()), config=CFG_ON,
        on_result=lambda job, res: seen.append((job.segment.segment_id, res.status)),
    )  # fmt: skip
    c = report.counters
    assert [r.status for r in report.results] == [
        "skipped", "accepted", "skipped", "rejected", "error", "error",
    ]  # fmt: skip
    assert (c.segments, c.eligible, c.called) == (6, 4, 3)
    assert (c.accepted, c.rejected, c.errors) == (1, 1, 2)
    assert c.skipped == {"not_event_phase": 1, "not_rendered": 1}
    assert c.rejected_by_rule == {"R4_collision": 1}
    assert c.errors_by_reason == {"error:RuntimeError": 1, "no_frames": 1}
    assert c.caption_seconds >= 0.0 and c.wall_seconds >= c.caption_seconds
    assert (
        len(seen) == 6 and len(cap.requests) == 3
    )  # only the 3 eligible, rendered, framed segments
    d = c.to_dict()
    assert d["accepted"] == 1 and d["skipped"] == {"not_event_phase": 1, "not_rendered": 1}
    for r in report.results:
        rec = r.to_record()
        assert "/" not in str(rec["reasons"]) and rec["status"] == r.status


def test_batch_survives_an_unexpected_exception_inside_one_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import robosearch.pipeline.vlm_captioner as mod

    real = mod.caption_segment_with_vlm
    n = {"i": 0}

    def flaky(*args: Any, **kwargs: Any) -> VlmCaptionResult:
        n["i"] += 1
        if n["i"] == 2:
            raise KeyError("surprise")
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "caption_segment_with_vlm", flaky)
    jobs = [VlmJob(make_segment(), []) for _ in range(3)]
    report = caption_segments_with_vlm(
        jobs, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
    )
    assert [r.status for r in report.results] == ["accepted", "error", "accepted"]
    assert report.results[1].reasons == ("internal:KeyError",)
    assert report.counters.errors_by_reason == {"internal:KeyError": 1}


def test_batch_keep_results_false_and_stream_cache() -> None:
    media = FakeMedia(timestamps())
    jobs = [VlmJob(make_segment(), []) for _ in range(3)]
    report = caption_segments_with_vlm(
        jobs, FakeCaptioner(faithful), media, config=CFG_ON, keep_results=False
    )
    assert report.results == [] and report.counters.accepted == 3
    assert len(media.opened) == 1  # one episode: its stream was opened once


def test_batch_is_deterministic() -> None:
    def run() -> list[dict[str, object]]:
        report = caption_segments_with_vlm(
            _jobs()[:2], FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
        )
        return [{**r.to_record(), "seconds": 0.0} for r in report.results]

    assert run() == run()


def test_batch_with_default_disabled_config_calls_nothing() -> None:
    cap = FakeCaptioner(_forbidden)
    media = FakeMedia(timestamps())
    report = caption_segments_with_vlm(_jobs(), cap, media)  # default config: enabled false
    assert report.counters.eligible == 0 and report.counters.skipped == {"disabled": 6}
    assert media.opened == []


def test_config_object_is_frozen() -> None:
    cfg: VlmCaptionerConfig = default_vlm_config()
    with pytest.raises(ValueError, match="frozen"):
        cfg.enabled = True  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]


def test_template_vocabulary_is_what_the_prompt_uses() -> None:
    """The prompt event phrases are the template event phrases (one vocabulary, ADR-0004)."""
    vocab = default_caption_templates()
    for token in PhysicsEventType:
        p = build_prompt(
            robot_model="franka_panda", mjcf_entities=(), event_sequence_tokens=token.value,
            peak_contact_force_n=1.0, task_success=True, keyframe_times_sec=(0.0,),
            config=default_vlm_config().prompt,
        )  # fmt: skip
        assert f"time order: {vocab.events[token].en}\n" in p


# ----------------------------------------------------------------------- real tiny lake media
EP: Final = "01KB3W4W0CT3JYJDKZ784Y1FS6"
EP_PLAIN: Final = "01KB3W4W0RV073B0CW1CFRK7ZP"


def _frame(k: int) -> NDArray[np.uint8]:
    rgb = (20 + (k * 17) % 200, 30 + (k * 29) % 190, 40 + (k * 41) % 180)
    return np.full((48, 64, 3), rgb, dtype=np.uint8)


def test_lake_keyframe_media_decodes_arbitrary_indices_in_order(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    steps = 1500

    def rand(*shape: int) -> NDArray[np.float32]:
        return rng.standard_normal(shape).astype(np.float32)

    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    arrays = EpisodeArrays(
        time=np.arange(steps, dtype=np.float64) * 0.002, qpos=rand(steps, 2), qvel=rand(steps, 2),
        qacc=rand(steps, 2), ctrl=rand(steps, 1), act=rand(steps, 0), actuator_force=rand(steps, 1),
        sensordata=rand(steps, 3), canonical=rand(steps, 16), contact_summary=rand(steps, 8),
    )  # fmt: skip
    tel = str(paths.telemetry_zarr(EP))
    write_episode(tel, arrays, episode_id=EP)
    write_episode(str(paths.telemetry_zarr(EP_PLAIN)), arrays, episode_id=EP_PLAIN)
    with open_telemetry(tel) as reader:
        time = np.array(reader.time)
    ts = time[np.round(np.arange(90) / FPS / 0.002).astype(np.int64)]
    write_frame_timestamps(tel, "third_person_cam", ts, fps=FPS)
    with VideoWriter(str(paths.video(EP, "third_person_cam")), 64, 48, FPS) as video:
        for k in range(90):
            video.write(_frame(k))
    media = LakeKeyframeMedia(paths)
    stream = media.open_stream(EP, "third_person_cam")
    assert stream is not None and stream.timestamps_sec.shape == (90,)
    assert media.open_stream(EP_PLAIN, "third_person_cam") is None  # never rendered
    assert media.open_stream(EP, "wrist_cam") is None
    frames = stream.read_frames([40, 10, 70])
    assert frames.shape == (3, 48, 64, 3) and frames.dtype == np.uint8
    for out, k in zip(frames, (40, 10, 70), strict=True):
        assert np.abs(out.reshape(-1, 3).mean(axis=0) - _frame(k)[0, 0]).max() < 8.0
    with pytest.raises(IndexError):
        stream.read_frames([89, 90])
    # end to end through the stage on the real mp4
    seg = make_segment(start=0.5, end=2.5)
    seg = seg.model_copy(update={"episode_id": EP})
    res = caption_segment_with_vlm(
        seg, timed((1.0, "CONTACT_START")), FakeCaptioner(faithful), media, config=CFG_ON
    )
    assert res.status == "accepted" and len(res.keyframe_times_sec) == 6
    assert set(res.keyframe_times_sec) <= set(ts.tolist())


# ------------------------------------------- scenario facts in the recomputed template (P6-B1)
SCENARIO_PARAMS: Final[dict[str, object]] = {
    "material_class": "wood",
    "controller_style": "cautious",
    "target_object": "box",
    "n_distractors": 0,
}
LEGACY_PARAMS: Final[dict[str, object]] = {  # what a legacy episode carries: no scenario keys
    "target_object": "box",
    "controller_kp_scale": 1.0,
    "controller_configs_sha256": "0" * 64,
}


def scenario_template_en(
    segment: SegmentDocument,
    events: Sequence[TimedPhysicsEvent] = (),
    controller_params: dict[str, object] | None = None,
) -> str:
    facts = CaptionFacts.from_segment(
        segment, list(events) if events else None, controller_params=controller_params
    )
    return caption_segment(facts, language="en")


def test_accepted_caption_keeps_the_scenario_material_and_style_words() -> None:
    """Regression (P6-B2 follow-up): the recomputed template must carry the episode's
    ``controller_params`` like the annotator's, so an accepted VLM caption keeps "wooden" and
    "with a cautious controller" instead of silently reverting to the legacy wording."""
    seg = make_segment()
    events = timed((1.3, "CONTACT_START"))
    res = caption_segment_with_vlm(
        seg, events, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON,
        controller_params=SCENARIO_PARAMS,
    )  # fmt: skip
    expected = scenario_template_en(seg, events, SCENARIO_PARAMS)
    assert "wooden box" in expected and "with a cautious controller" in expected
    assert res.status == "accepted" and res.vlm_text is not None
    assert res.caption_en == f"{expected} {res.vlm_text}"
    assert expected != template_en(seg, events)  # the scenario words really changed it


def test_fallback_template_keeps_the_scenario_words() -> None:
    seg = make_segment()
    for media, cap in (
        (FakeMedia(None), FakeCaptioner(_forbidden)),  # error: no video
        (FakeMedia(timestamps()), FakeCaptioner(lambda r: "The arm collides with the table.")),
    ):
        res = caption_segment_with_vlm(
            seg, [], cap, media, config=CFG_ON, controller_params=SCENARIO_PARAMS
        )
        assert res.status in ("error", "rejected")
        assert res.caption_en == scenario_template_en(seg, (), SCENARIO_PARAMS)
        assert res.caption_source is CaptionSource.template


def test_batch_job_passes_controller_params_through() -> None:
    seg = make_segment()
    events = timed((1.3, "CONTACT_START"))
    jobs = [
        VlmJob(seg, events, controller_params=SCENARIO_PARAMS),
        VlmJob(seg, events),
    ]
    report = caption_segments_with_vlm(
        jobs, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
    )
    scen, legacy = report.results
    assert scen.status == legacy.status == "accepted"
    expected = scenario_template_en(seg, events, SCENARIO_PARAMS)
    assert scen.caption_en == f"{expected} {scen.vlm_text}"
    assert legacy.caption_en == f"{template_en(seg, events)} {legacy.vlm_text}"


@pytest.mark.parametrize("params", [None, {}, LEGACY_PARAMS])
def test_legacy_controller_params_give_the_byte_identical_legacy_caption(
    params: dict[str, object] | None,
) -> None:
    seg = make_segment()
    events = timed((1.3, "CONTACT_START"), (2.1, "FORCE_SPIKE_Z"))
    baseline = caption_segment_with_vlm(
        seg, events, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON
    )
    res = caption_segment_with_vlm(
        seg, events, FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON,
        controller_params=params,
    )  # fmt: skip
    assert res.caption_en.encode() == baseline.caption_en.encode()
    assert res.caption_en == f"{template_en(seg, events)} {res.vlm_text}"
    job_default = VlmJob(seg, events)
    assert job_default.controller_params is None
    (batch,) = caption_segments_with_vlm(
        [VlmJob(seg, events, controller_params=params)],
        FakeCaptioner(faithful), FakeMedia(timestamps()), config=CFG_ON,
    ).results  # fmt: skip
    assert batch.caption_en.encode() == baseline.caption_en.encode()
