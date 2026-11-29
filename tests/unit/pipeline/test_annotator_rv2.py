"""RV-2 regression and mutation-gap tests of the annotate stage and its index-side staleness."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import robosearch.pipeline.annotator as annotator
from robosearch.pipeline._annotate.config import AnnotatorConfig, VlmStageConfig
from robosearch.pipeline._vlm.config import default_vlm_config
from robosearch.pipeline.annotator import (
    AnnotationContext,
    annotate_episode,
    annotate_run,
    segment_id_of,
)
from robosearch.pipeline.captioner_template import default_caption_templates
from robosearch.pipeline.indexer import IndexBuildError, index_run
from robosearch.pipeline.physics_events import default_physics_event_config
from robosearch.pipeline.sax_encoder import DEFAULT_SAX_CONFIG
from robosearch.pipeline.segmenter import DEFAULT_WINDOWING_CONFIG, WindowingConfig
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import SegmentType
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationError,
    AnnotationRecord,
    AnnotationStore,
)
from robosearch.storage.catalog import Catalog
from tests.unit.pipeline.test_annotator import _FakeCaptioner  # pyright: ignore[reportPrivateUsage]
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, episode_id, make_lake

pytestmark = pytest.mark.unit
Tok = PhysicsEventType


def _path(tiny: TinyLake, eid: str) -> Path:
    return Path(AnnotationStore(tiny.lake).uri(eid).removeprefix("file://"))


def _read(tiny: TinyLake, eid: str) -> AnnotationRecord:
    record = AnnotationStore(tiny.lake).read(eid)
    assert record is not None
    return record


def _providers() -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(48),
        "ts_embed": MockTSEmbedder(32),
        "video_embed": MockImageTextEmbedder(64),
    }


def _ctx(config: AnnotatorConfig | None = None, windowing: WindowingConfig | None = None) -> Any:
    return AnnotationContext(
        config=config or AnnotatorConfig(),
        windowing=windowing or DEFAULT_WINDOWING_CONFIG,
        events=default_physics_event_config(),
        sax=DEFAULT_SAX_CONFIG,
        templates=default_caption_templates(),
        vlm=default_vlm_config(),
        config_sha256="0" * 64,
    )


def _annotate_with_events(
    tiny: TinyLake, events: list[TimedPhysicsEvent], monkeypatch: pytest.MonkeyPatch
) -> AnnotationRecord:
    """Annotate episode 1 with a scripted event list instead of the detector's."""

    def scripted(arrays: Any, cfg: Any) -> list[TimedPhysicsEvent]:
        del arrays, cfg
        return events

    monkeypatch.setattr(annotator, "detect_episode_events", scripted)
    ep = Catalog(tiny.lake).get_episode(episode_id(1))
    assert ep is not None
    return annotate_episode(ep, tiny.lake, _ctx()).record


def _ev(t: float, token: Tok) -> TimedPhysicsEvent:
    return TimedPhysicsEvent(t_sec=t, token=token, magnitude=7.0)


# ------------------------------------------------------------- B-M1: trigger events stay in
def test_event_phase_windows_keep_their_own_trigger_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    events = [
        _ev(2.0519999999999956, Tok.CONTACT_START),  # raw float a few ulps below its phase start
        _ev(2.4999999999999996, Tok.FORCE_SPIKE_Z),  # ... and below a sliding-window start
        _ev(3.1229996, Tok.GRASP_ACQUIRED),  # 0.4 us below the grid point it rounds to
    ]
    rec = _annotate_with_events(tiny, events, monkeypatch)
    phases = [s for s in rec.segments if s.segment_type is SegmentType.event_phase]
    labels = [s.phase_label.value for s in phases if s.phase_label is not None]
    assert labels[:3] == ["APPROACH", "CONTACT", "GRASP_LIFT"]
    approach, contact, lift = phases[:3]
    assert (contact.start_sec, lift.start_sec) == (2.052, 3.123)
    assert approach.event_sequence_tokens == ""  # exactly one window owns each event
    assert contact.event_sequence_tokens.split()[0] == "CONTACT_START"
    assert lift.event_sequence_tokens.split()[0] == "GRASP_ACQUIRED"
    # the invariant, for every phase of the episode
    trigger = {"CONTACT": "CONTACT_START", "GRASP_LIFT": "GRASP_ACQUIRED"}
    for seg in phases:
        assert seg.phase_label is not None
        if seg.phase_label.value in trigger:
            assert trigger[seg.phase_label.value] in seg.event_sequence_tokens.split(), seg
    # sliding windows: the spike at 2.4999999999999996 is in [2.5, 4.5) and not in [0.5, 2.5)
    slides = {s.segment_id: s for s in rec.segments if s.segment_type is SegmentType.sliding_2s}
    sid = segment_id_of(episode_id(1), SegmentType.sliding_2s, 5)
    assert slides[sid].start_sec == 2.5 and "FORCE_SPIKE_Z" in slides[sid].event_sequence_tokens
    prev = slides[segment_id_of(episode_id(1), SegmentType.sliding_2s, 1)]
    assert prev.end_sec == 2.5 and "FORCE_SPIKE_Z" not in prev.event_sequence_tokens


def test_real_detector_phases_contain_their_trigger_on_the_synthetic_lake(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 4, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    n_checked = 0
    for eid in tiny.ids:
        for seg in _read(tiny, eid).segments:
            if seg.segment_type is not SegmentType.event_phase or seg.phase_label is None:
                continue
            want = {"CONTACT": "CONTACT_START", "GRASP_LIFT": "GRASP_ACQUIRED"}.get(
                seg.phase_label.value
            )
            if want is not None:
                assert want in seg.event_sequence_tokens.split(), seg.segment_id
                n_checked += 1
    assert n_checked >= 2


# ------------------------------------------------------- d20/d21: events on the last sample
def test_events_on_the_last_sample_reach_the_final_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    ep = Catalog(tiny.lake).get_episode(episode_id(1))
    assert ep is not None
    last = ep.duration_sec
    assert last == 5.0
    events = [
        _ev(2.052, Tok.CONTACT_START),
        _ev(3.0, Tok.GRASP_ACQUIRED),
        _ev(last, Tok.CONTACT_END),
        _ev(last, Tok.OBJECT_DROP),
    ]
    rec = _annotate_with_events(tiny, events, monkeypatch)
    final_slide = [s for s in rec.segments if s.segment_type is SegmentType.sliding_2s][-1]
    final_phase = [s for s in rec.segments if s.segment_type is SegmentType.event_phase][-1]
    for seg in (final_slide, final_phase):
        assert seg.end_sec == last
        tokens = seg.event_sequence_tokens.split()
        assert tokens[-2:] == ["CONTACT_END", "OBJECT_DROP"], seg.segment_id
    # a window that ends before the last sample never sees them
    earlier = [s for s in rec.segments if s.segment_type is SegmentType.sliding_2s][-2]
    assert earlier.end_sec < last and "OBJECT_DROP" not in earlier.event_sequence_tokens
    assert "CONTACT_END" not in earlier.event_sequence_tokens


# ------------------------------------------------------------------ d35: window atol honoured
def test_sample_window_tolerance_comes_from_the_windowing_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Samples stored 1e-12 s below the grid bounds still belong to the window starting there."""
    tiny = make_lake(tmp_path, 2, rendered=(), time_noise_sec=1.0e-12)
    ep = Catalog(tiny.lake).get_episode(episode_id(1))
    assert ep is not None

    def windows(windowing: WindowingConfig) -> list[Any]:
        seen: list[Any] = []
        real = annotator.encode_segment

        def spy(rows: Any, cfg: Any) -> Any:
            seen.append(np.asarray(rows).copy())
            return real(rows, cfg)

        monkeypatch.setattr(annotator, "encode_segment", spy)
        record = annotate_episode(ep, tiny.lake, _ctx(windowing=windowing)).record
        monkeypatch.setattr(annotator, "encode_segment", real)
        slides = [s for s in record.segments if s.segment_type is SegmentType.sliding_2s]
        return seen[: len(slides)]

    default = windows(DEFAULT_WINDOWING_CONFIG)
    assert [w.shape[0] for w in default] == [100] * 7
    strict = windows(WindowingConfig(time_atol_sec=0.0))
    # without the tolerance every window loses the sample stored just below its start bound (and
    # gains the one just below its end bound): the rows differ
    assert all(not np.array_equal(d, s) for d, s in zip(default, strict, strict=True))


# ------------------------------------------------------- d23: canonical_50hz row mismatch
def test_canonical_50hz_row_count_mismatch_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    ep = Catalog(tiny.lake).get_episode(episode_id(1))
    assert ep is not None
    real = annotator.open_telemetry

    class _Short:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> _Short:
            self._reader = self._inner.__enter__()
            self.time = self._reader.time
            return self

        def __exit__(self, *exc: object) -> None:
            self._inner.__exit__(*exc)

        def read_array(self, name: str) -> Any:
            arr = self._reader.read_array(name)
            return arr[:-1] if name == "canonical_50hz" else arr

    def short_open(uri: str) -> _Short:
        return _Short(real(uri))

    monkeypatch.setattr(annotator, "open_telemetry", short_open)
    with pytest.raises(ValueError, match="canonical_50hz has"):
        annotate_episode(ep, tiny.lake, _ctx())


# ------------------------------------------------------------- d33: captioner identity in hash
def _providers_config(tiny: TinyLake, **captioner: Any) -> Any:
    cfg = tiny.settings.load_providers()
    return cfg.model_copy(update={"captioner": cfg.captioner.model_copy(update=captioner)})


def test_captioner_model_and_revision_are_part_of_the_hash_only_when_the_vlm_is_on(
    tmp_path: Path,
) -> None:
    tiny = make_lake(tmp_path, 3, rendered=(0,))
    fake = _FakeCaptioner()
    on = AnnotatorConfig(vlm=VlmStageConfig(enabled=True))

    def run(cfg: AnnotatorConfig, **captioner: Any) -> Any:
        return annotate_run(
            RUN_ID,
            settings=tiny.settings,
            config=cfg,
            captioner=fake,
            providers_config=_providers_config(tiny, **captioner),
        )

    rev_a, rev_b = "a" * 40, "b" * 40
    first = run(on, revision=rev_a)
    assert first.annotated == 3
    again = run(on, revision=rev_a)
    assert (again.annotated, again.recovered) == (0, 3)
    assert again.annotation_config_sha256 == first.annotation_config_sha256
    new_rev = run(on, revision=rev_b)
    assert new_rev.annotation_config_sha256 != first.annotation_config_sha256
    assert (new_rev.annotated, new_rev.recovered) == (3, 0)
    new_model = run(on, revision=rev_b, model="mlx-community/other-vlm")
    assert new_model.annotation_config_sha256 != new_rev.annotation_config_sha256
    assert new_model.annotated == 3

    off = AnnotatorConfig()
    base = run(off, revision=rev_a)
    assert base.annotated == 3  # switching the pass off is itself a change
    other = run(off, revision=rev_b, model="mlx-community/yet-another")
    assert other.annotation_config_sha256 == base.annotation_config_sha256
    assert (other.annotated, other.recovered) == (0, 3)


# --------------------------------------------- d13/d14/d17/d38/d03: header fields and staleness
def _alter(tiny: TinyLake, eid: str, change: Callable[[dict[str, Any]], None]) -> bytes:
    path = _path(tiny, eid)
    original = path.read_bytes()
    raw = json.loads(original)
    change(raw)
    path.write_text(json.dumps(raw, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return original


ALTERATIONS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("layout_version", lambda raw: raw.update(layout_version=ANNOTATION_LAYOUT_VERSION - 1)),
    ("segment_schema_version", lambda raw: raw.update(segment_schema_version=99)),
    ("run_id", lambda raw: raw.update(run_id="another-run")),
    ("episode_id", lambda raw: raw.update(episode_id=episode_id(30))),
    ("rendered", lambda raw: raw.update(rendered=True)),
]


@pytest.mark.parametrize(("field", "change"), ALTERATIONS, ids=[a[0] for a in ALTERATIONS])
def test_annotate_run_redoes_a_record_with_an_altered_header(
    tmp_path: Path, field: str, change: Callable[[dict[str, Any]], None]
) -> None:
    tiny = make_lake(tmp_path, 3, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    original = _alter(tiny, episode_id(1), change)
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert (report.annotated, report.recovered) == (1, 2), field
    assert _path(tiny, episode_id(1)).read_bytes() == original  # restored byte-identically


@pytest.mark.parametrize(("field", "change"), ALTERATIONS, ids=[a[0] for a in ALTERATIONS])
def test_index_run_marks_a_record_with_an_altered_header_stale(
    tmp_path: Path, field: str, change: Callable[[dict[str, Any]], None]
) -> None:
    tiny = make_lake(tmp_path, 3, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    _alter(tiny, episode_id(1), change)
    report = index_run(
        RUN_ID, index_name="stale-check", settings=tiny.settings, providers=_providers()
    )
    assert set(report.failed) == {episode_id(1)}, field
    assert report.failed[episode_id(1)].startswith("stale annotation"), field
    assert report.indexed == 2 and not report.ok
    assert report.episodes_annotated == 3 and report.not_annotated == 0


def test_index_refuses_when_every_record_is_stale(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    for eid in tiny.ids:
        _alter(tiny, eid, ALTERATIONS[0][1])
    with pytest.raises(IndexBuildError, match="2 stale"):
        index_run(RUN_ID, index_name="all-stale", settings=tiny.settings, providers=_providers())


def test_a_record_copied_from_another_episode_cannot_be_read(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 3, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    store = AnnotationStore(tiny.lake)
    _path(tiny, episode_id(2)).write_bytes(_path(tiny, episode_id(1)).read_bytes())
    with pytest.raises(AnnotationError, match="another episode"):
        store.read(episode_id(2))
    report = annotate_run(RUN_ID, settings=tiny.settings)  # the stage heals it
    assert (report.annotated, report.recovered) == (1, 2)
    assert store.read(episode_id(2)) is not None


# ----------------------------------------------------- d08/d18/d19: pointers of rendered episodes
def test_pointers_follow_the_files_that_exist(tmp_path: Path) -> None:
    both = make_lake(tmp_path / "both", 1, rendered=(0,))
    annotate_run(RUN_ID, settings=both.settings)
    rec = _read(both, both.ids[0])
    uris = rec.uris(both.lake)
    assert uris.video_wrist_uri is not None and uris.video_wrist_uri.endswith("/wrist_cam.mp4")
    assert uris.video_third_person_uri is not None
    assert uris.video_third_person_uri.endswith("/third_person_cam.mp4")
    assert uris.video_depth_uri is None  # no depth store in the tiny lake

    wrist_only = make_lake(tmp_path / "wrist", 1, rendered=(0,), video_cameras=("wrist_cam",))
    annotate_run(RUN_ID, settings=wrist_only.settings)
    rec = _read(wrist_only, wrist_only.ids[0])
    assert rec.rendered
    assert rec.pointers.video_wrist_camera == "wrist_cam"
    assert rec.pointers.video_third_person_camera is None  # never a pointer to a missing file
    assert rec.pointers.video_depth_camera is None
    uris = rec.uris(wrist_only.lake)
    assert uris.video_wrist_uri is not None and uris.video_third_person_uri is None
    assert uris.video_depth_uri is None


def test_a_third_person_only_episode_gets_no_wrist_pointer(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 1, rendered=(0,), video_cameras=("third_person_cam",))
    annotate_run(RUN_ID, settings=tiny.settings)
    rec = _read(tiny, tiny.ids[0])
    assert rec.pointers.video_wrist_camera is None  # never a pointer to a missing file
    assert rec.pointers.video_third_person_camera == "third_person_cam"
    uris = rec.uris(tiny.lake)
    assert uris.video_wrist_uri is None and uris.video_third_person_uri is not None
