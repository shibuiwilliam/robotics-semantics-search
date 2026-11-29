"""Annotate stage on a tiny temporary lake: contents, determinism, idempotence, resume, VLM gate."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from robosearch.pipeline._annotate.config import (
    AnnotatorConfig,
    StatsConfig,
    VlmStageConfig,
    load_annotator_config,
)
from robosearch.pipeline.annotator import annotate_run, segment_id_of
from robosearch.pipeline.segmenter import SlidingConfig, WindowingConfig
from robosearch.providers.base import CaptionRequest, CaptionResult, ProviderInfo
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.segment import SegmentType
from robosearch.settings import Tier
from robosearch.storage.annotation_store import AnnotationRecord, AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.run_manifest import LATEST_NAME
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, episode_id, make_lake

pytestmark = pytest.mark.unit

ALL_SEGMENTS = AnnotatorConfig()  # sliding_2s + sliding_6s + event_phase (6 s off in windowing)


def _read(tiny: TinyLake, eid: str) -> AnnotationRecord:
    record = AnnotationStore(tiny.lake).read(eid)
    assert record is not None
    return record


def _bytes(tiny: TinyLake, eid: str) -> bytes:
    return Path(AnnotationStore(tiny.lake).uri(eid).removeprefix("file://")).read_bytes()


@pytest.fixture
def tiny(tmp_path: Path) -> TinyLake:
    return make_lake(tmp_path, 5, rendered=(0,), diverged=(3,))


def test_annotates_every_segment_with_full_content(tiny: TinyLake) -> None:
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert report.ok and report.episodes_total == 5
    assert report.annotated == 4 and report.recovered == 0
    assert report.skipped == {episode_id(3): "failure_mode:divergence"}
    assert not AnnotationStore(tiny.lake).has(episode_id(3))  # never annotated
    assert report.rendered_episodes == 1
    # 5 s episode: sliding_2s windows at 0, 0.5, ..., 3.0 (7), the end-anchored tail would be [3,5]
    # (== last regular window, so none extra); sliding_6s is off by default in windowing.yaml
    assert report.segments_by_type["sliding_2s"] == 4 * 7
    assert "sliding_6s" not in report.segments_by_type
    assert report.segments_by_type["event_phase"] >= 4
    assert (
        report.segments_total == report.segments_annotated == sum(report.segments_by_type.values())
    )

    rec = _read(tiny, episode_id(1))
    assert rec.run_id == RUN_ID and not rec.rendered and rec.pointers.video_wrist_camera is None
    ids = [s.segment_id for s in rec.segments]
    assert ids[0] == segment_id_of(episode_id(1), SegmentType.sliding_2s, 0)
    assert ids[0] == f"{episode_id(1)}:sliding_2s:000"
    assert len(set(ids)) == len(ids)
    for seg in rec.segments:
        assert seg.auto_caption_en.strip() and seg.auto_caption_ja.strip()
        assert seg.caption_source.value == "template"
        assert seg.mjcf_entities == ("object_box", "table_top")
        assert seg.params.robot_model == "franka_panda"
        stats = seg.sensor_stats.model_dump()
        assert all(np.isfinite(v) for v in stats.values())
    first = rec.segments[0]
    assert first.start_sec == 0.0 and first.end_sec == 2.0
    tail = rec.segments[6]  # [3.0, 5.0): no contact at all -> the force channel is flat
    assert tail.segment_id.endswith("sliding_2s:006") and tail.start_sec == 3.0
    assert tail.sax_tokens_force == "FLAT_0" and tail.sensor_stats.peak_contact_force_n == 0.0
    assert tail.sensor_stats.mean_contact_force_n == 0.0 and tail.event_sequence_tokens == ""
    # the window [1.0, 3.0) holds the whole contact pulse and its spike
    mid = next(s for s in rec.segments if s.segment_id.endswith("sliding_2s:002"))
    assert mid.start_sec == 1.0
    assert PhysicsEventType.CONTACT_START.value in mid.event_sequence_tokens.split()
    assert PhysicsEventType.FORCE_SPIKE_Z.value in mid.event_sequence_tokens.split()
    assert mid.sensor_stats.peak_contact_force_n > 30.0
    assert mid.sax_tokens_force not in ("", "FLAT_0")
    assert "N" in mid.auto_caption_en  # magnitudes are narrated (events passed to the template)
    phases = {s.phase_label.value for s in rec.segments if s.phase_label is not None}
    assert "APPROACH" in phases and len(phases) >= 2
    # event_phase intervals partition the episode
    ev = [s for s in rec.segments if s.segment_type is SegmentType.event_phase]
    assert ev[0].start_sec == 0.0 and ev[-1].end_sec == pytest.approx(rec.duration_sec)
    for a, b in itertools.pairwise(ev):
        assert a.end_sec == b.start_sec


def test_rendered_episode_carries_media_pointers(tiny: TinyLake) -> None:
    annotate_run(RUN_ID, settings=tiny.settings)
    rec = _read(tiny, episode_id(0))
    assert rec.rendered
    uris = rec.uris(tiny.lake)
    assert uris.video_wrist_uri is not None and uris.video_wrist_uri.endswith("wrist_cam.mp4")
    assert uris.video_third_person_uri is not None
    assert uris.video_depth_uri is None  # no depth store in the tiny lake: only existing files


def test_stage_does_not_steal_the_latest_pointer(tiny: TinyLake) -> None:
    runs = tiny.settings.runs_dir
    runs.mkdir(parents=True, exist_ok=True)
    (runs / LATEST_NAME).write_text("pass1-source\n", encoding="utf-8")
    annotate_run(RUN_ID, settings=tiny.settings)
    assert (runs / LATEST_NAME).read_text(encoding="utf-8").strip() == "pass1-source"
    assert any(p.name.startswith("annotate-unit-run-") for p in runs.iterdir())


def test_latest_resolves_to_the_pass1_run_even_if_a_stage_run_is_latest(tiny: TinyLake) -> None:
    runs = tiny.settings.runs_dir
    (runs / f"pass2-{RUN_ID}").mkdir(parents=True)
    (runs / LATEST_NAME).write_text(f"pass2-{RUN_ID}\n", encoding="utf-8")
    report = annotate_run("latest", settings=tiny.settings)
    assert report.run_id == RUN_ID and report.annotated == 4


def test_unknown_run_and_bad_ids_are_errors(tiny: TinyLake) -> None:
    with pytest.raises(ValueError, match="no episodes of run"):
        annotate_run("nope", settings=tiny.settings)
    with pytest.raises(ValueError, match="invalid run id"):
        annotate_run("../x", settings=tiny.settings)


def test_annotation_is_deterministic_across_lakes(tmp_path: Path) -> None:
    """Same inputs, same bytes: even in a different lake location (no absolute path stored)."""
    a = make_lake(tmp_path / "a", 3, rendered=(1,))
    b = make_lake(tmp_path / "b", 3, rendered=(1,))
    annotate_run(RUN_ID, settings=a.settings)
    annotate_run(RUN_ID, settings=b.settings)
    for eid in a.ids:
        assert _bytes(a, eid) == _bytes(b, eid)
        assert str(tmp_path).encode() not in _bytes(a, eid)


def test_rerun_is_idempotent_and_skips_committed_episodes(tiny: TinyLake) -> None:
    first = annotate_run(RUN_ID, settings=tiny.settings)
    before = {eid: _bytes(tiny, eid) for eid in tiny.ids if eid not in tiny.diverged}
    mtimes = {
        eid: Path(AnnotationStore(tiny.lake).uri(eid).removeprefix("file://")).stat().st_mtime_ns
        for eid in before
    }
    second = annotate_run(RUN_ID, settings=tiny.settings)
    assert (second.annotated, second.recovered) == (0, 4)
    assert second.segments_total == first.segments_total
    assert second.annotation_config_sha256 == first.annotation_config_sha256
    for eid, data in before.items():
        assert _bytes(tiny, eid) == data
        path = Path(AnnotationStore(tiny.lake).uri(eid).removeprefix("file://"))
        assert path.stat().st_mtime_ns == mtimes[eid]  # untouched, not rewritten


def test_changed_configuration_reannotates(tiny: TinyLake) -> None:
    first = annotate_run(RUN_ID, settings=tiny.settings)
    old = _bytes(tiny, episode_id(1))
    windowing = WindowingConfig(
        sliding_6s=SlidingConfig(enabled=True, window_sec=6.0, stride_sec=2.0)
    )
    second = annotate_run(RUN_ID, settings=tiny.settings, windowing=windowing)
    assert second.annotation_config_sha256 != first.annotation_config_sha256
    assert second.annotated == 4 and second.recovered == 0
    assert second.segments_by_type["sliding_6s"] == 4  # 5 s < 6 s: one clamped window per episode
    assert _bytes(tiny, episode_id(1)) != old
    cfg = AnnotatorConfig(stats=StatsConfig(snr_default_db=1.0))
    third = annotate_run(RUN_ID, settings=tiny.settings, config=cfg)
    assert third.annotated == 4  # a stats option is part of the identity too
    assert annotate_run(RUN_ID, settings=tiny.settings, config=cfg).recovered == 4


def test_segment_type_filter(tiny: TinyLake) -> None:
    cfg = AnnotatorConfig(segment_types=(SegmentType.event_phase,))
    report = annotate_run(RUN_ID, settings=tiny.settings, config=cfg)
    assert set(report.segments_by_type) == {"event_phase"}


def test_catalog_rendered_flag_change_reannotates(tiny: TinyLake) -> None:
    annotate_run(RUN_ID, settings=tiny.settings)
    catalog = Catalog(tiny.lake)
    ep = catalog.get_episode(episode_id(2))
    assert ep is not None
    catalog.append_episodes([ep.model_copy(update={"rendered": True})])
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert (report.annotated, report.recovered) == (1, 3)
    assert _read(tiny, episode_id(2)).rendered


def test_damaged_record_is_redone(tiny: TinyLake) -> None:
    annotate_run(RUN_ID, settings=tiny.settings)
    good = _bytes(tiny, episode_id(2))
    path = Path(AnnotationStore(tiny.lake).uri(episode_id(2)).removeprefix("file://"))
    path.write_bytes(good[:100])
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert report.annotated == 1 and _bytes(tiny, episode_id(2)) == good


def test_broken_episode_is_reported_not_fatal(tiny: TinyLake) -> None:
    store_path = Path(str(tiny.lake.telemetry_zarr(episode_id(2))).removeprefix("file://"))
    (store_path / "zarr.json").unlink()  # unreadable telemetry
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert set(report.failed) == {episode_id(2)} and not report.ok
    assert report.annotated == 3  # the others are committed
    assert not AnnotationStore(tiny.lake).has(episode_id(2))
    # the failure left the episode retryable (attempt 1 of 3)
    again = annotate_run(RUN_ID, settings=tiny.settings)
    assert set(again.failed) == {episode_id(2)} and again.recovered == 3


def test_too_short_episode_is_skipped(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 2, rendered=(), steps=1)
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert report.annotated == 0
    assert set(report.skipped.values()) == {"too_short"}


def test_missing_model_xml_gives_no_entities_and_a_note(tiny: TinyLake) -> None:
    Path(str(tiny.lake.mjcf(episode_id(1))).removeprefix("file://")).unlink()
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert report.notes == {"mjcf_missing": 1} and report.ok
    assert _read(tiny, episode_id(1)).segments[0].mjcf_entities == ()


def test_progress_callback_and_episode_filter(tiny: TinyLake) -> None:
    seen: list[tuple[str, str]] = []
    annotate_run(
        RUN_ID,
        settings=tiny.settings,
        episode_ids=[episode_id(1), episode_id(3)],
        progress=lambda e, s: seen.append((e, s)),
    )
    assert seen == [(episode_id(1), "annotated"), (episode_id(3), "skipped")]


# ------------------------------------------------------------------------------------ kill
KILL_SCRIPT = textwrap.dedent(
    """
    import sys, time
    import robosearch.pipeline.annotator as ann

    real = ann.annotate_episode
    calls = {"n": 0}

    def slow(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:  # claimed, nothing committed for this episode: die here
            print("READY", flush=True)
            time.sleep(120)
        return real(*args, **kwargs)

    ann.annotate_episode = slow
    ann.annotate_run("unit-run")
    """
)


def test_killed_run_resumes_to_identical_records(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path / "victim", 5, rendered=(0,))
    ref = make_lake(tmp_path / "ref", 5, rendered=(0,))
    annotate_run(RUN_ID, settings=ref.settings)

    env = {**os.environ, "ROBOSEARCH_DATA_DIR": str(tiny.settings.data_dir)}
    proc = subprocess.Popen(
        [sys.executable, "-c", KILL_SCRIPT],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        proc.kill()  # SIGKILL: no cleanup of any kind
    finally:
        proc.kill()
        proc.wait(timeout=30)
    store = AnnotationStore(tiny.lake)
    assert [e for e in tiny.ids if store.has(e)] == list(tiny.ids[:2])  # 2 committed, no torn file
    leftovers = [
        p.name
        for e in tiny.ids
        for p in Path(store.uri(e).removeprefix("file://")).parent.iterdir()
        if p.name.endswith(".tmp")
    ]
    assert leftovers == []

    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert (report.recovered, report.annotated) == (2, 3) and report.ok
    for eid in tiny.ids:
        assert _bytes(tiny, eid) == _bytes(ref, eid)  # identical to an uninterrupted run


# -------------------------------------------------------------------------------------- VLM
class _FakeCaptioner:
    """A ``Captioner`` that answers a fixed, fact-neutral sentence and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self._info = ProviderInfo(
            provider="mock", model="fake", revision="r", tier=Tier.MOCK, task="captioner"
        )

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        del timeout_sec
        self.calls += 1
        return CaptionResult(
            text="The robot arm moves above the table.", language="en", model=self._info, usage=None
        )

    def close(self) -> None:
        return None


def test_vlm_is_off_by_default_and_never_called(tiny: TinyLake) -> None:
    fake = _FakeCaptioner()
    report = annotate_run(RUN_ID, settings=tiny.settings, captioner=fake)
    assert fake.calls == 0 and report.vlm is None
    assert all(s.caption_source.value == "template" for s in _read(tiny, episode_id(0)).segments)


def test_vlm_runs_only_on_rendered_eligible_segments(tiny: TinyLake) -> None:
    fake = _FakeCaptioner()
    cfg = AnnotatorConfig(vlm=VlmStageConfig(enabled=True))
    report = annotate_run(RUN_ID, settings=tiny.settings, config=cfg, captioner=fake)
    assert report.ok and report.vlm is not None
    rec = _read(tiny, episode_id(0))  # the only rendered episode
    event_phase = [s for s in rec.segments if s.segment_type is SegmentType.event_phase]
    assert fake.calls == report.vlm["called"] and fake.calls >= len(event_phase)
    attempted = {o.segment_id for o in rec.vlm}
    assert attempted and attempted <= {s.segment_id for s in rec.segments}
    for seg in rec.segments:
        if seg.segment_id in {o.segment_id for o in rec.vlm if o.status == "accepted"}:
            assert seg.caption_source.value == "vlm"
            assert seg.auto_caption_en.endswith("The robot arm moves above the table.")
        else:
            assert seg.caption_source.value == "template"
    for eid in tiny.ids:  # never on unrendered episodes
        if eid != episode_id(0) and eid not in tiny.diverged:
            assert _read(tiny, eid).vlm == ()
    # the switch is part of the identity: turning it on re-annotates, off again re-annotates
    off = annotate_run(RUN_ID, settings=tiny.settings)
    assert off.annotated == 4


def test_diverged_failure_mode_is_the_only_default_skip() -> None:
    assert AnnotatorConfig().skip_failure_modes == (FailureMode.divergence,)


def test_shipped_config_mirrors_the_model_defaults_and_rejects_unknown_keys(tmp_path: Path) -> None:
    assert load_annotator_config() == AnnotatorConfig()
    bad = tmp_path / "bad.yaml"
    bad.write_text("segment_types: [sliding_2s]\nmodel: some/model-id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        load_annotator_config(bad)
    assert AnnotatorConfig().vlm.enabled is False  # the VLM pass is opt-in
