"""``SearchOrchestrator.search_by_example`` over a scripted backend (fakes for all three kinds)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import (
    CandidatePayload,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    RecallChannel,
    ScoredId,
    SegmentDocument,
    TsMatch,
)
from robosearch.search.orchestrator import (
    DtwAttach,
    ExampleQuery,
    ExampleSegmentNotFoundError,
    SearchOrchestrator,
)
from robosearch.search.query_by_example import ExampleLimits, read_segment_waveform
from robosearch.search.ranker import QueryContext, RerankedCandidate, Reranker
from tests.integration.contract_support import dims_of, unit_vector
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedTS,
    FakeBackend,
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

MOTION = QueryVectorKey.motion_to_canonical
WRIST = QueryVectorKey.example_video_to_video_wrist
THIRD = QueryVectorKey.example_video_to_video_third
TEXT = QueryVectorKey.example_text_to_text_emb
DIMS = dims_of()


def wave(rows: int = 100, seed: int = 0) -> NDArray[np.float32]:
    return np.random.default_rng(seed).normal(size=(rows, 16)).astype(np.float32)


def clip(n: int = 3, seed: int = 0) -> NDArray[np.uint8]:
    return np.random.default_rng(seed).integers(1, 255, size=(n, 8, 8, 3), dtype=np.uint8)


class Reader:
    """A scripted ``WaveformReader``: returns the rows of the segment, records who asked."""

    def __init__(self, rows: NDArray[np.float32] | Exception) -> None:
        self.rows = rows
        self.asked: list[str] = []

    def __call__(self, segment: SegmentDocument) -> NDArray[np.float32]:
        self.asked.append(segment.segment_id)
        if isinstance(self.rows, Exception):
            raise self.rows
        return self.rows


class Dtw:
    """A recording ``DtwAttach`` giving every candidate the match of ``match_of``."""

    def __init__(self, match_of: Mapping[str, TsMatch] | None = None) -> None:
        self.match_of = match_of or {}
        self.calls: list[tuple[QueryContext, list[str]]] = []

    def __call__(
        self, ctx: QueryContext, cands: Sequence[CandidatePayload]
    ) -> Mapping[str, TsMatch | None]:
        self.calls.append((ctx, [c.segment_id for c in cands]))
        return {c.segment_id: self.match_of.get(c.segment_id) for c in cands}


def rendered(n: int, **kw: object) -> SegmentDocument:
    return doc(
        n,
        episode=n,
        vectors__video_emb_wrist=unit_vector(
            np.random.default_rng(100 + n), DIMS["video_emb_wrist"]
        ),
        vectors__video_emb_third_person=unit_vector(
            np.random.default_rng(200 + n), DIMS["video_emb_third_person"]
        ),
        vectors__motion_sensor_emb_robot=unit_vector(
            np.random.default_rng(300 + n), DIMS["motion_sensor_emb_robot"]
        ),
        **kw,
    )


def build(
    backend: FakeBackend,
    *,
    reader: Reader | None = None,
    dtw: DtwAttach | None = None,
    example_limits: ExampleLimits | None = None,
    **kw: object,
) -> SearchOrchestrator:
    orchestrator = make_orchestrator(backend, dtw=dtw, **kw)  # type: ignore[arg-type]
    if example_limits is not None:
        orchestrator._example_limits = example_limits  # pyright: ignore[reportPrivateUsage]
    if reader is not None:
        orchestrator._waveform_reader = reader  # pyright: ignore[reportPrivateUsage]
    return orchestrator


def ids(n: int) -> list[str]:
    return [doc(i, episode=i).segment_id for i in range(n)]


def corpus_with(
    example: SegmentDocument,
    n_others: int = 3,
    script: Mapping[str, Sequence[ScoredId]] | None = None,
) -> FakeBackend:
    others = [doc(i, episode=100 + i) for i in range(1, n_others + 1)]
    return make_backend([example, *others], script=script)


def status(response: object) -> dict[str, str]:
    return {d.leg_id: d.status for d in response.legs}  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- (a) a segment
def test_a_segment_example_builds_plan_vectors_targets_and_the_dtw_query() -> None:
    example = doc(
        0,
        episode=0,
        params__object_mass_kg=2.0,
        params__surface_friction=0.4,
        params__robot_model="ur5e_2f85",
        params__ctrl_mode="torque",
        params__task_type="insertion",
    )
    rows = wave(100, seed=4)
    reader = Reader(rows)
    dtw = Dtw()
    other = doc(1, episode=1)
    backend = make_backend(
        [example, other],
        script={
            "ann_motion_canonical:motion_to_canonical": hits(example.segment_id, other.segment_id),
            "ann_text:example_text_to_text_emb": hits(example.segment_id, other.segment_id),
        },
    )
    with build(backend, reader=reader, dtw=dtw) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))

    assert reader.asked == [example.segment_id]
    plan = response.plan
    assert plan.ranking_profile is RankingProfile.sensor_anomaly_debug  # default for a TS example
    assert plan.ts_query_waveform is not None
    assert np.allclose(np.asarray(plan.ts_query_waveform), rows)  # the segment's OWN slice
    ((ctx, seen),) = dtw.calls  # the DTW hook ran, on the fused candidates
    assert ctx.ts_query_waveform is not None and ctx.ts_query_waveform.shape == (100, 16)
    assert set(seen) == {example.segment_id, other.segment_id}
    assert set(response.context.query_vectors) == {TEXT, MOTION}  # stored; unrendered: no video
    stored = example.vectors.motion_sensor_emb_canonical
    assert stored is not None
    assert np.allclose(response.context.query_vectors[MOTION], stored, atol=1e-6)
    assert response.context.example_segment_id == example.segment_id
    assert response.context.param_targets == {
        "object_mass_kg": 2.0,
        "surface_friction": 0.4,
        "robot_model": "ur5e_2f85",
        "ctrl_mode": "torque",
        "task_type": "insertion",
    }
    boosts = {b.filter.field for b in plan.soft_boosts}
    assert boosts == {
        "params.robot_model",
        "params.task_type",
        "params.ctrl_mode",
        "params.object_mass_kg",
        "params.surface_friction",
    }
    # the stored vectors were not re-encoded (no embedder is even configured)
    assert not any(d.status == "failed" for d in response.legs)


def test_no_leg_runs_for_a_missing_modality() -> None:
    example = doc(0, episode=0)  # unrendered, no robot embedding
    backend = corpus_with(example)
    with build(backend, reader=Reader(wave())) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    requested = backend.legs_requested()
    assert not any(leg.startswith(("ann_video", "ann_motion_robot")) for leg in requested)
    st = status(response)
    for leg in (
        "ann_video_wrist:example_video_to_video_wrist",
        "ann_video_third:example_video_to_video_third",
        "ann_motion_robot:motion_to_robot",
    ):
        assert st[leg] == "skipped"
    assert "ann_text:example_text_to_text_emb" in requested
    assert "ann_motion_canonical:motion_to_canonical" in requested


def test_a_rendered_segment_example_adds_video_and_robot_legs() -> None:
    example = rendered(0)
    backend = corpus_with(example)
    with build(backend, reader=Reader(wave())) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert set(response.context.query_vectors) == {
        TEXT,
        WRIST,
        THIRD,
        MOTION,
        QueryVectorKey.motion_to_robot,
    }
    assert {
        "ann_video_wrist:example_video_to_video_wrist",
        "ann_video_third:example_video_to_video_third",
        "ann_motion_robot:motion_to_robot",
    } <= set(backend.legs_requested())


def test_include_example_default_true_keeps_the_self_match_and_false_removes_it() -> None:
    example = doc(0, episode=0)
    other = doc(1, episode=1)
    script = {
        "ann_motion_canonical:motion_to_canonical": hits(example.segment_id, other.segment_id),
        "ann_text:example_text_to_text_emb": hits(example.segment_id, other.segment_id),
    }
    backend = make_backend([example, other], script=script)
    with build(backend, reader=Reader(wave())) as o:
        default = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
        yes = o.search_by_example(ExampleQuery(segment_id=example.segment_id, include_example=True))
        no = o.search_by_example(ExampleQuery(segment_id=example.segment_id, include_example=False))
    assert default.displayed_ids == yes.displayed_ids == (example.segment_id, other.segment_id)
    assert no.displayed_ids == (other.segment_id,)
    # the leg ranks of the others do not shift when the example is excluded AFTER recall
    assert no.candidates[0].channel_ranks["ann_text:example_text_to_text_emb"] == 1


def test_include_example_default_comes_from_the_profiles_config() -> None:
    from robosearch.search._orchestrator.config import ExampleConfig
    from tests.unit.search.test_orchestrator_support import profiles_with

    example = doc(0, episode=0)
    backend = corpus_with(
        example, script={"ann_text:example_text_to_text_emb": hits(example.segment_id)}
    )
    profiles = profiles_with().model_copy(update={"example": ExampleConfig(include_example=False)})
    with build(backend, reader=Reader(wave()), profiles=profiles) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert example.segment_id not in response.displayed_ids


def test_nms_still_applies_the_example_survives_unless_a_higher_overlap_outranks_it() -> None:
    example = doc(5, episode=1, start_sec=2.0)  # [2, 4]
    neighbour = doc(2, episode=1, start_sec=2.5)  # [2.5, 4.5]: IoU 1.5 / 2.5 = 0.6 > 0.3
    far = doc(9, episode=1, start_sec=8.0)  # same episode, no overlap
    legs = "ann_text:example_text_to_text_emb"

    backend = make_backend(
        [example, neighbour, far],
        script={legs: hits(example.segment_id, neighbour.segment_id, far.segment_id)},
    )
    with build(backend) as o:  # no DTW: the segment-interval NMS of scene_discovery
        first = o.search_by_example(
            ExampleQuery(segment_id=example.segment_id, profile=RankingProfile.scene_discovery)
        )
    assert first.displayed_ids == (example.segment_id, far.segment_id)
    assert [s.segment_id for s in first.suppressed] == [neighbour.segment_id]
    assert first.suppressed[0].by_segment_id == example.segment_id

    backend = make_backend(
        [example, neighbour, far],
        script={legs: hits(neighbour.segment_id, example.segment_id, far.segment_id)},
    )
    with build(backend) as o:  # a higher-scored overlapping segment of the episode wins
        second = o.search_by_example(
            ExampleQuery(segment_id=example.segment_id, profile=RankingProfile.scene_discovery)
        )
    assert second.displayed_ids == (neighbour.segment_id, far.segment_id)
    assert second.suppressed[0].segment_id == example.segment_id


def test_exactly_tied_overlapping_segments_put_the_example_first() -> None:
    """Same matched interval + equal scores: the segment overlapping its own match most wins."""
    example = doc(5, episode=1, start_sec=2.0)
    neighbour = doc(2, episode=1, start_sec=2.5)  # sorts BEFORE the example by segment_id
    both_boosted = hits((example.segment_id, 3.0), (neighbour.segment_id, 3.0))
    backend = make_backend([example, neighbour], script={"param_only": both_boosted})
    match = TsMatch(distance=0.0, match_start_sec=2.0, match_end_sec=4.0)
    dtw = Dtw({example.segment_id: match, neighbour.segment_id: match})
    with build(backend, reader=Reader(wave()), dtw=dtw) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    # identical scores (both rank 1 in the tied param_only leg): without the tie order the
    # reranker's ascending segment_id would show the neighbour; its logged rank stays that way
    assert response.rank_pre_postprocess[neighbour.segment_id] == 1
    assert response.displayed_ids == (example.segment_id,)
    assert response.suppressed[0].segment_id == neighbour.segment_id
    assert response.candidates[0].ts_match == match


def test_the_tie_order_never_overrides_the_reranker_scores() -> None:
    example = doc(5, episode=1, start_sec=2.0)
    neighbour = doc(2, episode=1, start_sec=2.5)
    match = TsMatch(distance=0.0, match_start_sec=2.0, match_end_sec=4.0)

    class Prefer(Reranker):
        def rerank(
            self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
        ) -> list[RerankedCandidate]:
            order = sorted(candidates, key=lambda c: c.segment_id != neighbour.segment_id)
            return [RerankedCandidate(c.segment_id, 10.0 - i) for i, c in enumerate(order)]

        def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
            return None

    backend = make_backend(
        [example, neighbour],
        script={"param_only": hits((example.segment_id, 3.0), (neighbour.segment_id, 3.0))},
    )
    dtw = Dtw({example.segment_id: match, neighbour.segment_id: match})
    with build(backend, reader=Reader(wave()), dtw=dtw, reranker=Prefer()) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert response.displayed_ids == (neighbour.segment_id,)  # strictly higher score wins


def test_query_id_top_k_filters_and_profile_are_passed_through() -> None:
    example = doc(0, episode=0)
    backend = corpus_with(example, 5, script={"ann_text:example_text_to_text_emb": hits(*ids(6))})
    flt = RangeFilter(field="params.object_mass_kg", gte=0.5, lte=2.0)
    with build(backend, reader=Reader(wave())) as o:
        response = o.search_by_example(
            ExampleQuery(
                segment_id=example.segment_id,
                query_id="q-1",
                top_k=2,
                filters=(flt,),
                profile=RankingProfile.training_data_mining,
            )
        )
    assert response.query_id == "q-1" and len(response.candidates) <= 2
    assert response.ranking_profile is RankingProfile.training_data_mining
    assert all(flt in r.plan.hard_filters for r in backend.requests)


# ----------------------------------------------------------------------------- segment slice
def test_an_unreadable_segment_slice_is_a_note_and_the_query_continues_vector_only() -> None:
    example = doc(0, episode=0)
    dtw = Dtw()
    backend = corpus_with(example, script={"ann_text:example_text_to_text_emb": hits(*ids(3))})
    with build(backend, reader=Reader(FileNotFoundError("gone")), dtw=dtw) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert response.plan.ts_query_waveform is None and dtw.calls == []
    assert any("example waveform unavailable: FileNotFoundError" in n for n in response.notes)
    assert response.ranking_profile is RankingProfile.sensor_anomaly_debug  # asked for, not lost
    assert "ann_text:example_text_to_text_emb" in backend.legs_requested()


def test_a_short_slice_is_not_used_and_a_long_slice_is_cropped() -> None:
    example = doc(0, episode=0)
    backend = corpus_with(example)
    with build(backend, reader=Reader(wave(5))) as o:
        short = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert short.plan.ts_query_waveform is None
    assert any("5 samples" in n for n in short.notes)
    rows = wave(260, seed=2)
    with build(backend, reader=Reader(rows)) as o:
        long = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert long.plan.ts_query_waveform is not None and len(long.plan.ts_query_waveform) == 200
    assert np.allclose(np.asarray(long.plan.ts_query_waveform), rows[30:230])
    assert any("central 200 of 260" in n for n in long.notes)


def test_use_segment_waveform_false_is_vector_only() -> None:
    example = doc(0, episode=0)
    reader = Reader(wave())
    dtw = Dtw()
    with build(corpus_with(example), reader=reader, dtw=dtw) as o:
        response = o.search_by_example(
            ExampleQuery(segment_id=example.segment_id, use_segment_waveform=False)
        )
    assert reader.asked == [] and dtw.calls == [] and response.plan.ts_query_waveform is None


# ----------------------------------------------------------------------------- (b) a waveform
def test_a_waveform_example_is_embedded_used_for_dtw_and_defaults_to_sensor_anomaly_debug() -> None:
    ts = AlignedTS()
    rows = wave(120, seed=7)
    backend = make_backend(
        [doc(i, episode=i) for i in range(3)],
        script={"ann_motion_canonical:motion_to_canonical": hits(*ids(3))},
    )
    dtw = Dtw()
    with build(backend, ts_embedder=ts, dtw=dtw) as o:
        response = o.search_by_example(ExampleQuery(waveform=rows))
    assert ts.windows_seen == [(2, 100, 16)]
    assert set(response.context.query_vectors) == {MOTION}
    assert backend.legs_requested() == ["ann_motion_canonical:motion_to_canonical"]
    assert response.ranking_profile is RankingProfile.sensor_anomaly_debug
    assert response.plan.soft_boosts == () and response.context.param_targets == {}
    assert response.context.example_segment_id is None
    assert dtw.calls and dtw.calls[0][0].ts_query_waveform is not None
    assert np.allclose(dtw.calls[0][0].ts_query_waveform, rows)


def test_invalid_waveforms_fail_before_any_leg_runs() -> None:
    backend = make_backend([doc(0, episode=0)])
    with build(backend, ts_embedder=AlignedTS()) as o:
        for bad in (wave(5), wave(201)):
            with pytest.raises(ValueError, match="between 10 and 200"):
                o.search_by_example(ExampleQuery(waveform=bad))
        with pytest.raises(ValueError, match="finite"):
            o.search_by_example(ExampleQuery(waveform=np.full((50, 16), np.nan)))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="16"):
            o.search_by_example(ExampleQuery(waveform=np.zeros((50, 3))))  # type: ignore[arg-type]
    assert backend.requests == []


def test_a_waveform_without_a_ts_embedder_skips_the_motion_leg() -> None:
    backend = make_backend([doc(0, episode=0)], script={})
    with build(backend) as o:
        response = o.search_by_example(ExampleQuery(waveform=wave()))
    reason = {d.leg_id: d for d in response.legs}["ann_motion_canonical:motion_to_canonical"]
    assert reason.status == "skipped" and "no time-series embedder" in (reason.reason or "")
    assert backend.requests == []


# ----------------------------------------------------------------------------- (c) a video clip
class RecordingImage(AlignedImageText):
    def __init__(self) -> None:
        super().__init__()
        self.frames_seen: list[int] = []

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        self.frames_seen.append(len(frames))
        return super().embed_images(frames)


def test_a_clip_is_embedded_frame_by_frame_and_mean_pooled_into_the_wrist_key() -> None:
    image = RecordingImage()
    frames = clip(3)
    backend = make_backend([doc(i, episode=i) for i in range(3)])
    dtw = Dtw()
    with build(backend, image_embedder=image, dtw=dtw) as o:
        response = o.search_by_example(ExampleQuery(clip=frames))
    assert image.frames_seen == [3]
    assert set(response.context.query_vectors) == {WRIST}
    rows = image.embed_images(list(frames)).astype(np.float64)
    expected = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).mean(axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(response.context.query_vectors[WRIST], expected, atol=1e-6)
    assert backend.legs_requested() == ["ann_video_wrist:example_video_to_video_wrist"]
    assert response.ranking_profile is RankingProfile.scene_discovery  # visual: nothing for DTW
    assert dtw.calls == [] and response.plan.ts_query_waveform is None


def test_the_camera_argument_selects_the_third_or_both_keys() -> None:
    image = RecordingImage()
    backend = make_backend([doc(i, episode=i) for i in range(2)])
    with build(backend, image_embedder=image) as o:
        third = o.search_by_example(ExampleQuery(clip=clip(), camera="third"))
        both = o.search_by_example(ExampleQuery(clip=clip(), camera="both"))
    assert set(third.context.query_vectors) == {THIRD}
    assert set(both.context.query_vectors) == {WRIST, THIRD}
    assert image.frames_seen == [3, 3]  # embedded once per query, whatever the camera count
    assert np.array_equal(both.context.query_vectors[WRIST], both.context.query_vectors[THIRD])


def test_a_clip_without_an_image_embedder_or_with_black_frames_skips_its_legs() -> None:
    backend = make_backend([doc(0, episode=0)])
    with build(backend) as o:
        none = o.search_by_example(ExampleQuery(clip=clip()))
    leg = {d.leg_id: d for d in none.legs}["ann_video_wrist:example_video_to_video_wrist"]
    assert leg.status == "skipped" and "no image-text embedder" in (leg.reason or "")
    with build(backend, image_embedder=RecordingImage()) as o:
        black = o.search_by_example(ExampleQuery(clip=np.zeros((2, 8, 8, 3), dtype=np.uint8)))
    leg = {d.leg_id: d for d in black.legs}["ann_video_wrist:example_video_to_video_wrist"]
    assert leg.status == "skipped" and "degenerate" in (leg.reason or "")
    assert backend.requests == []


def test_a_failing_image_embedder_skips_the_leg_instead_of_failing_the_query() -> None:
    class Broken(AlignedImageText):
        def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
            raise RuntimeError("mps out of memory")

    with build(make_backend([doc(0, episode=0)]), image_embedder=Broken()) as o:
        response = o.search_by_example(ExampleQuery(clip=clip()))
    leg = {d.leg_id: d for d in response.legs}["ann_video_wrist:example_video_to_video_wrist"]
    assert leg.status == "skipped" and "RuntimeError" in (leg.reason or "")


def test_too_many_frames_and_a_too_large_clip_are_rejected() -> None:
    backend = make_backend([doc(0, episode=0)])
    limits = ExampleLimits(
        max_frames=4, max_clip_bytes=10_000, min_waveform_samples=10, max_waveform_samples=200
    )
    with build(backend, image_embedder=RecordingImage(), example_limits=limits) as o:
        with pytest.raises(ValueError, match="5 frames"):
            o.search_by_example(ExampleQuery(clip=clip(5)))
        with pytest.raises(ValueError, match="MiB"):
            o.search_by_example(ExampleQuery(clip=np.ones((2, 60, 60, 3), dtype=np.uint8)))
    assert backend.requests == []


def test_the_default_frame_limit_comes_from_the_configuration() -> None:
    backend = make_backend([doc(0, episode=0)])
    image = RecordingImage()
    with build(backend, image_embedder=image) as o:
        limit = o.profiles.example.max_frames
        too_many = np.ones((limit + 1, 2, 2, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="frames"):
            o.search_by_example(ExampleQuery(clip=too_many))
        o.search_by_example(ExampleQuery(clip=too_many[:limit]))  # exactly at the limit: fine
    assert image.frames_seen == [limit]


# ----------------------------------------------------------------------------- combinations
def test_a_waveform_overrides_the_segments_slice_and_its_stored_motion_vector() -> None:
    ts = AlignedTS()
    example = doc(0, episode=0)
    reader = Reader(wave(100, seed=1))
    dtw = Dtw()
    own = wave(120, seed=9)
    with build(corpus_with(example), reader=reader, ts_embedder=ts, dtw=dtw) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id, waveform=own))
    assert reader.asked == []  # the user's waveform replaces the slice: no Zarr read
    assert np.allclose(np.asarray(response.plan.ts_query_waveform), own)
    stored = np.asarray(example.vectors.motion_sensor_emb_canonical, dtype=np.float32)
    assert ts.windows_seen == [(2, 100, 16)]  # embedded ...
    assert not np.allclose(
        response.context.query_vectors[MOTION], stored, atol=1e-3
    )  # ... and used
    assert {TEXT} <= set(response.context.query_vectors)  # the rest of the example stays stored
    assert response.context.example_segment_id == example.segment_id
    assert response.context.param_targets["robot_model"] == example.params.robot_model


def test_a_segment_slice_does_not_re_encode_the_stored_motion_vector() -> None:
    ts = AlignedTS()
    example = doc(0, episode=0)
    with build(corpus_with(example), reader=Reader(wave()), ts_embedder=ts) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert ts.windows_seen == []
    stored = np.asarray(example.vectors.motion_sensor_emb_canonical, dtype=np.float32)
    assert np.allclose(response.context.query_vectors[MOTION], stored, atol=1e-6)


def test_a_clip_overrides_the_stored_video_vector_of_its_camera_only() -> None:
    image = RecordingImage()
    example = rendered(0)
    with build(corpus_with(example), reader=Reader(wave()), image_embedder=image) as o:
        response = o.search_by_example(
            ExampleQuery(segment_id=example.segment_id, clip=clip(2), camera="wrist")
        )
    vectors = response.context.query_vectors
    stored_wrist = np.asarray(example.vectors.video_emb_wrist, dtype=np.float32)
    stored_third = np.asarray(example.vectors.video_emb_third_person, dtype=np.float32)
    assert not np.allclose(vectors[WRIST], stored_wrist, atol=1e-3)  # the clip's pooled vector
    assert np.allclose(vectors[THIRD], stored_third, atol=1e-6)  # untouched
    assert image.frames_seen == [2]


def test_a_clip_gives_an_unrendered_segment_a_video_leg() -> None:
    example = doc(0, episode=0)  # no stored video vectors
    backend = corpus_with(example)
    with build(backend, reader=Reader(wave()), image_embedder=RecordingImage()) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id, clip=clip()))
    assert WRIST in response.context.query_vectors
    assert "ann_video_wrist:example_video_to_video_wrist" in backend.legs_requested()
    assert status(response)["ann_video_third:example_video_to_video_third"] == "skipped"


# ----------------------------------------------------------------------------- errors, wrapper
def test_an_unknown_segment_is_an_error_and_runs_no_leg() -> None:
    backend = make_backend([doc(0, episode=0)])
    with build(backend, reader=Reader(wave())) as o, pytest.raises(ExampleSegmentNotFoundError):
        o.search_by_example(ExampleQuery(segment_id="01JDK3M9Q2R7T5V8X1ZB4C9999:x:0000"))
    assert backend.requests == []


def test_similar_to_segment_is_the_vector_only_wrapper() -> None:
    example = doc(0, episode=0)
    reader = Reader(wave())
    dtw = Dtw()
    backend = corpus_with(
        example, script={"ann_text:example_text_to_text_emb": hits(example.segment_id, *ids(3)[1:])}
    )
    with build(backend, reader=reader, dtw=dtw) as o:
        response = o.similar_to_segment(example.segment_id, top_k=5)
    assert reader.asked == [] and dtw.calls == []  # no DTW query: vectors and parameters only
    assert response.ranking_profile is RankingProfile.scene_discovery
    assert example.segment_id not in response.displayed_ids  # always excluded
    assert response.plan.ts_query_waveform is None and response.context.param_targets
    explicit = None
    with build(backend, reader=reader, dtw=dtw) as o:
        explicit = o.similar_to_segment(example.segment_id, profile="sim_config_match")
    assert explicit.ranking_profile is RankingProfile.sim_config_match


def test_search_with_example_segment_id_keeps_excluding_the_example() -> None:
    example = doc(0, episode=0)
    other = doc(1, episode=1)
    backend = make_backend(
        [example, other],
        script={"ann_text:example_text_to_text_emb": hits(example.segment_id, other.segment_id)},
    )
    with build(backend) as o:
        response = o.search(example_segment_id=example.segment_id)
    assert response.displayed_ids == (other.segment_id,)


# ----------------------------------------------------------------------------- default reader
def test_the_default_reader_reads_the_segments_own_canonical_50hz_slice(tmp_path: Path) -> None:
    from robosearch.schemas.uri import uri_from_local_path
    from tests.unit.search.test_dtw_attach import T_OFFSET, write

    uri = write(tmp_path, 1, plant=200, seed=1)
    start = T_OFFSET + 4.0  # the planted pattern starts at label 4.25
    segment = doc(
        0, episode=1, start_sec=start, **{"uris__zarr_uri": uri_from_local_path(tmp_path / "x")}
    ).model_copy(deep=True)
    uris = segment.uris.model_copy(update={"zarr_uri": uri})
    segment = segment.model_copy(update={"uris": uris})
    rows = read_segment_waveform(segment)
    assert rows.shape == (100, 16) and rows.dtype == np.float32
    from tests.unit.search.test_dtw_attach import pattern

    assert np.allclose(rows, pattern())
    # and through the orchestrator (default reader): the plan carries exactly those rows
    backend = make_backend([segment])
    with build(backend) as o:
        response = o.search_by_example(ExampleQuery(segment_id=segment.segment_id))
    assert np.allclose(np.asarray(response.plan.ts_query_waveform), pattern())


def test_a_missing_zarr_with_the_default_reader_is_a_note_not_an_error(tmp_path: Path) -> None:
    example = doc(0, episode=0)  # its zarr_uri points at a lake that does not exist
    with build(make_backend([example])) as o:
        response = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
    assert response.plan.ts_query_waveform is None
    assert any("example waveform unavailable" in n for n in response.notes)


# ----------------------------------------------------------------------------- RRF weights
def test_param_only_is_down_weighted_for_example_queries_only() -> None:
    example = doc(0, episode=0)
    boosted = doc(1, episode=1)
    script = {"param_only": hits((boosted.segment_id, 3.0))}  # only the param_only leg votes

    def rrf_of(call: str, query: ExampleQuery | None = None) -> float:
        backend = make_backend([example, boosted], script=script)
        with build(backend, reader=Reader(wave())) as o:
            if call == "example":
                assert query is not None
                response = o.search_by_example(query)
            else:
                response = o.similar_to_segment(example.segment_id)
        (cand,) = [c for c in response.candidates if c.segment_id == boosted.segment_id]
        return cand.rrf_score

    base = ExampleQuery(segment_id=example.segment_id)
    assert rrf_of("example", base) == pytest.approx(0.25 / 61)  # query_by_example.rrf_weights
    assert rrf_of("similar") == pytest.approx(1.0 / 61)  # similar_to_segment is unchanged
    own = ExampleQuery(segment_id=example.segment_id, rrf_weights={RecallChannel.param_only: 0.5})
    assert rrf_of("example", own) == pytest.approx(0.5 / 61)
    plain = ExampleQuery(segment_id=example.segment_id, rrf_weights={})
    assert rrf_of("example", plain) == pytest.approx(1.0 / 61)  # {} = the profile's own weights


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_rrf_weights_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="rrf_weights"):
        ExampleQuery(segment_id="s", rrf_weights={RecallChannel.param_only: bad})
    with pytest.raises(ValueError):
        ExampleQuery(segment_id="s", rrf_weights={"nope": 1.0})  # type: ignore[dict-item]
