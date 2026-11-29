"""Embedding stage (P2-07) against the mock providers and in-memory media/canonical sources.

Hermetic: no model, no network, no lake. The data-lake sources are covered in
``test_embedders_lake.py`` and the real models in ``test_embedders_models.py``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from robosearch.pipeline._embed.config import (
    EmbeddersConfig,
    MotionConfig,
    RobotEmbeddingConfig,
    TextConfig,
    VideoConfig,
    load_embedders_config,
)
from robosearch.pipeline._embed.keyframes import plan_runs, select_keyframe_indices
from robosearch.pipeline._embed.sources import MediaUnavailableError
from robosearch.pipeline._embed.windows import (
    REASON_EMPTY_WINDOW,
    REASON_NONFINITE_WINDOW,
    to_model_windows,
)
from robosearch.pipeline.embedders import (
    EmbeddingBundle,
    EmbeddingError,
    EmbeddingStage,
    MotionEmbedStage,
    SegmentInput,
    TextEmbedStage,
    VectorResult,
    VideoEmbedStage,
    check_dims,
    vector_specs_from_providers,
)
from robosearch.providers.base import EmbedRole, ProviderInfo
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas.errors import ManifestMismatchError
from robosearch.schemas.index import IndexManifest, VectorDType, VectorFieldManifest
from robosearch.schemas.segment import SegmentDocument, SegmentVectors
from robosearch.settings import Tier
from robosearch.storage.video_io import VideoError

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

EP_A: Final = "01KB3W4W0CT3JYJDKZ784Y1FS6"
EP_B: Final = "01KB3W4W0RV073B0CW1CFRK7ZP"
EP_C: Final = "01KB3W4W0SYJ4CYW2VDJH4AEV8"
FPS: Final = 30.0
WRIST: Final = "wrist_cam"
THIRD: Final = "third_person_cam"


# ----------------------------------------------------------------------------- fakes / helpers
def seg(
    i: int,
    episode: str = EP_A,
    start: float = 0.0,
    end: float = 2.0,
    *,
    robot: str = "franka_panda",
    caption: str | None = None,
) -> SegmentInput:
    return SegmentInput(
        segment_id=f"{episode}:{i}",
        episode_id=episode,
        start_sec=start,
        end_sec=end,
        robot_model=robot,
        task_type="pick_and_place",
        auto_caption_en=caption if caption is not None else f"The arm moves object {i}.",
    )


def frame_timestamps(n: int = 300) -> F64:
    """Persisted-style timestamps: ``k / 30`` snapped to the 2 ms physics grid."""
    return np.round(np.arange(n) / FPS / 0.002) * 0.002


def colour_frame(k: int) -> U8:
    """A distinct, never-black solid frame per frame index."""
    rgb = ((k * 37) % 200 + 30, (k * 91) % 200 + 30, (k * 53) % 200 + 30)
    return np.full((8, 8, 3), rgb, dtype=np.uint8)


class ArrayStream:
    """In-memory :class:`CameraStream`; ``bad`` frame indices make a decode run raise."""

    def __init__(
        self, ts: F64, *, black: frozenset[int] = frozenset(), bad: frozenset[int] = frozenset()
    ) -> None:
        self.ts = ts
        self.black = black
        self.bad = bad
        self.calls: list[tuple[int, int]] = []

    @property
    def timestamps_sec(self) -> F64:
        return self.ts

    def read_frames(self, start_index: int, stop_index: int) -> U8:
        self.calls.append((start_index, stop_index))
        if any(start_index <= k < stop_index for k in self.bad):
            raise VideoError("corrupt")
        frames = [
            np.zeros((8, 8, 3), dtype=np.uint8) if k in self.black else colour_frame(k)
            for k in range(start_index, stop_index)
        ]
        return np.stack(frames)


class DictMedia:
    def __init__(self, table: dict[tuple[str, str], ArrayStream | Exception | None]) -> None:
        self.table = table

    def open_stream(self, episode_id: str, camera: str) -> ArrayStream | None:
        value = self.table.get((episode_id, camera))
        if isinstance(value, Exception):
            raise value
        return value


class ArrayCanonical:
    """In-memory canonical_50hz: episode -> ``(T50, 16)`` with labels ``i / 50``."""

    def __init__(self, table: dict[str, F32 | Exception]) -> None:
        self.table = table

    def read_window(self, episode_id: str, start_sec: float, end_sec: float) -> F32:
        value = self.table[episode_id]
        if isinstance(value, Exception):
            raise value
        labels: F64 = np.arange(value.shape[0], dtype=np.float64) / 50.0
        lo = int(np.searchsorted(labels, start_sec - 1e-9, side="left"))
        hi = int(np.searchsorted(labels, end_sec - 1e-9, side="left"))
        return value[lo:hi].copy()


def canonical_rows(seed: int, n: int = 700, channels: int = 16) -> F32:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 14.0, n)[:, None]
    base = np.sin(t * rng.uniform(0.5, 3.0, channels)[None] + rng.uniform(0, 6, channels)[None])
    return (base + 0.05 * rng.standard_normal((n, channels))).astype(np.float32)


class RecordingText(MockTextEmbedder):
    def __init__(self, dims: int) -> None:
        super().__init__(dims)
        self.calls: list[tuple[tuple[str, ...], EmbedRole]] = []

    def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> F32:
        self.calls.append((tuple(texts), role))
        return super().embed_texts(texts, role=role)


class RecordingImage(MockImageTextEmbedder):
    def __init__(self, dims: int) -> None:
        super().__init__(dims)
        self.n_frames = 0
        self.batches: list[int] = []

    def embed_images(self, frames: Sequence[U8]) -> F32:
        self.n_frames += len(frames)
        self.batches.append(len(frames))
        return super().embed_images(frames)


def video_stage(
    media: DictMedia,
    *,
    dims: int = 64,
    config: VideoConfig | None = None,
    provider: MockImageTextEmbedder | None = None,
) -> VideoEmbedStage:
    return VideoEmbedStage(provider or MockImageTextEmbedder(dims), media, config)


def full_stage(
    media: DictMedia,
    canonical: ArrayCanonical,
    *,
    dims: tuple[int, int, int] = (48, 64, 32),
    batch: int = 32,
) -> EmbeddingStage:
    text_cfg = TextConfig(batch_size=batch)
    video_cfg = VideoConfig(batch_size=batch, pooling="mean4")
    motion_cfg = MotionConfig(batch_size=batch)
    return EmbeddingStage(
        TextEmbedStage(MockTextEmbedder(dims[0]), text_cfg),
        MotionEmbedStage(MockTSEmbedder(dims[2]), canonical, motion_cfg),
        VideoEmbedStage(MockImageTextEmbedder(dims[1]), media, video_cfg),
    )


def f32(vec: NDArray[np.floating]) -> F32:
    return np.asarray(vec, dtype=np.float32)


def assert_unit_or_zero(vec: NDArray[np.float16]) -> None:
    assert vec.dtype == np.float16
    assert np.isfinite(vec).all()
    norm = float(np.linalg.norm(vec.astype(np.float64)))
    assert norm == 0.0 or abs(norm - 1.0) < 2e-3  # float16 rounding of a unit vector


# ----------------------------------------------------------------------------- config
def test_shipped_yaml_equals_model_defaults() -> None:
    assert load_embedders_config() == EmbeddersConfig()


def test_config_defaults_follow_adr_0003() -> None:
    cfg = EmbeddersConfig()
    assert cfg.video.pooling == "centre"
    assert cfg.video.active_fractions == (0.5,)
    assert VideoConfig(pooling="mean4").active_fractions == (0.125, 0.375, 0.625, 0.875)
    assert cfg.motion.robot_embedding.enabled is False


@pytest.mark.parametrize(
    "template",
    [
        "no caption here",
        "{auto_caption_en} {unknown}",
        "{auto_caption_en:>10}",
        "{auto_caption_en!r}",
    ],
)
def test_text_template_validation(template: str) -> None:
    with pytest.raises(ValueError):
        TextConfig(template=template)


def test_video_fractions_must_be_increasing_in_open_unit_interval() -> None:
    for bad in ((0.5, 0.4), (0.0, 0.5), (0.5, 1.0), ()):
        with pytest.raises(ValueError):
            VideoConfig(fractions={"centre": (0.5,), "mean4": bad})
    with pytest.raises(ValueError):
        VideoConfig(cameras={"video_emb_wrist": "cam", "video_emb_third_person": "cam"})
    with pytest.raises(ValueError):
        VideoConfig(cameras={"nope": "cam"})


def test_robot_embedding_enabled_needs_models() -> None:
    with pytest.raises(ValueError):
        RobotEmbeddingConfig(enabled=True)


# ----------------------------------------------------------------------------- keyframes
@st.composite
def _window_case(draw: st.DrawFn) -> tuple[F64, float, float, tuple[float, ...]]:
    steps = draw(st.lists(st.floats(0.005, 0.2), min_size=1, max_size=120))
    ts = np.cumsum(np.asarray(steps, dtype=np.float64))
    a = draw(st.floats(0.0, float(ts[-1]) + 0.2))
    width = draw(st.floats(0.01, 4.0))
    fr = draw(st.lists(st.floats(0.01, 0.99), min_size=1, max_size=6, unique=True))
    return ts, a, a + width, tuple(sorted(fr))


@settings(max_examples=300, deadline=None)
@given(_window_case())
def test_keyframes_are_persisted_frames_inside_the_window(
    case: tuple[F64, float, float, tuple[float, ...]],
) -> None:
    ts, start, end, fractions = case
    idx = select_keyframe_indices(ts, start, end, fractions)
    inside = np.flatnonzero((ts >= start) & (ts <= end))
    if inside.size == 0:
        assert idx.size == 0
        return
    assert idx.size >= 1
    assert np.all(np.diff(idx) > 0)  # strictly increasing frame times
    assert np.isin(ts[idx], ts).all()
    assert np.all((ts[idx] >= start) & (ts[idx] <= end))
    # nearest-persisted-frame property, ties to the earlier frame (brute force)
    expected = {
        int(inside[np.argmin(np.abs(ts[inside] - (start + f * (end - start))))]) for f in fractions
    }
    assert set(idx.tolist()) == expected


def test_four_keyframes_of_a_2s_window_are_distinct_and_increasing() -> None:
    ts = frame_timestamps()
    idx = select_keyframe_indices(ts, 3.0, 5.0, (0.125, 0.375, 0.625, 0.875))
    assert idx.size == 4 and np.all(np.diff(idx) > 0) and np.all(np.diff(ts[idx]) > 0)
    for k, target in zip(idx, (3.25, 3.75, 4.25, 4.75), strict=True):
        assert abs(ts[k] - target) <= 0.5 / FPS + 0.002  # within half a frame (+ grid snap)
    centre = select_keyframe_indices(ts, 3.0, 5.0, (0.5,))
    assert centre.tolist() == [round(4.0 * FPS)]


def test_keyframes_use_persisted_times_not_index_arithmetic() -> None:
    # frames drift away from k/fps: the chosen index must follow the persisted values
    ts = frame_timestamps(120) + np.linspace(0.0, 0.5, 120)
    idx = select_keyframe_indices(ts, 1.0, 3.0, (0.5,))
    assert abs(ts[idx[0]] - 2.0) <= abs(ts - 2.0)[(ts >= 1.0) & (ts <= 3.0)].min() + 1e-12
    assert idx[0] != round(2.0 * FPS)


def test_keyframes_empty_when_no_frame_in_window() -> None:
    ts = frame_timestamps(30)  # 0 .. ~0.97 s
    assert select_keyframe_indices(ts, 5.0, 7.0, (0.5,)).size == 0
    assert select_keyframe_indices(ts, 0.101, 0.103, (0.5,)).size == 0


@settings(max_examples=200, deadline=None)
@given(
    st.lists(st.integers(0, 600), max_size=60),
    st.integers(1, 40),
    st.integers(1, 20),
)
def test_plan_runs_partitions_the_needed_indices(
    indices: list[int], max_run: int, gap: int
) -> None:
    runs = plan_runs(indices, max_run_frames=max_run, merge_gap_frames=gap)
    needed = sorted(set(indices))
    covered = [k for a, b in runs for k in range(a, b) if k in set(needed)]
    assert covered == needed
    for (_a, b), (c, _d) in itertools.pairwise(runs):
        assert b <= c  # disjoint and ordered
    for a, b in runs:
        assert b - a <= max_run
        assert a in needed and (b - 1) in needed  # no run starts or ends on an unneeded frame


def test_plan_runs_rejects_bad_limits() -> None:
    with pytest.raises(ValueError):
        plan_runs([1], max_run_frames=0, merge_gap_frames=1)


# ----------------------------------------------------------------------------- windows
@settings(max_examples=200, deadline=None)
@given(st.integers(0, 400), st.sampled_from(["strided_mean", "centre_crop"]))
def test_to_model_windows_shapes_and_content(n: int, policy: str) -> None:
    length, tol = 100, 2
    x = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    wins, reason = to_model_windows(
        x,
        length,
        long_window="strided_mean" if policy == "strided_mean" else "centre_crop",
        length_tolerance_samples=tol,
    )
    if n == 0:
        assert reason == REASON_EMPTY_WINDOW and wins.shape == (0, length, 3)
        return
    assert reason is None and wins.shape[1:] == (length, 3)
    if n <= length:
        assert wins.shape[0] == 1
        np.testing.assert_array_equal(wins[0, :n], x)
        assert (wins[0, n:] == x[-1]).all()  # edge padding
    elif n <= length + tol or policy == "centre_crop":
        assert wins.shape[0] == 1
        off = (n - length) // 2
        np.testing.assert_array_equal(wins[0], x[off : off + length])
    else:
        starts = [int(w[0, 0] // 3) for w in wins]  # first element encodes the start row
        assert starts[0] == 0 and starts[-1] == n - length
        assert all(b > a for a, b in itertools.pairwise(starts))
        assert all(b - a <= length // 2 for a, b in itertools.pairwise(starts))
        for s, w in zip(starts, wins, strict=True):
            np.testing.assert_array_equal(w, x[s : s + length])


def test_six_second_window_gives_five_half_overlapping_windows() -> None:
    wins, _ = to_model_windows(canonical_rows(1, 300), 100)
    assert wins.shape == (5, 100, 16)


def test_non_finite_window_is_rejected_with_reason() -> None:
    x = canonical_rows(2, 100)
    x[10, 4] = np.nan
    wins, reason = to_model_windows(x, 100)
    assert wins.shape[0] == 0 and reason == REASON_NONFINITE_WINDOW
    x[10, 4] = np.inf
    assert to_model_windows(x, 100)[1] == REASON_NONFINITE_WINDOW


# ----------------------------------------------------------------------------- text stage
def test_text_template_is_documented_default_and_excludes_ja() -> None:
    stage = TextEmbedStage(MockTextEmbedder(16))
    s = seg(0, caption="Contact starts,  then slips.")
    assert (
        stage.compose(s) == "task: pick_and_place; robot: franka_panda; Contact starts, then slips."
    )
    custom = TextEmbedStage(
        MockTextEmbedder(16), TextConfig(template="{robot_model}|{phase_label}|{auto_caption_en}")
    )
    assert custom.compose(s) == "franka_panda|none|Contact starts, then slips."


def test_text_stage_uses_document_role_and_one_row_per_unique_text() -> None:
    provider = RecordingText(32)
    stage = TextEmbedStage(provider, TextConfig(batch_size=2))
    segs = [
        seg(0, caption="a b"),
        seg(1, caption="c d"),
        seg(2, caption="a b"),
        seg(3, caption="e f"),
    ]
    out = stage.embed(segs)["text_emb"]
    assert len(out) == 4
    assert [c[1] for c in provider.calls] == ["document", "document"]
    assert [len(c[0]) for c in provider.calls] == [2, 1]  # 3 unique texts, batches of 2
    first, third = out[0].vector, out[2].vector
    assert first is not None and third is not None
    assert first.tobytes() == third.tobytes()


def test_text_output_is_float16_unit_and_finite() -> None:
    out = TextEmbedStage(MockTextEmbedder(1024)).embed([seg(i) for i in range(5)])["text_emb"]
    for r in out:
        assert r.vector is not None and r.vector.shape == (1024,)
        assert_unit_or_zero(r.vector)
        assert float(np.linalg.norm(r.vector.astype(np.float64))) > 0.99
        assert not r.vector.flags.writeable
        assert r.reasons == ()


@pytest.mark.parametrize("caption", ["", "   ", "\n\t"])
def test_blank_caption_gives_zero_row_and_reason(caption: str) -> None:
    (r,) = TextEmbedStage(MockTextEmbedder(24)).embed([seg(0, caption=caption)])["text_emb"]
    assert r.vector is not None and not r.vector.any() and np.isfinite(r.vector).all()
    assert [x.code for x in r.reasons] == ["empty_caption"]


def test_text_batch_size_does_not_change_results() -> None:
    segs = [seg(i, caption=f"caption number {i % 7} of the run") for i in range(40)]
    a = TextEmbedStage(MockTextEmbedder(64), TextConfig(batch_size=1)).embed(segs)["text_emb"]
    b = TextEmbedStage(MockTextEmbedder(64), TextConfig(batch_size=32)).embed(segs)["text_emb"]
    for x, y in zip(a, b, strict=True):
        assert x.vector is not None and y.vector is not None
        assert x.vector.tobytes() == y.vector.tobytes()


def test_text_provider_contract_breach_raises() -> None:
    class Broken(MockTextEmbedder):
        def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> F32:
            out = super().embed_texts(texts, role=role)
            out[0, 0] = np.nan
            return out

    with pytest.raises(EmbeddingError):
        TextEmbedStage(Broken(8)).embed([seg(0)])

    class WrongDims(MockTextEmbedder):
        def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> F32:
            return super().embed_texts(texts, role=role)[:, :4]

    with pytest.raises(EmbeddingError):
        TextEmbedStage(WrongDims(8)).embed([seg(0)])


def test_stage_requires_provider_dims() -> None:
    class NoDims(MockTextEmbedder):
        @property
        def info(self) -> ProviderInfo:
            return ProviderInfo(provider="mock", model="m", revision="r", dims=None, tier=Tier.MOCK)

    with pytest.raises(ValueError):
        TextEmbedStage(NoDims(8))


# ----------------------------------------------------------------------------- video stage
def test_unrendered_segments_have_no_video_vector_and_no_reason() -> None:
    stage = video_stage(DictMedia({}))
    out = stage.embed([seg(0), seg(1)])
    assert set(out) == {"video_emb_wrist", "video_emb_third_person"}
    for results in out.values():
        assert all(r.vector is None and r.reasons == () for r in results)


def test_centre_frame_vector_is_that_frames_embedding() -> None:
    ts = frame_timestamps()
    media = DictMedia({(EP_A, WRIST): ArrayStream(ts)})
    provider = MockImageTextEmbedder(64)
    (r,) = video_stage(media, provider=provider).embed([seg(0, start=1.0, end=3.0)])[
        "video_emb_wrist"
    ]
    k = int(select_keyframe_indices(ts, 1.0, 3.0, (0.5,))[0])
    expected = provider.embed_images([colour_frame(k)])[0].astype(np.float16)
    assert r.vector is not None and r.vector.dtype == np.float16
    np.testing.assert_array_equal(r.vector, expected)
    third = video_stage(media).embed([seg(0, start=1.0, end=3.0)])["video_emb_third_person"][0]
    assert third.vector is None and third.reasons == ()  # that camera is not rendered


def test_mean4_pooling_is_renormalised_mean_of_frame_vectors() -> None:
    ts = frame_timestamps()
    media = DictMedia({(EP_A, WRIST): ArrayStream(ts)})
    provider = MockImageTextEmbedder(64)
    cfg = VideoConfig(pooling="mean4")
    (r,) = video_stage(media, config=cfg, provider=provider).embed([seg(0, start=1.0, end=3.0)])[
        "video_emb_wrist"
    ]
    idx = select_keyframe_indices(ts, 1.0, 3.0, cfg.active_fractions)
    assert idx.size == 4
    rows = provider.embed_images([colour_frame(int(k)) for k in idx]).astype(np.float64)
    mean = rows.mean(axis=0)
    expected = (mean / np.linalg.norm(mean)).astype(np.float16)
    assert r.vector is not None
    np.testing.assert_array_equal(r.vector, expected)
    assert_unit_or_zero(r.vector)


def test_overlapping_windows_embed_each_unique_frame_once() -> None:
    ts = frame_timestamps()
    stream = ArrayStream(ts)
    media = DictMedia({(EP_A, WRIST): stream})
    provider = RecordingImage(32)
    cfg = VideoConfig(pooling="mean4", batch_size=5)
    segs = [seg(i, start=0.5 * i, end=0.5 * i + 2.0) for i in range(8)]
    out = video_stage(media, config=cfg, provider=provider).embed(segs)["video_emb_wrist"]
    unique = {
        int(k)
        for s in segs
        for k in select_keyframe_indices(ts, s.start_sec, s.end_sec, cfg.active_fractions)
    }
    assert provider.n_frames == len(unique) < 4 * len(segs)
    assert max(provider.batches) <= 5
    assert all(r.vector is not None for r in out)
    assert len(stream.calls) < len(unique)  # needed frames share decode runs


def test_video_batch_size_does_not_change_results() -> None:
    ts = frame_timestamps()
    segs = [seg(i, start=0.5 * i, end=0.5 * i + 2.0) for i in range(10)]

    def run(batch: int) -> list[VectorResult]:
        media = DictMedia({(EP_A, WRIST): ArrayStream(ts)})
        cfg = VideoConfig(pooling="mean4", batch_size=batch)
        return video_stage(media, config=cfg).embed(segs)["video_emb_wrist"]

    for x, y in zip(run(1), run(16), strict=True):
        assert x.vector is not None and y.vector is not None
        assert x.vector.tobytes() == y.vector.tobytes()


def test_missing_or_corrupt_video_gives_none_with_reason_and_keeps_the_batch() -> None:
    ts = frame_timestamps()
    media = DictMedia(
        {
            (EP_A, WRIST): ArrayStream(ts),
            (EP_B, WRIST): MediaUnavailableError("frame timestamps but no mp4"),
            (EP_C, WRIST): ArrayStream(ts, bad=frozenset(range(100, 160))),
        }
    )
    segs = [
        seg(0, EP_A, 0.0, 2.0),
        seg(1, EP_B, 0.0, 2.0),
        seg(2, EP_C, 0.0, 2.0),  # frames 0..60 decode fine
        seg(3, EP_C, 3.5, 5.5),  # frames in 105..165: corrupt
        seg(4, EP_A, 400.0, 402.0),  # beyond the last frame
    ]
    res = video_stage(media).embed(segs)["video_emb_wrist"]
    assert res[0].vector is not None and res[0].reasons == ()
    assert res[1].vector is None and [r.code for r in res[1].reasons] == ["media_unavailable"]
    assert res[1].reasons[0].detail == "MediaUnavailableError"
    assert res[2].vector is not None
    assert res[3].vector is None and [r.code for r in res[3].reasons] == ["decode_failed"]
    assert res[4].vector is None and [r.code for r in res[4].reasons] == ["no_frame_in_window"]
    assert all(r.field == "video_emb_wrist" for x in res for r in x.reasons)


def test_short_decode_read_is_a_failure_not_a_crash() -> None:
    class Short(ArrayStream):
        def read_frames(self, start_index: int, stop_index: int) -> U8:
            return super().read_frames(start_index, stop_index)[:-1]

    media = DictMedia({(EP_A, WRIST): Short(frame_timestamps())})
    (r,) = video_stage(media).embed([seg(0)])["video_emb_wrist"]
    assert r.vector is None and [x.code for x in r.reasons] == ["decode_failed"]


def test_all_black_frames_are_degenerate_not_a_zero_vector() -> None:
    ts = frame_timestamps()
    media = DictMedia({(EP_A, WRIST): ArrayStream(ts, black=frozenset(range(300)))})
    (r,) = video_stage(media).embed([seg(0)])["video_emb_wrist"]
    assert r.vector is None and [x.code for x in r.reasons] == ["degenerate_frames"]


def test_a_black_frame_is_left_out_of_the_pool() -> None:
    ts = frame_timestamps()
    cfg = VideoConfig(pooling="mean4")
    idx = select_keyframe_indices(ts, 0.0, 2.0, cfg.active_fractions)
    media = DictMedia({(EP_A, WRIST): ArrayStream(ts, black=frozenset({int(idx[0])}))})
    provider = MockImageTextEmbedder(64)
    (r,) = video_stage(media, config=cfg, provider=provider).embed([seg(0)])["video_emb_wrist"]
    rows = provider.embed_images([colour_frame(int(k)) for k in idx[1:]]).astype(np.float64)
    mean = rows.mean(axis=0)
    assert r.vector is not None
    np.testing.assert_array_equal(r.vector, (mean / np.linalg.norm(mean)).astype(np.float16))


# ----------------------------------------------------------------------------- motion stage
def motion_stage(
    table: dict[str, F32 | Exception],
    *,
    dims: int = 40,
    config: MotionConfig | None = None,
    robot: MockTSEmbedder | None = None,
) -> MotionEmbedStage:
    return MotionEmbedStage(
        MockTSEmbedder(dims), ArrayCanonical(table), config, robot_provider=robot
    )


def test_two_second_window_equals_direct_provider_embedding() -> None:
    rows = canonical_rows(3)
    provider = MockTSEmbedder(40)
    out = motion_stage({EP_A: rows}).embed([seg(0, start=1.0, end=3.0)])
    (r,) = out["motion_sensor_emb_canonical"]
    expected = provider.embed_windows(rows[50:150][None])[0].astype(np.float16)
    assert r.vector is not None and r.reasons == ()
    np.testing.assert_array_equal(r.vector, expected)
    assert_unit_or_zero(r.vector)
    assert out["motion_sensor_emb_robot"][0].vector is None


def test_six_second_window_is_the_renormalised_mean_of_strided_windows() -> None:
    rows = canonical_rows(4)
    provider = MockTSEmbedder(40)
    (r,) = motion_stage({EP_A: rows}).embed([seg(0, start=2.0, end=8.0)])[
        "motion_sensor_emb_canonical"
    ]
    wins, _ = to_model_windows(rows[100:400], 100)
    assert wins.shape[0] == 5
    unit = provider.embed_windows(wins).astype(np.float64)
    mean = unit.mean(axis=0)
    expected = (mean / np.linalg.norm(mean)).astype(np.float16)
    assert r.vector is not None
    np.testing.assert_array_equal(r.vector, expected)
    centre = motion_stage({EP_A: rows}, config=MotionConfig(long_window="centre_crop")).embed(
        [seg(0, start=2.0, end=8.0)]
    )["motion_sensor_emb_canonical"][0]
    assert centre.vector is not None and centre.vector.tobytes() != r.vector.tobytes()


def test_nan_window_is_a_zero_row_with_reason() -> None:
    rows = canonical_rows(5)
    rows[60, 3] = np.nan
    res = motion_stage({EP_A: rows}).embed(
        [seg(0, start=1.0, end=3.0), seg(1, start=4.0, end=6.0)]
    )["motion_sensor_emb_canonical"]
    assert res[0].vector is not None and not res[0].vector.any()
    assert [r.code for r in res[0].reasons] == [REASON_NONFINITE_WINDOW]
    assert res[1].vector is not None and res[1].vector.any() and res[1].reasons == ()


def test_empty_unavailable_and_constant_windows_are_zero_rows_with_reasons() -> None:
    const = np.ones((700, 16), dtype=np.float32)
    table: dict[str, F32 | Exception] = {
        EP_A: canonical_rows(6),
        EP_B: FileNotFoundError("no store"),
        EP_C: const,
    }
    res = motion_stage(table).embed([seg(0, EP_A, 500.0, 502.0), seg(1, EP_B), seg(2, EP_C)])[
        "motion_sensor_emb_canonical"
    ]
    codes = [[r.code for r in x.reasons] for x in res]
    assert codes == [[REASON_EMPTY_WINDOW], ["canonical_unavailable"], ["degenerate_window"]]
    assert res[1].reasons[0].detail == "FileNotFoundError"
    for x in res:
        assert x.vector is not None and x.vector.shape == (40,) and not x.vector.any()


def test_short_window_is_edge_padded() -> None:
    rows = canonical_rows(7, 60)  # a 1.2 s episode
    (r,) = motion_stage({EP_A: rows}).embed([seg(0, start=0.0, end=1.2)])[
        "motion_sensor_emb_canonical"
    ]
    padded = np.concatenate([rows, np.repeat(rows[-1:], 40, axis=0)])
    expected = MockTSEmbedder(40).embed_windows(padded[None])[0].astype(np.float16)
    assert r.vector is not None and r.reasons == ()
    np.testing.assert_array_equal(r.vector, expected)


def test_motion_batch_size_does_not_change_results() -> None:
    table: dict[str, F32 | Exception] = {EP_A: canonical_rows(8), EP_B: canonical_rows(9)}
    segs = [
        seg(i, EP_A if i % 2 else EP_B, 0.5 * (i % 10), 0.5 * (i % 10) + 2.0) for i in range(24)
    ]
    segs += [seg(100, EP_A, 1.0, 7.0)]
    outs = [
        motion_stage(table, config=MotionConfig(batch_size=b)).embed(segs)[
            "motion_sensor_emb_canonical"
        ]
        for b in (1, 7, 64)
    ]
    for other in outs[1:]:
        for x, y in zip(outs[0], other, strict=True):
            assert x.vector is not None and y.vector is not None
            assert x.vector.tobytes() == y.vector.tobytes()


def test_robot_embedding_only_for_listed_robots() -> None:
    table: dict[str, F32 | Exception] = {EP_A: canonical_rows(10), EP_B: canonical_rows(11)}
    cfg = MotionConfig(
        robot_embedding=RobotEmbeddingConfig(enabled=True, robot_models=("franka_panda",))
    )
    robot = MockTSEmbedder(24)
    stage = motion_stage(table, config=cfg, robot=robot)
    out = stage.embed([seg(0, EP_A, robot="franka_panda"), seg(1, EP_B, robot="ur5e_2f85")])
    res = out["motion_sensor_emb_robot"]
    assert res[0].vector is not None and res[0].vector.shape == (24,)
    assert res[1].vector is None and res[1].reasons == ()
    assert stage.robot_info is not None and stage.robot_info.dims == 24
    assert out["motion_sensor_emb_canonical"][0].vector is not None
    assert out["motion_sensor_emb_canonical"][0].vector.shape == (40,)  # type: ignore[union-attr]


def test_robot_configuration_is_validated_loudly() -> None:
    table: dict[str, F32 | Exception] = {EP_A: canonical_rows(12)}
    enabled = MotionConfig(robot_embedding=RobotEmbeddingConfig(enabled=True, robot_models=("x",)))
    with pytest.raises(ValueError):
        motion_stage(table, config=enabled)  # enabled but no provider
    with pytest.raises(ValueError):
        motion_stage(table, robot=MockTSEmbedder(8))  # provider but disabled
    with pytest.raises(ValueError):
        motion_stage(table, config=enabled, robot=MockTSEmbedder(8, window_len=50))  # other spec


def test_ts_encoder_with_other_rate_or_channels_is_refused() -> None:
    with pytest.raises(ValueError):
        MotionEmbedStage(MockTSEmbedder(8, sample_rate_hz=25.0), ArrayCanonical({}))
    stage = MotionEmbedStage(
        MockTSEmbedder(8, channels=12), ArrayCanonical({EP_A: canonical_rows(13)})
    )
    with pytest.raises(EmbeddingError):
        stage.embed([seg(0)])


# ----------------------------------------------------------------------------- integrity
def infos_for(dims: tuple[int, int, int, int | None]) -> dict[str, ProviderInfo]:
    text, video, motion, robot = dims

    def info(model: str, rev: str, d: int, task: str) -> ProviderInfo:
        return ProviderInfo(
            provider="hf_local", model=model, revision=rev, dims=d, tier=Tier.LOCAL, task=task
        )

    out = {
        "text_emb": info(
            "intfloat/multilingual-e5-base",
            "d128750597153bb5987e10b1c3493a34e5a4502a",
            text,
            "text_embed",
        ),
        "video_emb_wrist": info(
            "google/siglip2-base-patch16-224",
            "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
            video,
            "video_embed",
        ),
        "video_emb_third_person": info(
            "google/siglip2-base-patch16-224",
            "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
            video,
            "video_embed",
        ),
        "motion_sensor_emb_canonical": info("robosearch-ts-cnn", "abc1234", motion, "ts_embed"),
    }
    if robot is not None:
        out["motion_sensor_emb_robot"] = info("robosearch-ts-cnn", "abc1234", robot, "ts_embed")
    return out


def manifest_of(specs: tuple[VectorFieldManifest, ...]) -> IndexManifest:
    return IndexManifest.model_validate(
        {
            "schema_version": 1,
            "feature_spec_hash": "0" * 64,
            "vector_fields": [s.model_dump() for s in specs],
            "created_at": "2026-11-28T00:00:00+00:00",
            "corpus_name": "t",
        }
    )


@pytest.mark.parametrize(
    "dims", [(768, 768, 256, None), (1024, 512, 256, None), (768, 768, 256, 128)]
)
def test_specs_and_check_dims_agree_for_both_dim_sets(
    dims: tuple[int, int, int, int | None],
) -> None:
    infos = infos_for(dims)
    specs = vector_specs_from_providers(infos)
    assert [s.field for s in specs] == [f for f in SegmentVectors.model_fields if f in infos]
    assert {s.field: s.dims for s in specs}["text_emb"] == dims[0]
    assert all(s.dtype.value == "float16" for s in specs)
    manifest = manifest_of(specs)
    check_dims(infos, manifest)  # no raise


@pytest.mark.parametrize(
    ("field", "patch", "needle"),
    [
        ("text_emb", {"dims": 384}, "dims"),
        ("text_emb", {"revision": "ffffff0"}, "revision"),
        ("video_emb_wrist", {"model": "google/siglip-base-patch16-224"}, "model"),
        ("motion_sensor_emb_canonical", {"provider": "mock"}, "provider"),
    ],
)
def test_check_dims_refuses_provider_mismatch(
    field: str, patch: dict[str, object], needle: str
) -> None:
    infos = infos_for((768, 768, 256, None))
    manifest = manifest_of(vector_specs_from_providers(infos))
    changed = dict(infos)
    changed[field] = infos[field].model_copy(update=patch)
    with pytest.raises(ManifestMismatchError, match=needle) as exc:
        check_dims(changed, manifest)
    assert any(d.startswith(field) for d in exc.value.differences)


def test_check_dims_refuses_missing_or_extra_fields() -> None:
    infos = infos_for((768, 768, 256, None))
    manifest = manifest_of(vector_specs_from_providers(infos))
    fewer = {k: v for k, v in infos.items() if k != "video_emb_third_person"}
    with pytest.raises(ManifestMismatchError, match="no provider"):
        check_dims(fewer, manifest)
    more = infos_for((768, 768, 256, 128))
    with pytest.raises(ManifestMismatchError, match="no such field"):
        check_dims(more, manifest)


def test_vector_specs_reject_unpinned_or_misassigned_providers() -> None:
    infos = infos_for((768, 768, 256, None))
    with pytest.raises(ValueError, match="revision"):
        vector_specs_from_providers(
            {"text_emb": infos["text_emb"].model_copy(update={"revision": None})}
        )
    with pytest.raises(ValueError, match="dims"):
        vector_specs_from_providers(
            {"text_emb": infos["text_emb"].model_copy(update={"dims": None})}
        )
    with pytest.raises(ValueError, match="task"):
        vector_specs_from_providers({"text_emb": infos["video_emb_wrist"]})
    with pytest.raises(ValueError, match="unknown"):
        vector_specs_from_providers({"nope": infos["text_emb"]})


# ----------------------------------------------------------------------------- facade
def make_world() -> tuple[DictMedia, ArrayCanonical]:
    ts = frame_timestamps()
    media = DictMedia({(EP_A, WRIST): ArrayStream(ts), (EP_A, THIRD): ArrayStream(ts)})
    canonical = ArrayCanonical({EP_A: canonical_rows(20), EP_B: canonical_rows(21)})
    return media, canonical


def world_segments() -> list[SegmentInput]:
    return [seg(i, EP_A, 0.5 * i, 0.5 * i + 2.0) for i in range(6)] + [
        seg(10 + i, EP_B, 0.5 * i, 0.5 * i + 2.0, robot="ur5e_2f85") for i in range(3)
    ]


def test_facade_bundles_vectors_dims_and_presence() -> None:
    media, canonical = make_world()
    stage = full_stage(media, canonical, dims=(48, 64, 32))
    bundles = stage.embed(world_segments())
    assert len(bundles) == 9
    for b in bundles[:6]:  # rendered episode
        assert b.video_wrist is not None and b.video_third is not None
    for b in bundles[6:]:  # unrendered episode
        assert b.video_wrist is None and b.video_third is None
        assert b.reasons == ()
    for b in bundles:
        assert b.text.shape == (48,) and b.motion_canonical.shape == (32,)
        assert b.motion_robot is None
        for vec in b.vectors().values():
            assert_unit_or_zero(vec)
        sv = b.to_segment_vectors()  # valid SegmentVectors (finite, non-empty)
        assert len(sv.text_emb) == 48 and len(sv.motion_sensor_emb_canonical) == 32
        assert (sv.video_emb_wrist is None) == (b.video_wrist is None)
    assert [b.segment_id for b in bundles] == [s.segment_id for s in world_segments()]
    assert stage.embed([]) == []


def test_facade_dims_equal_config_and_manifest_for_both_dim_sets() -> None:
    for text, video, motion in ((768, 768, 256), (1024, 512, 256)):
        media, canonical = make_world()
        stage = full_stage(media, canonical, dims=(text, video, motion))
        specs = stage.vector_specs()
        manifest = manifest_of(specs)
        check_dims(stage.provider_infos(), manifest)
        assert {s.field: s.dims for s in specs} == {
            "text_emb": text,
            "video_emb_wrist": video,
            "video_emb_third_person": video,
            "motion_sensor_emb_canonical": motion,
        }
        bundle = stage.embed(world_segments()[:2])[0]
        check_dims(bundle, manifest)  # vectors match the manifest dims and float16
        other = manifest_of(tuple(s.model_copy(update={"dims": s.dims + 1}) for s in specs))
        with pytest.raises(ManifestMismatchError):
            check_dims(bundle, other)


def test_check_dims_on_bundle_refuses_dtype_and_extra_vectors() -> None:
    media, canonical = make_world()
    stage = full_stage(media, canonical)
    bundle = stage.embed(world_segments()[:1])[0]
    specs = stage.vector_specs()
    f32_manifest = manifest_of(
        tuple(s.model_copy(update={"dtype": VectorDType.float32}) for s in specs)
    )
    with pytest.raises(ManifestMismatchError, match="dtype"):
        check_dims(bundle, f32_manifest)
    no_video = manifest_of(tuple(s for s in specs if not s.field.startswith("video")))
    with pytest.raises(ManifestMismatchError, match="no such field"):
        check_dims(bundle, no_video)
    no_text = manifest_of(tuple(s for s in specs if s.field != "text_emb"))
    with pytest.raises(ManifestMismatchError, match="required"):
        check_dims(bundle, no_text)


def test_facade_is_bit_deterministic_across_runs_and_batch_sizes() -> None:
    segs = world_segments()

    def run(batch: int) -> list[EmbeddingBundle]:
        media, canonical = make_world()
        return full_stage(media, canonical, batch=batch).embed(segs)

    base = run(32)
    for other in (run(32), run(1), run(5)):
        for x, y in zip(base, other, strict=True):
            assert x.reasons == y.reasons
            assert x.vectors().keys() == y.vectors().keys()
            for name, vec in x.vectors().items():
                assert vec.tobytes() == y.vectors()[name].tobytes()


def test_facade_collects_reasons_and_video_can_be_disabled() -> None:
    media = DictMedia({(EP_A, WRIST): MediaUnavailableError("gone")})
    canonical = ArrayCanonical({EP_A: canonical_rows(30), EP_B: FileNotFoundError("x")})
    stage = full_stage(media, canonical)
    bundles = stage.embed([seg(0, EP_A, caption=""), seg(1, EP_B)])
    codes = [[(r.field, r.code) for r in b.reasons] for b in bundles]
    assert ("text_emb", "empty_caption") in codes[0]
    assert ("video_emb_wrist", "media_unavailable") in codes[0]
    assert ("motion_sensor_emb_canonical", "canonical_unavailable") in codes[1]
    for b in bundles:  # required vectors exist even when degenerate
        assert b.text.shape == (48,) and b.motion_canonical.shape == (32,)

    no_video = EmbeddingStage(
        TextEmbedStage(MockTextEmbedder(16)), MotionEmbedStage(MockTSEmbedder(8), canonical)
    )
    b = no_video.embed([seg(0, EP_A)])[0]
    assert b.video_wrist is None and b.video_third is None
    assert "video_emb_wrist" not in no_video.provider_infos()


def test_segment_input_from_document(fixture_segments: list[SegmentDocument]) -> None:
    doc = fixture_segments[0]
    s = SegmentInput.from_document(doc)
    assert s.segment_id == doc.segment_id and s.episode_id == doc.episode_id
    assert s.auto_caption_en == doc.auto_caption_en
    assert s.start_sec == doc.start_sec and s.end_sec == doc.end_sec
    assert doc.auto_caption_ja not in TextEmbedStage(MockTextEmbedder(8)).compose(s)
