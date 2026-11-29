"""Embedder sources on a real (tiny, temporary) data lake: Zarr telemetry, mp4 video, LakePaths.

Hermetic: the lake is written into ``tmp_path`` with the storage writers (ffmpeg of
``imageio-ffmpeg`` encodes the mp4); nothing under ``data/`` is touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline._embed.sources import (
    LakeCanonicalSource,
    LakeMediaSource,
    MediaUnavailableError,
)
from robosearch.pipeline.embedders import (
    EmbeddingStage,
    SegmentInput,
    VideoEmbedStage,
    check_dims,
)
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas.index import IndexManifest
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import VideoWriter
from robosearch.storage.zarr_store import (
    EpisodeArrays,
    open_telemetry,
    write_episode,
    write_frame_timestamps,
)

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

EP_RENDERED: Final = "01KB3W4W0CT3JYJDKZ784Y1FS6"
EP_PLAIN: Final = "01KB3W4W0RV073B0CW1CFRK7ZP"
EP_NOVIDEO: Final = "01KB3W4W0SYJ4CYW2VDJH4AEV8"
EP_MISSING: Final = "01KB3W4W0TJ8R3X6KX9XW1XQ6K"
STEPS: Final = 1500  # 3 s at 500 Hz
FPS: Final = 30.0


def _arrays(steps: int, seed: int) -> EpisodeArrays:
    rng = np.random.default_rng(seed)

    def rand(*shape: int) -> F32:
        return rng.standard_normal(shape).astype(np.float32)

    return EpisodeArrays(
        time=np.arange(steps, dtype=np.float64) * 0.002,
        qpos=rand(steps, 2),
        qvel=rand(steps, 2),
        qacc=rand(steps, 2),
        ctrl=rand(steps, 1),
        act=rand(steps, 0),
        actuator_force=rand(steps, 1),
        sensordata=rand(steps, 3),
        canonical=rand(steps, 16),
        contact_summary=rand(steps, 8),
    )


def _frame(k: int) -> NDArray[np.uint8]:
    rgb = (20 + (k * 17) % 200, 30 + (k * 29) % 190, 40 + (k * 41) % 180)
    return np.full((48, 64, 3), rgb, dtype=np.uint8)


def _write_video(uri: str, n_frames: int) -> None:
    with VideoWriter(uri, 64, 48, FPS) as video:
        for k in range(n_frames):
            video.write(_frame(k))


@pytest.fixture
def lake(tmp_path: Path) -> LakePaths:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    for ep, seed in ((EP_RENDERED, 1), (EP_PLAIN, 2), (EP_NOVIDEO, 3)):
        write_episode(str(paths.telemetry_zarr(ep)), _arrays(STEPS, seed), episode_id=ep)
    with open_telemetry(str(paths.telemetry_zarr(EP_RENDERED))) as reader:
        time = np.array(reader.time)
    ts = time[np.round(np.arange(90) / FPS / 0.002).astype(np.int64)]  # 90 frames = 3 s
    tel = str(paths.telemetry_zarr(EP_RENDERED))
    write_frame_timestamps(tel, "wrist_cam", ts, fps=FPS)
    _write_video(str(paths.video(EP_RENDERED, "wrist_cam")), 90)
    # third camera: timestamps persisted but the mp4 is missing
    write_frame_timestamps(tel, "third_person_cam", ts, fps=FPS)
    # an mp4 without frame timestamps (a camera the telemetry does not know)
    _write_video(str(paths.video(EP_NOVIDEO, "wrist_cam")), 30)
    return paths


def test_lake_media_source_rules(lake: LakePaths) -> None:
    media = LakeMediaSource(lake)
    stream = media.open_stream(EP_RENDERED, "wrist_cam")
    assert stream is not None and stream.timestamps_sec.shape == (90,)
    assert media.open_stream(EP_RENDERED, "wrist_cam") is stream  # cached
    assert media.open_stream(EP_PLAIN, "wrist_cam") is None  # never rendered
    assert media.open_stream(EP_MISSING, "wrist_cam") is None  # no episode at all
    with pytest.raises(MediaUnavailableError, match="no mp4"):
        media.open_stream(EP_RENDERED, "third_person_cam")
    with pytest.raises(MediaUnavailableError, match="without frame_timestamps"):
        media.open_stream(EP_NOVIDEO, "wrist_cam")


def test_lake_camera_stream_decodes_the_requested_frames(lake: LakePaths) -> None:
    stream = LakeMediaSource(lake).open_stream(EP_RENDERED, "wrist_cam")
    assert stream is not None
    block = stream.read_frames(20, 26)
    assert block.shape == (6, 48, 64, 3) and block.dtype == np.uint8
    for offset in range(6):
        decoded = block[offset].reshape(-1, 3).mean(axis=0)
        # lossy H.264: the right frame is within a few levels, a neighbour is 17+ away
        assert np.abs(decoded - _frame(20 + offset)[0, 0]).max() < 8.0
    with pytest.raises(IndexError):
        stream.read_frames(80, 95)


def test_video_stage_on_real_mp4_matches_manual_decode(lake: LakePaths) -> None:
    provider = MockImageTextEmbedder(32)
    stage = VideoEmbedStage(provider, LakeMediaSource(lake))
    segs = [
        SegmentInput(f"s{i}", ep, 0.5 * i, 0.5 * i + 2.0, "franka_panda", "pick_and_place", "c")
        for i, ep in ((0, EP_RENDERED), (1, EP_RENDERED), (2, EP_PLAIN), (3, EP_NOVIDEO))
    ]
    out = stage.embed(segs)
    wrist = out["video_emb_wrist"]
    assert wrist[0].vector is not None and wrist[1].vector is not None
    assert wrist[2].vector is None and wrist[2].reasons == ()  # unrendered episode
    assert [r.code for r in wrist[3].reasons] == ["media_unavailable"]  # mp4 w/o timestamps
    third = out["video_emb_third_person"]
    assert [r.code for r in third[0].reasons] == ["media_unavailable"]  # mp4 missing
    assert third[2].vector is None and third[2].reasons == ()
    # the centre frame of [0, 2) is ~frame 30; decode it by hand and compare
    stream = LakeMediaSource(lake).open_stream(EP_RENDERED, "wrist_cam")
    assert stream is not None
    k = int(np.argmin(np.abs(stream.timestamps_sec - 1.0)))
    expected = provider.embed_images([stream.read_frames(k, k + 1)[0]])[0].astype(np.float16)
    np.testing.assert_array_equal(wrist[0].vector, expected)


def test_lake_canonical_source_matches_reader_and_closes_handles(lake: LakePaths) -> None:
    with open_telemetry(str(lake.telemetry_zarr(EP_RENDERED))) as reader:
        want = reader.read_window_50hz(0.5, 2.5).arrays["canonical_50hz"]
    with LakeCanonicalSource(lake) as source:
        got = source.read_window(EP_RENDERED, 0.5, 2.5)
        np.testing.assert_array_equal(got, want)
        assert got.shape == (100, 16)
        source.read_window(EP_PLAIN, 0.0, 2.0)
        assert len(source._readers) == 2  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(FileNotFoundError):
            source.read_window(EP_MISSING, 0.0, 2.0)
    assert not source._readers  # pyright: ignore[reportPrivateUsage]
    source.close()  # idempotent


def test_lake_canonical_source_bounds_open_handles(tmp_path: Path) -> None:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    ids = [f"01KB3W4W0{i}91RK03Z2RZARKSCQ" for i in range(6)]
    for i, ep in enumerate(ids):
        write_episode(str(paths.telemetry_zarr(ep)), _arrays(500, i), episode_id=ep)
    with LakeCanonicalSource(paths) as source:
        for ep in ids:
            assert source.read_window(ep, 0.0, 1.0).shape == (50, 16)
        assert len(source._readers) <= 4  # pyright: ignore[reportPrivateUsage]


def test_embedding_stage_from_providers_on_the_lake(lake: LakePaths) -> None:
    segs = [
        SegmentInput(
            "a", EP_RENDERED, 0.0, 2.0, "franka_panda", "pick_and_place", "Contact starts."
        ),
        SegmentInput("b", EP_PLAIN, 0.5, 2.5, "franka_panda", "pick_and_place", "Free motion."),
    ]
    with EmbeddingStage.from_providers(
        text_embedder=MockTextEmbedder(48),
        ts_embedder=MockTSEmbedder(32),
        image_embedder=MockImageTextEmbedder(64),
        lake=lake,
    ) as stage:
        a, b = stage.embed(segs)
        assert a.video_wrist is not None and a.video_wrist.shape == (64,)
        assert a.video_third is None  # mp4 missing
        assert [r.code for r in a.reasons] == ["media_unavailable"]
        assert b.video_wrist is None and b.video_third is None and b.reasons == ()
        assert a.motion_canonical.shape == (32,) and a.motion_canonical.any()
        manifest = IndexManifest.model_validate(
            {
                "schema_version": 1,
                "feature_spec_hash": "0" * 64,
                "vector_fields": [s.model_dump() for s in stage.vector_specs()],
                "created_at": "2026-11-28T00:00:00+00:00",
                "corpus_name": "t",
            }
        )
        check_dims(stage.provider_infos(), manifest)
        check_dims(a, manifest)

    off = EmbeddingStage.from_providers(
        text_embedder=MockTextEmbedder(48),
        ts_embedder=MockTSEmbedder(32),
        image_embedder=None,
        lake=lake,
    )
    assert off.embed(segs[:1])[0].video_wrist is None
    off.close()
