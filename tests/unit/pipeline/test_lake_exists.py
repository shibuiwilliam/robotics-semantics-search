"""Lake reads of the pipeline on ``s3://`` (ADR-0015): "not there" must be a definite answer.

A refused, failed or timed-out request and a missing bucket raise; they are never read as "the
episode has no video", nor recorded as a missing or zero vector, which a stage would persist.
Hermetic: the in-memory object store of ``tests/unit/storage/remote_support.py``.
"""

from __future__ import annotations

import errno
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from robosearch.pipeline._embed import sources
from robosearch.pipeline._embed.sources import (
    LakeCanonicalSource,
    LakeMediaSource,
    MediaUnavailableError,
)
from robosearch.pipeline._vlm.config import default_vlm_config
from robosearch.pipeline.embedders import (
    MotionEmbedStage,
    SegmentInput,
    VectorResult,
    VideoEmbedStage,
)
from robosearch.pipeline.vlm_captioner import LakeKeyframeMedia, caption_segment_with_vlm
from robosearch.providers.mock import MockCaptioner, MockImageTextEmbedder, MockTSEmbedder
from robosearch.schemas.segment import SegmentDocument, SegmentType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage import _s3
from robosearch.storage import zarr_store as zs
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import StorageError
from robosearch.storage.video_io import VideoWriter
from tests.unit.schemas._examples import segment_data
from tests.unit.storage.remote_support import ROOT, FakeObjectStore, store
from tests.unit.storage.test_zarr_store import EPISODE_ID, make_arrays

pytestmark = pytest.mark.unit

__all__ = ["store"]

CAMERA: Final = "third_person_cam"
OTHER_CAMERA: Final = "wrist_cam"
GHOST_ROOT: Final = "s3://no-such-bucket/lake"

BACKEND_FAILURES: list[Callable[[], Exception]] = [
    lambda: PermissionError("Access Denied."),
    lambda: OSError(errno.EIO, "InternalError (500)"),
    lambda: TimeoutError("read timed out"),
    lambda: StorageError("S3 request failed (EndpointConnectionError)"),
]
FAILURE_IDS = ["access-denied", "server-500", "timeout", "unreachable"]


def _put_video(store: FakeObjectStore, paths: LakePaths) -> None:
    # existence is all these tests look at: nothing decodes the object
    store.put(paths.video(EPISODE_ID, CAMERA).removeprefix("s3://"), b"mp4")


def _put_telemetry(paths: LakePaths) -> None:
    uri = paths.telemetry_zarr(EPISODE_ID)
    arrays = make_arrays(500)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    zs.write_frame_timestamps(uri, CAMERA, np.array(arrays.time[::17], dtype=np.float64))


def _failing_video_metadata(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    """Metadata requests about an mp4 fail; the backend's own ``exists`` swallows that (as generic
    fsspec filesystems do). Everything else, the telemetry included, keeps answering."""
    real_info, real_exists = store.fs.info, store.fs.exists

    def info(path: str, **kwargs: Any) -> Any:
        if path.endswith(".mp4"):
            raise error()
        return real_info(path, **kwargs)

    def exists(path: str, **kwargs: Any) -> bool:
        return False if path.endswith(".mp4") else bool(real_exists(path, **kwargs))

    monkeypatch.setattr(store.fs, "info", info)
    monkeypatch.setattr(store.fs, "exists", exists)


def _failing_telemetry(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    """Listing the telemetry tree fails; the existence check of the mp4 still answers."""
    real_find = store.fs.find

    def find(path: str, *args: Any, **kwargs: Any) -> Any:
        if "telemetry.zarr" in path:
            raise error()
        return real_find(path, *args, **kwargs)

    monkeypatch.setattr(store.fs, "find", find)


def _segment() -> SegmentDocument:
    data = segment_data()
    data.update(
        episode_id=EPISODE_ID,
        segment_type=SegmentType.event_phase.value,
        start_sec=0.0,
        end_sec=0.9,
        phase_label="MANIPULATE",
    )
    return SegmentDocument.model_validate(data)


# ------------------------------------------------------------------- failures are not "absent"
@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
def test_keyframe_media_propagates_a_failed_existence_check(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    kind = type(error())
    _failing_video_metadata(store, monkeypatch, error)
    with pytest.raises(kind) as caught:
        LakeKeyframeMedia(paths).open_stream(EPISODE_ID, CAMERA)
    assert type(caught.value) is kind


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("has_telemetry", [False, True], ids=["no-telemetry", "telemetry"])
def test_embed_media_reports_a_failed_existence_check_as_a_storage_error(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    has_telemetry: bool,
) -> None:
    """``StorageError`` and not the raw ``OSError``: the embed stage records an ``OSError`` as
    ``media_unavailable`` and goes on."""
    paths = LakePaths(root=ROOT)
    if has_telemetry:
        _put_telemetry(paths)
    _put_video(store, paths)
    _failing_video_metadata(store, monkeypatch, error)
    media = LakeMediaSource(paths)
    for _ in range(2):  # a failure is not cached as an answer
        with pytest.raises(StorageError):
            media.open_stream(EPISODE_ID, CAMERA)


def test_a_missing_bucket_is_not_a_missing_video(store: FakeObjectStore) -> None:
    ghost = LakePaths(root=GHOST_ROOT)
    with pytest.raises(StorageError, match="bucket"):
        LakeKeyframeMedia(ghost).open_stream(EPISODE_ID, CAMERA)
    with pytest.raises(StorageError, match="bucket"):
        LakeMediaSource(ghost).open_stream(EPISODE_ID, CAMERA)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("has_video", [False, True], ids=["no-mp4", "mp4"])
def test_a_failed_telemetry_read_is_not_an_answer_about_the_episode(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    has_video: bool,
) -> None:
    """Without the mp4 this used to be "not rendered" (``None``), with it "unavailable"."""
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    if has_video:
        _put_video(store, paths)
    _failing_telemetry(store, monkeypatch, error)
    with pytest.raises(StorageError):
        LakeMediaSource(paths).open_stream(EPISODE_ID, CAMERA)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
def test_video_embed_stage_fails_instead_of_dropping_the_vector(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    _failing_video_metadata(store, monkeypatch, error)
    stage = VideoEmbedStage(MockImageTextEmbedder(32), LakeMediaSource(paths))
    segment = SegmentInput("s0", EPISODE_ID, 0.0, 0.9, "franka_panda", "pick_and_place", "c")
    with pytest.raises(StorageError):
        stage.embed([segment])


def test_vlm_segment_records_the_failure_and_not_no_video(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    _failing_video_metadata(store, monkeypatch, lambda: PermissionError("Access Denied."))
    config = default_vlm_config().model_copy(update={"enabled": True})
    result = caption_segment_with_vlm(
        _segment(), [], MockCaptioner(), LakeKeyframeMedia(paths), rendered=True, config=config
    )
    assert result.status == "error" and result.reasons == ("error:PermissionError",)
    assert not result.called


# ----------------------------------------------------------------- definite answers unchanged
def test_a_definite_not_found_is_no_video(store: FakeObjectStore) -> None:
    paths = LakePaths(root=ROOT)
    keyframes, embed = LakeKeyframeMedia(paths), LakeMediaSource(paths)
    assert keyframes.open_stream(EPISODE_ID, CAMERA) is None  # no episode at all
    assert embed.open_stream(EPISODE_ID, CAMERA) is None
    _put_telemetry(paths)
    assert keyframes.open_stream(EPISODE_ID, OTHER_CAMERA) is None  # never rendered
    assert LakeMediaSource(paths).open_stream(EPISODE_ID, OTHER_CAMERA) is None


def test_a_complete_remote_episode_opens(store: FakeObjectStore) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    for media in (LakeKeyframeMedia(paths), LakeMediaSource(paths)):
        stream = media.open_stream(EPISODE_ID, CAMERA)
        assert stream is not None and stream.timestamps_sec.shape == (30,)


def test_inconsistent_remote_episodes_are_still_media_unavailable(store: FakeObjectStore) -> None:
    paths = LakePaths(root=ROOT)
    _put_video(store, paths)
    with pytest.raises(MediaUnavailableError, match="unreadable telemetry"):  # not committed
        LakeMediaSource(paths).open_stream(EPISODE_ID, CAMERA)
    _put_telemetry(paths)
    store.delete(paths.video(EPISODE_ID, CAMERA).removeprefix("s3://"))
    with pytest.raises(MediaUnavailableError, match="no mp4"):
        LakeMediaSource(paths).open_stream(EPISODE_ID, CAMERA)


# ------------------------------------------------------------------------- file:// unchanged
def test_local_unreadable_telemetry_keeps_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))

    def denied(uri: str) -> Any:
        raise PermissionError("denied")

    monkeypatch.setattr(sources, "open_telemetry", denied)
    assert LakeMediaSource(paths).open_stream(EPISODE_ID, CAMERA) is None
    video = tmp_path / "lake" / "episodes" / EPISODE_ID / f"{CAMERA}.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"mp4")
    with pytest.raises(MediaUnavailableError, match="unreadable telemetry"):
        LakeMediaSource(paths).open_stream(EPISODE_ID, CAMERA)


# --------------------------------------------------------------- reading frames and canonical rows
def _segment_input() -> SegmentInput:
    return SegmentInput("s0", EPISODE_ID, 0.0, 0.9, "franka_panda", "pick_and_place", "c")


def _opened_media(paths: LakePaths) -> LakeMediaSource:
    """Both cameras already resolved (and cached), so that only reading frames is left to do."""
    media = LakeMediaSource(paths)
    assert media.open_stream(EPISODE_ID, OTHER_CAMERA) is None
    assert media.open_stream(EPISODE_ID, CAMERA) is not None
    return media


def _video_result(media: LakeMediaSource) -> VectorResult:
    stage = VideoEmbedStage(MockImageTextEmbedder(32), media)
    return stage.embed([_segment_input()])["video_emb_third_person"][0]


def _motion_result(source: LakeCanonicalSource) -> VectorResult:
    stage = MotionEmbedStage(MockTSEmbedder(32), source)
    return stage.embed([_segment_input()])["motion_sensor_emb_canonical"][0]


def _codes(result: VectorResult) -> list[tuple[str, str]]:
    return [(r.code, r.detail) for r in result.reasons]


def _failing_download(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    def get_file(rpath: str, lpath: str, **kwargs: Any) -> None:
        raise error()

    monkeypatch.setattr(store.fs, "get_file", get_file)


def _failing_objects(
    monkeypatch: pytest.MonkeyPatch, part: str, error: Callable[[], Exception]
) -> None:
    """Reading an object whose key contains ``part`` fails."""
    real = _s3.get_object

    async def get_object(client: object, key: str) -> tuple[bytes, str]:
        if part in key:
            raise error()
        return await real(client, key)

    monkeypatch.setattr(_s3, "get_object", get_object)


FRAME_REQUESTS = {"head": _failing_video_metadata, "download": _failing_download}


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("request_name", sorted(FRAME_REQUESTS))
def test_a_failed_frame_read_is_a_storage_error(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    request_name: str,
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    stream = _opened_media(paths).open_stream(EPISODE_ID, CAMERA)
    assert stream is not None
    FRAME_REQUESTS[request_name](store, monkeypatch, error)
    with pytest.raises(StorageError):
        stream.read_frames(0, 5)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("request_name", sorted(FRAME_REQUESTS))
def test_video_embed_stage_fails_when_the_frames_cannot_be_read(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    request_name: str,
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    media = _opened_media(paths)
    FRAME_REQUESTS[request_name](store, monkeypatch, error)
    with pytest.raises(StorageError):
        _video_result(media)


def test_remote_frames_are_read_and_embedded(store: FakeObjectStore) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    with VideoWriter(str(paths.video(EPISODE_ID, CAMERA)), 64, 48, 30.0) as video:
        for k in range(30):
            video.write(np.full((48, 64, 3), 8 * k, dtype=np.uint8))
    media = _opened_media(paths)
    stream = media.open_stream(EPISODE_ID, CAMERA)
    assert stream is not None and stream.read_frames(3, 8).shape == (5, 48, 64, 3)
    result = _video_result(media)
    assert result.vector is not None and result.reasons == ()


@pytest.mark.parametrize("when", ["before-the-check", "during-the-download"])
def test_a_video_that_is_definitely_gone_is_still_a_decode_failure(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)
    media = _opened_media(paths)
    if when == "before-the-check":
        store.delete(paths.video(EPISODE_ID, CAMERA).removeprefix("s3://"))
    else:
        _failing_download(store, monkeypatch, lambda: FileNotFoundError("no such key"))
    result = _video_result(media)
    assert result.vector is None
    assert _codes(result) == [("decode_failed", "FileNotFoundError")]


def test_a_corrupt_remote_video_is_still_a_decode_failure(store: FakeObjectStore) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _put_video(store, paths)  # three bytes: not an mp4
    result = _video_result(_opened_media(paths))
    assert result.vector is None and _codes(result) == [("decode_failed", "VideoError")]


def _fail_canonical(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    stage_of_read: str,
) -> None:
    if stage_of_read == "listing":
        _failing_telemetry(store, monkeypatch, error)
    else:
        _failing_objects(monkeypatch, "canonical_50hz/c/", error)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("stage_of_read", ["listing", "chunk"])
def test_a_failed_canonical_read_is_a_storage_error(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    stage_of_read: str,
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _fail_canonical(store, monkeypatch, error, stage_of_read)
    with LakeCanonicalSource(paths) as source, pytest.raises(StorageError):
        source.read_window(EPISODE_ID, 0.0, 0.9)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
def test_a_failed_read_through_an_open_handle_is_a_storage_error(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    with LakeCanonicalSource(paths) as source:
        rows = source.read_window(EPISODE_ID, 0.0, 0.9)
        _failing_objects(monkeypatch, "canonical_50hz/c/", error)
        with pytest.raises(StorageError):
            source.read_window(EPISODE_ID, 0.0, 0.9)
    assert rows.shape == (45, 16)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("stage_of_read", ["listing", "chunk"])
def test_motion_embed_stage_fails_instead_of_writing_a_zero_vector(
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    error: Callable[[], Exception],
    stage_of_read: str,
) -> None:
    paths = LakePaths(root=ROOT)
    _put_telemetry(paths)
    _fail_canonical(store, monkeypatch, error, stage_of_read)
    with LakeCanonicalSource(paths) as source, pytest.raises(StorageError):
        _motion_result(source)


def test_a_missing_episode_is_still_canonical_unavailable(store: FakeObjectStore) -> None:
    with LakeCanonicalSource(LakePaths(root=ROOT)) as source:
        with pytest.raises(FileNotFoundError):
            source.read_window(EPISODE_ID, 0.0, 0.9)
        result = _motion_result(source)
    assert result.vector is not None and not result.vector.any()
    assert _codes(result) == [("canonical_unavailable", "FileNotFoundError")]


def test_a_missing_bucket_is_not_a_missing_episode(store: FakeObjectStore) -> None:
    with (
        LakeCanonicalSource(LakePaths(root=GHOST_ROOT)) as source,
        pytest.raises(StorageError, match="bucket"),
    ):
        _motion_result(source)


@pytest.mark.parametrize("stage_of_read", ["open", "read"])
def test_local_canonical_errors_keep_their_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_of_read: str
) -> None:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    _put_telemetry(paths)

    def denied(*args: object, **kwargs: object) -> Any:
        raise PermissionError("denied")

    if stage_of_read == "open":
        monkeypatch.setattr(sources, "open_telemetry", denied)
    else:
        monkeypatch.setattr(zs.TelemetryReader, "read_window_50hz", denied)
    with LakeCanonicalSource(paths) as source:
        with pytest.raises(PermissionError):
            source.read_window(EPISODE_ID, 0.0, 0.9)
        result = _motion_result(source)
    assert result.vector is not None and not result.vector.any()
    assert _codes(result) == [("canonical_unavailable", "PermissionError")]


def test_local_frame_read_errors_keep_their_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    _put_telemetry(paths)
    (tmp_path / "lake" / "episodes" / EPISODE_ID / f"{CAMERA}.mp4").write_bytes(b"mp4")
    media = _opened_media(paths)

    def denied(*args: object, **kwargs: object) -> Any:
        raise PermissionError("denied")

    monkeypatch.setattr(sources, "read_video_window", denied)
    stream = media.open_stream(EPISODE_ID, CAMERA)
    assert stream is not None
    with pytest.raises(PermissionError):
        stream.read_frames(0, 5)
    result = _video_result(media)
    assert result.vector is None and _codes(result) == [("decode_failed", "PermissionError")]
