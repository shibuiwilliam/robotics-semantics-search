"""Unit tests for the annotation record store (``robosearch.storage.annotation_store``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.schemas.segment import SegmentDocument, SegmentType, SegmentVectors
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationError,
    AnnotationRecord,
    AnnotationStore,
    EpisodePointers,
    SegmentAnnotation,
    VlmOutcome,
    digest_of,
    encode_record,
    placeholder_vectors,
)
from robosearch.storage.lake_paths import LakePaths
from tests.unit.schemas._examples import EPISODE_ID, segment_data

pytestmark = pytest.mark.unit


def _annotation(k: int = 0, **update: Any) -> SegmentAnnotation:
    data = segment_data()
    data.pop("vectors")
    data.pop("uris")
    data["segment_id"] = f"{EPISODE_ID}:sliding_2s:{k:03d}"
    data["start_sec"] = 0.5 * k
    data["end_sec"] = 0.5 * k + 2.0
    data.update(update)
    return SegmentAnnotation.model_validate(data)


def _record(n: int = 3, **update: Any) -> AnnotationRecord:
    base: dict[str, Any] = {
        "layout_version": ANNOTATION_LAYOUT_VERSION,
        "segment_schema_version": 1,
        "episode_id": EPISODE_ID,
        "run_id": "r1",
        "annotation_config_sha256": "d" * 64,
        "rendered": True,
        "duration_sec": 4.0,
        "pointers": EpisodePointers(
            video_wrist_camera="wrist_cam",
            video_third_person_camera="third_person_cam",
            video_depth_camera="third_person_cam",
        ),
        "segments": tuple(_annotation(k) for k in range(n)),
        "vlm": (VlmOutcome(segment_id=f"{EPISODE_ID}:sliding_2s:000", status="rejected"),),
    }
    base.update(update)
    return AnnotationRecord(**base)


@pytest.fixture
def store(tmp_path: Path) -> AnnotationStore:
    return AnnotationStore(LakePaths(root=uri_from_local_path(tmp_path / "lake")))


def test_segment_annotation_is_the_document_minus_vectors_and_uris() -> None:
    """Schema rule (CLAUDE.md 9.2): the record must follow SegmentDocument."""
    assert set(SegmentAnnotation.model_fields) == set(SegmentDocument.model_fields) - {
        "vectors",
        "uris",
    }
    for name, field in SegmentAnnotation.model_fields.items():
        assert field.annotation == SegmentDocument.model_fields[name].annotation, name


def test_roundtrip_and_canonical_bytes(store: AnnotationStore) -> None:
    record = _record()
    digest = store.write(record)
    got = store.read_with_digest(EPISODE_ID)
    assert got is not None and got[0] == record and got[1] == digest
    data = encode_record(record)
    assert digest == digest_of(data)
    # canonical form: sorted keys, compact, UTF-8 (the Japanese caption is not \u-escaped)
    assert b": " not in data and "Frankaが".encode() in data
    assert json.loads(data)["segments"][0]["segment_id"].endswith(":000")
    assert store.write(record) == digest  # idempotent
    assert store.read(EPISODE_ID) == record


def test_write_is_atomic_and_leaves_no_temp_file(store: AnnotationStore) -> None:
    store.write(_record())
    names = {p.name for p in Path(store.uri(EPISODE_ID).removeprefix("file://")).parent.iterdir()}
    assert names == {"annotation.json"}


def test_missing_corrupt_and_foreign_records(store: AnnotationStore) -> None:
    assert store.read(EPISODE_ID) is None and store.peek(EPISODE_ID) is None
    assert not store.has(EPISODE_ID) and store.episodes_with_records([EPISODE_ID]) == []
    store.write(_record())
    path = Path(store.uri(EPISODE_ID).removeprefix("file://"))
    path.write_bytes(b'{"layout_version": 1, "segments": [')  # torn by some other writer
    assert store.peek(EPISODE_ID) is None  # resume logic: counts as "not annotated"
    with pytest.raises(AnnotationError, match="invalid"):
        store.read(EPISODE_ID)
    path.write_bytes(b"[]")
    assert store.peek(EPISODE_ID) is None
    assert store.delete(EPISODE_ID) and not store.delete(EPISODE_ID)


def test_peek_reports_the_header(store: AnnotationStore) -> None:
    digest = store.write(_record(4))
    header = store.peek(EPISODE_ID)
    assert header is not None
    assert (header.n_segments, header.rendered, header.run_id) == (4, True, "r1")
    assert header.annotation_config_sha256 == "d" * 64 and header.digest == digest
    assert header.layout_version == ANNOTATION_LAYOUT_VERSION


def test_pointers_are_rebuilt_from_the_lake_root(tmp_path: Path) -> None:
    record = _record()
    a = LakePaths(root=uri_from_local_path(tmp_path / "lake_a"))
    b = LakePaths(root=uri_from_local_path(tmp_path / "moved" / "lake_b"))
    uris_a, uris_b = record.uris(a), record.uris(b)
    assert uris_a.zarr_uri.endswith(f"episodes/{EPISODE_ID}/telemetry.zarr")
    assert str(tmp_path / "lake_a") in uris_a.zarr_uri
    assert str(tmp_path / "moved") in uris_b.zarr_uri  # re-anchored, never stored absolute
    assert uris_a.video_wrist_uri is not None and uris_a.video_wrist_uri.endswith("wrist_cam.mp4")
    assert uris_a.video_depth_uri is not None
    assert uris_a.video_depth_uri.endswith("third_person_cam_depth.zarr")
    assert str(tmp_path) not in encode_record(record).decode()  # no absolute path persisted
    plain = _record(pointers=EpisodePointers(), rendered=False).uris(a)
    assert plain.video_wrist_uri is None and plain.video_third_person_uri is None


def test_documents_carry_vectors_and_pointers(tmp_path: Path) -> None:
    lake = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    record = _record(2)
    vectors = {
        s.segment_id: SegmentVectors(
            text_emb=[0.5, 0.5], motion_sensor_emb_canonical=[1.0], video_emb_wrist=[0.1]
        )
        for s in record.segments
    }
    docs = record.to_documents(lake, vectors)
    assert [d.segment_id for d in docs] == [s.segment_id for s in record.segments]
    assert docs[0].vectors.video_emb_wrist == [0.1] and docs[0].uris.video_wrist_uri is not None
    # the annotation fields survive unchanged
    assert SegmentAnnotation.from_document(docs[1]) == record.segments[1]
    placeholders = record.to_placeholder_documents(lake)
    assert placeholders[0].vectors == placeholder_vectors()


def test_record_validation() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _record(segments=(_annotation(0), _annotation(0)))
    foreign = _annotation(0).model_copy(update={"episode_id": "01JD8Z3X6QK4M7N9P2R5T8V0WZ"})
    with pytest.raises(ValueError, match="another episode"):
        _record(segments=(foreign,))
    with pytest.raises(ValueError):
        _record(segments=())
    with pytest.raises(ValueError, match="event_phase"):
        _annotation(segment_type=SegmentType.event_phase.value, phase_label=None)
    with pytest.raises(ValueError, match="end_sec"):
        _annotation(end_sec=0.0)
    with pytest.raises(ValueError, match="event tokens"):
        _annotation(event_sequence_tokens="CONTACT_START NOPE")


def test_episode_id_must_be_a_ulid(store: AnnotationStore) -> None:
    with pytest.raises(ValueError, match="ULID"):
        store.uri("../escape")


def test_each_pointer_is_built_from_its_own_camera(tmp_path: Path) -> None:
    """Distinct camera names: a wrist/third/depth mix-up (or a wrong kind) cannot hide."""
    lake = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    pointers = EpisodePointers(
        video_wrist_camera="cam_w",
        video_third_person_camera="cam_t",
        video_depth_camera="cam_d",
    )
    uris = _record(pointers=pointers).uris(lake)
    episode_dir = f"{uri_from_local_path(tmp_path / 'lake')}/episodes/{EPISODE_ID}"
    assert uris.zarr_uri == f"{episode_dir}/telemetry.zarr"
    assert uris.video_wrist_uri == f"{episode_dir}/cam_w.mp4"
    assert uris.video_third_person_uri == f"{episode_dir}/cam_t.mp4"
    assert uris.video_depth_uri == f"{episode_dir}/cam_d_depth.zarr"
    only_wrist = _record(pointers=EpisodePointers(video_wrist_camera="cam_w")).uris(lake)
    assert only_wrist.video_wrist_uri == f"{episode_dir}/cam_w.mp4"
    assert only_wrist.video_third_person_uri is None and only_wrist.video_depth_uri is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("layout_version", ANNOTATION_LAYOUT_VERSION + 1),
        ("segment_schema_version", 99),
        ("run_id", "another-run"),
        ("annotation_config_sha256", "e" * 64),
        ("rendered", False),
    ],
)
def test_peek_reflects_every_header_field(store: AnnotationStore, field: str, value: Any) -> None:
    store.write(_record(**{field: value}))
    header = store.peek(EPISODE_ID)
    assert header is not None and getattr(header, field) == value


def test_a_record_copied_to_another_episode_is_refused(store: AnnotationStore) -> None:
    """A record whose body names episode A but sits in episode B's directory must not load."""
    other = "01JD8Z3X6QK4M7N9P2R5T8V0WZ"
    store.write(_record())
    src = Path(store.uri(EPISODE_ID).removeprefix("file://"))
    dst = Path(store.uri(other).removeprefix("file://"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    with pytest.raises(AnnotationError, match="another episode"):
        store.read(other)
    with pytest.raises(AnnotationError, match="another episode"):
        store.read_with_digest(other)
    assert store.read(EPISODE_ID) is not None  # the original is fine


def test_layout_version_is_current_value() -> None:
    """Pin: the event-window tolerance fix (B-M1) bumped the layout from 1 to 2."""
    assert ANNOTATION_LAYOUT_VERSION == 2
