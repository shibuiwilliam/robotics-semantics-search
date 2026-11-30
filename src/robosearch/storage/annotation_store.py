"""Persistence of per-episode annotation records in the data lake (CLAUDE.md 3.2 step 5, 8.1).

L2 (``storage``): imports ``schemas``, ``storage.lake_paths`` and ``storage.uri`` only. The
annotate stage (``pipeline/annotator.py``) writes one **annotation record** per episode to
``episodes/<episode_id>/annotation.json``; the index stage (``pipeline/indexer.py``) reads it back,
adds the embedding vectors and feeds the ``SegmentDocument`` s to an ``IndexBackend``. Embeddings
are INDEX-time (changing an embedder means re-embed + re-index), so the record carries no vectors.

Record content (:class:`AnnotationRecord`): every ``SegmentDocument`` field except the vectors and
the ``uris`` (:class:`SegmentAnnotation`), plus the episode-level facts needed to rebuild the
pointers (:class:`EpisodePointers`). Pointers are stored as **camera names**, never as URIs, and
re-anchored at the lake root on load (:meth:`AnnotationRecord.uris`): a lake that is moved or
shared read-only from another data directory (``ROBOSEARCH_SHARED_DATA_DIR``) therefore never
carries stale absolute ``file://`` paths into the index (invariant 14).

Durability: the whole record is ONE file published with temp file + ``os.replace``
(:func:`robosearch.storage.uri.write_bytes`), so the file's presence is the per-episode commit
marker and a killed run can never leave a torn record (the temp file is swept by the next write
of the directory). Bytes are canonical (sorted keys, no whitespace, UTF-8, no timestamps), so
annotating the same episode twice with the same configuration yields byte-identical files and the
same :func:`digest`. The digest identifies the content: the index ledger keys its shards by it, so a
re-annotated episode is re-fed and an unchanged one is skipped.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, model_validator

from robosearch.schemas.episode import NonEmptyStr, Sha256Hex, UlidStr
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.segment import (
    CaptionSource,
    CaptionStr,
    PhaseLabel,
    SaxTokens,
    SegmentDocument,
    SegmentParams,
    SegmentType,
    SegmentVectors,
    SensorStats,
    StorageURIs,
)
from robosearch.storage.lake_paths import LakePaths, VideoKind
from robosearch.storage.uri import exists, join, read_bytes, remove, write_bytes

__all__ = [
    "ANNOTATION_FILE_NAME",
    "ANNOTATION_LAYOUT_VERSION",
    "AnnotationError",
    "AnnotationHeader",
    "AnnotationRecord",
    "AnnotationStore",
    "EpisodePointers",
    "SegmentAnnotation",
    "VlmOutcome",
    "digest_of",
    "encode_record",
    "placeholder_vectors",
]

ANNOTATION_FILE_NAME: Final[str] = "annotation.json"
ANNOTATION_LAYOUT_VERSION: Final[int] = 2
"""Bump when the record layout or a hard-coded annotation rule (not the configuration) changes:
older records are re-annotated (annotate stage) and marked stale (index stage).

History: 2 = event-window membership uses the shared microsecond-grid tolerance
(``pipeline/_events/timing.py``); version 1 records lost the event that opened an event phase."""

_VALID_EVENT_TOKENS: Final[frozenset[str]] = frozenset(e.value for e in PhysicsEventType)


class AnnotationError(RuntimeError):
    """An annotation record is missing, unreadable or inconsistent (messages carry no paths)."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SegmentAnnotation(_Frozen):
    """A ``SegmentDocument`` without ``vectors`` and ``uris`` (see the module docstring).

    ``tests/unit/storage/test_annotation_store.py`` pins ``model_fields`` against
    ``SegmentDocument`` so a schema change cannot silently desynchronise the record (Schema rule,
    CLAUDE.md 9.2).
    """

    segment_id: NonEmptyStr
    episode_id: UlidStr
    segment_type: SegmentType
    start_sec: FiniteFloat = Field(ge=0.0)
    end_sec: FiniteFloat
    phase_label: PhaseLabel | None = None

    params: SegmentParams
    sensor_stats: SensorStats

    auto_caption_en: CaptionStr
    auto_caption_ja: CaptionStr
    caption_source: CaptionSource
    mjcf_entities: tuple[NonEmptyStr, ...] = ()
    event_sequence_tokens: str = ""
    sax_tokens_force: SaxTokens
    sax_tokens_slip: SaxTokens
    sax_tokens_torque: SaxTokens
    sax_tokens_ee_vel: SaxTokens

    @model_validator(mode="after")
    def _check(self) -> SegmentAnnotation:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        if self.segment_type is SegmentType.event_phase and self.phase_label is None:
            raise ValueError("event_phase segments require a phase_label")
        bad = [
            t for t in self.event_sequence_tokens.split(" ") if t and t not in _VALID_EVENT_TOKENS
        ]
        if bad:
            raise ValueError(f"invalid event tokens: {bad!r}")
        return self

    def to_document(self, uris: StorageURIs, vectors: SegmentVectors) -> SegmentDocument:
        """The searchable document: this annotation plus pointers and vectors."""
        return SegmentDocument(**self.model_dump(), uris=uris, vectors=vectors)

    @classmethod
    def from_document(cls, doc: SegmentDocument) -> SegmentAnnotation:
        return cls.model_validate(doc.model_dump(exclude={"vectors", "uris"}))


class EpisodePointers(_Frozen):
    """Camera names behind the media pointers of every segment (``None`` = not persisted).

    The telemetry pointer is always present and needs no field (``LakePaths.telemetry_zarr``).
    """

    video_wrist_camera: NonEmptyStr | None = None
    video_third_person_camera: NonEmptyStr | None = None
    video_depth_camera: NonEmptyStr | None = None


class VlmOutcome(_Frozen):
    """What the optional VLM pass did for one eligible segment (no timings: bytes stay stable)."""

    segment_id: NonEmptyStr
    status: NonEmptyStr  # accepted | rejected | error
    reasons: tuple[str, ...] = ()


class AnnotationRecord(_Frozen):
    """All segments of one episode with their annotations (``annotation.json``)."""

    layout_version: int = Field(ge=1)
    segment_schema_version: int = Field(ge=1)
    episode_id: UlidStr
    run_id: NonEmptyStr
    annotation_config_sha256: Sha256Hex
    rendered: bool
    duration_sec: FiniteFloat = Field(gt=0.0)
    pointers: EpisodePointers
    segments: tuple[SegmentAnnotation, ...] = Field(min_length=1)
    vlm: tuple[VlmOutcome, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> AnnotationRecord:
        ids = [s.segment_id for s in self.segments]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate segment_id in the annotation record")
        for seg in self.segments:
            if seg.episode_id != self.episode_id:
                raise ValueError(f"segment {seg.segment_id} belongs to another episode")
        return self

    def uris(self, lake: LakePaths) -> StorageURIs:
        """Pointers of this episode's segments, anchored at ``lake`` (invariant 14)."""
        ep = self.episode_id
        p = self.pointers

        def video(camera: str | None, kind: VideoKind) -> str | None:
            return None if camera is None else str(lake.video(ep, camera, kind))

        return StorageURIs(
            zarr_uri=lake.telemetry_zarr(ep),
            video_wrist_uri=video(p.video_wrist_camera, "rgb"),
            video_third_person_uri=video(p.video_third_person_camera, "rgb"),
            video_depth_uri=video(p.video_depth_camera, "depth"),
        )

    def to_documents(
        self, lake: LakePaths, vectors: Mapping[str, SegmentVectors]
    ) -> list[SegmentDocument]:
        """``SegmentDocument`` s in record order; ``vectors`` maps ``segment_id`` -> vectors."""
        uris = self.uris(lake)
        return [s.to_document(uris, vectors[s.segment_id]) for s in self.segments]

    def to_placeholder_documents(self, lake: LakePaths) -> list[SegmentDocument]:
        """Documents with 1-d zero vectors, for consumers that only read the non-vector fields
        (the template and VLM captioners take a ``SegmentDocument``). NEVER index these."""
        uris = self.uris(lake)
        zero = placeholder_vectors()
        return [s.to_document(uris, zero) for s in self.segments]


def placeholder_vectors() -> SegmentVectors:
    """Vectors that satisfy the schema but carry no information (see ``to_placeholder_...``)."""
    return SegmentVectors(text_emb=[0.0], motion_sensor_emb_canonical=[0.0])


# ------------------------------------------------------------------------------------ encoding
def encode_record(record: AnnotationRecord) -> bytes:
    """Canonical bytes of a record: sorted keys, compact, UTF-8, finite numbers only."""
    payload: object = record.model_dump(mode="json")
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest_of(data: bytes) -> str:
    """SHA-256 hex of the record bytes (the content identity used by the index ledger)."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class AnnotationHeader:
    """Cheap view of a stored record (no pydantic validation of the segments)."""

    episode_id: str
    run_id: str
    layout_version: int
    segment_schema_version: int
    annotation_config_sha256: str
    rendered: bool
    n_segments: int
    digest: str


class AnnotationStore:
    """Reads and writes ``annotation.json`` beside each episode of one lake."""

    def __init__(self, lake: LakePaths) -> None:
        self.lake = lake

    def uri(self, episode_id: str) -> str:
        """``episodes/<episode_id>/annotation.json`` (the episode id must be a valid ULID)."""
        return join(self.lake.episode_dir(episode_id), ANNOTATION_FILE_NAME)

    def has(self, episode_id: str) -> bool:
        return exists(self.uri(episode_id))

    def write(self, record: AnnotationRecord) -> str:
        """Atomically publish ``record`` and return its digest (idempotent for equal content)."""
        data = encode_record(record)
        write_bytes(self.uri(record.episode_id), data)
        return digest_of(data)

    def read(self, episode_id: str) -> AnnotationRecord | None:
        """The record, ``None`` when it was never written; :class:`AnnotationError` if corrupt."""
        got = self.read_with_digest(episode_id)
        return None if got is None else got[0]

    def read_with_digest(self, episode_id: str) -> tuple[AnnotationRecord, str] | None:
        uri = self.uri(episode_id)
        if not exists(uri):
            return None
        data = read_bytes(uri)
        try:
            record = AnnotationRecord.model_validate_json(data)
        except ValidationError as exc:
            raise AnnotationError(
                f"annotation record of {episode_id} is invalid ({exc.error_count()} errors)"
            ) from exc
        if record.episode_id != episode_id:
            raise AnnotationError(f"annotation record of {episode_id} names another episode")
        return record, digest_of(data)

    def peek(self, episode_id: str) -> AnnotationHeader | None:
        """Header of the stored record; ``None`` when absent, unparsable or of another layout.

        Used for the resume decision, where a damaged file simply counts as "not annotated". A
        file that cannot be *read* raises (on a remote lake also when its presence cannot be
        established: ``storage.uri.exists``).
        """
        uri = self.uri(episode_id)
        if not exists(uri):
            return None
        data = read_bytes(uri)
        try:
            raw = cast("dict[str, Any]", json.loads(data))
            segments = cast("list[object]", raw["segments"])
            return AnnotationHeader(
                episode_id=str(raw["episode_id"]),
                run_id=str(raw["run_id"]),
                layout_version=int(raw["layout_version"]),
                segment_schema_version=int(raw["segment_schema_version"]),
                annotation_config_sha256=str(raw["annotation_config_sha256"]),
                rendered=bool(raw["rendered"]),
                n_segments=len(segments),
                digest=digest_of(data),
            )
        except (ValueError, KeyError, TypeError):
            return None

    def delete(self, episode_id: str) -> bool:
        """Remove the record; ``False`` if there was none."""
        uri = self.uri(episode_id)
        if not exists(uri):
            return False
        remove(uri)
        return True

    def episodes_with_records(self, episode_ids: Sequence[str]) -> list[str]:
        """The subset of ``episode_ids`` that has a record file, in input order."""
        return [e for e in episode_ids if self.has(e)]
