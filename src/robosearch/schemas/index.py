"""`IndexManifest`: embedding-space integrity contract (CLAUDE.md section 4.5, invariant 12)."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Final

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .episode import NonEmptyStr, Sha256Hex
from .errors import ManifestMismatchError
from .segment import SegmentVectors

SCHEMA_VERSION: Final[int] = 1
"""Bump together with any change to `schemas/segment.py` (CLAUDE.md section 9.2)."""

VECTOR_FIELD_TO_TASK: Final[dict[str, str]] = {
    "text_emb": "text_embed",
    "video_emb_wrist": "video_embed",
    "video_emb_third_person": "video_embed",
    "motion_sensor_emb_canonical": "ts_embed",
    "motion_sensor_emb_robot": "ts_embed",
}
"""``SegmentVectors`` field -> ``configs/providers.yaml`` task name; the indexer derives the
expected manifest from it."""


class VectorDType(StrEnum):
    float16 = "float16"
    float32 = "float32"


class VectorFieldManifest(BaseModel):
    """One vector field: ``provider`` + ``model@revision`` identify the embedding space."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: NonEmptyStr
    provider: NonEmptyStr  # e.g. hf_local, mlx_local, mock
    model: NonEmptyStr
    revision: NonEmptyStr
    dims: int = Field(gt=0)
    dtype: VectorDType = VectorDType.float16

    @model_validator(mode="after")
    def _known_field(self) -> VectorFieldManifest:
        if self.field not in SegmentVectors.model_fields:
            raise ValueError(f"unknown vector field {self.field!r}")
        return self


class IndexManifest(BaseModel):
    """`data/index/<name>/index_manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(ge=1)
    feature_spec_hash: Sha256Hex
    vector_fields: tuple[VectorFieldManifest, ...]
    created_at: AwareDatetime
    corpus_name: Annotated[str, StringConstraints(min_length=1)]
    segment_count: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _unique_fields(self) -> IndexManifest:
        names = [v.field for v in self.vector_fields]
        if len(set(names)) != len(names):
            raise ValueError("vector_fields must be unique by field name")
        return self

    def assert_compatible(self, other: IndexManifest) -> None:
        """Raise `ManifestMismatchError` unless both describe the same schema and spaces.

        Compared: schema_version, feature_spec_hash, the set of vector fields, and per field
        the provider, model, revision, dims and dtype. ``corpus_name``, ``created_at`` and
        ``segment_count`` are informational and ignored. Typically ``self`` is the on-disk
        manifest and ``other`` the one derived from the current configuration.
        """
        diffs: list[str] = []
        if self.schema_version != other.schema_version:
            diffs.append(f"schema_version {self.schema_version} != {other.schema_version}")
        if self.feature_spec_hash != other.feature_spec_hash:
            diffs.append("feature_spec_hash differs")
        mine = {v.field: v for v in self.vector_fields}
        theirs = {v.field: v for v in other.vector_fields}
        for name in sorted(set(mine) | set(theirs)):
            a, b = mine.get(name), theirs.get(name)
            if a is None or b is None:
                side = "other" if a is None else "self"
                diffs.append(f"{name}: present only in {side}")
                continue
            if a.provider != b.provider:
                diffs.append(f"{name}: provider {a.provider!r} != {b.provider!r}")
            if a.model != b.model:
                diffs.append(f"{name}: model {a.model!r} != {b.model!r}")
            if a.revision != b.revision:
                diffs.append(f"{name}: revision {a.revision!r} != {b.revision!r}")
            if a.dims != b.dims:
                diffs.append(f"{name}: dims {a.dims} != {b.dims}")
            if a.dtype != b.dtype:
                diffs.append(f"{name}: dtype {a.dtype.value} != {b.dtype.value}")
        if diffs:
            raise ManifestMismatchError(diffs)
