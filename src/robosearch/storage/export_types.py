"""Shared types of the dataset export (CLAUDE.md 3.1 L6 "dataset export", PLAN.md P4-03).

L2 (``storage``). The request / result records, the typed refusal (:class:`ExportError`), the caps
(:class:`ExportLimits`, :class:`ExportConfig`, loaded from ``configs/api/export.yaml``) and the
interface between the exporter and the per-format writers. No file of the lake is touched here.

Error messages name ids, counts and cap names only: never a file-system path (invariant 14).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from robosearch.schemas.episode import ULID_PATTERN

__all__ = [
    "EXPORT_CONFIG_RELATIVE",
    "ExportConfig",
    "ExportConfigError",
    "ExportError",
    "ExportErrorKind",
    "ExportFormat",
    "ExportLimits",
    "ExportRequest",
    "ExportResult",
    "ExportedFile",
    "WriterOutput",
    "default_export_config_path",
    "load_export_config",
]

EXPORT_CONFIG_RELATIVE: Final[Path] = Path("configs") / "api" / "export.yaml"

_ULID: Final[re.Pattern[str]] = re.compile(ULID_PATTERN)
_DIRECTORY: Final[str] = r"^[a-z][a-z0-9_-]{0,63}$"


class ExportFormat(StrEnum):
    parquet = "parquet"
    hdf5 = "hdf5"
    lerobot_v3 = "lerobot_v3"


class ExportErrorKind(StrEnum):
    """Why an export was refused or failed (the API maps each to one HTTP status)."""

    invalid = "invalid"  # the request itself is wrong
    not_found = "not_found"  # an episode or segment does not exist in the lake
    conflict = "conflict"  # the caller's view of a segment differs from the lake
    unprocessable = "unprocessable"  # the selected data cannot be exported in this format
    too_large = "too_large"  # a per-export cap
    storage_full = "storage_full"  # the cap on all retained exports, or no space left on disk
    busy = "busy"  # another export is running
    source = "source"  # lake data is unreadable or inconsistent, or writing failed
    unavailable = "unavailable"  # a server-side rule the format needs is not configured


class ExportError(RuntimeError):
    """A refused or failed export. Nothing is published when it is raised."""

    def __init__(self, kind: ExportErrorKind, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.kind = kind
        self.code = code
        self.detail = detail


class ExportConfigError(ValueError):
    """``configs/api/export.yaml`` is missing, unreadable or invalid."""


class ExportLimits(BaseModel):
    """Hard caps. All are inclusive upper bounds.

    ``max_items`` requested ids; ``max_episodes`` distinct source episodes; ``max_steps`` 500 Hz
    telemetry rows over all items; ``max_frames`` frames of the ``fps`` grid over all items (the
    rows of a LeRobot dataset, and the frames of each exported camera); ``max_bytes`` of one
    export (an estimate before writing, then the files and the final archive); ``max_stored_bytes``
    of everything kept in the export directory (nothing is ever deleted automatically).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_items: int = Field(ge=1, le=10_000)
    max_episodes: int = Field(ge=1, le=10_000)
    max_steps: int = Field(ge=1)
    max_frames: int = Field(ge=1)
    max_bytes: int = Field(ge=1)
    max_stored_bytes: int = Field(ge=1)


class ExportConfig(BaseModel):
    """``configs/api/export.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1, le=1)
    directory: str = Field(pattern=_DIRECTORY)
    """One path segment under the data directory that receives the archives."""
    fps: int = Field(ge=1, le=240)
    """The frame grid of LeRobot rows and of re-encoded segment clips; it must equal the frame rate
    the episodes were rendered at (checked against ``frame_timestamps_sec``)."""
    limits: ExportLimits

    @model_validator(mode="after")
    def _stored_covers_one(self) -> ExportConfig:
        if self.limits.max_stored_bytes < self.limits.max_bytes:
            raise ValueError("limits.max_stored_bytes must be >= limits.max_bytes")
        return self


def default_export_config_path() -> Path:
    """``configs/api/export.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / EXPORT_CONFIG_RELATIVE
        if candidate.is_file():
            return candidate
    raise ExportConfigError(f"{EXPORT_CONFIG_RELATIVE.as_posix()} was not found")


def load_export_config(path: Path | str | None = None) -> ExportConfig:
    """Parse and validate the export configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_export_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ExportConfigError(f"cannot read {target.name}: {type(exc).__name__}") from exc
    try:
        return ExportConfig.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()
        )
        raise ExportConfigError(f"{target.name} is invalid: {details}") from exc


@dataclass(frozen=True, slots=True)
class ExportRequest:
    """What to export: whole episodes OR segment time windows (exactly one list is non-empty).

    ``expected_segments`` maps a segment id to the ``(episode_id, start_sec, end_sec)`` the caller
    believes it has (the search index); a lake record that disagrees refuses the export
    (``segment_stale``) instead of silently exporting another window.
    """

    format: ExportFormat
    episode_ids: tuple[str, ...] = ()
    segment_ids: tuple[str, ...] = ()
    include_video: bool = True
    expected_segments: Mapping[str, tuple[str, float, float]] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        if bool(self.episode_ids) == bool(self.segment_ids):
            raise ExportError(
                ExportErrorKind.invalid,
                "invalid_selection",
                "give episode_ids or segment_ids (exactly one of them, non-empty)",
            )
        ids = self.episode_ids or self.segment_ids
        if len(set(ids)) != len(ids):
            raise ExportError(
                ExportErrorKind.invalid, "duplicate_ids", "an id is listed more than once"
            )
        if any(not _ULID.fullmatch(e) for e in self.episode_ids):
            raise ExportError(
                ExportErrorKind.invalid, "invalid_episode_id", "episode ids must be ULIDs"
            )


@dataclass(frozen=True, slots=True)
class ExportedFile:
    path: str  # relative POSIX path inside the archive
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ExportResult:
    export_id: str
    format: ExportFormat
    n_items: int
    n_episodes: int
    n_steps: int
    n_frames: int
    archive_bytes: int
    files: tuple[ExportedFile, ...]
    cameras: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WriterOutput:
    """What a format writer reports for the export manifest."""

    format_schema: str
    items: tuple[Mapping[str, JsonValue], ...]
    cameras: tuple[str, ...]
    notes: tuple[str, ...] = ()
    extra: Mapping[str, JsonValue] = field(default_factory=lambda: {})


Checkpoint = Callable[[], None]
"""Called by a writer after each item: raises ``export_too_large`` once the files written so far
exceed ``max_bytes``."""
