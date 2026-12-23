"""Media query (L4; ADR-0023 D-9 and D-11, CLAUDE.md 4.6; task P7-D1): search by an uploaded image
or MP4 clip.

Two parts, both without HTTP (``api/`` maps the typed errors to 422 / 503 later):

* **The planner** (:func:`plan_from_media_parse`, :func:`safe_media_plan`): a deterministic map
  from a :class:`~robosearch.schemas.MediaQueryParse` (ER's reading of the media) to the ordinary
  :class:`~robosearch.schemas.ParsedSearchPlan`; the plan schema is NOT changed. A value's tier is
  the trust-policy tier of its ``media_parse.*`` capability (default consumer rule, the media
  route knows no stratum), capped at ``soft_boost`` when ``confidence`` is below the configured
  threshold (``configs/search/media_query.yaml``):

  ====================  =====================  ==================================  ==========
  parse element         ``hard_filter``        ``soft_boost``                      otherwise
  ====================  =====================  ==================================  ==========
  robot, task, outcome  ``eq`` filter          :class:`~robosearch.schemas.SoftBoost`  echoed only
  failure kind          ``params.failure_mode``  SoftBoost                         echoed only
  shape, env. part      ``mjcf_entities`` eq   the word in ``lexical_query``       echoed only
  material              lexical word           lexical word                        echoed only
  visible events        ``EventQuery``         ``EventQuery`` (unordered)          echoed only
  ====================  =====================  ==================================  ==========

  ``fail_closed`` (the default policy, a missing file) makes every value ``audit_only``: nothing
  becomes a filter, a boost, a word or an event query, and the plan equals :func:`safe_media_plan`.
  Unknown, ``other`` and null values are dropped with a note. The user's text goes through the
  router as usual; the router's filters on the same scalar field win over the parse (the parse
  filter is dropped and noted), parse filters sit above preset and profile default filters (the
  orchestrator merges those tiers), ``mjcf_entities`` filters are ANDed.

* **The service** (:class:`MediaQueryService`): limits, decode, local SigLIP2 embedding into the
  ``example_video_to_video_*`` keys, the ER parse through an INJECTED ``EmbodiedReasoner`` (``None``
  means no ER call at all), the plan, and the search through the injected orchestrator. ANY failure
  of the ER leg (API not allowed, budget, invalid parse, timeout, ...) falls back to
  :func:`safe_media_plan` with the note ``parse: unavailable (<reason class>)``; it never raises.
  The user's text is NEVER sent to ER. The cache identity handed to the parser is the decoded
  pixel hash of every frame (``ERFrame.image_sha256``, ADR-0023 D-1); the sha256 of the uploaded
  bytes is reported in :class:`MediaInfo`. The size DECLARED in the header (PNG, JPEG, WebP, MP4)
  is checked against ``max_side_px`` / ``max_pixels`` before any decode (``media_too_large``, 422;
  no new error code). Uploads live in memory or in a temp directory deleted in
  a ``finally`` block; neither pixels nor embeddings are stored.

L4 imports only lower layers: no ``api``, ``ltr``, ``pipeline`` or provider implementation (the
reasoner and the embedder are Protocols, injected), and no Google package.
"""

from __future__ import annotations

import hashlib
import logging
import re
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import ClassVar, Final, Literal, Protocol, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from robosearch.providers.base import (
    ApiNotAllowedError,
    BudgetExceededError,
    EmbodiedReasoner,
    ERFrame,
    ERRequest,
    ImageTextEmbedder,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.schemas import (
    ENTITY_NAME_PATTERN,
    MEDIA_ENVIRONMENT_PARTS,
    MEDIA_MATERIALS,
    MEDIA_SHAPES,
    EventQuery,
    FailureMode,
    IndexManifest,
    MediaQueryParse,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    SoftBoost,
    TrustPolicy,
    TrustUse,
    UseCasePreset,
    VectorQuery,
)
from robosearch.schemas.er import ThinkingLevel
from robosearch.search._orchestrator.vectors import (
    check_embedders_match_manifest,
    pool_unit_rows,
)
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
from robosearch.search.query_router import QueryRouter, default_router
from robosearch.search.usecases import preset_shaping
from robosearch.storage.video_io import find_ffmpeg

__all__ = [
    "DecodedClip",
    "FfmpegMediaDecoder",
    "MediaAmbiguousError",
    "MediaCamera",
    "MediaConfig",
    "MediaDecision",
    "MediaDecoder",
    "MediaEmbedUnavailableError",
    "MediaInfo",
    "MediaInput",
    "MediaInputError",
    "MediaMissingError",
    "MediaPlan",
    "MediaQueryError",
    "MediaQueryService",
    "MediaSearchResult",
    "MediaTimings",
    "MediaTooLargeError",
    "MediaTooLongError",
    "MediaUndecodableError",
    "MediaUnsupportedTypeError",
    "UnknownProfileError",
    "check_media_dimensions",
    "declared_dimensions",
    "default_media_config",
    "load_media_config",
    "plan_from_media_parse",
    "safe_media_plan",
    "sniff_media_type",
]

_log = logging.getLogger(__name__)

MediaCamera = Literal["third", "wrist", "both"]
MediaKind = Literal["image", "video"]
SniffedType = Literal["jpeg", "png", "webp", "mp4"]
ParseStatus = Literal["ok", "unavailable"]
Route = Literal["hard_filter", "soft_boost", "lexical", "event_query", "echo", "dropped"]

_CAMERA_KEYS: Final[dict[str, tuple[QueryVectorKey, ...]]] = {
    "third": (QueryVectorKey.example_video_to_video_third,),
    "wrist": (QueryVectorKey.example_video_to_video_wrist,),
    "both": (
        QueryVectorKey.example_video_to_video_third,
        QueryVectorKey.example_video_to_video_wrist,
    ),
}
_IMAGE_KEYS: Final[frozenset[QueryVectorKey]] = frozenset(
    {QueryVectorKey.example_video_to_video_third, QueryVectorKey.example_video_to_video_wrist}
)
_CAPABILITY: Final[dict[str, str]] = {
    "robot_model": "media_parse.robot_model",
    "task_type": "media_parse.task_type",
    "outcome": "media_parse.outcome",
    "failure_kind": "media_parse.failure_kind",
    "shape": "media_parse.shape",
    "environment_part": "media_parse.environment_part",
    "material": "media_parse.material",
    "visible_events": "media_parse.visible_events",
}
_SCALAR_FIELD: Final[dict[str, str]] = {
    "robot_model": "params.robot_model",
    "task_type": "params.task_type",
    "outcome": "params.task_success",
    "failure_kind": "params.failure_mode",
}
_ENTITY_FIELD: Final[str] = "mjcf_entities"
_MAX_TOP_K: Final[int] = 1000  # SearchRequest.top_k upper bound
_ZERO_NORM_EPS: Final[float] = 1e-12


# ----------------------------------------------------------------------------- configuration
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LimitsConfig(_Frozen):
    """Upload limits (D-11) and the decode settings."""

    max_image_bytes: int = Field(gt=0)
    max_video_bytes: int = Field(gt=0)
    max_video_sec: float = Field(gt=0.0)
    long_side_px: int = Field(ge=16)
    video_frames: int = Field(ge=1, le=32)
    decode_timeout_sec: float = Field(gt=0.0)
    # Declared pixel dimensions, read from the header BEFORE any decode (error `media_too_large`).
    max_side_px: int = Field(default=8192, ge=16)
    max_pixels: int = Field(default=40_000_000, ge=256)

    @model_validator(mode="after")
    def _dimensions_admit_the_resize_target(self) -> LimitsConfig:
        if self.max_side_px < self.long_side_px:
            raise ValueError("max_side_px must be at least long_side_px")
        if self.max_pixels < self.long_side_px:
            raise ValueError("max_pixels must be at least long_side_px")
        return self


class ParseConfig(_Frozen):
    """The ER leg: prompt texts (owned by L4, ADR-0004 prompt ownership) and request settings."""

    prompt_version: str = Field(min_length=1)
    thinking_level: ThinkingLevel
    max_output_tokens: int = Field(gt=0)
    max_retries: int = Field(ge=0, le=5)
    timeout_sec: float = Field(gt=0.0)
    camera_label: str = Field(min_length=1)
    system_instruction: str = Field(min_length=1)
    prompt_image: str = Field(min_length=1)
    prompt_video: str = Field(min_length=1)


class ConfidenceConfig(_Frozen):
    """Values of a parse with ``confidence < low_threshold`` are capped at tier ``cap``."""

    low_threshold: float = Field(ge=0.0, le=1.0)
    cap: Literal["soft_boost", "audit_only"]


class EventMapping(_Frozen):
    max_gap: int = Field(ge=0)
    ordered: bool


class WordsConfig(_Frozen):
    shape: dict[str, str]
    environment_part: dict[str, str]
    material: dict[str, str]


class MappingConfig(_Frozen):
    """The parse-to-plan table (D-11)."""

    boost_weight: float = Field(gt=0.0)
    event: EventMapping
    shape_entity_prefix: str = Field(min_length=1)
    environment_entities: dict[str, tuple[str, ...]]
    words: WordsConfig
    failure_modes: tuple[str, ...]

    @model_validator(mode="after")
    def _closed(self) -> MappingConfig:
        shapes = {s for s in MEDIA_SHAPES if s != "other"}
        checks = (
            ("words.shape", set(self.words.shape), shapes),
            (
                "words.environment_part",
                set(self.words.environment_part),
                set(MEDIA_ENVIRONMENT_PARTS),
            ),
            ("words.material", set(self.words.material), set(MEDIA_MATERIALS)),
            (
                "environment_entities",
                set(self.environment_entities),
                set(MEDIA_ENVIRONMENT_PARTS),
            ),
        )
        for name, have, want in checks:
            if have != want:
                raise ValueError(f"{name} must cover exactly {sorted(want)}, got {sorted(have)}")
        names = [self.shape_entity_prefix + s for s in sorted(shapes)]
        for entities in self.environment_entities.values():
            names.extend(entities)
        pattern = re.compile(ENTITY_NAME_PATTERN)
        bad = [n for n in names if pattern.fullmatch(n) is None]
        if bad:
            raise ValueError(f"not entity names: {bad}")
        known = {m.value for m in FailureMode}
        unknown = sorted(set(self.failure_modes) - known)
        if unknown:
            raise ValueError(f"failure_modes {unknown} are not FailureMode values")
        return self


class MediaConfig(_Frozen):
    """``configs/search/media_query.yaml``."""

    version: Literal[1]
    limits: LimitsConfig
    video_pooling: Literal["centre", "mean4"]
    default_profile: RankingProfile
    parse: ParseConfig
    confidence: ConfidenceConfig
    mapping: MappingConfig


def _config_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "search" / "media_query.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("configs/search/media_query.yaml not found above this package")


def load_media_config(path: Path | str | None = None) -> MediaConfig:
    """Load and validate the media-query configuration (default: the repository's)."""
    target = Path(path) if path is not None else _config_path()
    raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{target.name}: the document must be a mapping")
    return MediaConfig.model_validate(raw)


@cache
def default_media_config() -> MediaConfig:
    """The repository's configuration, loaded once per process."""
    return load_media_config()


# ----------------------------------------------------------------------------- errors
class MediaQueryError(Exception):
    """Base of the typed media errors; ``code`` is the machine-readable code the API maps."""

    code: ClassVar[str] = "media_error"


class MediaInputError(MediaQueryError, ValueError):
    """The upload itself is not acceptable (the API answers 422 with ``code``)."""


class MediaMissingError(MediaInputError):
    code: ClassVar[str] = "media_missing"


class MediaAmbiguousError(MediaInputError):
    """An image and a video were both given."""

    code: ClassVar[str] = "media_ambiguous"


class MediaTooLargeError(MediaInputError):
    code: ClassVar[str] = "media_too_large"


class MediaTooLongError(MediaInputError):
    code: ClassVar[str] = "media_too_long"


class MediaUnsupportedTypeError(MediaInputError):
    code: ClassVar[str] = "media_unsupported_type"


class MediaUndecodableError(MediaInputError):
    code: ClassVar[str] = "media_undecodable"


class MediaEmbedUnavailableError(MediaQueryError):
    """The local image-text embedder cannot embed the media (the API answers 503)."""

    code: ClassVar[str] = "media_embed_unavailable"


class UnknownProfileError(MediaInputError):
    """A forced ranking profile that is not one of the registered profiles (API: 422
    ``unknown_profile``, like ``unknown_usecase``).

    ``name`` is the requested value, ``known`` the registered profile names in order.
    """

    code: ClassVar[str] = "unknown_profile"

    def __init__(self, name: str, known: Sequence[str]) -> None:
        self.name = name
        self.known: tuple[str, ...] = tuple(known)
        super().__init__(f"unknown profile {name!r}; known profiles: {', '.join(self.known)}")


# ----------------------------------------------------------------------------- sniffing, decode
def sniff_media_type(data: bytes) -> SniffedType | None:
    """The type of ``data`` by its magic bytes (never by the declared name or content type)."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[4:8] == b"ftyp":
        return "mp4"
    return None


# ----------------------------------------------------------------------------- declared size
_JPEG_SOF: Final[frozenset[int]] = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
_MP4_BOX_BUDGET: Final[int] = 4096  # boxes visited per file: bounds the walk of a crafted file
_JPEG_SEGMENT_BUDGET: Final[int] = 4096
_MP4_VISUAL_ENTRY_SIZE_OFFSET: Final[int] = 24  # width/height of a visual sample entry payload


def _png_size(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return (width, height) if width > 0 and height > 0 else None


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    n = len(data)
    pos = 2
    for _ in range(_JPEG_SEGMENT_BUDGET):
        if pos + 4 > n or data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # standalone markers carry no length
            pos += 2
            continue
        if marker in (0xD9, 0xDA):  # EOI or SOS before any frame header
            return None
        length = (data[pos + 2] << 8) | data[pos + 3]
        if length < 2:
            return None
        if marker in _JPEG_SOF:
            if pos + 9 > n:
                return None
            height = (data[pos + 5] << 8) | data[pos + 6]
            width = (data[pos + 7] << 8) | data[pos + 8]
            return (width, height) if width > 0 and height > 0 else None
        pos += 2 + length
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    fourcc = data[12:16]
    if fourcc == b"VP8X" and len(data) >= 30:  # canvas size, 24 bit little endian, minus one
        return (
            1 + int.from_bytes(data[24:27], "little"),
            1 + int.from_bytes(data[27:30], "little"),
        )
    if fourcc == b"VP8 " and len(data) >= 30:  # lossy: frame tag, start code, 14 bit sizes
        if data[23:26] != b"\x9d\x01\x2a":
            return None
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        return (width, height) if width > 0 and height > 0 else None
    if fourcc == b"VP8L" and len(data) >= 25:  # lossless: signature byte, 14 + 14 bits minus one
        if data[20] != 0x2F:
            return None
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def _mp4_size(data: bytes) -> tuple[int, int] | None:
    """The largest declared video track size of ``moov`` (``tkhd`` and visual sample entries)."""
    budget = _MP4_BOX_BUDGET

    def children(start: int, end: int) -> list[tuple[bytes, int, int]]:
        nonlocal budget
        found: list[tuple[bytes, int, int]] = []
        pos = start
        while pos + 8 <= end and budget > 0:
            budget -= 1
            size = int.from_bytes(data[pos : pos + 4], "big")
            head = 8
            if size == 1:
                if pos + 16 > end:
                    break
                size = int.from_bytes(data[pos + 8 : pos + 16], "big")
                head = 16
            elif size == 0:
                size = end - pos
            if size < head:
                break
            found.append((data[pos + 4 : pos + 8], pos + head, min(pos + size, end)))
            pos += size
        return found

    def first(start: int, end: int, kind: bytes) -> tuple[int, int] | None:
        for typ, s, e in children(start, end):
            if typ == kind:
                return s, e
        return None

    width = height = 0
    for typ, moov_s, moov_e in children(0, len(data)):
        if typ != b"moov":
            continue
        for trak_typ, trak_s, trak_e in children(moov_s, moov_e):
            if trak_typ != b"trak":
                continue
            tkhd = first(trak_s, trak_e, b"tkhd")
            if tkhd is not None:
                offset = 76 if data[tkhd[0] : tkhd[0] + 1] == b"\x00" else 88
                if tkhd[0] + offset + 8 <= tkhd[1]:
                    w, h = struct.unpack(">II", data[tkhd[0] + offset : tkhd[0] + offset + 8])
                    width = max(width, (w + 0xFFFF) >> 16)
                    height = max(height, (h + 0xFFFF) >> 16)
            mdia = first(trak_s, trak_e, b"mdia")
            if mdia is None:
                continue
            hdlr = first(*mdia, b"hdlr")
            if hdlr is not None and data[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
                continue
            minf = first(*mdia, b"minf")
            stbl = None if minf is None else first(*minf, b"stbl")
            stsd = None if stbl is None else first(*stbl, b"stsd")
            if stsd is None:
                continue
            for _entry, entry_s, entry_e in children(stsd[0] + 8, stsd[1]):
                at = entry_s + _MP4_VISUAL_ENTRY_SIZE_OFFSET
                if at + 4 <= entry_e:
                    w, h = struct.unpack(">HH", data[at : at + 4])
                    width, height = max(width, w), max(height, h)
    return (width, height) if width > 0 and height > 0 else None


def declared_dimensions(data: bytes) -> tuple[int, int] | None:
    """``(width, height)`` in pixels as DECLARED by the header of ``data``, without decoding.

    PNG ``IHDR``, JPEG ``SOF``, WebP ``VP8``/``VP8L``/``VP8X`` and, for MP4, the largest video track
    in ``moov`` (``tkhd`` and the visual sample entry; a width and a height that may come from
    different tracks, which only makes the limit check stricter). ``None`` when the type is not
    recognised or the header cannot be parsed (truncated, unusual layout): the caller then
    falls back to its other defences. Never reads beyond ``data``; the walk is bounded.
    """
    kind = sniff_media_type(data)
    if kind == "png":
        return _png_size(data)
    if kind == "jpeg":
        return _jpeg_size(data)
    if kind == "webp":
        return _webp_size(data)
    if kind == "mp4":
        return _mp4_size(data)
    return None


def _enforce_dimensions(width: int, height: int, *, max_side_px: int, max_pixels: int) -> None:
    if max(width, height) > max_side_px or width * height > max_pixels:
        raise MediaTooLargeError(
            f"the media is {width}x{height} px; the limits are {max_side_px} px per side "
            f"and {max_pixels} pixels"
        )


def check_media_dimensions(data: bytes, *, max_side_px: int, max_pixels: int) -> bool:
    """Refuse (``media_too_large``) media whose DECLARED size exceeds ``max_side_px`` per side or
    ``max_pixels`` in total, before anything is decoded. Returns whether a size could be read
    (``False``: unparsable header, nothing was checked)."""
    dims = declared_dimensions(data)
    if dims is None:
        return False
    _enforce_dimensions(dims[0], dims[1], max_side_px=max_side_px, max_pixels=max_pixels)
    return True


@dataclass(frozen=True, slots=True, eq=False)
class DecodedClip:
    """``n`` frames ``(n, H, W, 3)`` uint8 of a clip, their clip times (display only; the labels
    are what ER answers with) and the clip duration."""

    frames: NDArray[np.uint8]  # shape: (n, H, W, 3)
    times_sec: NDArray[np.float64]  # shape: (n,)
    duration_sec: float


class MediaDecoder(Protocol):
    """Decodes an upload (L4 seam; the default is :class:`FfmpegMediaDecoder`)."""

    def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
        """``(H, W, 3)`` uint8 RGB, the long side at most ``long_side_px`` (never upscaled)."""
        ...

    def decode_clip(
        self, data: bytes, *, n_frames: int, long_side_px: int, max_duration_sec: float
    ) -> DecodedClip:
        """``n_frames`` evenly spaced frames including the first and the last; raises
        :class:`MediaTooLongError` above ``max_duration_sec``."""
        ...


_VIDEO_LINE: Final[re.Pattern[str]] = re.compile(r"Video:.*?, (\d{1,5})x(\d{1,5})")
_DURATION: Final[re.Pattern[str]] = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FPS: Final[re.Pattern[str]] = re.compile(r"(\d+(?:\.\d+)?) fps")
_FRAME_STAT: Final[re.Pattern[str]] = re.compile(r"frame=\s*(\d+)")
_PTS_TIME: Final[re.Pattern[str]] = re.compile(r"pts_time:\s*(-?\d+(?:\.\d+)?)")
_DECLARED_SIZE: Final[re.Pattern[str]] = re.compile(r"Video:.*?, (\d{1,9})x(\d{1,9})")
_SUFFIX: Final[dict[str, str]] = {"jpeg": ".jpg", "png": ".png", "webp": ".webp", "mp4": ".mp4"}


def _fit(width: int, height: int, long_side_px: int) -> tuple[int, int]:
    """Size with the long side at most ``long_side_px``, aspect kept, never upscaled."""
    long = max(width, height)
    if long <= long_side_px:
        return width, height
    scale = long_side_px / long
    return max(1, round(width * scale)), max(1, round(height * scale))


class FfmpegMediaDecoder:
    """:class:`MediaDecoder` over the ffmpeg of ``storage.video_io`` (no new dependency).

    The upload is written to a temp directory that is removed in a ``finally`` block; ffmpeg runs
    with ``-protocol_whitelist file`` so a crafted container cannot reach the network.

    Before ffmpeg is spawned at all, the DECLARED width and height are read from the header
    (:func:`declared_dimensions`) and refused above ``max_side_px`` / ``max_pixels`` with
    :class:`MediaTooLargeError`. When the header cannot be parsed, one no-output ffmpeg probe reads
    the size the container reports and the same limits apply before any frame is decoded; the
    size ffmpeg reports for the first decode is checked again before the scaled decode. The
    limits default to ``configs/search/media_query.yaml``.
    """

    def __init__(
        self,
        ffmpeg_exe: str | None = None,
        *,
        timeout_sec: float = 60.0,
        max_side_px: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        self._exe = ffmpeg_exe
        self._timeout = timeout_sec
        limits = default_media_config().limits
        self._max_side = max_side_px if max_side_px is not None else limits.max_side_px
        self._max_pixels = max_pixels if max_pixels is not None else limits.max_pixels
        if self._max_side < 1 or self._max_pixels < 1:
            raise ValueError("max_side_px and max_pixels must be positive")

    def _ffmpeg(self) -> str:
        if self._exe is None:
            try:
                self._exe = find_ffmpeg()
            except Exception as exc:  # VideoError: no ffmpeg on this machine
                raise MediaEmbedUnavailableError("ffmpeg is not available") from exc
        return self._exe

    def _run(self, args: Sequence[str], path: Path) -> tuple[bytes, str]:
        cmd = [
            self._ffmpeg(),
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "info",
            "-protocol_whitelist",
            "file",
            "-i",
            str(path),
            *args,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=self._timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise MediaUndecodableError("the media took too long to decode") from exc
        stderr = proc.stderr.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise MediaUndecodableError("the media could not be decoded")
        return proc.stdout, stderr

    @staticmethod
    def _size(stderr: str) -> tuple[int, int]:
        match = _VIDEO_LINE.search(stderr)
        if match is None:
            raise MediaUndecodableError("the media has no video stream")
        return int(match.group(1)), int(match.group(2))

    def _enforce(self, width: int, height: int) -> None:
        _enforce_dimensions(width, height, max_side_px=self._max_side, max_pixels=self._max_pixels)

    def _probe(self, path: Path) -> None:
        """Header probe for a file whose header :func:`declared_dimensions` could not read: ffmpeg
        with no output prints the container's streams and exits non-zero without a decode
        pass; the reported size is checked against the limits."""
        cmd = [
            self._ffmpeg(),
            "-hide_banner",
            "-nostdin",
            "-protocol_whitelist",
            "file",
            "-i",
            str(path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=self._timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise MediaUndecodableError("the media took too long to inspect") from exc
        match = _DECLARED_SIZE.search(proc.stderr.decode("utf-8", errors="replace"))
        if match is not None:
            self._enforce(int(match.group(1)), int(match.group(2)))

    def _stage(self, data: bytes, directory: Path) -> Path:
        kind = sniff_media_type(data)
        if kind is None:
            raise MediaUndecodableError("unrecognised media")
        dims = declared_dimensions(data)
        if dims is not None:  # refused here: ffmpeg is never spawned for an oversize header
            self._enforce(*dims)
        path = directory / f"upload{_SUFFIX[kind]}"
        path.write_bytes(data)
        if dims is None:
            self._probe(path)
        return path

    def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
        with tempfile.TemporaryDirectory(prefix="robosearch-media-") as tmp:
            path = self._stage(data, Path(tmp))
            _, info = self._run(["-frames:v", "1", "-f", "null", "-"], path)
            width, height = self._size(info)
            self._enforce(width, height)
            out_w, out_h = _fit(width, height, long_side_px)
            args = ["-an", "-sn", "-frames:v", "1"]
            if (out_w, out_h) != (width, height):
                args += ["-vf", f"scale={out_w}:{out_h}:flags=area"]
            args += ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
            raw, _ = self._run(args, path)
        if len(raw) != out_w * out_h * 3:
            raise MediaUndecodableError("the image decoded to an unexpected size")
        return np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w, 3).copy()

    def decode_clip(
        self, data: bytes, *, n_frames: int, long_side_px: int, max_duration_sec: float
    ) -> DecodedClip:
        with tempfile.TemporaryDirectory(prefix="robosearch-media-") as tmp:
            path = self._stage(data, Path(tmp))
            _, head = self._run(["-frames:v", "1", "-f", "null", "-"], path)
            width, height = self._size(head)
            self._enforce(width, height)
            duration = self._header_duration(head)
            if duration is not None and duration > max_duration_sec:
                raise MediaTooLongError(
                    f"the clip lasts {duration:.1f} s; the limit is {max_duration_sec:g} s"
                )
            _, stats = self._run(["-map", "0:v:0", "-an", "-sn", "-f", "null", "-"], path)
            counted = [int(m) for m in _FRAME_STAT.findall(stats)]
            count = counted[-1] if counted else 0
            if count < 1:
                raise MediaUndecodableError("the clip has no decodable frames")
            if duration is None:
                fps = _FPS.search(head)
                if fps is None or float(fps.group(1)) <= 0.0:
                    raise MediaUndecodableError("the clip duration is unknown")
                duration = count / float(fps.group(1))
                if duration > max_duration_sec:
                    raise MediaTooLongError(
                        f"the clip lasts {duration:.1f} s; the limit is {max_duration_sec:g} s"
                    )
            picks = np.unique(np.rint(np.linspace(0, count - 1, n_frames)).astype(np.int64))
            out_w, out_h = _fit(width, height, long_side_px)
            select = "+".join(f"eq(n,{int(i)})" for i in picks)
            chain = f"select='{select}'"
            if (out_w, out_h) != (width, height):
                chain += f",scale={out_w}:{out_h}:flags=area"
            chain += ",showinfo"
            raw, log = self._run(
                [
                    "-an",
                    "-sn",
                    "-map",
                    "0:v:0",
                    "-vf",
                    chain,
                    "-fps_mode",
                    "passthrough",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                path,
            )
        frame_bytes = out_w * out_h * 3
        got = len(raw) // frame_bytes
        if got != len(picks) or len(raw) != got * frame_bytes:
            raise MediaUndecodableError("the clip decoded to an unexpected number of frames")
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(got, out_h, out_w, 3).copy()
        stamps = [float(m) for m in _PTS_TIME.findall(log)]
        times = (
            np.asarray(stamps, dtype=np.float64)
            if len(stamps) == got
            else picks.astype(np.float64) * (duration / count)
        )
        return DecodedClip(
            frames=frames, times_sec=np.maximum(times, 0.0), duration_sec=float(duration)
        )

    @staticmethod
    def _header_duration(head: str) -> float | None:
        match = _DURATION.search(head)
        if match is None:
            return None
        return int(match.group(1)) * 3600.0 + int(match.group(2)) * 60.0 + float(match.group(3))


# ----------------------------------------------------------------------------- plan model
@dataclass(frozen=True, slots=True)
class MediaDecision:
    """What happened to one parse value: its capability, the effective tier and the plan route."""

    element: str
    value: str
    capability: str
    tier: str
    route: Route
    note: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MediaPlan:
    """The plan of a media query plus how it came about (the API echoes this as debug output).

    ``parse`` is ER's reading (``None`` when it is unavailable); ``parse_status`` ``unavailable``
    carries the reason class in ``fallback_reason``; ``decisions`` and ``notes`` explain every
    mapped, echoed and dropped value.
    """

    plan: ParsedSearchPlan
    parse: MediaQueryParse | None
    parse_status: ParseStatus
    fallback_reason: str | None
    decisions: tuple[MediaDecision, ...] = ()
    notes: tuple[str, ...] = ()

    def to_debug(self) -> dict[str, JsonValue]:
        """JSON form for the debug output (no media, no embedding)."""
        return {
            "parse": None if self.parse is None else self.parse.model_dump(mode="json"),
            "parse_status": self.parse_status,
            "fallback_reason": self.fallback_reason,
            "decisions": [
                {
                    "element": d.element,
                    "value": d.value,
                    "capability": d.capability,
                    "tier": d.tier,
                    "route": d.route,
                    "note": d.note,
                }
                for d in self.decisions
            ],
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class _Base:
    """The plan before the parse: the router's plan of the text plus the visual legs."""

    hard_filters: tuple[RangeFilter, ...] = ()
    soft_boosts: tuple[SoftBoost, ...] = ()
    lexical_query: str | None = None
    event_query: EventQuery | None = None
    vector_queries: tuple[VectorQuery, ...] = ()
    profile: RankingProfile = RankingProfile.scene_discovery
    notes: list[str] = field(default_factory=lambda: [])


def _image_vector_queries(
    image_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None, notes: list[str]
) -> tuple[VectorQuery, ...]:
    queries: list[VectorQuery] = []
    for key in sorted(image_vectors or {}, key=lambda k: k.value):
        if key not in _IMAGE_KEYS:
            raise ValueError(f"image vectors fill example_video_to_video_* keys only, got {key}")
        assert image_vectors is not None
        vector = np.asarray(image_vectors[key], dtype=np.float64)
        if (
            vector.ndim != 1
            or vector.size == 0
            or not bool(np.isfinite(vector).all())
            or float(np.linalg.norm(vector)) < _ZERO_NORM_EPS
        ):
            notes.append(f"image vector for {key.value} skipped: empty, zero or not finite")
            continue
        queries.append(VectorQuery(key=key, vector=[float(x) for x in vector]))
    return tuple(queries)


def _base_plan(
    text: str | None,
    image_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None,
    usecase: UseCasePreset | None,
    router: QueryRouter | None,
    cfg: MediaConfig,
    profile: RankingProfile | None = None,
) -> _Base:
    base = _Base(profile=cfg.default_profile)
    routed: ParsedSearchPlan | None = None
    if text is not None and text.strip():
        routed = (router if router is not None else default_router()).route(text)
        base.hard_filters = routed.hard_filters
        base.soft_boosts = routed.soft_boosts
        base.lexical_query = routed.lexical_query
        base.event_query = routed.event_query
        base.profile = routed.ranking_profile
    image_queries = _image_vector_queries(image_vectors, base.notes)
    text_queries = () if routed is None else routed.vector_queries
    base.vector_queries = (*text_queries, *image_queries)
    if usecase is not None and usecase.ranking_profile is not None:
        base.profile = usecase.ranking_profile
    if profile is not None:  # a forced profile wins over preset, router and default
        base.profile = profile
    return base


def _assemble(
    base: _Base,
    *,
    hard: Sequence[RangeFilter] = (),
    boosts: Sequence[SoftBoost] = (),
    lexical: str | None,
    event: EventQuery | None,
) -> ParsedSearchPlan:
    return ParsedSearchPlan(
        hard_filters=(*base.hard_filters, *hard),
        soft_boosts=(*base.soft_boosts, *boosts),
        lexical_query=lexical,
        event_query=event,
        vector_queries=base.vector_queries,
        ranking_profile=base.profile,
    )


def safe_media_plan(
    *,
    reason: str,
    text: str | None = None,
    image_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None = None,
    usecase: UseCasePreset | None = None,
    router: QueryRouter | None = None,
    config: MediaConfig | None = None,
    profile: RankingProfile | None = None,
) -> MediaPlan:
    """The fallback plan: the SigLIP2 legs plus the router's plan of the text (if given).

    ``ParsedSearchPlan(ranking_profile=scene_discovery, vector_queries=<legs>)`` without text; with
    text the router's filters, lexical query, event query and text vectors come with it. The notes
    say ``parse: unavailable (<reason>)``. Used for ANY failure of the ER leg; never an error.
    ``profile`` forces the ranking profile (and nothing else).
    """
    cfg = config if config is not None else default_media_config()
    base = _base_plan(text, image_vectors, usecase, router, cfg, profile)
    plan = _assemble(base, lexical=base.lexical_query, event=base.event_query)
    return MediaPlan(
        plan=plan,
        parse=None,
        parse_status="unavailable",
        fallback_reason=reason,
        decisions=(),
        notes=(*base.notes, f"parse: unavailable ({reason})"),
    )


# ----------------------------------------------------------------------------- the mapper
class _Mapper:
    """One application of the D-11 table (state of one ``plan_from_media_parse`` call)."""

    def __init__(self, parse: MediaQueryParse, policy: TrustPolicy, cfg: MediaConfig, base: _Base):
        self.parse = parse
        self.policy = policy
        self.cfg = cfg
        self.base = base
        self.hard: list[RangeFilter] = []
        self.boosts: list[SoftBoost] = []
        self.words: list[str] = []
        self.event: EventQuery | None = None
        self.decisions: list[MediaDecision] = []
        self.notes: list[str] = list(base.notes)
        self.taken: set[str] = {f.field for f in base.hard_filters if f.field != _ENTITY_FIELD} | {
            b.filter.field for b in base.soft_boosts
        }
        self._cap = TrustUse(cfg.confidence.cap)

    # -------------------------------------------------------------- tiers and records
    def tier(self, element: str) -> TrustUse:
        capability = _CAPABILITY[element]
        if self.policy.allows(TrustUse.hard_filter, capability):
            tier = TrustUse.hard_filter
        elif self.policy.allows(TrustUse.soft_boost, capability):
            tier = TrustUse.soft_boost
        else:
            tier = TrustUse.audit_only
        if self.parse.confidence < self.cfg.confidence.low_threshold and tier.rank > self._cap.rank:
            tier = self._cap
        return tier

    def record(
        self, element: str, value: str, tier: TrustUse | None, route: Route, note: str | None = None
    ) -> None:
        self.decisions.append(
            MediaDecision(
                element,
                value,
                _CAPABILITY[element],
                "none" if tier is None else tier.value,
                route,
                note,
            )
        )
        if note is not None:
            self.notes.append(note)

    def drop(self, element: str, value: str, reason: str) -> None:
        self.record(element, value, None, "dropped", f"dropped {element}={value!r}: {reason}")

    # -------------------------------------------------------------- scalar fields
    def scalar(self, element: str, shown: str, value: str | bool) -> None:
        tier = self.tier(element)
        if tier is TrustUse.audit_only:
            self.record(element, shown, tier, "echo")
            return
        name = _SCALAR_FIELD[element]
        if name in self.taken:
            self.record(
                element,
                shown,
                tier,
                "dropped",
                f"{name}: the text plan's filter or boost wins over the media parse ({shown})",
            )
            return
        self.taken.add(name)
        if tier is TrustUse.hard_filter:
            self.hard.append(RangeFilter.model_validate({"field": name, "eq": value}))
            self.record(element, shown, tier, "hard_filter")
        else:
            flt = RangeFilter.model_validate({"field": name, "eq": value})
            self.boosts.append(SoftBoost(filter=flt, weight=self.cfg.mapping.boost_weight))
            self.record(element, shown, tier, "soft_boost")

    def outcome_and_failure(self) -> None:
        parse = self.parse
        modes = set(self.cfg.mapping.failure_modes)
        kind = parse.failure_kind
        if parse.outcome == "success" and kind in modes:
            reason = f"contradictory outcome: success with failure_kind={kind}"
            self.drop("outcome", "success", reason)
            self.drop("failure_kind", kind, reason)
            return
        if parse.outcome == "unknown":
            self.drop("outcome", "unknown", "not decided")
        else:
            self.scalar("outcome", parse.outcome, parse.outcome == "success")
        if kind in modes:
            self.scalar("failure_kind", kind, kind)
        else:
            self.drop("failure_kind", kind, "not a failure mode")

    # -------------------------------------------------------------- list fields
    def add_words(self, element: str, shown: str, tier: TrustUse, words: Sequence[str]) -> None:
        present = set((self.base.lexical_query or "").lower().split()) | {
            w.lower() for w in self.words
        }
        fresh = [w for w in words if w.lower() not in present]
        self.words.extend(fresh)
        self.record(element, shown, tier, "lexical")

    def entity_filter(
        self, element: str, shown: str, tier: TrustUse, entities: Sequence[str], word: str
    ) -> None:
        if tier is TrustUse.audit_only:
            self.record(element, shown, tier, "echo")
        elif tier is TrustUse.soft_boost:
            self.add_words(element, shown, tier, [word])
        else:
            payload: dict[str, object] = {"field": _ENTITY_FIELD}
            if len(entities) == 1:
                payload["eq"] = entities[0]
            else:
                payload["in"] = list(entities)
            flt = RangeFilter.model_validate(payload)
            if flt in self.base.hard_filters or flt in self.hard:
                self.record(element, shown, tier, "hard_filter", None)
            else:
                self.hard.append(flt)
                self.record(element, shown, tier, "hard_filter")

    def shapes(self) -> None:
        mapping = self.cfg.mapping
        seen: list[str] = []
        for obj in self.parse.objects:
            if obj.shape == "other":
                self.drop("shape", "other", "not a catalog shape")
            elif obj.shape not in seen:
                seen.append(obj.shape)
        if not seen:
            return
        tier = self.tier("shape")
        if tier is TrustUse.hard_filter:
            entities = [mapping.shape_entity_prefix + s for s in seen]
            self.entity_filter("shape", ",".join(seen), tier, entities, "")
        elif tier is TrustUse.soft_boost:
            self.add_words("shape", ",".join(seen), tier, [mapping.words.shape[s] for s in seen])
        else:
            self.record("shape", ",".join(seen), tier, "echo")

    def environment(self) -> None:
        mapping = self.cfg.mapping
        for part in self.parse.environment_parts:
            tier = self.tier("environment_part")
            self.entity_filter(
                "environment_part",
                part,
                tier,
                mapping.environment_entities[part],
                mapping.words.environment_part[part],
            )

    def materials(self) -> None:
        seen = list(dict.fromkeys(o.material for o in self.parse.objects if o.material is not None))
        if not seen:
            return
        tier = self.tier("material")
        shown = ",".join(seen)
        if tier is TrustUse.audit_only:
            self.record("material", shown, tier, "echo")
        else:
            self.add_words(
                "material", shown, tier, [self.cfg.mapping.words.material[m] for m in seen]
            )

    def events(self) -> None:
        tokens = tuple(dict.fromkeys(self.parse.visible_events))
        if not tokens:
            return
        shown = ",".join(tokens)
        tier = self.tier("visible_events")
        if tier is TrustUse.audit_only:
            self.record("visible_events", shown, tier, "echo")
        elif self.base.event_query is not None:
            self.record(
                "visible_events",
                shown,
                tier,
                "dropped",
                "event query: the text plan's event query wins over the visible events",
            )
        else:
            self.event = EventQuery(
                tokens=tuple(PhysicsEventType(t) for t in tokens),
                max_gap=self.cfg.mapping.event.max_gap,
                ordered=self.cfg.mapping.event.ordered,
            )
            self.record("visible_events", shown, tier, "event_query")

    # -------------------------------------------------------------- run
    def run(self) -> MediaPlan:
        parse = self.parse
        if parse.robot_model is None:
            pass
        elif parse.robot_model == "other":
            self.drop("robot_model", "other", "not a catalog robot_model")
        else:
            self.scalar("robot_model", parse.robot_model, parse.robot_model)
        if parse.task_type is not None:
            self.scalar("task_type", parse.task_type, parse.task_type)
        self.outcome_and_failure()
        self.shapes()
        self.environment()
        self.materials()
        self.events()
        lexical = self.base.lexical_query
        if self.words:
            lexical = " ".join([*(lexical.split() if lexical else []), *self.words])
        plan = _assemble(
            self.base,
            hard=self.hard,
            boosts=self.boosts,
            lexical=lexical,
            event=self.base.event_query if self.base.event_query is not None else self.event,
        )
        return MediaPlan(
            plan=plan,
            parse=parse,
            parse_status="ok",
            fallback_reason=None,
            decisions=tuple(self.decisions),
            notes=tuple(self.notes),
        )


def plan_from_media_parse(
    parse: MediaQueryParse,
    policy: TrustPolicy | None = None,
    *,
    text: str | None = None,
    image_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None = None,
    usecase: UseCasePreset | None = None,
    router: QueryRouter | None = None,
    config: MediaConfig | None = None,
    profile: RankingProfile | None = None,
) -> MediaPlan:
    """Map ``parse`` to a :class:`~robosearch.schemas.ParsedSearchPlan` (module docstring).

    ``policy=None`` is :meth:`TrustPolicy.fail_closed`: every value is ``audit_only``, so nothing
    becomes a filter, a boost, a word or an event query. ``text`` goes through ``router`` (default:
    the process router) and its plan is the base the parse values are added to.
    ``image_vectors`` fill ``example_video_to_video_*`` vector queries (a zero or non-finite one is
    skipped with a note). ``usecase`` supplies the ranking profile (preset > router > default);
    ``profile``, when given, overrides all of them and changes nothing but the ranking profile
    (every filter, boost, word and event query is as without it).
    """
    cfg = config if config is not None else default_media_config()
    pol = policy if policy is not None else TrustPolicy.fail_closed()
    base = _base_plan(text, image_vectors, usecase, router, cfg, profile)
    return _Mapper(parse, pol, cfg, base).run()


# ----------------------------------------------------------------------------- the service
@dataclass(frozen=True, slots=True, eq=False)
class MediaInput:
    """Exactly one of an image (JPEG, PNG, WebP) or an MP4 clip, as bytes."""

    image: bytes | None = None
    video: bytes | None = None


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """What was decoded: ``sha256`` of the uploaded bytes, the labels, clip times and the pixel
    hashes (``ERFrame.image_sha256``) of the frames that ER receives."""

    kind: MediaKind
    sha256: str
    nbytes: int
    n_frames: int
    frame_labels: tuple[str, ...]
    frame_times_sec: tuple[float, ...]
    frame_sha256s: tuple[str, ...]
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MediaTimings:
    """Milliseconds per stage; ``parse_ms`` is 0 when no ER call was made."""

    decode_ms: float = 0.0
    embed_ms: float = 0.0
    parse_ms: float = 0.0
    search_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class MediaSearchResult:
    response: SearchResponse
    media_plan: MediaPlan
    media: MediaInfo
    timings: MediaTimings


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def fallback_reason_of(exc: BaseException) -> str:
    """The reason class of a failed ER call (never the message: it may name a path or a key)."""
    if isinstance(exc, ApiNotAllowedError):
        return "api_not_allowed"
    if isinstance(exc, BudgetExceededError):
        return "budget_exceeded"
    if isinstance(exc, (StructuredOutputError, ValidationError)):
        return "invalid_parse"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ProviderUnavailableError):
        text = str(exc).lower()
        return "timeout" if ("timed out" in text or "timeout" in text) else "provider_unavailable"
    if isinstance(exc, ProviderError):
        return "provider_error"
    return "parser_error"


class MediaQueryService:
    """Search by an uploaded image or clip (module docstring). Thread-safe: one ER parse is in
    flight at a time (D-11), everything else is per call."""

    def __init__(
        self, config: MediaConfig | None = None, *, decoder: MediaDecoder | None = None
    ) -> None:
        self._cfg = config if config is not None else default_media_config()
        self._decoder: MediaDecoder = (
            decoder
            if decoder is not None
            else FfmpegMediaDecoder(
                timeout_sec=self._cfg.limits.decode_timeout_sec,
                max_side_px=self._cfg.limits.max_side_px,
                max_pixels=self._cfg.limits.max_pixels,
            )
        )
        self._parse_lock = threading.Lock()

    @property
    def config(self) -> MediaConfig:
        return self._cfg

    # -------------------------------------------------------------- validation and decode
    def _validate(self, media: MediaInput) -> tuple[MediaKind, bytes]:
        lim = self._cfg.limits
        if media.image and media.video:
            raise MediaAmbiguousError("send an image or a video, not both")
        if media.image:
            kind: MediaKind = "image"
            data, limit, allowed = media.image, lim.max_image_bytes, ("jpeg", "png", "webp")
        elif media.video:
            kind = "video"
            data, limit, allowed = media.video, lim.max_video_bytes, ("mp4",)
        else:
            raise MediaMissingError("send one image or one MP4 clip")
        if len(data) > limit:
            raise MediaTooLargeError(
                f"the {kind} is {len(data) / 2**20:.1f} MiB; the limit is {limit / 2**20:.0f} MiB"
            )
        if sniff_media_type(data) not in allowed:
            raise MediaUnsupportedTypeError(f"a {kind} must be {'/'.join(allowed)}")
        # the declared size, from the header, before any decode (an unparsable header passes: the
        # decoder's own defences and its undecodable handling take over)
        check_media_dimensions(data, max_side_px=lim.max_side_px, max_pixels=lim.max_pixels)
        return kind, data

    def _decode(
        self, kind: MediaKind, data: bytes
    ) -> tuple[NDArray[np.uint8], tuple[float, ...], tuple[str, ...]]:
        lim = self._cfg.limits
        if kind == "image":
            frame = self._decoder.decode_image(data, long_side_px=lim.long_side_px)
            frames = np.asarray(frame, dtype=np.uint8)[None, ...]
            times: tuple[float, ...] = (0.0,)
        else:
            clip = self._decoder.decode_clip(
                data,
                n_frames=lim.video_frames,
                long_side_px=lim.long_side_px,
                max_duration_sec=lim.max_video_sec,
            )
            frames = np.asarray(clip.frames, dtype=np.uint8)
            times = tuple(float(t) for t in clip.times_sec)
        if frames.ndim != 4 or frames.shape[3] != 3 or frames.shape[0] < 1 or min(frames.shape) < 1:
            raise MediaUndecodableError("the media decoded to an unexpected shape")
        if len(times) != frames.shape[0]:
            raise MediaUndecodableError("the media decoded to an unexpected number of frames")
        labels = tuple(f"F{j:02d}" for j in range(frames.shape[0]))
        return frames, times, labels

    # -------------------------------------------------------------- embedding
    def _embed(
        self, embedder: ImageTextEmbedder, frames: NDArray[np.uint8], camera: MediaCamera
    ) -> dict[QueryVectorKey, NDArray[np.float32]]:
        n = int(frames.shape[0])
        try:
            rows = np.asarray(embedder.embed_images(list(frames)), dtype=np.float32)
        except Exception as exc:
            raise MediaEmbedUnavailableError(
                f"the image-text embedder failed: {type(exc).__name__}"
            ) from exc
        if rows.ndim != 2 or rows.shape[0] != n:
            raise MediaEmbedUnavailableError(
                f"the image-text embedder returned shape {tuple(rows.shape)} for {n} frames"
            )
        if self._cfg.video_pooling == "centre":
            mid = (n - 1) // 2
            pooled = pool_unit_rows(rows[mid : mid + 1])
        else:
            pooled = pool_unit_rows(rows)
        if pooled is None:
            raise MediaEmbedUnavailableError("the media has a degenerate image embedding")
        return {key: pooled for key in _CAMERA_KEYS[camera]}

    # -------------------------------------------------------------- ER
    def _request(self, kind: MediaKind, frames: tuple[ERFrame, ...]) -> ERRequest:
        parse = self._cfg.parse
        return ERRequest(
            prompt=parse.prompt_image if kind == "image" else parse.prompt_video,
            system_instruction=parse.system_instruction,
            max_output_tokens=parse.max_output_tokens,
            thinking_level=parse.thinking_level,
            frames=frames,
        )

    def _parse(
        self, parser: EmbodiedReasoner | None, kind: MediaKind, frames: tuple[ERFrame, ...]
    ) -> tuple[MediaQueryParse | None, str | None]:
        """``(parse, None)`` or ``(None, reason class)``; never raises."""
        if parser is None:
            return None, "no_parser"
        try:
            request = self._request(kind, frames)
            with self._parse_lock:  # one parse in flight at a time (D-11)
                result = parser.reason_json(
                    request,
                    MediaQueryParse,
                    max_retries=self._cfg.parse.max_retries,
                    timeout_sec=self._cfg.parse.timeout_sec,
                )
            value = cast("object", result.value)  # a misbehaving parser may return anything
        except Exception as exc:
            reason = fallback_reason_of(exc)
            _log.warning("media parse unavailable: %s (%s)", reason, type(exc).__name__)
            return None, reason
        if not isinstance(value, MediaQueryParse):
            return None, "invalid_parse"
        sent = {f.label for f in frames} if kind == "video" else set[str]()
        if value.failure_frame is not None and value.failure_frame not in sent:
            _log.warning("media parse refused: a frame label that was not sent")
            return None, "invalid_parse"
        return value, None

    # -------------------------------------------------------------- forced profile
    @staticmethod
    def _resolve_profile(
        profile: RankingProfile | str | None, orchestrator: SearchOrchestrator
    ) -> RankingProfile | None:
        """``None`` stays ``None``; a name must be a registered ranking profile."""
        if profile is None:
            return None
        registered = tuple(orchestrator.profiles.profiles)
        try:
            resolved: RankingProfile | None = RankingProfile(profile)
        except ValueError:
            resolved = None
        if resolved is None or resolved not in registered:
            raise UnknownProfileError(str(profile), [p.value for p in registered])
        return resolved

    # -------------------------------------------------------------- the query
    def search_media(
        self,
        media: MediaInput,
        *,
        text: str | None = None,
        usecase: str | None = None,
        top_k: int | None = None,
        camera: MediaCamera = "third",
        parser: EmbodiedReasoner | None = None,
        image_embedder: ImageTextEmbedder,
        policy: TrustPolicy | None = None,
        orchestrator: SearchOrchestrator,
        router: QueryRouter | None = None,
        manifest: IndexManifest | None = None,
        profile: RankingProfile | str | None = None,
    ) -> MediaSearchResult:
        """Decode, embed, parse (through ``parser`` only), plan and search.

        Order: input checks, the use-case lookup and the manifest check (all free), decode, local
        embedding, THEN the optional paid parse, so an input error never costs a call. Raises
        :class:`MediaInputError` subclasses (422), :class:`MediaEmbedUnavailableError` (503),
        ``UnknownUseCaseError`` (422 ``unknown_usecase``), ``ValueError`` for a bad ``top_k`` or
        ``camera``, :class:`UnknownProfileError` (422 ``unknown_profile``) for a ``profile`` that is
        not a registered ranking profile, ``ManifestMismatchError`` when ``manifest`` is given and
        ``image_embedder`` is not its embedding space; the orchestrator's own errors propagate. A
        failure of the ER leg never raises: it selects :func:`safe_media_plan`.

        ``profile`` (default ``None``: unchanged behaviour) forces the ranking profile of the plan;
        precedence is ``profile`` > preset > router > ``default_profile``. It changes only
        ``ParsedSearchPlan.ranking_profile``: filters, boosts, words, event query, ``top_k`` and the
        preset's shaping are what they would be without it, so it never loosens a hard filter.
        """
        started = time.perf_counter()
        if camera not in _CAMERA_KEYS:
            raise ValueError(f"camera must be one of {sorted(_CAMERA_KEYS)}, got {camera!r}")
        if top_k is not None and not 1 <= top_k <= _MAX_TOP_K:
            raise ValueError(f"top_k must be in [1, {_MAX_TOP_K}], got {top_k}")
        kind, data = self._validate(media)
        forced = self._resolve_profile(profile, orchestrator)
        preset = orchestrator.usecases.get(usecase) if usecase is not None else None
        if manifest is not None:
            check_embedders_match_manifest(manifest, image_embedder=image_embedder)
        effective_top_k = top_k if top_k is not None or preset is None else preset.top_k

        t = time.perf_counter()
        pixels, times, labels = self._decode(kind, data)
        decode_ms = _ms(t)
        t = time.perf_counter()
        vectors = self._embed(image_embedder, pixels, camera)
        embed_ms = _ms(t)

        er_frames = tuple(
            ERFrame(
                image=pixels[j],
                t_sec=times[j],
                camera=self._cfg.parse.camera_label,
                label=labels[j],
            )
            for j in range(pixels.shape[0])
        )
        info = MediaInfo(
            kind=kind,
            sha256=hashlib.sha256(data).hexdigest(),
            nbytes=len(data),
            n_frames=len(er_frames),
            frame_labels=labels,
            frame_times_sec=times,
            frame_sha256s=tuple(f.image_sha256 for f in er_frames),
            width=int(pixels.shape[2]),
            height=int(pixels.shape[1]),
        )
        query_text = text if text is not None and text.strip() else None

        t = time.perf_counter()
        parse, reason = self._parse(parser, kind, er_frames)
        parse_ms = 0.0 if parser is None else _ms(t)
        if parse is None:
            media_plan = safe_media_plan(
                reason=reason or "parser_error",
                text=query_text,
                image_vectors=vectors,
                usecase=preset,
                router=router,
                config=self._cfg,
                profile=forced,
            )
        else:
            media_plan = plan_from_media_parse(
                parse,
                policy,
                text=query_text,
                image_vectors=vectors,
                usecase=preset,
                router=router,
                config=self._cfg,
                profile=forced,
            )

        t = time.perf_counter()
        response = orchestrator.search(
            query_text,
            plan=media_plan.plan,
            top_k=effective_top_k,
            shaping=None if preset is None else preset_shaping(preset),
            usecase=preset,
        )
        search_ms = _ms(t)
        return MediaSearchResult(
            response=response,
            media_plan=media_plan,
            media=info,
            timings=MediaTimings(
                decode_ms=decode_ms,
                embed_ms=embed_ms,
                parse_ms=parse_ms,
                search_ms=search_ms,
                total_ms=_ms(started),
            ),
        )
