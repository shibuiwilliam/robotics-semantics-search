"""Tunable limits of the L6 API (CLAUDE.md 9.3, invariant 14): config, not constants.

Everything here has a safe default; ``create_app(config=ApiConfig(...))`` overrides it. The bounds
are validated once at construction so a typo cannot silently disable a guard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

__all__ = [
    "DEFAULT_CAMERAS",
    "DEFAULT_HOST",
    "MAX_TOP_K",
    "ApiConfig",
    "DtwServingConfig",
    "ExampleApiConfig",
    "ExportServingConfig",
    "FeedbackServingConfig",
    "LtrServingConfig",
    "MediaSearchApiConfig",
    "ShipLike",
]

DEFAULT_HOST: Final[str] = "127.0.0.1"
"""Where the server should bind. ``create_app`` binds nothing itself (uvicorn is started by the
``robosearch serve`` command); exposing the API on ``0.0.0.0`` is an explicit user decision."""

MAX_TOP_K: Final[int] = 200
"""Hard ceiling of ``top_k`` (the default ``K`` of the recall legs); ``ApiConfig.max_top_k`` can
only lower it."""

DEFAULT_CAMERAS: Final[tuple[str, ...]] = ("wrist_cam", "third_person_cam")
"""Cameras whose video may be streamed (the ``SimConfig`` default camera names)."""


class ShipLike(Protocol):
    """What serving needs of the ship config of ADR-0012 (``ltr.ship.ShipConfig`` satisfies it).

    Declared here so this module stays free of ``robosearch.ltr`` imports (only ``serving.py``
    may import L5); ``LtrServingConfig.ship_config`` accepts any object of this shape in tests.
    """

    @property
    def shipped(self) -> frozenset[str]: ...

    @property
    def fallback(self) -> frozenset[str]: ...

    def is_fallback(self, profile: str) -> bool: ...

    def fallback_reason(self, profile: str) -> str | None: ...


@dataclass(frozen=True, slots=True)
class LtrServingConfig:
    """Whether and how the L5 ``LTRReranker`` is wired into the default services (Phase 3).

    ``enabled=None`` (auto) wires it only when at least one exported model directory or one
    promoted pointer exists under ``models_dir``; ``True`` wires it always (without a model it
    serves the RRF order and still collects the feature log: the data-collection mode); ``False``
    keeps the orchestrator's ``IdentityReranker``. ``log=False`` serves without writing the feature
    log. ``models_dir`` ``None`` is ``Settings.models_dir`` (``<data_dir>/models``).

    What is served is what ``<models_dir>/<profile>/PROMOTED.json`` names (ADR-0013 D-7), never the
    latest export. Under ``configs/ltr/ship.yaml`` (ADR-0012 D-8) a bootstrap model is served only
    for ``shipped_model_profiles``; an ``rrf_fallback`` profile needs fresh promotion-gate evidence
    and otherwise serves the RRF order (keeping its feature log), and a missing or invalid ship
    config serves NO model (fail safe). ``ship_config`` (an already validated config) or
    ``ship_config_path`` (another file) override the repository's ``configs/ltr/ship.yaml``; they
    exist for tests.
    """

    enabled: bool | None = None
    log: bool = True
    models_dir: Path | None = None
    ship_config: ShipLike | None = None
    ship_config_path: Path | None = None


@dataclass(frozen=True, slots=True)
class DtwServingConfig:
    """The exact Subsequence DTW hook of the default services and its startup cache prewarm.

    ``prewarm`` loads the ``canonical_50hz`` arrays of the opened index's episodes into the DTW
    cache in a background thread (decision D-026). Startup waits for it at most
    ``prewarm_wait_sec`` and then serves with whatever is cached by then (the thread goes on);
    ``prewarm_max_episodes`` bounds the work. ``workers=None`` is ``Settings.workers``.
    """

    enabled: bool = True
    prewarm: bool = True
    prewarm_wait_sec: float = 30.0
    prewarm_max_episodes: int = 50_000
    workers: int | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.prewarm_wait_sec) and self.prewarm_wait_sec >= 0.0):
            raise ValueError(f"prewarm_wait_sec must be >= 0, got {self.prewarm_wait_sec}")
        if self.prewarm_max_episodes < 1:
            raise ValueError(f"prewarm_max_episodes must be >= 1, got {self.prewarm_max_episodes}")
        if self.workers is not None and self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")


@dataclass(frozen=True, slots=True)
class FeedbackServingConfig:
    """Whether impressions and ``/v1/feedback`` events are recorded (ADR-0013 D-3, D-5, D-12).

    ``enabled=False`` switches feedback off entirely: no sink is built or used (an injected one
    included), searches record no impression and ``/v1/feedback`` answers 503.

    The app binds nothing itself, so "off on a non-loopback bind" is enforced twice:
    ``robosearch serve`` disables feedback for a non-loopback ``--host`` unless ``--feedback`` is
    given, and every request whose connection was accepted on a non-loopback IP address (e.g.
    ``uvicorn --host`` used directly) is served without feedback unless ``allow_non_loopback`` is
    true. Write routes still require a loopback ``Host`` header (``api/guards.py``); that check is
    NOT access control (a non-browser client can send any ``Host``).
    """

    enabled: bool = True
    allow_non_loopback: bool = False


@dataclass(frozen=True, slots=True)
class ExportServingConfig:
    """Whether ``/v1/export`` writes dataset archives (``storage.export``).

    The caps, the export directory name and the frame rate come from ``configs/api/export.yaml``
    (``config_path`` overrides the file; it exists for tests). A missing or invalid file switches
    the export off (503 ``export_unavailable``). Like feedback (ADR-0013 D-12), export is off for
    connections accepted on a non-loopback address unless ``allow_non_loopback`` is true: it writes
    to this machine's disk and the loopback ``Host`` guard is not access control.
    """

    enabled: bool = True
    allow_non_loopback: bool = False
    config_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ExampleApiConfig:
    """Bounds of ``POST /v1/search/example`` checked BEFORE a clip is base64-decoded.

    ``max_clip_bytes`` is the decoded size of the raw uint8 clip (the orchestrator's own
    ``query_by_example`` limits apply on top; the stricter one wins). Its base64 form must also fit
    ``ApiConfig.max_body_bytes`` (413 otherwise), so the effective cap is the smaller of the two.
    """

    max_clip_bytes: int = 6 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.max_clip_bytes < 1:
            raise ValueError(f"max_clip_bytes must be >= 1, got {self.max_clip_bytes}")


@dataclass(frozen=True, slots=True)
class MediaSearchApiConfig:
    """``POST /v1/search/media``: the upload route of the media query (ADR-0023 D-11, P7-D2).

    ``max_body_bytes`` is the request-body limit of THIS path only (the other routes keep
    ``ApiConfig.max_body_bytes``); ``None`` derives it from the media limits of
    ``configs/search/media_query.yaml`` (twice the larger of the two file limits plus 1 MiB of
    multipart overhead), so an over-limit file is answered with the typed 422 ``media_too_large``
    and only a request far beyond it with the generic 413. ``trust_policy_path`` overrides
    ``configs/pipeline/er/trust_policy.yaml`` and ``media_config_path`` the media-query
    configuration (both exist for tests); a missing or invalid trust policy is the fail-closed
    policy (every parse value is echoed only). Like feedback and export, the route is off for
    connections accepted on a non-loopback address unless ``allow_non_loopback`` is true: a request
    may cause a paid ER call and sends the media to Google.
    """

    enabled: bool = True
    allow_non_loopback: bool = False
    max_body_bytes: int | None = None
    trust_policy_path: Path | None = None
    media_config_path: Path | None = None

    def __post_init__(self) -> None:
        if self.max_body_bytes is not None and self.max_body_bytes < 1:
            raise ValueError(f"max_body_bytes must be >= 1, got {self.max_body_bytes}")


@dataclass(frozen=True, slots=True)
class ApiConfig:
    """Limits of one API instance.

    ``max_query_chars=None`` reuses the query router's own cap (``configs/search/router.yaml``
    ``limits.max_chars``). ``telemetry_max_rows`` bounds the rows of ONE time axis of a telemetry
    slice (500 Hz or 50 Hz) and ``telemetry_max_values`` the total number of scalars returned.
    ``cors_allow_origins`` is empty = CORS is off (no CORS middleware is installed).

    A user-supplied ``plan`` is capped like the other inputs: ``max_filters`` counts the plan's
    hard filters together with the body's, ``max_soft_boosts`` / ``max_event_tokens`` /
    ``max_event_gap`` bound the boosts and the event phrase, ``max_filter_values`` the members of
    an ``in`` filter, ``max_vector_dims`` an explicit query vector (the index dims are checked by
    the orchestrator). Text in a plan (lexical query, ``embed_text``, string filter values) is
    limited to ``max_query_chars`` (the router's cap by default).
    """

    max_body_bytes: int = 8 * 1024 * 1024
    max_top_k: int = MAX_TOP_K
    max_query_chars: int | None = None
    max_waveform_rows: int = 12_000
    max_filters: int = 64
    max_soft_boosts: int = 32
    max_event_tokens: int = 16
    max_event_gap: int = 64
    max_filter_values: int = 256
    max_vector_dims: int = 8192
    telemetry_max_rows: int = 5_000
    telemetry_max_values: int = 1_000_000
    stream_chunk_bytes: int = 256 * 1024
    cameras: tuple[str, ...] = DEFAULT_CAMERAS
    cors_allow_origins: tuple[str, ...] = field(default_factory=tuple)
    ltr: LtrServingConfig = field(default_factory=LtrServingConfig)
    dtw: DtwServingConfig = field(default_factory=DtwServingConfig)
    feedback: FeedbackServingConfig = field(default_factory=FeedbackServingConfig)
    example: ExampleApiConfig = field(default_factory=ExampleApiConfig)
    export: ExportServingConfig = field(default_factory=ExportServingConfig)
    media: MediaSearchApiConfig = field(default_factory=MediaSearchApiConfig)

    def __post_init__(self) -> None:
        if not 1 <= self.max_top_k <= MAX_TOP_K:
            raise ValueError(f"max_top_k must be in [1, {MAX_TOP_K}], got {self.max_top_k}")
        for name in (
            "max_body_bytes",
            "max_waveform_rows",
            "max_filters",
            "max_soft_boosts",
            "max_event_tokens",
            "max_event_gap",
            "max_filter_values",
            "max_vector_dims",
            "telemetry_max_rows",
            "telemetry_max_values",
            "stream_chunk_bytes",
        ):
            value: int = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.max_query_chars is not None and self.max_query_chars < 1:
            raise ValueError(f"max_query_chars must be >= 1, got {self.max_query_chars}")
        if not self.cameras:
            raise ValueError("cameras must not be empty")
        if "*" in self.cors_allow_origins:
            raise ValueError("cors_allow_origins must list explicit origins, not '*'")
