"""Media query wiring of the L6 layer (ADR-0023 D-11 and Addendum 2026-12-19; task P7-D2).

L4 (``search/media_query.py``) does the work: limits, decode, local SigLIP2 embedding, the ER
parse through an INJECTED reasoner, the deterministic plan and the search. This module is the L6
side of it, shared by ``POST /v1/search/media`` (``routes_media_search.py``) and
``robosearch search --media`` (``cli.py``):

* :class:`MediaSearch` owns ONE :class:`~robosearch.search.media_query.MediaQueryService` per app
  or process, the ER parser and the trust policy, all built lazily (nothing loads at import time or
  at app creation, invariant 10); it embeds with the image-text embedder the orchestrator was built
  with (``Services.image_embedder``) and checks it against the index manifest;
* :func:`build_media_parser` builds the ``media_query`` reasoner from the providers config: the
  mock tier through the provider factory, the ``api`` tier ONLY through the budgeted
  :class:`~robosearch.providers.api_guard.ApiGuard` (``ROBOSEARCH_ALLOW_API=1`` / ``--allow-api``,
  rail 1; without it the call raises ``ApiNotAllowedError`` and the answer is the documented safe
  plan, ``fallback_reason`` ``api_not_allowed``), no row means no ER call (``no_parser``);
* :func:`load_trust_policy` reads ``configs/pipeline/er/trust_policy.yaml``; a missing, invalid or
  other-model file is ``None``, which the planner treats as fail-closed (every parsed value is
  echoed only);
* :class:`MediaSearchInfo` is the parsed-plan summary of the response (and of the CLI output).

Privacy (D-11): the upload is held in memory only here; neither pixels nor embeddings are stored.
The search runs under ``recording(False)`` (no query log, whose record would hold the embedded query
vectors, and no impression), nothing here logs bytes, names or paths, and the response never echoes
a query vector. The media leaves the machine only inside ER frames, only when the ``api`` tier is
allowed.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from robosearch.api.config import MediaSearchApiConfig
from robosearch.api.errors import ApiError, scrub
from robosearch.api.recording import recording
from robosearch.index.base import IndexBackend
from robosearch.providers.api_guard import ApiGuard
from robosearch.providers.base import EmbodiedReasoner, ImageTextEmbedder
from robosearch.providers.factory import build_provider
from robosearch.providers.gemini_robotics import build_gemini_robotics
from robosearch.schemas import MediaQueryParse, RankingProfile, TrustPolicy
from robosearch.search.media_query import (
    MediaCamera,
    MediaConfig,
    MediaDecision,
    MediaEmbedUnavailableError,
    MediaInput,
    MediaInputError,
    MediaMissingError,
    MediaQueryError,
    MediaQueryService,
    MediaSearchResult,
    MediaTooLargeError,
    MediaUnsupportedTypeError,
    load_media_config,
    sniff_media_type,
)
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.settings import ProvidersConfig, Settings, Tier

__all__ = [
    "MEDIA_PRIVACY_NOTICE",
    "MEDIA_SEARCH_PATH",
    "MediaDecisionBody",
    "MediaFileInfo",
    "MediaParseBody",
    "MediaSearch",
    "MediaSearchInfo",
    "MediaSearchWiring",
    "build_media_parser",
    "default_trust_policy_path",
    "describe_media_search",
    "format_media_summary",
    "load_trust_policy",
    "media_api_error",
    "read_media_file",
]

_log = logging.getLogger(__name__)

MEDIA_SEARCH_PATH: Final[str] = "/v1/search/media"

MEDIA_PRIVACY_NOTICE: Final[str] = (
    "People in uploaded images or videos need notice and consent under the Gemini API terms. "
    "When the API tier is allowed, the frames of the upload are sent to Google to be read; "
    "otherwise nothing leaves this machine. The upload is not stored."
)
"""The notice the UI shows next to the upload control (ADR-0023 D-11, privacy and governance)."""

_BODY_OVERHEAD_BYTES: Final[int] = 1024 * 1024
_SNIFF_BYTES: Final[int] = 16
_MAX_NOTE_CHARS: Final[int] = 300


# ----------------------------------------------------------------------------- response models
class _Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MediaFileInfo(_Wire):
    """What was decoded from the upload (no pixels): the kind, the sha256 of the uploaded bytes,
    the size, the frames ER read (labels and their clip times) and their size."""

    kind: Literal["image", "video"]
    nbytes: int
    sha256: str
    n_frames: int
    width: int
    height: int
    frame_labels: tuple[str, ...]
    frame_times_sec: tuple[FiniteFloat, ...]


class MediaDecisionBody(_Wire):
    """What happened to one parsed value: the capability, the effective trust tier and the plan
    element it became (``hard_filter``, ``soft_boost``, ``lexical``, ``event_query``, ``echo`` or
    ``dropped``)."""

    element: str
    value: str
    capability: str
    tier: str
    route: str
    note: str | None = None


class MediaParseBody(_Wire):
    """The parsed-plan summary: whether ER's reading was used and which fallback was.

    ``fallback`` is ``none`` when the parse was mapped and ``safe_plan`` when it was not (the plan
    is then the visual legs plus the text, ``fallback_reason`` names the class: ``api_not_allowed``,
    ``no_parser``, ``budget_exceeded``, ``invalid_parse``, ``timeout``, ``provider_unavailable``,
    ``provider_error``, ``parser_error``). ``failure_time_sec`` is the display time of ER's
    ``failure_frame`` label in the clip; the label is the answer, the seconds are only shown.
    """

    status: Literal["ok", "unavailable"]
    fallback: Literal["none", "safe_plan"]
    fallback_reason: str | None
    parse: MediaQueryParse | None
    failure_time_sec: FiniteFloat | None
    decisions: tuple[MediaDecisionBody, ...]
    notes: tuple[str, ...]


class MediaSearchInfo(_Wire):
    """The ``media`` block of ``POST /v1/search/media`` and of ``search --media --json``.

    ``recorded`` is always false: a media search writes no query log and no impression, because
    the log would hold the embedding of the upload (D-11).
    """

    media: MediaFileInfo
    parse: MediaParseBody
    timings_ms: dict[str, FiniteFloat] = Field(default_factory=lambda: {})
    recorded: bool = False


def _decision(d: MediaDecision) -> MediaDecisionBody:
    return MediaDecisionBody(
        element=d.element,
        value=d.value,
        capability=d.capability,
        tier=d.tier,
        route=d.route,
        note=None if d.note is None else scrub(d.note, limit=_MAX_NOTE_CHARS),
    )


def describe_media_search(result: MediaSearchResult) -> MediaSearchInfo:
    """The wire summary of a finished media search (no pixels, no embeddings)."""
    plan, media, timings = result.media_plan, result.media, result.timings
    failure_time: float | None = None
    if plan.parse is not None and plan.parse.failure_frame in media.frame_labels:
        failure_time = media.frame_times_sec[media.frame_labels.index(plan.parse.failure_frame)]
    return MediaSearchInfo(
        media=MediaFileInfo(
            kind=media.kind,
            nbytes=media.nbytes,
            sha256=media.sha256,
            n_frames=media.n_frames,
            width=media.width,
            height=media.height,
            frame_labels=media.frame_labels,
            frame_times_sec=media.frame_times_sec,
        ),
        parse=MediaParseBody(
            status=plan.parse_status,
            fallback="none" if plan.parse_status == "ok" else "safe_plan",
            fallback_reason=plan.fallback_reason,
            parse=plan.parse,
            failure_time_sec=failure_time,
            decisions=tuple(_decision(d) for d in plan.decisions),
            notes=tuple(scrub(n, limit=_MAX_NOTE_CHARS) for n in plan.notes),
        ),
        timings_ms={
            "decode": timings.decode_ms,
            "embed": timings.embed_ms,
            "parse": timings.parse_ms,
            "search": timings.search_ms,
            "total": timings.total_ms,
        },
    )


def format_media_summary(info: MediaSearchInfo) -> list[str]:
    """The summary as text lines (the CLI prints them; no media, no embeddings)."""
    media, parse = info.media, info.parse
    lines = [
        f"media: {media.kind} {media.nbytes} bytes sha256={media.sha256[:12]} "
        f"frames={media.n_frames} {media.width}x{media.height}",
    ]
    if parse.status == "ok":
        lines.append("parse: ok (no fallback)")
        if parse.parse is not None:
            p = parse.parse
            shown = {
                "robot_model": p.robot_model,
                "task_type": p.task_type,
                "outcome": p.outcome,
                "failure_kind": p.failure_kind,
                "objects": ",".join(f"{o.shape}" for o in p.objects) or None,
                "environment_parts": ",".join(p.environment_parts) or None,
                "visible_events": ",".join(p.visible_events) or None,
                "confidence": f"{p.confidence:.2f}",
            }
            lines.append("  " + " ".join(f"{k}={v}" for k, v in shown.items() if v is not None))
            if parse.failure_time_sec is not None:
                lines.append(
                    f"  failure at {p.failure_frame} (clip time {parse.failure_time_sec:.2f} s)"
                )
    else:
        lines.append(f"parse: unavailable, fallback=safe_plan reason={parse.fallback_reason}")
    for d in parse.decisions:
        suffix = "" if d.note is None else f" ({d.note})"
        lines.append(f"  {d.element}={d.value}: {d.tier} -> {d.route}{suffix}")
    return lines


# ----------------------------------------------------------------------------- trust policy
def default_trust_policy_path() -> Path:
    """``configs/pipeline/er/trust_policy.yaml`` of the repository (the file may be absent)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "configs" / "pipeline").is_dir():
            return parent / "configs" / "pipeline" / "er" / "trust_policy.yaml"
    return Path("configs") / "pipeline" / "er" / "trust_policy.yaml"


def load_trust_policy(path: Path | None = None, *, model: str | None = None) -> TrustPolicy | None:
    """The trust policy file, or ``None`` (the planner then fails closed: audit only).

    ``None`` for a missing file (the state until the ER bench has produced one), an unreadable or
    invalid file (logged by class only) and, when ``model`` is given, a policy that was measured on
    another ER model (the ER rule of CLAUDE.md 9.2: new outputs need a re-measured policy).
    """
    target = path if path is not None else default_trust_policy_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except FileNotFoundError:
        return None
    except (OSError, yaml.YAMLError) as exc:
        _log.warning("the trust policy cannot be read: %s", type(exc).__name__)
        return None
    try:
        policy = TrustPolicy.model_validate(raw)
    except ValidationError:
        _log.warning("the trust policy is invalid; every parsed value is audit-only")
        return None
    if model is not None and policy.model != model:
        _log.warning("the trust policy was measured on another ER model; audit-only")
        return None
    return policy


# ----------------------------------------------------------------------------- parser
def build_media_parser(
    settings: Settings, providers: ProvidersConfig | None = None
) -> EmbodiedReasoner | None:
    """The ER parser of the ``media_query`` task, or ``None`` when no row is configured.

    ``mock``: the deterministic mock reasoner of the provider factory. ``api``: the Gemini
    Robotics provider over a budgeted, cached :class:`ApiGuard`; building it needs no key and no
    network (the SDK and the key are touched only when a paid request is about to be sent, and
    the guard refuses that unless the API tier is allowed). Never loads a local model.
    """
    conf = providers if providers is not None else settings.load_providers()
    row = conf.media_query
    if row is None:
        return None
    if row.tier is Tier.MOCK:
        return cast(EmbodiedReasoner, build_provider("media_query", row, device=settings.device))
    if row.tier is Tier.API:
        return build_gemini_robotics("media_query", row, ApiGuard(settings, conf), settings)
    return None


# ----------------------------------------------------------------------------- runtime
@dataclass(frozen=True, slots=True)
class MediaSearchWiring:
    """Overrides of the lazily built parts (tests; nothing here is required).

    ``service`` replaces the :class:`MediaQueryService`, ``parser_factory`` the ER parser
    (``lambda: None`` is "no parser": the safe plan), ``policy`` the trust policy file and
    ``image_embedder`` the embedder of the services bundle. The caller owns what it passes in.
    """

    service: MediaQueryService | None = None
    parser_factory: Callable[[], EmbodiedReasoner | None] | None = None
    policy: TrustPolicy | None = None
    image_embedder: ImageTextEmbedder | None = None


class MediaSearch:
    """One media-query runtime per app or process (module docstring). Thread-safe."""

    def __init__(
        self,
        settings: Settings,
        config: MediaSearchApiConfig | None = None,
        wiring: MediaSearchWiring | None = None,
    ) -> None:
        self._settings = settings
        self._config = config if config is not None else MediaSearchApiConfig()
        self._wiring = wiring if wiring is not None else MediaSearchWiring()
        self._lock = threading.Lock()
        self._service: MediaQueryService | None = self._wiring.service
        self._parser_built = False
        self._parser: EmbodiedReasoner | None = None
        self._owned_parser = False
        self._policy_built = False
        self._policy: TrustPolicy | None = None

    @property
    def config(self) -> MediaSearchApiConfig:
        return self._config

    def service(self) -> MediaQueryService:
        """The one service of this runtime (built on first use; raises when the media-query
        configuration cannot be loaded)."""
        with self._lock:
            if self._service is None:
                path = self._config.media_config_path
                self._service = MediaQueryService(load_media_config(path))
            return self._service

    def media_config(self) -> MediaConfig:
        return self.service().config

    def body_limit(self) -> int | None:
        """The request-body limit of the upload path: the configured one, else twice the larger
        file limit plus 1 MiB; ``None`` when the media configuration cannot be loaded (the route
        then answers 503, and the default body limit stays)."""
        if self._config.max_body_bytes is not None:
            return self._config.max_body_bytes
        try:
            lim = self.media_config().limits
        except (OSError, ValueError):
            return None
        return 2 * max(lim.max_image_bytes, lim.max_video_bytes) + _BODY_OVERHEAD_BYTES

    def _get_parser(self) -> EmbodiedReasoner | None:
        with self._lock:
            if not self._parser_built:
                self._parser_built = True
                factory = self._wiring.parser_factory
                try:
                    if factory is not None:
                        self._parser = factory()
                    else:
                        self._parser = build_media_parser(self._settings)
                        self._owned_parser = self._parser is not None
                except Exception as exc:  # a broken ER row must not break the safe plan
                    _log.warning("the media parser cannot be built: %s", type(exc).__name__)
                    self._parser = None
            return self._parser

    def _get_policy(self) -> TrustPolicy | None:
        with self._lock:
            if not self._policy_built:
                self._policy_built = True
                if self._wiring.policy is not None:
                    self._policy = self._wiring.policy
                else:
                    self._policy = load_trust_policy(
                        self._config.trust_policy_path, model=self._api_model()
                    )
            return self._policy

    def _api_model(self) -> str | None:
        """The configured ER model id when the row is an ``api`` row (the policy must match)."""
        try:
            row = self._settings.load_providers().media_query
        except Exception:
            return None
        return row.model if row is not None and row.tier is Tier.API else None

    def search(
        self,
        media: MediaInput,
        *,
        orchestrator: SearchOrchestrator,
        backend: IndexBackend,
        image_embedder: ImageTextEmbedder | None,
        text: str | None = None,
        usecase: str | None = None,
        top_k: int | None = None,
        camera: MediaCamera = "third",
        profile: RankingProfile | str | None = None,
    ) -> MediaSearchResult:
        """Run one media query. Raises the typed errors of ``MediaQueryService.search_media``
        (:class:`MediaInputError` including ``UnknownProfileError``,
        :class:`MediaEmbedUnavailableError`, ``UnknownUseCaseError``, ``ManifestMismatchError``,
        the orchestrator's errors); an ER failure never raises.

        ``profile`` forces the ranking profile (precedence: forced profile > preset > router >
        default); an unknown name raises before any decode, embedding or ER call.

        Nothing is recorded: not the query log (it would hold the embedded upload) and not an
        impression.
        """
        embedder = self._wiring.image_embedder or image_embedder
        if embedder is None:
            raise MediaEmbedUnavailableError("no image-text embedder is wired for the media query")
        service = self.service()
        parser = self._get_parser()
        policy = self._get_policy()
        with recording(False):
            return service.search_media(
                media,
                text=text,
                usecase=usecase,
                top_k=top_k,
                camera=camera,
                profile=profile,
                parser=parser,
                image_embedder=embedder,
                policy=policy,
                orchestrator=orchestrator,
                manifest=backend.manifest(),
            )

    def close(self) -> None:
        """Close the parser this runtime built itself (an injected one belongs to its caller)."""
        with self._lock:
            parser, owned = self._parser, self._owned_parser
            self._parser, self._owned_parser = None, False
        if parser is not None and owned:
            try:
                parser.close()
            except Exception:
                _log.warning("error while closing the media parser", exc_info=True)


# ----------------------------------------------------------------------------- errors, files
def media_api_error(exc: MediaQueryError) -> ApiError:
    """The typed API error of a media failure: 422 for the upload itself (``code`` as in D-11),
    503 ``media_embed_unavailable`` when the local embedder cannot embed it."""
    if isinstance(exc, MediaInputError):
        return ApiError(422, exc.code, scrub(str(exc)))
    return ApiError(503, exc.code, scrub(str(exc)))


def read_media_file(path: Path, config: MediaConfig) -> MediaInput:
    """The file at ``path`` as a :class:`MediaInput` (the CLI's reader): an MP4 is a video, JPEG,
    PNG and WebP are images; anything else is :class:`MediaUnsupportedTypeError` and an empty file
    :class:`MediaMissingError` (the service's own checks, run here so that the CLI answers before
    it opens the index).

    The size limit is enforced BEFORE the whole file is read: at most ``limit + 1`` bytes are
    read, so a huge file raises :class:`MediaTooLargeError` without being loaded. ``OSError``
    propagates (missing, unreadable, a directory).
    """
    lim = config.limits
    with path.open("rb") as handle:
        head = handle.read(_SNIFF_BYTES)
        is_video = sniff_media_type(head) == "mp4"
        limit = lim.max_video_bytes if is_video else lim.max_image_bytes
        data = head + handle.read(limit + 1 - len(head))
    kind = "video" if is_video else "image"
    if not data:
        raise MediaMissingError("the file is empty")
    if len(data) > limit:
        raise MediaTooLargeError(f"the {kind} is larger than the limit of {limit / 2**20:.0f} MiB")
    if not is_video and sniff_media_type(data) not in ("jpeg", "png", "webp"):
        raise MediaUnsupportedTypeError("an image must be jpeg/png/webp, a video an mp4")
    return MediaInput(video=data) if is_video else MediaInput(image=data)
