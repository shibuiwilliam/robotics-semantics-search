"""Application state and the default wiring of the L6 layer (ADR-0001: L6 wires L4 and L5).

``Services`` bundles what a request needs: the ONE ``SearchOrchestrator`` of the app, the
``IndexBackend`` it queries (for ``/v1/segments`` and ``/v1/health``) and the objects the app owns
and must close at shutdown.

**Reranker injection point (ADR-0001).** ``build_default_services(..., config=ApiConfig(...))``
wires the Phase 3 components in ``api/serving.py`` (the only ``api`` module that imports ``ltr``):
the models the promoted pointers name (ADR-0013 D-7; an ``LTRReranker``, or an ``AbReranker`` over
two for an A/B experiment) with an asynchronous feature log, the DTW hook with a prewarmed episode
cache and the feedback sink (ADR-0013 D-5; also overridable: ``feedback_sink=...``).
``reranker=...`` is the explicit override (the caller owns it;
the LTR wiring is skipped). Without ``config`` (the one-shot ``robosearch search``)
nothing of Phase 3 is wired and the orchestrator keeps its ``IdentityReranker`` (RRF order) and no
DTW. Wiring tests assert the injected types.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

from robosearch.api.config import ApiConfig
from robosearch.api.errors import scrub
from robosearch.api.media_paths import MediaRoots
from robosearch.api.serving import ServingInfo, Wired, build_serving
from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline._embed.integrity import embedding_options_digest
from robosearch.pipeline._index.sidecar import SIDECAR_FILE_NAME, read_embedding_options_digest
from robosearch.providers.base import ImageTextEmbedder, Provider, TextEmbedder, TSEmbedder
from robosearch.providers.factory import build_provider
from robosearch.schemas import (
    SCHEMA_VERSION,
    FeedbackSink,
    IndexManifest,
    ManifestMismatchError,
    feature_spec_hash,
    is_local,
    local_path_from_uri,
    uri_from_local_path,
)
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.ranker import Reranker
from robosearch.settings import ProvidersConfig, Settings, load_providers_config
from robosearch.storage.export import DatasetExporter

__all__ = [
    "INDEX_MANIFEST_FILE",
    "AppState",
    "RemoteLakeError",
    "Services",
    "ServicesFactory",
    "StartupFailure",
    "build_default_services",
    "require_local_lake",
]

INDEX_MANIFEST_FILE: Final[str] = "index_manifest.json"
"""``data/index/<name>/index_manifest.json`` (CLAUDE.md 4.5)."""

_log = logging.getLogger(__name__)


@dataclass(slots=True)
class Services:
    """The query-side objects of one app.

    ``closers`` run in reverse order at shutdown (after ``orchestrator.close()``), each isolated
    so one failure cannot skip the rest. Whether the app closes the bundle at all is decided by
    who built it (see ``create_app``): a factory-built bundle is owned by the app.
    """

    orchestrator: SearchOrchestrator
    backend: IndexBackend
    closers: list[Callable[[], None]] = field(default_factory=lambda: [])
    warnings: list[str] = field(default_factory=lambda: [])
    """Scrubbed, non-fatal facts about the opened index (shown by ``/v1/health``)."""
    serving: ServingInfo = field(default_factory=ServingInfo)
    """The serving wiring facts for ``/v1/health`` (DTW cache, feature logger, skipped models)
    and the feedback sink."""
    image_embedder: ImageTextEmbedder | None = None
    """The image-text embedder the orchestrator was built with (``None``: not known to the
    bundle). The media query embeds an upload with THIS instance (ADR-0023 D-11); the bundle's
    closers own it."""

    @property
    def feedback(self) -> FeedbackSink | None:
        """The sink of the default wiring (``None``: none; see ``serving.feedback_note``)."""
        return self.serving.feedback

    def close(self) -> None:
        steps: list[Callable[[], None]] = [self.orchestrator.close, *reversed(self.closers)]
        for step in steps:
            try:
                step()
            except Exception:
                _log.warning("error while closing the API services", exc_info=True)


ServicesFactory = Callable[[], Services]


@dataclass(frozen=True, slots=True)
class StartupFailure:
    """Why the app runs degraded (no search): a stable ``code`` and a scrubbed ``detail``."""

    code: str
    detail: str

    @classmethod
    def from_exception(cls, exc: BaseException) -> StartupFailure:
        if isinstance(exc, FileNotFoundError):
            return cls(
                "index_unavailable", "no index is available; build one with `robosearch index`"
            )
        if isinstance(exc, ManifestMismatchError):
            return cls("manifest_mismatch", scrub(str(exc)))
        return cls("index_unavailable", scrub(f"{type(exc).__name__}: {exc}"))


@dataclass(slots=True)
class AppState:
    """Mutable per-app state, stored on ``app.state.robosearch``."""

    config: ApiConfig
    settings: Settings
    media: MediaRoots
    services: Services | None = None
    failure: StartupFailure | None = None
    owns_services: bool = False
    factory: ServicesFactory | None = None
    max_query_chars: int = 500
    injected_feedback: FeedbackSink | None = None
    """A caller-owned sink (``create_app(feedback_sink=...)``); it replaces the wired one."""
    exporter: DatasetExporter | None = None
    """The dataset exporter (``None``: export is off; ``export_note`` says why)."""
    export_note: str | None = None
    _impression_errors: int = field(default=0, init=False)
    _unrecorded_searches: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def feedback_sink(self, *, remote: bool) -> FeedbackSink | None:
        """The sink for a request, or ``None`` when nothing may be recorded for it.

        ``remote``: the connection was accepted on a non-loopback address; feedback is then off
        unless the configuration allows it explicitly (ADR-0013 D-12).
        """
        config = self.config.feedback
        if not config.enabled or (remote and not config.allow_non_loopback):
            return None
        if self.injected_feedback is not None:
            return self.injected_feedback
        return None if self.services is None else self.services.feedback

    @property
    def impression_errors(self) -> int:
        """Impressions the API could not hand to the sink since startup."""
        return self._impression_errors

    def count_impression_error(self) -> None:
        with self._lock:
            self._impression_errors += 1

    @property
    def unrecorded_searches(self) -> int:
        """Searches served but deliberately not recorded since startup (a foreign ``Host`` or a
        cross-site request on a loopback connection, ADR-0013 D-12)."""
        return self._unrecorded_searches

    def count_unrecorded_search(self) -> None:
        with self._lock:
            self._unrecorded_searches += 1


def _embedder_task_provider(providers: ProvidersConfig, settings: Settings, task: str) -> Provider:
    return build_provider(task, providers.get(task), device=settings.device)


_REBUILD_HINT: Final[str] = "re-run `robosearch index --rebuild` to re-embed the index"


def _expected_manifest(stored: IndexManifest) -> IndexManifest:
    """The manifest the RUNNING code expects: its schema version and ``FEATURE_SPEC`` hash.

    The per-field provider ``model@revision``, dims and dtype are taken from the stored manifest
    here (the query-side embedders are checked against them by the orchestrator), so the backend
    factory's ``assert_compatible`` refuses an index written by other code (invariant 12).
    """
    return stored.model_copy(
        update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
    )


def _check_embedding_options(index_path: Path, providers: ProvidersConfig) -> list[str]:
    """Compare the index's recorded embedding-options digest with the query side's own.

    Mismatch raises ``ManifestMismatchError`` (prefixes / pooling / max length change the vectors
    without changing ``model@revision`` or dims). An absent sidecar (an index that predates it) is
    accepted; the returned list holds the warning to surface.
    """
    recorded = read_embedding_options_digest(index_path)
    if recorded is None:
        warning = (
            f"the index has no {SIDECAR_FILE_NAME}: its embedding options cannot be verified "
            "(built before the sidecar existed); `robosearch index --rebuild` records them"
        )
        _log.warning(warning)
        return [warning]
    if recorded != embedding_options_digest(providers):
        raise ManifestMismatchError(
            [
                "the embedding-affecting provider options (prefixes, pooling, max length) differ "
                f"from those the index was built with; {_REBUILD_HINT}"
            ]
        )
    return []


def build_default_services(
    settings: Settings,
    *,
    index_name: str = "default",
    reranker: Reranker | None = None,
    config: ApiConfig | None = None,
    feedback_sink: FeedbackSink | None = None,
    image_embedder: ImageTextEmbedder | None = None,
) -> Services:
    """Open ``<index_dir>/<index_name>`` and wire the orchestrator (local backend, no network).

    ``image_embedder`` replaces the image-text embedder of the providers config (``video_embed``);
    the caller owns it (it is not closed with the bundle). The media evaluation passes a cache
    reader so that the process holding the index never loads a model.

    Refuses (``ManifestMismatchError``) an index that was written by other code or with other
    embedding options: the backend factory verifies the stored ``schema_version`` and
    ``feature_spec_hash`` against the RUNNING code (``_expected_manifest``), the embedding-options
    digest in ``index_build.json`` is compared with the one of the current providers config (absent
    sidecar: accepted with a warning), and the orchestrator refuses query-side embedders whose
    model, revision or dims differ from the manifest (invariant 12). ``reranker=None`` keeps the
    orchestrator's ``IdentityReranker``. ``config`` switches the Phase 3 wiring on (see the module
    docstring and ``api/serving.py``): DTW + prewarm, the promoted model of each profile and the
    feature log; an explicit ``reranker`` suppresses the LTR part. It also opens the feedback sink
    (``config.feedback``), or uses ``feedback_sink``; without ``config`` there is none. Raises
    ``FileNotFoundError`` when the index does not exist.
    """
    index_path = settings.index_dir / index_name
    manifest_file = index_path / INDEX_MANIFEST_FILE
    if not manifest_file.is_file():
        raise FileNotFoundError(f"no index named {index_name!r}")
    stored = IndexManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    providers = load_providers_config(settings.providers_config_path)
    warnings = _check_embedding_options(index_path, providers)  # before the writer lock is taken
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(index_path), _expected_manifest(stored)
    )
    closers: list[Callable[[], None]] = [backend.close]
    wired: Wired | None = None
    try:
        text = cast(TextEmbedder, _embedder_task_provider(providers, settings, "text_embed"))
        closers.append(text.close)
        if image_embedder is not None:
            image = image_embedder
        else:
            image = cast(
                ImageTextEmbedder, _embedder_task_provider(providers, settings, "video_embed")
            )
            closers.append(image.close)
        ts = cast(TSEmbedder, _embedder_task_provider(providers, settings, "ts_embed"))
        closers.append(ts.close)
        wired = (
            build_serving(settings, backend, config, reranker=reranker, feedback_sink=feedback_sink)
            if config is not None
            else None
        )
        if wired is not None:
            ship = wired.info.ship
            if ship is not None and not ship.available:  # fail safe (ADR-0012 D-8.2): say so
                warnings.append(f"ship config unavailable, no LTR model is served: {ship.error}")
            # reverse order at shutdown: reranker.close -> logger.close -> DTW stop + cache clear
            closers.extend(wired.closers)
        orchestrator = SearchOrchestrator(
            backend,
            text_embedder=text,
            image_embedder=image,
            ts_embedder=ts,
            reranker=reranker if wired is None else wired.reranker,
            dtw=None if wired is None else wired.dtw,
        )
    except BaseException:
        for closer in reversed(closers):
            try:
                closer()
            except Exception:
                _log.warning("error while releasing a half-built service", exc_info=True)
        raise
    return Services(
        orchestrator,
        backend,
        closers,
        warnings,
        ServingInfo() if wired is None else wired.info,
        image,
    )


class RemoteLakeError(ValueError):
    """The active data lake is not on the local filesystem, which this API needs (ADR-0015). The
    message names no URI."""


def require_local_lake(settings: Settings) -> Path:
    """The directory of the ACTIVE lake (``Settings.lake_root_uri``).

    Raises :class:`RemoteLakeError` for a remote lake: media streaming and dataset export read
    local files, and serving the unused ``<data_dir>/lake`` instead would silently answer from
    other data.
    """
    uri = settings.lake_root_uri
    if not is_local(uri):
        raise RemoteLakeError(
            "the API needs a local data lake: ROBOSEARCH_LAKE_URI names a remote lake, and media "
            "streaming and dataset export read local files only (ADR-0015); unset it or point it "
            "at a file:// lake"
        )
    return local_path_from_uri(uri)


def default_media_roots(settings: Settings) -> list[Path]:
    """Lake roots the media routes and the export may read: the active lake and, if set, the
    shared lake. Raises :class:`RemoteLakeError` for a remote active lake."""
    roots = [require_local_lake(settings)]
    if settings.shared_data_dir is not None:
        roots.append(settings.shared_data_dir / "lake")
    return roots


def as_paths(roots: Sequence[Path | str]) -> list[Path]:
    return [Path(r) for r in roots]
