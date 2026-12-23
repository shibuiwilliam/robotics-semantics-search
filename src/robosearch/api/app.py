"""FastAPI application factory (L6; CLAUDE.md 3.1, 3.2, 9.3; ADR-0001).

``create_app`` wires the query side: ONE ``SearchOrchestrator`` per app (created at startup and
closed at shutdown), the typed JSON error handlers, the body-size limit and the routes::

    POST /v1/search                         POST /v1/search/example   (segment / waveform / clip)
    POST /v1/search/media                   (multipart image or MP4; routes_media_search.py)
    GET  /v1/similar/{segment_id}           GET /v1/segments/{segment_id}
    POST /v1/feedback                       (play / bookmark / export events)
    POST /v1/export                         (dataset archive: parquet / hdf5 / lerobot_v3)
    GET|HEAD /v1/export/{export_id}/download
    GET  /v1/health  (index, reranker mode per profile, DTW cache, feature-log counters, feedback)
    GET|HEAD /v1/media/episodes/{episode_id}/video/{camera}      (HTTP Range)
    GET  /v1/media/episodes/{episode_id}/telemetry               (JSON slice by time)
    GET|HEAD /ui/                                                (static web UI, routes_ui.py)
    GET  /v1/openapi.json                                        (the schema; no docs UI)

The interactive docs pages are OFF: FastAPI's Swagger UI / ReDoc pages load scripts from a CDN
without integrity pins, which would run on the API's own origin.

The app binds nothing itself. Start it with the CLI (``robosearch serve``) or
``uvicorn robosearch.api.app:app --host 127.0.0.1 --port 8000``; the documented bind address is
``127.0.0.1`` (``config.DEFAULT_HOST``), exposing it on ``0.0.0.0`` is an explicit user decision.
CORS is off unless ``ApiConfig.cors_allow_origins`` lists explicit origins. There is no
authentication: the API is a local inspection service, so the write routes refuse foreign ``Host``
/ ``Origin`` headers and non-JSON content types (``api/guards.py``, ADR-0013 D-12; a check of
request headers against browsers, NOT access control). No rendering and
no model loading at import time happen here (invariant 10); embedders are built lazily by the
providers.

The searches record what they displayed (impressions) in the feedback sink the default wiring
builds; ``ApiConfig.feedback`` switches it off. ``/v1/export`` records no feedback (ADR-0013 D-4);
it needs no index and is wired for every mode (``ApiConfig.export``).

The default wiring also builds the Phase 3 parts in ``api/serving.py`` (ADR-0001, L6 is where L4
and L5 meet): the DTW hook with a prewarmed episode cache, the LTR models the promoted pointers name
(ADR-0013 D-7, resolved once at startup; an A/B split when a pointer carries an experiment) plus
their feature log (``ApiConfig.ltr`` / ``ApiConfig.dtw``), and the feedback sink
(``ApiConfig.feedback``). No route promotes, demotes, shares or rolls back.

Ownership: a bundle produced by ``orchestrator_factory`` (or the default factory) belongs to the app
and is closed at shutdown; an ``orchestrator`` + ``backend`` passed in belong to the caller.
Without an index the app starts DEGRADED: media routes work, ``/v1/health`` answers 503 with the
reason and search routes answer 503 with the same stable code.

Run the lifespan in tests with ``with TestClient(app):`` (plain ``TestClient(app)`` skips it).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from robosearch import __version__
from robosearch.api.config import ApiConfig
from robosearch.api.errors import install_error_handlers
from robosearch.api.media_paths import MediaRoots
from robosearch.api.media_search import MEDIA_SEARCH_PATH, MediaSearch, MediaSearchWiring
from robosearch.api.middleware import BodyLimitMiddleware
from robosearch.api.routes_export import build_export_router
from robosearch.api.routes_feedback import build_feedback_router
from robosearch.api.routes_media import build_media_router
from robosearch.api.routes_media_search import build_media_search_router
from robosearch.api.routes_search import build_search_router
from robosearch.api.routes_ui import UiSecurityHeadersMiddleware, build_ui_router
from robosearch.api.serving import wire_export
from robosearch.api.state import (
    AppState,
    Services,
    ServicesFactory,
    StartupFailure,
    as_paths,
    build_default_services,
    default_media_roots,
)
from robosearch.index.base import IndexBackend
from robosearch.schemas import FeedbackSink
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.query_router import default_router
from robosearch.search.ranker import Reranker
from robosearch.settings import Settings, get_settings
from robosearch.storage.export import DatasetExporter

__all__ = ["create_app"]

_log = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    orchestrator: SearchOrchestrator | None = None,
    backend: IndexBackend | None = None,
    orchestrator_factory: ServicesFactory | None = None,
    media_roots: Sequence[Path | str] | None = None,
    config: ApiConfig | None = None,
    index_name: str = "default",
    reranker: Reranker | None = None,
    on_ready: Callable[[Services], None] | None = None,
    feedback_sink: FeedbackSink | None = None,
    exporter: DatasetExporter | None = None,
    media_search: MediaSearchWiring | None = None,
) -> FastAPI:
    """Build the app.

    * ``orchestrator`` + ``backend``: use these (the caller owns and closes them);
    * ``orchestrator_factory``: ``() -> Services``, called at startup, closed by the app;
    * neither: ``build_default_services(settings, index_name=..., reranker=...)`` at startup (the
      local index under ``<data_dir>/index/<index_name>``, embedders from ``providers.yaml``).

    ``reranker`` is the L5 injection point of the DEFAULT wiring only (None = the promoted models,
    see ``config.ltr``; the caller owns an explicit one); combining it with an explicit
    orchestrator or factory is an error (wire it there instead).
    ``media_roots`` are the lake roots the media routes may read (default: the settings' active
    lake and the shared lake; a remote active lake raises ``RemoteLakeError``, ADR-0015).
    ``config`` overrides the request limits. ``on_ready`` is called once per
    startup with the services about to serve (not when the app starts degraded), e.g. to report what
    was actually loaded; its failure is logged and ignored. ``feedback_sink`` replaces the sink of
    every wiring mode (tests; the caller owns and closes it); the default wiring then opens none.
    ``ApiConfig.feedback.enabled=False`` ignores it. ``exporter`` replaces the dataset exporter
    built over ``media_roots`` (``ApiConfig.export.enabled=False`` ignores it). ``media_search``
    overrides parts of the lazily built media-query runtime (service, ER parser, trust policy,
    image embedder; tests): without it the parser comes from the ``media_query`` row of
    ``providers.yaml`` and the policy from ``configs/pipeline/er/trust_policy.yaml``.
    """
    if (orchestrator is None) != (backend is None):
        raise ValueError("pass `orchestrator` and `backend` together (or neither)")
    if orchestrator is not None and orchestrator_factory is not None:
        raise ValueError("pass either `orchestrator` or `orchestrator_factory`, not both")
    if reranker is not None and (orchestrator is not None or orchestrator_factory is not None):
        raise ValueError("`reranker` only applies to the default wiring; inject it where you build")
    cfg = config or ApiConfig()
    resolved = settings if settings is not None else get_settings()
    roots = default_media_roots(resolved) if media_roots is None else as_paths(media_roots)

    state = AppState(
        config=cfg,
        settings=resolved,
        media=MediaRoots(roots),
        max_query_chars=(
            cfg.max_query_chars
            if cfg.max_query_chars is not None
            else default_router().config.limits.max_chars
        ),
        injected_feedback=feedback_sink,
    )
    if exporter is not None and cfg.export.enabled:
        state.exporter = exporter
    else:
        export = wire_export(resolved, cfg.export, roots, cfg.cameras)
        state.exporter, state.export_note = export.exporter, export.note
    media_runtime = MediaSearch(resolved, cfg.media, media_search)
    if orchestrator is not None and backend is not None:
        state.services = Services(orchestrator, backend)
    elif orchestrator_factory is not None:
        state.factory = orchestrator_factory
        state.owns_services = True
    else:

        def default_factory() -> Services:
            return build_default_services(
                resolved,
                index_name=index_name,
                reranker=reranker,
                config=cfg,
                feedback_sink=feedback_sink,
            )

        state.factory = default_factory
        state.owns_services = True

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        del app
        if state.factory is not None and state.services is None:
            try:
                state.services = state.factory()
                state.failure = None
            except Exception as exc:
                state.failure = StartupFailure.from_exception(exc)
                if isinstance(exc, FileNotFoundError):
                    _log.warning("the API starts degraded: %s", state.failure.code)
                else:
                    _log.error("the API starts degraded: %s", state.failure.code, exc_info=exc)
        try:
            if on_ready is not None and state.services is not None:
                try:
                    on_ready(state.services)
                except Exception:
                    _log.warning("the on_ready callback failed", exc_info=True)
            yield
        finally:
            services, state.services = state.services, None
            if services is not None and state.owns_services:
                services.close()
            media_runtime.close()

    app = FastAPI(
        title="RoboSearch API",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,  # Swagger UI / ReDoc pull unpinned CDN scripts onto the API origin
        redoc_url=None,
        swagger_ui_oauth2_redirect_url=None,
        openapi_url="/v1/openapi.json",
    )
    app.state.robosearch = state
    app.state.media_search = media_runtime
    install_error_handlers(app)
    app.include_router(build_search_router(cfg))
    app.include_router(build_media_search_router(cfg))
    app.include_router(build_media_router(cfg))
    app.include_router(build_feedback_router(cfg))
    app.include_router(build_export_router(cfg))
    app.include_router(build_ui_router())
    if cfg.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_allow_origins),
            allow_methods=["GET", "HEAD", "POST"],
            allow_headers=["Content-Type", "Range"],
            expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
        )
    media_limit = media_runtime.body_limit() if cfg.media.enabled else None
    app.add_middleware(
        BodyLimitMiddleware,
        max_body_bytes=cfg.max_body_bytes,
        path_limits=None if media_limit is None else {MEDIA_SEARCH_PATH: media_limit},
    )
    app.add_middleware(UiSecurityHeadersMiddleware)  # outermost: its 413 carries them too
    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazy module attribute ``app`` so ``uvicorn robosearch.api.app:app`` works (settings from
    the environment); importing this module builds nothing."""
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(name)
