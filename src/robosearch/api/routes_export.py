"""``POST /v1/export`` and the archive download (PLAN.md P4-03; ADR-0013 D-4, D-12).

``POST /v1/export``
    Body ``{"format": "parquet"|"hdf5"|"lerobot_v3", "episode_ids": [...] | "segment_ids": [...],
    "include_video": true}``. A write route: the guards of ``api/guards.py`` (loopback ``Host``,
    own ``Origin``, JSON content type) run before the body is read, and a connection accepted on a
    non-loopback address gets none unless ``ApiConfig.export.allow_non_loopback``. A whole episode
    is exported entirely, a segment as its half-open time window. Answers
    ``ExportResponseBody``; errors::

        404 episode_not_found | segment_not_found     409 segment_stale (index differs from lake)
        413 export_too_large (a configured cap)       422 invalid selection / unexportable data
        429 export_busy                               500 unreadable lake data / write failure
        503 export_unavailable | corruption_rule_unavailable
        507 export_storage_full (the cap on retained exports, or a full disk / quota)

    ``lerobot_v3`` is training data: 422 ``corrupted_rollout`` (divergence or a stability score
    under the floor of ``configs/ltr/labels.yaml``, ADR-0009 D3) and 422 ``non_finite_data`` (a
    non-finite value anywhere in an item's 500 Hz window) refuse the whole request. ``parquet`` and
    ``hdf5`` are inspection formats: they keep such rollouts and record ``task_success``,
    ``failure_mode``, ``physics_stability_score`` and non-finite counts per item in the manifest.

    It records NO feedback (the client reports an export through ``/v1/feedback``).

``GET|HEAD /v1/export/{export_id}/download``
    Streams the archive (``application/zip``, attachment). The id is a random server-chosen token
    matched against a strict pattern; no other file can be named.

The route writes nothing itself: ``storage.export.DatasetExporter`` (injected through
``api/serving.py``) reads the lake and publishes the archive.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Annotated, Final

from fastapi import APIRouter, Path, Request
from fastapi.responses import Response, StreamingResponse

from robosearch.api.config import ApiConfig
from robosearch.api.errors import ApiError, scrub
from robosearch.api.guards import WriteRoute, is_remote_connection
from robosearch.api.models import ExportBody, ExportFileBody, ExportResponseBody
from robosearch.api.state import AppState
from robosearch.storage.export import (
    EXPORT_ID_PATTERN,
    DatasetExporter,
    ExportError,
    ExportErrorKind,
    ExportRequest,
    ExportResult,
)
from robosearch.storage.uri import open_read

__all__ = ["build_export_router"]

_log = logging.getLogger(__name__)

_STATUS: Final[dict[ExportErrorKind, int]] = {
    ExportErrorKind.invalid: 422,
    ExportErrorKind.not_found: 404,
    ExportErrorKind.conflict: 409,
    ExportErrorKind.unprocessable: 422,
    ExportErrorKind.too_large: 413,
    ExportErrorKind.storage_full: 507,
    ExportErrorKind.busy: 429,
    ExportErrorKind.source: 500,
    ExportErrorKind.unavailable: 503,
}

ExportId = Annotated[str, Path(pattern=EXPORT_ID_PATTERN, description="Export id")]


def _state(request: Request) -> AppState:
    state = request.app.state.robosearch
    assert isinstance(state, AppState)
    return state


def _exporter(request: Request) -> DatasetExporter:
    state = _state(request)
    config = state.config.export
    if is_remote_connection(request.scope) and not config.allow_non_loopback:
        raise ApiError(
            503,
            "export_unavailable",
            "dataset export is off for connections on a non-loopback address",
        )
    if state.exporter is None or not config.enabled:
        raise ApiError(
            503, "export_unavailable", state.export_note or "dataset export is not available"
        )
    return state.exporter


def _index_windows(
    state: AppState, exporter: DatasetExporter, segment_ids: tuple[str, ...]
) -> dict[str, tuple[str, float, float]]:
    """What the opened search index says about the requested segments (empty without an index):
    the exporter refuses a segment whose lake record differs from it."""
    services = state.services
    if services is None or not segment_ids or len(segment_ids) > exporter.limits.max_items:
        return {}
    try:
        documents = services.backend.fetch(list(segment_ids))
    except Exception as exc:  # the lake is the source of truth: export without the cross-check
        _log.warning(
            "the index could not be read for an export: %s",
            scrub(f"{type(exc).__name__}: {exc}"),
        )
        return {}
    return {d.segment_id: (d.episode_id, d.start_sec, d.end_sec) for d in documents}


def _body(result: ExportResult) -> ExportResponseBody:
    return ExportResponseBody(
        export_id=result.export_id,
        format=result.format,
        download_url=f"/v1/export/{result.export_id}/download",
        archive_bytes=result.archive_bytes,
        n_items=result.n_items,
        n_episodes=result.n_episodes,
        n_steps=result.n_steps,
        n_frames=result.n_frames,
        cameras=result.cameras,
        notes=tuple(scrub(n) for n in result.notes),
        files=tuple(
            ExportFileBody(path=f.path, bytes=f.bytes, sha256=f.sha256) for f in result.files
        ),
    )


def _iter_archive(uri: str, length: int, chunk: int) -> Iterator[bytes]:
    remaining = length
    with open_read(uri) as handle:
        while remaining > 0:
            data = handle.read(min(chunk, remaining))
            if not data:
                return
            remaining -= len(data)
            yield data


def build_export_router(config: ApiConfig) -> APIRouter:
    chunk = config.stream_chunk_bytes
    write = APIRouter(route_class=WriteRoute)
    read = APIRouter()

    # a plain ``def``: the export (file I/O, ffmpeg) runs in the threadpool
    @write.post("/export", response_model=ExportResponseBody)
    def export(body: ExportBody, request: Request) -> ExportResponseBody:
        exporter = _exporter(request)
        windows = _index_windows(_state(request), exporter, body.segment_ids)
        try:
            result = exporter.export(
                ExportRequest(
                    format=body.format,
                    episode_ids=body.episode_ids,
                    segment_ids=body.segment_ids,
                    include_video=body.include_video,
                    expected_segments=windows,
                )
            )
        except ExportError as exc:
            status = _STATUS[exc.kind]
            if status >= 500:
                _log.error("export failed: %s", scrub(str(exc)))
            raise ApiError(status, exc.code, exc.detail) from exc
        return _body(result)

    @read.head("/export/{export_id}/download", include_in_schema=False)
    @read.get("/export/{export_id}/download")
    def download(request: Request, export_id: ExportId) -> Response:
        found = _exporter(request).archive(export_id)
        if found is None:
            raise ApiError(404, "export_not_found", "no such export")
        uri, size = found
        headers = {
            "Content-Type": "application/zip",
            "Content-Length": str(size),
            "Content-Disposition": f'attachment; filename="robosearch-export-{export_id}.zip"',
            "X-Content-Type-Options": "nosniff",
        }
        if request.method == "HEAD":
            return Response(headers=headers)
        return StreamingResponse(_iter_archive(uri, size, chunk), headers=headers)

    router = APIRouter(prefix="/v1", tags=["export"])
    router.include_router(write)
    router.include_router(read)
    return router
