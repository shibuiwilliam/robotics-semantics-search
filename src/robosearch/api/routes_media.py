"""Media routes (read-only lake inspection; CLAUDE.md 3.1 L6, 4.1, invariants 2, 10, 14).

``GET|HEAD /v1/media/episodes/{episode_id}/video/{camera}``
    The RGB mp4 with HTTP Range support: ``206`` with the exact bytes and ``Content-Range``,
    ``416`` when unsatisfiable, ``Accept-Ranges: bytes`` always, streamed in chunks (the file is
    never read into memory). Single ranges only (see ``ranges.py``).

``GET /v1/media/episodes/{episode_id}/telemetry?arrays=a,b&start_sec=&end_sec=``
    A JSON slice of the Raw Stream read through ``storage.zarr_store`` BY ``time`` (half-open
    window ``[start_sec, end_sec)``, invariant 2). Arrays come from an allow-list; the number of
    rows per time axis and of scalars is capped (``413 window_too_large``). Non-finite float values
    (a diverged rollout) are returned as ``null``.

Nothing here renders (invariant 10); ids and cameras are validated by strict patterns and files are
resolved only inside the lake roots (``media_paths.py``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path as FsPath
from typing import Annotated, Any, Final

import numpy as np
from fastapi import APIRouter, Depends, Header, Path, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from numpy.typing import NDArray

from robosearch.api.config import ApiConfig
from robosearch.api.errors import ApiError, problem_response
from robosearch.api.ranges import ByteRange, RangeNotSatisfiableError, parse_range
from robosearch.api.state import AppState
from robosearch.schemas import ULID_PATTERN
from robosearch.schemas.raw import ZARR_ARRAY_NAMES, ZARR_OPTIONAL_ARRAY_NAMES
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.lake_paths import CAMERA_PATTERN
from robosearch.storage.uri import open_read, size
from robosearch.storage.zarr_store import open_telemetry

__all__ = ["TELEMETRY_ARRAYS", "build_media_router"]

TELEMETRY_ARRAYS: Final[tuple[str, ...]] = tuple(
    n for n in (*ZARR_ARRAY_NAMES, *ZARR_OPTIONAL_ARRAY_NAMES) if n != "time"
)
"""Arrays a telemetry request may name (the documented Raw Stream arrays; ``time`` is always
returned and is not an array of its own)."""

_AXIS_50HZ: Final[str] = "canonical_50hz"
_MAX_ARRAYS_PARAM: Final[int] = 256

EpisodeId = Annotated[str, Path(pattern=ULID_PATTERN, description="Episode ULID")]
Camera = Annotated[str, Path(pattern=CAMERA_PATTERN, description="Camera name")]


def _state(request: Request) -> AppState:
    state = request.app.state.robosearch
    assert isinstance(state, AppState)
    return state


StateDep = Annotated[AppState, Depends(_state)]


def _iter_file(real_path: FsPath, start: int, length: int, chunk: int) -> Iterator[bytes]:
    """Yield ``length`` bytes from ``start`` in ``chunk`` sized reads (never the whole file)."""
    uri = uri_from_local_path(real_path)
    remaining = length
    with open_read(uri) as handle:
        handle.seek(start)
        while remaining > 0:
            data = handle.read(min(chunk, remaining))
            if not data:  # the file shrank after the size check: stop, never spin
                return
            remaining -= len(data)
            yield data


def _json_values(array: NDArray[Any]) -> list[Any]:
    """``array`` as nested lists with non-finite floats replaced by ``None`` (strict JSON)."""
    if array.dtype.kind != "f":
        return array.tolist()
    finite = np.isfinite(array)
    if bool(finite.all()):
        return array.tolist()
    boxed = array.astype(object)
    boxed[~finite] = None
    return boxed.tolist()


def _parse_arrays(raw: str) -> list[str]:
    if len(raw) > _MAX_ARRAYS_PARAM * 32:
        raise ApiError(422, "invalid_arrays", "the `arrays` parameter is too long")
    names = [n.strip() for n in raw.split(",") if n.strip()]
    if not names:
        raise ApiError(422, "invalid_arrays", "name at least one array")
    if len(names) > len(TELEMETRY_ARRAYS):
        raise ApiError(422, "invalid_arrays", "too many arrays requested")
    unknown = sorted(set(names) - set(TELEMETRY_ARRAYS))
    if unknown:
        shown = ", ".join(repr(n[:40]) for n in unknown[:5])
        raise ApiError(
            422,
            "unknown_array",
            f"not a Raw Stream array: {shown}; allowed: {', '.join(TELEMETRY_ARRAYS)}",
        )
    return list(dict.fromkeys(names))  # de-duplicated, order kept


def build_media_router(config: ApiConfig) -> APIRouter:
    router = APIRouter(prefix="/v1/media", tags=["media"])

    @router.head("/episodes/{episode_id}/video/{camera}", include_in_schema=False)
    @router.get("/episodes/{episode_id}/video/{camera}")
    def stream_video(
        request: Request,
        state: StateDep,
        episode_id: EpisodeId,
        camera: Camera,
        range_header: Annotated[str | None, Header(alias="Range")] = None,
    ) -> Response:
        if camera not in config.cameras:
            raise ApiError(404, "media_not_found", "unknown camera")
        real = state.media.video_file(episode_id, camera)
        if real is None:
            raise ApiError(404, "media_not_found", "no such video")
        uri = uri_from_local_path(real)
        try:
            total = size(uri)
        except OSError:
            raise ApiError(404, "media_not_found", "no such video") from None
        base_headers = {
            "Accept-Ranges": "bytes",
            "Content-Type": "video/mp4",
            "X-Content-Type-Options": "nosniff",
        }
        try:
            byte_range: ByteRange | None = parse_range(range_header, total)
        except RangeNotSatisfiableError:
            return problem_response(
                416,
                "range_not_satisfiable",
                "the requested range cannot be served",
                headers={"Content-Range": f"bytes */{total}", "Accept-Ranges": "bytes"},
            )
        if byte_range is None:
            status, start, length = 200, 0, total
            headers = {**base_headers, "Content-Length": str(total)}
        else:
            status, start, length = 206, byte_range.start, byte_range.length
            headers = {
                **base_headers,
                "Content-Length": str(length),
                "Content-Range": byte_range.content_range(total),
            }
        if request.method == "HEAD" or length == 0:
            return Response(status_code=status, headers=headers)
        return StreamingResponse(
            _iter_file(real, start, length, config.stream_chunk_bytes),
            status_code=status,
            headers=headers,
        )

    @router.get("/episodes/{episode_id}/telemetry")
    def telemetry_slice(
        state: StateDep,
        episode_id: EpisodeId,
        start_sec: Annotated[float, Query(allow_inf_nan=False)],
        end_sec: Annotated[float, Query(allow_inf_nan=False)],
        arrays: Annotated[str, Query(description="comma separated Raw Stream array names")] = (
            _AXIS_50HZ
        ),
    ) -> JSONResponse:
        names = _parse_arrays(arrays)
        if not (math.isfinite(start_sec) and math.isfinite(end_sec)) or end_sec <= start_sec:
            raise ApiError(422, "invalid_window", "need finite start_sec < end_sec")
        store = state.media.telemetry_dir(episode_id)
        if store is None:
            raise ApiError(404, "media_not_found", "no such episode telemetry")
        names_500 = [n for n in names if n != _AXIS_50HZ]
        want_50 = _AXIS_50HZ in names
        try:
            with open_telemetry(uri_from_local_path(store)) as reader:
                lo, hi = reader.index_range(start_sec, end_sec)
                rows_500 = hi - lo
                rows_50 = -(-rows_500 // 10) + 1 if want_50 else 0
                if (names_500 and rows_500 > config.telemetry_max_rows) or (
                    want_50 and rows_50 > config.telemetry_max_rows
                ):
                    raise ApiError(
                        413,
                        "window_too_large",
                        f"the window holds {rows_500} steps; at most "
                        f"{config.telemetry_max_rows} rows per time axis are served",
                    )
                time_axes: dict[str, list[float]] = {}
                payload: dict[str, dict[str, Any]] = {}
                total_values = 0
                if names_500:
                    window = reader.read_window(start_sec, end_sec, names_500)
                    time_axes["500hz"] = window.time.tolist()
                    for name, data in window.arrays.items():
                        total_values += int(data.size)
                        payload[name] = {"axis": "500hz", "shape": list(data.shape), "data": data}
                if want_50:
                    window50 = reader.read_window_50hz(start_sec, end_sec)
                    time_axes["50hz"] = window50.time.tolist()
                    for name, data in window50.arrays.items():
                        total_values += int(data.size)
                        payload[name] = {"axis": "50hz", "shape": list(data.shape), "data": data}
        except KeyError:
            raise ApiError(
                404, "array_not_found", "an array is not present in this episode"
            ) from None
        except FileNotFoundError:
            raise ApiError(404, "media_not_found", "no such episode telemetry") from None
        if total_values > config.telemetry_max_values:
            raise ApiError(
                413,
                "window_too_large",
                f"the slice holds {total_values} values; at most "
                f"{config.telemetry_max_values} are served",
            )
        body: dict[str, Any] = {
            "episode_id": episode_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "time": time_axes,
            "arrays": {
                name: {
                    "axis": item["axis"],
                    "shape": item["shape"],
                    "values": _json_values(item["data"]),
                }
                for name, item in payload.items()
            },
            "nonfinite": "null",
        }
        return JSONResponse(body)

    return router
