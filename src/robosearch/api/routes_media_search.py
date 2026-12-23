"""``POST /v1/search/media``: search by an uploaded image or MP4 clip (ADR-0023 D-11; task P7-D2).

A multipart upload of EXACTLY ONE of ``image`` (JPEG, PNG or WebP) or ``video`` (MP4), plus the
optional text fields ``text``, ``usecase``, ``profile`` (a ranking profile name that forces the
profile of the plan: forced profile > preset > router > default), ``top_k`` and ``camera``
(``third`` default, ``wrist`` or ``both``). The answer is the ordinary ``SearchResponseBody`` plus
a ``media`` block (:class:`~robosearch.api.media_search.MediaSearchInfo`): what was decoded, the
parsed-plan summary (ER's reading, how each value became a filter, a boost, a word or only an echo,
and which fallback was used) and per-stage timings. Without ER (the API tier is not allowed, no
price or budget, an invalid or failed parse, no ``media_query`` row) the plan is the documented
safe plan, the visual legs plus the text, and ``media.parse`` says ``fallback: safe_plan`` with its
reason: never an error.

Errors, all typed (``problem+json``): 422 ``media_missing`` (neither file, or an empty one),
``media_ambiguous`` (both), ``media_too_large`` (beyond the limit of its kind; the limits come from
``configs/search/media_query.yaml``), ``media_unsupported_type`` (by magic bytes, never by the
declared name or content type), ``media_too_long`` (clip over the duration limit),
``media_undecodable``, ``unknown_usecase``, ``unknown_profile`` (not a registered ranking
profile; refused before any decode, embedding or ER call), ``top_k_out_of_range``,
``query_too_long``, ``invalid_request`` (a malformed or unknown form field); 503
``media_embed_unavailable`` (the local embedder cannot embed it), ``media_search_unavailable``
(route off or configuration unreadable), ``manifest_mismatch``, ``recall_failed`` and the
degraded-index codes of the other search routes;
413 ``body_too_large`` far beyond the file limits; 403 ``forbidden_host`` / ``forbidden_origin``
and 415 ``unsupported_media_type`` (not multipart) before the body is read (``api/guards.py``).

Privacy: the upload lives in memory (the multipart parser may spool a large part to an anonymous
temp file that is closed, hence deleted, in the ``finally`` below); neither the bytes, a file name
nor an embedding is logged, stored or echoed; the search writes no query log and no impression
(``recording(False)``); the response is ``Cache-Control: no-store``. Rendering never happens here
(invariant 10) and ER never receives the file, only decoded frames of at most 640 px.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from typing import Annotated, Any, Final

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException

from robosearch.api.config import ApiConfig
from robosearch.api.errors import ApiError
from robosearch.api.guards import check_upload_request, is_remote_connection
from robosearch.api.media_search import (
    MEDIA_SEARCH_PATH,
    MediaSearch,
    MediaSearchInfo,
    describe_media_search,
    media_api_error,
)
from robosearch.api.models import SearchResponseBody
from robosearch.api.routes_search import (
    _body,  # pyright: ignore[reportPrivateUsage]
    _translate,  # pyright: ignore[reportPrivateUsage]
)
from robosearch.api.state import AppState, Services
from robosearch.schemas import USECASE_NAME_PATTERN, ManifestMismatchError
from robosearch.search.media_query import (
    MediaAmbiguousError,
    MediaCamera,
    MediaInput,
    MediaMissingError,
    MediaQueryError,
)
from robosearch.search.orchestrator import SearchError
from robosearch.search.usecases import UnknownUseCaseError, UseCaseConfigError

__all__ = ["MediaSearchResponseBody", "build_media_search_router"]

_log = logging.getLogger(__name__)

_FILE_FIELDS: Final[frozenset[str]] = frozenset({"image", "video"})
_TEXT_FIELDS: Final[frozenset[str]] = frozenset({"text", "usecase", "profile", "top_k", "camera"})
_CAMERAS: Final[tuple[str, ...]] = ("third", "wrist", "both")
_MAX_FIELDS: Final[int] = 8
_MAX_USECASE_CHARS: Final[int] = 64
_MAX_PROFILE_CHARS: Final[int] = 64
_USECASE_NAME: Final[re.Pattern[str]] = re.compile(USECASE_NAME_PATTERN)


class MediaSearchResponseBody(SearchResponseBody):
    """The normal search response plus the ``media`` block (what was decoded and parsed)."""

    media: MediaSearchInfo


_OPENAPI_REQUEST: Final[dict[str, Any]] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "description": "Exactly one of `image` or `video`.",
                    "properties": {
                        "image": {"type": "string", "format": "binary"},
                        "video": {"type": "string", "format": "binary"},
                        "text": {"type": "string"},
                        "usecase": {"type": "string"},
                        "profile": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1},
                        "camera": {"type": "string", "enum": list(_CAMERAS), "default": "third"},
                    },
                }
            }
        },
    }
}

_ERROR_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    413: {"description": "The request body is far beyond the file limits."},
    415: {"description": "The Content-Type is not multipart/form-data."},
    422: {
        "description": "A typed media or request error, including unknown_profile and "
        "unknown_usecase (see the module docstring)."
    },
    503: {"description": "The media query or the index is not available."},
}


def _state(request: Request) -> AppState:
    state = request.app.state.robosearch
    assert isinstance(state, AppState)
    return state


def _runtime(request: Request) -> MediaSearch:
    runtime = request.app.state.media_search
    assert isinstance(runtime, MediaSearch)
    return runtime


StateDep = Annotated[AppState, Depends(_state)]
RuntimeDep = Annotated[MediaSearch, Depends(_runtime)]


def _unavailable(detail: str) -> ApiError:
    return ApiError(503, "media_search_unavailable", detail)


def _services(state: AppState) -> Services:
    if state.services is None:
        failure = state.failure
        code = failure.code if failure is not None else "index_unavailable"
        detail = failure.detail if failure is not None else "the index is not available"
        raise ApiError(503, code, detail)
    return state.services


def _invalid(detail: str) -> ApiError:
    return ApiError(422, "invalid_request", detail)


def _single(form: FormData, name: str) -> str | None:
    """The one text value of ``name`` (``None``: absent), or 422 for a repeated or file field."""
    values = form.getlist(name)
    if not values:
        return None
    if len(values) > 1 or not isinstance(values[0], str):
        raise _invalid(f"`{name}` must be given once, as a text field")
    return values[0]


async def _file(form: FormData, name: str, limit: int) -> bytes | None:
    """The bytes of the upload ``name`` (at most ``limit + 1`` are read, so the service answers
    ``media_too_large`` without a whole oversize file in memory), ``None`` when the field is
    absent. The declared file name and content type are never looked at."""
    values = form.getlist(name)
    if not values:
        return None
    upload = values[0]
    if len(values) > 1 or not isinstance(upload, UploadFile):
        raise _invalid(f"`{name}` must be given once, as a file")
    return await upload.read(limit + 1)


def _parse_top_k(value: str | None, config: ApiConfig) -> int | None:
    if value is None:
        return None
    try:
        top_k = int(value)
    except ValueError:
        raise _invalid("`top_k` must be an integer") from None
    if not 1 <= top_k <= config.max_top_k:
        raise ApiError(422, "top_k_out_of_range", f"top_k must be in [1, {config.max_top_k}]")
    return top_k


def build_media_search_router(config: ApiConfig) -> APIRouter:
    del config  # limits are read from the per-app state; kept for a uniform router signature
    router = APIRouter(prefix="/v1", tags=["search"])
    assert MEDIA_SEARCH_PATH == "/v1/search/media"

    @router.post(
        "/search/media",
        response_model=MediaSearchResponseBody,
        openapi_extra=_OPENAPI_REQUEST,
        responses=_ERROR_RESPONSES,
    )
    async def search_media(
        request: Request, response: Response, state: StateDep, runtime: RuntimeDep
    ) -> MediaSearchResponseBody:
        check_upload_request(request)  # host, origin, multipart: before the body is read
        media_config = state.config.media
        if not media_config.enabled:
            raise _unavailable("the media query is switched off by configuration")
        if is_remote_connection(request.scope) and not media_config.allow_non_loopback:
            raise _unavailable("the media query is off for connections on a non-loopback address")
        if importlib.util.find_spec("python_multipart") is None:
            raise _unavailable("the multipart parser (python-multipart) is not installed")
        try:
            limits = runtime.media_config().limits
        except (OSError, ValueError) as exc:
            _log.error("the media-query configuration cannot be loaded: %s", type(exc).__name__)
            raise _unavailable("the media-query configuration cannot be loaded") from exc
        try:
            form = await request.form(max_files=2, max_fields=_MAX_FIELDS)
        except HTTPException as exc:  # malformed multipart, too many parts
            raise _invalid("the multipart body cannot be parsed") from exc
        try:
            unknown = set(form.keys()) - _FILE_FIELDS - _TEXT_FIELDS
            if unknown:
                raise _invalid(
                    "unknown form field; the fields are image, video, text, usecase, "
                    "profile, top_k and camera"
                )
            present = [name for name in ("image", "video") if form.getlist(name)]
            if len(present) > 1 or any(len(form.getlist(n)) > 1 for n in present):
                raise media_api_error(MediaAmbiguousError("send an image or a video, not both"))
            if not present:
                raise media_api_error(MediaMissingError("send one image or one MP4 clip"))
            image = await _file(form, "image", limits.max_image_bytes)
            video = await _file(form, "video", limits.max_video_bytes)
            text = _single(form, "text")
            usecase = _single(form, "usecase")
            profile = _single(form, "profile")
            camera_text = _single(form, "camera") or "third"
            top_k = _parse_top_k(_single(form, "top_k"), state.config)
            if text is not None and len(text) > state.max_query_chars:
                raise ApiError(
                    422,
                    "query_too_long",
                    f"the text is limited to {state.max_query_chars} characters",
                )
            if camera_text not in _CAMERAS:
                raise _invalid("`camera` must be one of third, wrist, both")
            if usecase is not None and (
                len(usecase) > _MAX_USECASE_CHARS or _USECASE_NAME.fullmatch(usecase) is None
            ):
                raise ApiError(422, "unknown_usecase", "the use-case name is not valid")
            if profile is not None and len(profile) > _MAX_PROFILE_CHARS:
                raise ApiError(422, "unknown_profile", "the ranking-profile name is not valid")
            upload = MediaInput(image=image, video=video)
            del image, video
            services = _services(state)
            result_body = await run_in_threadpool(
                _run,
                runtime,
                services,
                state,
                upload,
                text,
                usecase,
                top_k,
                camera_text,
                profile,
            )
        finally:
            await form.close()  # deletes any spooled temp file of the upload
        response.headers["Cache-Control"] = "no-store"
        return result_body

    return router


def _run(
    runtime: MediaSearch,
    services: Services,
    state: AppState,
    upload: MediaInput,
    text: str | None,
    usecase: str | None,
    top_k: int | None,
    camera: MediaCamera,
    profile: str | None,
) -> MediaSearchResponseBody:
    """The blocking part (decode, embed, ER parse, search), in the worker thread pool."""
    orchestrator = services.orchestrator
    try:
        effective = top_k
        if effective is None and usecase is not None:
            effective = orchestrator.usecases.get(usecase).top_k  # unknown name: 422 below
        if effective is not None and effective > state.config.max_top_k:
            raise ApiError(
                422, "top_k_out_of_range", f"top_k must be in [1, {state.config.max_top_k}]"
            )
        result = runtime.search(
            upload,
            orchestrator=orchestrator,
            backend=services.backend,
            image_embedder=services.image_embedder,
            text=text,
            usecase=usecase,
            top_k=top_k,
            camera=camera,
            profile=profile,
        )
    except MediaQueryError as exc:  # before ValueError: the input errors are ValueErrors
        raise media_api_error(exc) from exc
    except (
        ValueError,
        SearchError,
        ManifestMismatchError,
        UnknownUseCaseError,
        UseCaseConfigError,
    ) as exc:
        raise _translate(exc) from exc
    body = _body(result.response, debug=False)
    return MediaSearchResponseBody(
        **{name: getattr(body, name) for name in SearchResponseBody.model_fields},
        media=describe_media_search(result),
    )
