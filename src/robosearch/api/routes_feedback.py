"""``POST /v1/feedback``: play / bookmark / export events (ADR-0013 D-4, D-12).

Request ``{"events": [FeedbackSubmission, ...]}`` (1 to ``MAX_FEEDBACK_BATCH``); the server stamps
ONE ``received_at`` on all events of a request and answers ``{"outcomes": [...]}`` with one status
per event, in request order::

    200  every event has a status (accepted | duplicate | conflict | unknown_query |
         not_displayed | query_limit); accepted events are durable
    403  foreign ``Host`` or ``Origin`` (``api/guards.py``, before the body is read)
    415  the content type is not ``application/json`` (same)
    413  the body exceeds ``ApiConfig.max_body_bytes`` (``api/middleware.py``)
    422  any event is invalid: nothing of the batch is written
    503  feedback is off / unavailable, or the batch could not be made durable (nothing of it is
         acknowledged; the client may send it again)

The route only translates: idempotency, replay and the join against the recorded impressions are the
sink's (``robosearch.schemas.FeedbackSink``, injected by ``api/serving.py``). This module imports
only ``schemas`` and ``api`` and writes nothing itself. No user id, address or user agent is read or
stored, and there is no route that writes an impression (``routes_search`` records them).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Request

from robosearch.api.config import ApiConfig
from robosearch.api.errors import ApiError, scrub
from robosearch.api.guards import WriteRoute, is_remote_connection
from robosearch.api.models import FeedbackBody, FeedbackResponseBody
from robosearch.api.state import AppState
from robosearch.schemas import FeedbackEvent, FeedbackWriteError

__all__ = ["build_feedback_router"]

_log = logging.getLogger(__name__)


def build_feedback_router(config: ApiConfig) -> APIRouter:
    del config  # read from the per-app state; kept for a uniform router signature
    router = APIRouter(prefix="/v1", tags=["feedback"], route_class=WriteRoute)

    # a plain ``def``: the durable write (fsync) runs in the threadpool
    @router.post("/feedback", response_model=FeedbackResponseBody)
    def feedback(body: FeedbackBody, request: Request) -> FeedbackResponseBody:
        state = request.app.state.robosearch
        assert isinstance(state, AppState)
        sink = state.feedback_sink(remote=is_remote_connection(request.scope))
        if sink is None:
            raise ApiError(
                503,
                "feedback_unavailable",
                "this server does not record feedback; see the feedback block of /v1/health",
            )
        received_at = datetime.now(UTC)
        events = tuple(
            FeedbackEvent.model_validate({**item.model_dump(), "received_at": received_at})
            for item in body.events
        )
        try:
            outcomes = sink.record_events(events)
        except FeedbackWriteError as exc:
            _log.error("feedback events were not stored: %s", scrub(str(exc)))
            raise ApiError(
                503,
                "feedback_write_failed",
                "the feedback events could not be stored; nothing of this request was acknowledged",
            ) from exc
        return FeedbackResponseBody(outcomes=outcomes)

    return router
