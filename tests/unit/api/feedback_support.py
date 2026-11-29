"""Builders of the feedback tests (no tests here): an in-memory ``FeedbackSink``.

The fake follows the status rules of the L1 Protocol (``schemas/feedback.py``) so the routes can be
tested end to end without the L5 log, and records every call. Nothing is written to disk.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig
from robosearch.schemas import (
    MAX_EVENTS_PER_QUERY,
    AssignmentRecord,
    FeedbackEvent,
    FeedbackOutcome,
    FeedbackSink,
    FeedbackStatus,
    FeedbackSubmission,
    FeedbackWriteError,
    ImpressionRecord,
)
from robosearch.settings import Settings
from tests.unit.api.phase3_support import FakeDtw, install_dtw, make_settings

LOCAL_URL: Final[str] = "http://127.0.0.1:8000"
"""A loopback base URL: the write routes refuse the test client's default host ``testserver``."""

SEG_A: Final[str] = "01JDK3M9Q2R7T5V8X1ZB4C6D0A:sliding_2s:0001"
SEG_B: Final[str] = "01JDK3M9Q2R7T5V8X1ZB4C6D0B:event_phase:0003"


def event_id(n: int) -> str:
    return f"{n:032x}"


def submission(
    n: int,
    query_id: str = "q1",
    segment_id: str = SEG_A,
    action: str = "bookmark",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "event_id": event_id(n),
        "query_id": query_id,
        "segment_id": segment_id,
        "action": action,
        **extra,
    }


def _client_fields(event: FeedbackEvent) -> dict[str, Any]:
    return event.model_dump(include=set(FeedbackSubmission.model_fields))


class MemorySink:
    """An in-memory ``FeedbackSink``.

    ``write_error``: ``record_events`` raises it (nothing remembered). ``impression_error``:
    ``record_impression`` raises it (a sink breaking its contract). ``accept``: what
    ``record_impression`` answers.
    """

    def __init__(self) -> None:
        self.impressions: dict[str, ImpressionRecord] = {}
        self.impression_calls: list[tuple[ImpressionRecord, AssignmentRecord | None]] = []
        self.batches: list[tuple[FeedbackEvent, ...]] = []
        self.accepted: dict[str, FeedbackEvent] = {}
        self.write_error: Exception | None = None
        self.impression_error: Exception | None = None
        self.stats_error: Exception | None = None
        self.accept = True
        self.closed = 0
        self.flushed = 0
        self._lock = threading.Lock()

    def record_impression(
        self, impression: ImpressionRecord, assignment: AssignmentRecord | None = None
    ) -> bool:
        with self._lock:
            self.impression_calls.append((impression, assignment))
            if self.impression_error is not None:
                raise self.impression_error
            if not self.accept:
                return False
            self.impressions[impression.query_id] = impression
            return True

    def record_events(self, events: Sequence[FeedbackEvent]) -> tuple[FeedbackOutcome, ...]:
        with self._lock:
            self.batches.append(tuple(events))
            if self.write_error is not None:
                raise self.write_error
            if self.closed:
                raise FeedbackWriteError("the sink is closed")
            outcomes: list[FeedbackOutcome] = []
            for event in events:
                outcomes.append(
                    FeedbackOutcome(event_id=event.event_id, status=self._status(event))
                )
            return tuple(outcomes)

    def _status(self, event: FeedbackEvent) -> FeedbackStatus:
        known = self.accepted.get(event.event_id)
        if known is not None:
            same = _client_fields(known) == _client_fields(event)
            return FeedbackStatus.duplicate if same else FeedbackStatus.conflict
        impression = self.impressions.get(event.query_id)
        if impression is None:
            return FeedbackStatus.unknown_query
        if event.segment_id not in {item.segment_id for item in impression.items}:
            return FeedbackStatus.not_displayed
        per_query = sum(e.query_id == event.query_id for e in self.accepted.values())
        if per_query >= MAX_EVENTS_PER_QUERY:
            return FeedbackStatus.query_limit
        self.accepted[event.event_id] = event
        return FeedbackStatus.accepted

    def stats(self) -> Mapping[str, int]:
        if self.stats_error is not None:
            raise self.stats_error
        return {"impressions": len(self.impressions), "events": len(self.accepted)}

    def flush(self, timeout_sec: float = 30.0) -> bool:
        del timeout_sec
        self.flushed += 1
        return True

    def close(self) -> None:
        self.closed += 1


CONFORMS: Final[Callable[[], FeedbackSink]] = MemorySink
"""Pyright verifies the fake against the Protocol here."""


@contextmanager
def serving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sink: FeedbackSink | None,
    config: ApiConfig | None = None,
    settings: Settings | None = None,
    base_url: str = LOCAL_URL,
    **app_kwargs: Any,
) -> Generator[TestClient]:
    """The default wiring over a tiny real index (fake DTW), addressed as a loopback server."""
    install_dtw(monkeypatch, FakeDtw())
    resolved = settings if settings is not None else make_settings(tmp_path)
    app = create_app(resolved, media_roots=[], config=config, feedback_sink=sink, **app_kwargs)
    with TestClient(app, base_url=base_url) as client:
        yield client
