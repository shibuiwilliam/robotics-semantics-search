"""How the simulator talks to the API: an injected transport (``ltr`` never imports ``api``).

:class:`ApiTransport` is the part of an HTTP client the simulator uses. A FastAPI / Starlette
``TestClient`` over the real app satisfies it as it is (``base_url="http://127.0.0.1:8000"``: the
write routes refuse a non-loopback ``Host``, ADR-0013 D-12). The functions here translate the three
routes the simulator calls (``/v1/health``, ``/v1/search``, ``/v1/feedback``) into typed values.

Error messages carry status codes and the API's stable error codes only, never response bodies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Final, Protocol, cast

from robosearch.schemas import FeedbackStatus, FeedbackSubmission, RankingProfile

__all__ = [
    "ApiTransport",
    "ReplyLike",
    "SearchFailedError",
    "SearchReply",
    "ServerSnapshot",
    "SimulationError",
    "post_events",
    "read_server_snapshot",
    "search",
]

HEALTH_PATH: Final[str] = "/v1/health"
SEARCH_PATH: Final[str] = "/v1/search"
FEEDBACK_PATH: Final[str] = "/v1/feedback"


class SimulationError(RuntimeError):
    """A simulation run cannot continue or cannot be trusted."""


class SearchFailedError(SimulationError):
    """One search request was not answered with a usable result."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(f"search status {status} ({code})")
        self.status = status

    @property
    def retryable(self) -> bool:
        """False for a rejected request (422): sending the same body again cannot succeed."""
        return self.status != 422


class ReplyLike(Protocol):
    @property
    def status_code(self) -> int: ...
    def json(self) -> Any: ...


class ApiTransport(Protocol):
    """``get`` and ``post(json=...)`` of an HTTP client bound to the API's base URL."""

    def get(self, url: str) -> ReplyLike: ...
    def post(self, url: str, *, json: Any = None) -> ReplyLike: ...


@dataclass(frozen=True, slots=True)
class ServerSnapshot:
    """What ``/v1/health`` says about the server a run talks to."""

    corpus_name: str
    segment_count: int
    schema_version: int
    feature_spec_hash: str
    served: Mapping[str, str | None]
    """``profile -> model_version`` (``None``: the RRF order)."""
    modes: Mapping[str, str]
    logger_enabled: bool
    feedback_enabled: bool
    usable_for_training: bool
    counters: Mapping[str, int] = field(default_factory=lambda: {})
    """Loss counters since the server started (impressions and feature-log records)."""

    def identity(self) -> dict[str, Any]:
        """The part that must not change between the runs that share one run directory."""
        out = asdict(self)
        for key in ("counters", "logger_enabled", "feedback_enabled", "usable_for_training"):
            del out[key]
        return out


@dataclass(frozen=True, slots=True)
class SearchReply:
    query_id: str
    model_version: str | None
    segment_ids: tuple[str, ...]
    """The hits in displayed order (ranks 1..n)."""


def _body(reply: ReplyLike, what: str) -> dict[str, Any]:
    try:
        data: object = reply.json()
    except ValueError:
        raise SimulationError(f"{what}: the answer is not JSON") from None
    if not isinstance(data, dict):
        raise SimulationError(f"{what}: the answer is not a JSON object")
    return cast("dict[str, Any]", data)


def _error_code(reply: ReplyLike) -> str:
    try:
        data: object = reply.json()
        if isinstance(data, dict):
            code = cast("dict[str, object]", data).get("code")
            if isinstance(code, str):
                return code[:64]
    except ValueError:
        pass
    return "unknown"


def read_server_snapshot(transport: ApiTransport) -> ServerSnapshot:
    """``GET /v1/health``; a degraded or unexpected answer is a :class:`SimulationError`."""
    reply = transport.get(HEALTH_PATH)
    if reply.status_code != 200:
        raise SimulationError(f"the server is not healthy (status {reply.status_code})")
    body = _body(reply, "health")
    try:
        index = body["index"]
        serving = body["serving"]
        reranker = serving["reranker"]
        logger = serving["logger"]
        feedback = serving["feedback"]
        stats = cast("dict[str, Any]", feedback.get("stats") or {})
        return ServerSnapshot(
            corpus_name=str(index["corpus_name"]),
            segment_count=int(index["segment_count"]),
            schema_version=int(index["schema_version"]),
            feature_spec_hash=str(index["feature_spec_hash"]),
            served={str(p["profile"]): p.get("model_version") for p in reranker["profiles"]},
            modes={str(p["profile"]): str(p["mode"]) for p in reranker["profiles"]},
            logger_enabled=bool(logger["enabled"]),
            feedback_enabled=bool(feedback["enabled"]),
            usable_for_training=bool(feedback["usable_for_training"]),
            counters={
                "impression_errors": int(feedback.get("impression_errors", 0)),
                "impressions_dropped": int(stats.get("impressions_dropped", 0)),
                "impression_write_errors": int(stats.get("impression_write_errors", 0)),
                "feature_log_dropped": int(logger.get("dropped", 0)),
                "feature_log_errors": int(logger.get("errors", 0)),
            },
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SimulationError(
            f"unexpected health answer ({type(exc).__name__}: {str(exc)[:80]})"
        ) from None


def search(
    transport: ApiTransport, body: Mapping[str, Any], profile: RankingProfile
) -> SearchReply:
    """``POST /v1/search``; the hits must be ranked ``1..n`` and served under ``profile``."""
    reply = transport.post(SEARCH_PATH, json=dict(body))
    if reply.status_code != 200:
        raise SearchFailedError(reply.status_code, _error_code(reply))
    data = _body(reply, "search")
    try:
        query_id = str(data["query_id"])
        served = str(data["ranking_profile"])
        version = data.get("model_version")
        hits = cast("list[dict[str, Any]]", data["hits"])
        ranks = [int(h["rank"]) for h in hits]
        ids = tuple(str(h["segment_id"]) for h in hits)
    except (KeyError, TypeError, ValueError) as exc:
        raise SimulationError(f"unexpected search answer ({type(exc).__name__})") from None
    if served != profile.value:
        raise SimulationError(f"asked for profile {profile.value}, served {served}")
    if ranks != list(range(1, len(hits) + 1)) or len(set(ids)) != len(ids):
        raise SimulationError(f"the hits of query {query_id} are not ranked 1..n without repeats")
    return SearchReply(query_id, None if version is None else str(version), ids)


def post_events(
    transport: ApiTransport, events: Sequence[FeedbackSubmission]
) -> tuple[FeedbackStatus, ...]:
    """``POST /v1/feedback`` with one batch; one status per event, in order."""
    reply = transport.post(
        FEEDBACK_PATH, json={"events": [e.model_dump(mode="json") for e in events]}
    )
    if reply.status_code != 200:
        code = _error_code(reply)
        hint = (
            " (the transport's base URL must name a loopback host, e.g. http://127.0.0.1:8000)"
            if code == "forbidden_host"
            else ""
        )
        raise SimulationError(f"feedback status {reply.status_code} ({code}){hint}")
    data = _body(reply, "feedback")
    try:
        outcomes = cast("list[dict[str, Any]]", data["outcomes"])
        ids = [str(o["event_id"]) for o in outcomes]
        statuses = tuple(FeedbackStatus(str(o["status"])) for o in outcomes)
    except (KeyError, TypeError, ValueError) as exc:
        raise SimulationError(f"unexpected feedback answer ({type(exc).__name__})") from None
    if ids != [e.event_id for e in events]:
        raise SimulationError("the feedback outcomes do not match the submitted events")
    return statuses
