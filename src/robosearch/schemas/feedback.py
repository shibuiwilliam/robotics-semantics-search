"""Feedback contract: user actions, impressions, A/B assignments and the sink Protocol.

ADR-0013 D-1 to D-5 (consumers also: ADR-0008 Tier 3 labels). Pure pydantic and standard
library. ``ltr/feedback_log.py`` implements :class:`FeedbackSink`, ``api/serving.py`` builds and
injects it, and ``api/`` imports only this contract (``api/`` writes no files).

Who creates what: a client sends :class:`FeedbackSubmission`; the server adds ``received_at``
(:class:`FeedbackEvent`) and records :class:`ImpressionRecord` / :class:`AssignmentRecord` itself.
No client input ever supplies ranks, model versions or arms.

Feedback log layout
-------------------
Root: ``Settings.feedback_logs_dir`` (``<data_dir>/logs/feedback``)::

    impressions/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
    assignments/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
    events/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet

* ``<seq>``: decimal counter zero-padded to at least 6 digits; ``<uuid32>``: 32 lower-case hex.
  Name patterns, hidden temp files and the atomic write (fsync, ``os.replace``, directory fsync)
  are those of the search log (``ltr/_logging/layout.py``). Readers open only final names.
* ``dt`` is the UTC calendar date of the rows' ``timestamp``. One accepted event batch is ONE
  file, and the server stamps ONE ``received_at`` on all events of a request.
* One row per record. Columns (strings unless stated; ``timestamp`` is int64 microseconds since
  the Unix epoch, UTC)::

      impressions  query_id, timestamp, ranking_profile, model_version (nullable), record_json
      assignments  query_id, timestamp, ranking_profile, model_version (nullable: the arm's),
                   record_json
      events       event_id, query_id, segment_id, timestamp (= received_at), record_json

* ``record_json`` is ``model_dump_json()`` of the record below. It is authoritative (readers
  validate it through the model); the other columns are copies for filtering.
* Total order for duplicates: ``(timestamp, dt, file name, row index)``. Impressions and
  assignments keep the LAST row per ``query_id``; events keep the FIRST row per ``event_id``.

Join keys (orphans are counted and excluded)::

    QueryLogRecord / FeatureLog (search log)       query_id
    ImpressionRecord <-> QueryLogRecord            query_id
    ImpressionRecord.items <-> FeatureLog          (query_id, segment_id = candidate_id)
    AssignmentRecord <-> ImpressionRecord          query_id
    FeedbackEvent <-> ImpressionRecord             (query_id, segment_id)

Promoted pointer (informative: an L5 format owned by ``ltr/``, ADR-0013 D-7)
----------------------------------------------------------------------------
``<data_dir>/models/<profile>/PROMOTED.json``; examples in ``tests/fixtures/phase4/``. There is
no L1 model for it. Details D-7 leaves open, fixed here:

* every key named in D-7 is present (``null`` where not applicable) and there is no other key;
  ``demotions`` is ``[]`` when empty;
* ``version`` and ``control_version`` are model DIRECTORY names under ``models/<profile>/``; a
  masked twin is located by ``masked_model_sha256`` under ``models-masked/<profile>/`` (its
  directory name differs from that of the full model);
* ``version`` null: ``model_sha256``, ``manifest_sha256``, ``masked_model_sha256`` and
  ``evidence`` are null (also inside ``previous``); ``control_version`` null: the ``control_*``
  hashes and ``control_evidence`` are null;
* ``written_at`` is UTC ``YYYY-MM-DDTHH:MM:SS.ffffffZ``;
* ``pointer_sha256`` is the sha256 hex of ``json.dumps(body, sort_keys=True,
  separators=(",", ":"), allow_nan=False).encode("utf-8")`` where ``body`` is the object without
  ``pointer_sha256`` (``ensure_ascii`` stays True, as for ``manifest_sha256``); the formatting
  of the file itself is free;
* ``experiment.experiment_id`` is :func:`experiment_id_of` of ``(profile,
  experiment.control_version, version, experiment.treatment_share_bp)``: directory names, NOT
  the ``model_version`` strings of responses and :class:`AssignmentRecord`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .episode import NonEmptyStr, UlidStr
from .ltr import RankingProfile

FEEDBACK_SCHEMA_VERSION: Final = 1
MAX_IMPRESSION_ITEMS: Final[int] = 200
MAX_FEEDBACK_BATCH: Final[int] = 100
"""Most events of one ``/v1/feedback`` request (the route enforces 1..this)."""
MAX_EVENTS_PER_QUERY: Final[int] = 1_000
"""Accepted events per ``query_id``; further ones get ``query_limit`` (ADR-0013 D-4)."""
MAX_WATCHED_SEC: Final[float] = 3600.0
AB_BUCKETS: Final[int] = 10_000

SEGMENT_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
"""Segment ids look like ``<episode ULID>:<segment type>:<n>``; the pattern keeps ids short and
free of separators and control characters."""
QUERY_ID_PATTERN: Final[str] = SEGMENT_ID_PATTERN
EVENT_ID_PATTERN: Final[str] = r"^[0-9a-f]{32}$"
EXPERIMENT_ID_PATTERN: Final[str] = r"^[0-9a-f]{12}$"

SegmentIdStr = Annotated[str, StringConstraints(pattern=SEGMENT_ID_PATTERN)]
QueryIdStr = Annotated[str, StringConstraints(pattern=QUERY_ID_PATTERN)]
EventIdStr = Annotated[str, StringConstraints(pattern=EVENT_ID_PATTERN)]
ExperimentIdStr = Annotated[str, StringConstraints(pattern=EXPERIMENT_ID_PATTERN)]

_WatchedSec = Annotated[
    float, Field(strict=True, ge=0.0, le=MAX_WATCHED_SEC, allow_inf_nan=False)
]  # strict: a bool or a numeric string from an untrusted client is not a duration


def assignment_bucket(experiment_id: str, query_id: str) -> int:
    """A/B bucket in ``[0, AB_BUCKETS)``: a pure function of the two ids (ADR-0013 D-1)."""
    digest = hashlib.sha256(f"{experiment_id}|{query_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % AB_BUCKETS


def experiment_id_of(
    profile: RankingProfile,
    control_version: str | None,
    treatment_version: str | None,
    share_bp: int,
) -> str:
    """12-hex experiment id; a ``None`` version is the RRF arm (ADR-0013 D-1).

    The versions are the pointer's model directory names (see the module docstring).
    """
    text = f"{profile}|{control_version or 'rrf'}|{treatment_version or 'rrf'}|{share_bp}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class FeedbackAction(StrEnum):
    play = "play"
    bookmark = "bookmark"
    export = "export"


class EntryPoint(StrEnum):
    """The search entry point that produced an impression."""

    search = "search"
    example = "example"
    similar = "similar"


class AssignmentArm(StrEnum):
    control = "control"
    treatment = "treatment"


class FeedbackStatus(StrEnum):
    """Per-event result of :meth:`FeedbackSink.record_events`."""

    accepted = "accepted"
    duplicate = "duplicate"
    conflict = "conflict"
    unknown_query = "unknown_query"
    not_displayed = "not_displayed"
    query_limit = "query_limit"


class FeedbackSubmission(BaseModel):
    """One user action as the CLIENT sends it. These fields are the "client fields" of D-4.

    ``event_id`` is the idempotency key. ``watched_sec`` is required iff ``action`` is ``play``
    and must be null otherwise. ``client_timestamp`` is informational: it never orders events or
    determines a label.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: EventIdStr
    query_id: QueryIdStr
    segment_id: SegmentIdStr
    action: FeedbackAction
    watched_sec: _WatchedSec | None = None
    client_timestamp: AwareDatetime | None = None

    @model_validator(mode="after")
    def _watched_iff_play(self) -> FeedbackSubmission:
        if self.action is FeedbackAction.play:
            if self.watched_sec is None:
                raise ValueError("watched_sec is required for action 'play'")
        elif self.watched_sec is not None:
            raise ValueError(f"watched_sec must be null for action {self.action.value!r}")
        return self


class FeedbackEvent(FeedbackSubmission):
    """The stored record: a submission plus what the server adds."""

    schema_version: Literal[1] = FEEDBACK_SCHEMA_VERSION
    received_at: AwareDatetime


class FeedbackOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: EventIdStr
    status: FeedbackStatus


class ImpressionItem(BaseModel):
    """One displayed hit; ``rank`` is the 1-based displayed position."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: SegmentIdStr
    episode_id: UlidStr
    rank: int = Field(ge=1, le=MAX_IMPRESSION_ITEMS)


class ImpressionRecord(BaseModel):
    """What one query displayed (server-side; authoritative for the displayed ranks).

    ``model_version`` is the version that scored THIS query (``None``: RRF order). ``items`` are
    in display order with ranks exactly ``1..n``; segment ids are unique. A query without hits
    has no impression.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = FEEDBACK_SCHEMA_VERSION
    query_id: QueryIdStr
    timestamp: AwareDatetime
    entry_point: EntryPoint
    ranking_profile: RankingProfile
    model_version: NonEmptyStr | None
    corpus_name: NonEmptyStr
    items: tuple[ImpressionItem, ...] = Field(min_length=1, max_length=MAX_IMPRESSION_ITEMS)

    @model_validator(mode="after")
    def _display_list(self) -> ImpressionRecord:
        if [item.rank for item in self.items] != list(range(1, len(self.items) + 1)):
            raise ValueError("item ranks must be exactly 1..n in order")
        if len({item.segment_id for item in self.items}) != len(self.items):
            raise ValueError("item segment_ids must be unique")
        return self


class AssignmentRecord(BaseModel):
    """The A/B assignment of one query (only for a profile with an active experiment).

    ``bucket`` must equal :func:`assignment_bucket` of ``(experiment_id, query_id)`` and ``arm``
    is ``treatment`` iff ``bucket < treatment_share_bp``. A ``None`` arm version is the RRF arm.
    :attr:`model_version` is the assigned arm's version (a property, not serialized).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = FEEDBACK_SCHEMA_VERSION
    query_id: QueryIdStr
    timestamp: AwareDatetime
    ranking_profile: RankingProfile
    experiment_id: ExperimentIdStr
    treatment_share_bp: int = Field(ge=1, le=AB_BUCKETS - 1)
    bucket: int = Field(ge=0, le=AB_BUCKETS - 1)
    arm: AssignmentArm
    control_model_version: NonEmptyStr | None
    treatment_model_version: NonEmptyStr | None

    @model_validator(mode="after")
    def _deterministic(self) -> AssignmentRecord:
        expected = assignment_bucket(self.experiment_id, self.query_id)
        if self.bucket != expected:
            raise ValueError(
                f"bucket must be assignment_bucket(experiment_id, query_id)={expected}"
            )
        if (self.arm is AssignmentArm.treatment) != (self.bucket < self.treatment_share_bp):
            raise ValueError("arm must be 'treatment' iff bucket < treatment_share_bp")
        return self

    @property
    def model_version(self) -> str | None:
        """The model version of the assigned arm (``None``: RRF)."""
        if self.arm is AssignmentArm.treatment:
            return self.treatment_model_version
        return self.control_model_version


@runtime_checkable
class FeedbackSink(Protocol):
    """Durable store of impressions, assignments and feedback events. Thread-safe."""

    def record_impression(
        self, impression: ImpressionRecord, assignment: AssignmentRecord | None = None
    ) -> bool:
        """Queue one impression (and its assignment) for asynchronous writing; NEVER raises.

        ``True``: accepted, and immediately visible to :meth:`record_events` (durable only after
        :meth:`flush` / :meth:`close`). ``False``: dropped and counted; nothing of the call is
        written or visible (queue full, sink closed, or an ``assignment`` whose ``query_id`` or
        ``ranking_profile`` differs from the impression's).
        """
        ...

    def record_events(self, events: Sequence[FeedbackEvent]) -> tuple[FeedbackOutcome, ...]:
        """One outcome per event, in input order; accepted events are DURABLE on return.

        Each event gets the first status that applies:

        1. its ``event_id`` was already accepted (in the log or earlier in this batch):
           ``duplicate`` if all :class:`FeedbackSubmission` fields are equal, else ``conflict``
           (``received_at`` is not compared);
        2. ``unknown_query``: no impression for ``query_id``;
        3. ``not_displayed``: ``segment_id`` is not an item of that impression;
        4. ``query_limit``: ``MAX_EVENTS_PER_QUERY`` events of the query are already accepted;
        5. ``accepted``.

        Only accepted events are written and use up their ``event_id`` (a rejected one may be
        sent again). Raises :class:`~robosearch.schemas.errors.FeedbackWriteError` if the batch
        cannot be made durable or the sink is closed: then nothing of the batch is acknowledged
        or remembered. An empty batch returns ``()``.
        """
        ...

    def stats(self) -> Mapping[str, int]:
        """Counters, including drops. Key names belong to the implementation."""
        ...

    def flush(self, timeout_sec: float = 30.0) -> bool:
        """``True`` iff everything accepted before the call is durable within ``timeout_sec``."""
        ...

    def close(self) -> None:
        """Flush and release resources; idempotent."""
        ...
