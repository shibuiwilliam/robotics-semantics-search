"""Run directory of the simulator: descriptor, write-ahead journal and session manifest.

::

    <data_dir>/<output_root>/<run-id>/
        run.json        identity of the run; a resume with another identity is refused
        journal.jsonl   one JSON record per line, appended while the run progresses
        manifest.json   rebuilt from the journal at the end of every invocation (atomic)

**Write-ahead rule.** The record of a feedback session (server query id, seed episode, shown
segments, the events about to be sent) is durable BEFORE its first event is posted. So every
impression that can ever carry a label has its seed episode on record, also after a crash. A run
that did not finish has no complete manifest: use :func:`load_seed_episode_ids` (journals).

The files are local operational files and hold no path and no secret. A torn last line (a kill
during an append) is dropped; any other unreadable line is an error.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Annotated, Any, BinaryIO, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from robosearch.ltr._logging import layout
from robosearch.ltr._simulation.transport import SimulationError
from robosearch.schemas import FeedbackSubmission, RankingProfile

__all__ = [
    "DESCRIPTOR_FILE",
    "JOURNAL_FILE",
    "MANIFEST_FILE",
    "MANIFEST_SCHEMA",
    "FeedbackDone",
    "FeedbackSearch",
    "Record",
    "SessionError",
    "SessionJournal",
    "SessionManifest",
    "SessionQuery",
    "SwapSession",
    "canonical_sha256",
    "check_or_write_descriptor",
    "load_seed_episode_ids",
    "load_session_manifest",
    "read_journal",
    "write_json_atomic",
]

DESCRIPTOR_FILE: Final[str] = "run.json"
JOURNAL_FILE: Final[str] = "journal.jsonl"
MANIFEST_FILE: Final[str] = "manifest.json"
MANIFEST_SCHEMA: Final[str] = "robosearch-sim-session-v1"
_SHA_FIELD: Final[str] = "manifest_sha256"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    """Stable identity of a planned session: ``feedback:<profile>:<n>`` or ``swap:<n>``."""


class _Searched(_Record):
    """A session whose search was answered (the server assigned ``query_id``)."""

    query_id: str
    profile: RankingProfile
    tier1_query_id: str
    seed_episode_id: str
    example_episode_id: str | None = None
    model_version: str | None = None


class FeedbackSearch(_Searched):
    """Write-ahead record of a feedback session."""

    type: Literal["feedback"] = "feedback"
    segment_ids: tuple[str, ...]
    events: tuple[FeedbackSubmission, ...]


class FeedbackDone(_Record):
    """Every event of ``query_id`` was acknowledged by the server."""

    type: Literal["done"] = "done"
    query_id: str
    statuses: dict[str, int]


class SwapSession(_Searched):
    """One randomised impression: the server's rank-1 item (probe) shown at rank ``r``."""

    type: Literal["swap"] = "swap"
    attempt: int
    n_hits: int
    r: int | None
    probe_segment_id: str | None
    clicked: bool
    counted: bool
    """Part of the eta sample (a list shorter than ``swap.max_rank`` may be left out)."""


class SessionError(_Record):
    """A planned session without a search result. ``retry``: a later invocation runs it again
    (False: the query has nothing searchable or the API rejected the request)."""

    type: Literal["error"] = "error"
    profile: RankingProfile
    tier1_query_id: str
    message: str
    retry: bool


Record = Annotated[
    FeedbackSearch | FeedbackDone | SwapSession | SessionError, Field(discriminator="type")
]
_ADAPTER: Final[TypeAdapter[FeedbackSearch | FeedbackDone | SwapSession | SessionError]] = (
    TypeAdapter(Record)
)


def canonical_sha256(payload: object) -> str:
    """sha256 of the canonical JSON of ``payload``."""
    text = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Indented, key-sorted JSON through a temp file, fsync and ``os.replace``."""
    blob = (
        json.dumps(payload, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")

    def _write(handle: BinaryIO) -> None:
        handle.write(blob)

    layout.atomic_write(path, _write)


def read_journal(run_dir: Path) -> list[FeedbackSearch | FeedbackDone | SwapSession | SessionError]:
    """Every complete record of the run's journal, in order (empty without a journal)."""
    path = run_dir / JOURNAL_FILE
    if not path.is_file():
        return []
    lines = path.read_bytes().split(b"\n")
    out: list[FeedbackSearch | FeedbackDone | SwapSession | SessionError] = []
    for number, line in enumerate(lines[:-1], start=1):  # the last piece has no newline: torn
        try:
            out.append(_ADAPTER.validate_json(line))
        except ValidationError:
            raise SimulationError(f"{JOURNAL_FILE} line {number} is unreadable") from None
    return out


class SessionJournal:
    """Append-only writer of ``journal.jsonl`` (one writer per run directory)."""

    def __init__(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / JOURNAL_FILE
        if path.is_file():  # cut a torn tail, or the next record would be glued onto it
            blob = path.read_bytes()
            keep = blob.rfind(b"\n") + 1
            if keep != len(blob):
                os.truncate(path, keep)
        self._file = open(path, "ab")  # noqa: SIM115 - closed by close() / the with block
        layout.fsync_dir(run_dir)

    def __enter__(self) -> SessionJournal:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def append(self, record: BaseModel, *, durable: bool) -> None:
        """Append one record; ``durable``: fsync before returning."""
        self._file.write(record.model_dump_json().encode("utf-8") + b"\n")
        self._file.flush()
        if durable:
            os.fsync(self._file.fileno())

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()


def check_or_write_descriptor(run_dir: Path, descriptor: Mapping[str, Any]) -> bool:
    """Write ``run.json``, or check that it describes the same run. True: resumed."""
    path = run_dir / DESCRIPTOR_FILE
    wanted = cast("dict[str, Any]", json.loads(json.dumps(descriptor, allow_nan=False)))
    if not path.is_file():
        if (run_dir / JOURNAL_FILE).exists():
            raise SimulationError(f"the run directory has a journal but no {DESCRIPTOR_FILE}")
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, wanted)
        return False
    found = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
    if found != wanted:
        differs = sorted(k for k in {*found, *wanted} if found.get(k) != wanted.get(k))
        raise SimulationError(
            f"run id already used with another identity (differs in: {', '.join(differs)}); "
            "choose another run id"
        )
    return True


# ------------------------------------------------------------------------------ consumers
@dataclass(frozen=True, slots=True)
class SessionQuery:
    """One server query a run created."""

    query_id: str
    stream: str
    profile: str
    tier1_query_id: str
    seed_episode_id: str
    example_episode_id: str | None


@dataclass(frozen=True, slots=True, eq=False)
class SessionManifest:
    """A verified ``manifest.json``; ``raw`` is the whole document."""

    run_id: str
    status: str
    corpus: str
    eta_true: float
    queries: tuple[SessionQuery, ...]
    sha256: str
    behaviour_sha256: str
    raw: Mapping[str, Any]

    def seed_episode_ids(self) -> dict[str, str]:
        """``{server query id: seed episode id}``: ``Tier3Inputs.seed_episode_ids``."""
        return {q.query_id: q.seed_episode_id for q in self.queries}


def load_session_manifest(path: Path) -> SessionManifest:
    """Read ``manifest.json`` (or the run directory holding it) and verify its sha256."""
    target = path / MANIFEST_FILE if path.is_dir() else path
    try:
        raw = cast("dict[str, Any]", json.loads(target.read_text(encoding="utf-8")))
        if raw.get("schema") != MANIFEST_SCHEMA:
            raise SimulationError(f"{target.name} is not a {MANIFEST_SCHEMA} document")
        stored = str(raw[_SHA_FIELD])
        if canonical_sha256({k: v for k, v in raw.items() if k != _SHA_FIELD}) != stored:
            raise SimulationError(f"{target.name} does not match its sha256")
        queries = tuple(SessionQuery(**q) for q in cast("list[dict[str, Any]]", raw["queries"]))
        return SessionManifest(
            run_id=str(raw["run_id"]),
            status=str(raw["status"]),
            corpus=str(raw["corpus"]["name"]),
            eta_true=float(raw["click_model"]["eta_true"]),
            queries=queries,
            sha256=stored,
            behaviour_sha256=str(raw["behaviour_sha256"]),
            raw=raw,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SimulationError(f"cannot read the session manifest ({type(exc).__name__})") from None


def load_seed_episode_ids(run_dirs: Sequence[Path]) -> dict[str, str]:
    """``{server query id: seed episode id}`` of every search the runs journaled.

    Read from the journals, so unfinished runs are covered too. A training build over logs that
    simulated sessions wrote must receive the map of EVERY such run: a simulated query without
    its seed would be treated as real traffic (ADR-0008 D-4).
    """
    out: dict[str, str] = {}
    for run_dir in run_dirs:
        if not (run_dir / JOURNAL_FILE).is_file():
            raise SimulationError(f"no {JOURNAL_FILE} in run directory {run_dir.name!r}")
        for record in read_journal(run_dir):
            if isinstance(record, FeedbackSearch | SwapSession):
                known = out.setdefault(record.query_id, record.seed_episode_id)
                if known != record.seed_episode_id:
                    raise SimulationError(
                        f"query {record.query_id!r} is recorded with two seed episodes"
                    )
    return out
