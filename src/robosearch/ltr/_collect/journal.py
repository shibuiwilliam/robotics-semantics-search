"""Run descriptor and append-only journal of a collection run (local operational files).

``<log root>/collect_run.json`` pins what the log root belongs to (corpus, Tier 1 qrels version and
manifest hash, ``FEATURE_SPEC`` hash, collect config hash): resuming into a log root with another
descriptor raises :class:`RunMismatchError` (rows of two different query sets must never mix).

``<log root>/collect_journal.jsonl`` gets one JSON line per query, appended and ``fsync``ed only
AFTER the logger made that query's rows visible. A query is FINISHED when its last journal line
says ``ok`` and the number of logged rows equals ``n_candidates`` (a rerun of a half-logged query
is therefore harmless: readers keep the last row per ``(query, candidate)``), ``empty`` (the search
returned no candidate; deterministic) or ``skipped`` (the query cannot be turned into a search,
like a waveform shorter than the DTW minimum; deterministic). An ``error`` line is retried on
resume. A torn last line (crash mid-write) is ignored. The files hold no absolute paths and no
secrets.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, cast

from robosearch.ltr._logging.layout import atomic_write

__all__ = [
    "JOURNAL_FILE",
    "RUN_FILE",
    "Journal",
    "JournalEntry",
    "RunDescriptor",
    "RunMismatchError",
    "check_or_write_descriptor",
]

JOURNAL_FILE: Final[str] = "collect_journal.jsonl"
RUN_FILE: Final[str] = "collect_run.json"
Status = Literal["ok", "empty", "skipped", "error"]


class RunMismatchError(RuntimeError):
    """The log root was started for another corpus / qrels / FEATURE_SPEC / config."""


@dataclass(frozen=True, slots=True)
class RunDescriptor:
    run_id: str
    corpus: str
    qrels_version: str
    qrels_manifest_sha256: str
    feature_spec_hash: str
    config_sha256: str


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """One finished (or failed) query."""

    query_id: str
    status: Status
    profile: str
    route: str
    n_candidates: int = 0
    seconds: float = 0.0
    notes: tuple[str, ...] = ()
    error: str | None = None
    extra: Mapping[str, float] = field(default_factory=lambda: {})

    def to_json(self) -> str:
        data = asdict(self)
        data["notes"] = list(self.notes)
        data["extra"] = dict(self.extra)
        return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, line: str) -> JournalEntry:
        raw = cast("dict[str, Any]", json.loads(line))
        return cls(
            query_id=str(raw["query_id"]),
            status=cast("Status", raw["status"]),
            profile=str(raw["profile"]),
            route=str(raw["route"]),
            n_candidates=int(raw.get("n_candidates", 0)),
            seconds=float(raw.get("seconds", 0.0)),
            notes=tuple(str(n) for n in raw.get("notes", ())),
            error=None if raw.get("error") is None else str(raw["error"]),
            extra={
                str(k): float(v) for k, v in cast("dict[str, Any]", raw.get("extra", {})).items()
            },
        )


def check_or_write_descriptor(root: Path, descriptor: RunDescriptor) -> bool:
    """Write the descriptor of a fresh log root; verify it on an existing one.

    Returns True when the root already belonged to this run (resume). Raises
    :class:`RunMismatchError` on any difference.
    """
    path = root / RUN_FILE
    blob = (json.dumps(asdict(descriptor), sort_keys=True, indent=2) + "\n").encode("utf-8")
    if path.is_file():
        try:
            parsed: object = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):  # empty, truncated, binary or unreadable
            parsed = None
        if not isinstance(parsed, dict):
            raise RunMismatchError(
                f"the run descriptor {RUN_FILE} of the log root of run {descriptor.run_id!r} is "
                "corrupt or empty (an interrupted first write?); use a new run id or remove the "
                "log root"
            )
        stored = cast("dict[str, Any]", parsed)
        diff = sorted(k for k, v in asdict(descriptor).items() if stored.get(k) != v)
        if diff:
            raise RunMismatchError(
                f"log root of run {descriptor.run_id!r} belongs to another run "
                f"(differs in {diff}); "
                "use a new run id"
            )
        return True

    # unique temp name, fsync, atomic rename: a crash never leaves a half-written descriptor
    def _write(handle: BinaryIO) -> None:
        handle.write(blob)

    atomic_write(path, _write)
    return False


class Journal:
    """Append-only, fsynced journal (thread-safe appends; the last line per query wins)."""

    def __init__(self, root: Path) -> None:
        self._path = root / JOURNAL_FILE
        self._lock = threading.Lock()

    def append(self, entries: list[JournalEntry]) -> None:
        if not entries:
            return
        # a leading newline isolates the batch from a torn last line left by a crash
        data = ("\n" + "".join(e.to_json() + "\n" for e in entries)).encode("utf-8")
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, data)
                os.fsync(fd)
            finally:
                os.close(fd)

    def read(self) -> dict[str, JournalEntry]:
        """``{query_id: last entry}``; undecodable (torn) lines are skipped."""
        out: dict[str, JournalEntry] = {}
        if not self._path.is_file():
            return out
        with self._path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = JournalEntry.from_json(line)
                except (ValueError, KeyError, TypeError):
                    continue
                out[entry.query_id] = entry
        return out
