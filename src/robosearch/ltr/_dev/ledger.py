"""The dev ledger: every val evaluation, counted (ADR-0019 D-9).

"Val is also the early-stopping and ``alpha`` fold, so val figures are optimistic; the report
counts every val evaluation made, including failed or repeated ones." Append-only JSONL
(``dev_ledger.jsonl`` in the report directory), one line per event:

* ``start``: written BEFORE the evaluation scores anything (kind, time, the inputs by hash);
* ``finish``: ``status`` ``ok`` or ``failed`` plus the report digest, appended afterwards;
* ``defect``: a recorded defect that releases exactly one further run of a once-only kind ("a
  rerun is allowed only for a defect, which is recorded").

A line is written with one ``write`` on an ``O_APPEND`` descriptor and fsynced, under a file lock
for the sequence number. Nothing is ever rewritten or deleted. A ledger that cannot be read or
written fails closed (no val evaluation proceeds). The decisions taken once (``ja-confirm``, D-5;
``augment-adopt``, D-6) are refused a second time, whatever happened to the first.

**One ledger per data directory (the count cannot be reset by changing directory).** Every report
directory has its own ``dev_ledger.jsonl``, so a fresh ``--report-dir`` would start at zero. A
ledger opened with ``peer_roots`` (the CLI passes ``<data_dir>/reports``, plus the default data
directory's ``reports`` when ``--data-dir`` overrides it) refuses to START its first val
evaluation, or to take a defect, while it holds no ``start`` record and ANOTHER ledger under those
roots holds at least one (:meth:`DevLedger.check_continuity`). Ledgers are compared by resolved
path (a symlink to the active report directory is the same ledger). The scan never enters the
frozen evidence directories (``reports/{p4-gate,p4-12,p3-06,p3-eval}``). Hence, once the first
val evaluation has been recorded, every later one goes to that same ledger, and the once-only
kinds stay once-only. Residual: two report directories racing for the very first evaluation, a
ledger outside every scanned root on a different data directory, or deleting the ledger file.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from filelock import FileLock

from robosearch.ltr._dev.guards import PROTECTED_REPORT_DIRS, DevInputError

__all__ = ["LEDGER_FILE", "ONCE_KINDS", "VAL_KINDS", "DevLedger", "Ticket", "find_ledgers"]

LEDGER_FILE: Final[str] = "dev_ledger.jsonl"
VAL_KINDS: Final[tuple[str, ...]] = (
    "ja-confirm",
    "augment-adopt",
    "criteria",
    "breakdown",
    "null-pass-share",
)
ONCE_KINDS: Final[frozenset[str]] = frozenset({"ja-confirm", "augment-adopt"})
_PRUNE: Final[frozenset[str]] = PROTECTED_REPORT_DIRS | {"tier2", "logs"}


@dataclass(frozen=True, slots=True)
class Ticket:
    """The ``start`` record of one val evaluation (pass it to :meth:`DevLedger.finish`)."""

    seq: int
    kind: str


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def find_ledgers(roots: Sequence[Path]) -> list[Path]:
    """Every ``dev_ledger.jsonl`` under ``roots`` (resolved, sorted, de-duplicated); symlinked
    directories are not followed and the protected evidence directories are never entered."""
    found: set[Path] = set()
    for root in roots:
        top = Path(root)
        if not top.is_dir():
            continue
        for current, dirs, files in os.walk(top, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in _PRUNE)
            if LEDGER_FILE in files:
                found.add((Path(current) / LEDGER_FILE).resolve())
    return sorted(found)


class DevLedger:
    """Append-only ledger under ``directory``."""

    def __init__(self, directory: Path | str, *, peer_roots: Sequence[Path] = ()) -> None:
        self._dir = Path(directory)
        self._path = self._dir / LEDGER_FILE
        self._peer_roots = tuple(Path(r) for r in peer_roots)

    # --------------------------------------------------------------------------- continuity
    def check_continuity(self) -> None:
        """Refuse an EMPTY ledger (no ``start`` record) while another ledger under the peer
        roots holds val evaluations (see the module docstring); no-op without peer roots."""
        if not self._peer_roots or self.val_evaluations() > 0:
            return
        own = self._path.resolve()
        active: list[tuple[str, int]] = []
        for path in find_ledgers(self._peer_roots):
            if path == own:
                continue
            n = DevLedger(path.parent).val_evaluations()
            if n > 0:
                active.append((path.parent.name, n))
        if active:
            where = ", ".join(f"{name} ({n} val evaluations)" for name, n in active)
            raise DevInputError(
                "this report directory has an empty dev ledger while another dev ledger of the "
                f"data directory already counts val evaluations: {where}; use that report "
                "directory (ADR-0019 D-9: the count of val evaluations cannot be reset by "
                "changing --report-dir)"
            )

    # -------------------------------------------------------------------------------- reading
    def records(self) -> list[dict[str, Any]]:
        """Every record in file order; a malformed line is an error (fail closed)."""
        if not self._path.is_file():
            return []
        out: list[dict[str, Any]] = []
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DevInputError(f"the dev ledger cannot be read ({type(exc).__name__})") from None
        for n, line in enumerate(text.splitlines(), start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                raise DevInputError(f"the dev ledger is corrupt at line {n}") from None
            if not isinstance(rec, dict) or "event" not in rec or "seq" not in rec:
                raise DevInputError(f"the dev ledger is corrupt at line {n}")
            out.append({str(k): v for k, v in rec.items()})  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        return out

    def val_evaluations(self) -> int:
        """Number of val evaluations started so far (failed and repeated ones included)."""
        return sum(1 for r in self.records() if r["event"] == "start")

    def summary(self) -> dict[str, Any]:
        recs = self.records()
        starts = [r for r in recs if r["event"] == "start"]
        return {
            "val_evaluations": len(starts),
            "by_kind": dict(sorted(Counter(str(r["kind"]) for r in starts).items())),
            "failed": sum(
                1 for r in recs if r["event"] == "finish" and r.get("status") == "failed"
            ),
            "defects": sum(1 for r in recs if r["event"] == "defect"),
        }

    def precheck(self, kind: str) -> None:
        """Every refusal :meth:`begin` would make for ``kind`` (unknown kind, a once-only kind
        already used, a fresh ledger that would reset the count), read-only: callers run it
        BEFORE they open anything; :meth:`begin` repeats it under the lock."""
        if kind not in VAL_KINDS:
            raise DevInputError(f"kind {kind!r} is not a val evaluation kind {list(VAL_KINDS)}")
        self.check_continuity()
        self._check_once(kind, self.records())

    @staticmethod
    def _check_once(kind: str, recs: Sequence[Mapping[str, Any]]) -> None:
        if kind not in ONCE_KINDS:
            return
        started = sum(1 for r in recs if r["event"] == "start" and r["kind"] == kind)
        allowed = 1 + sum(1 for r in recs if r["event"] == "defect" and r.get("kind") == kind)
        if started >= allowed:
            raise DevInputError(
                f"{kind} is decided once on the val fold (ADR-0019 D-5, D-6) and has already "
                "run; a rerun needs a recorded defect (record-defect)"
            )

    # -------------------------------------------------------------------------------- writing
    def begin(self, kind: str, details: Mapping[str, Any]) -> Ticket:
        """Record the start of a val evaluation BEFORE it scores anything.

        Refuses an unknown kind, a repeated once-only kind (``ja-confirm``, ``augment-adopt``; one
        per recorded defect more) and a fresh ledger that would reset the count
        (:meth:`check_continuity`), writing nothing in any case.
        """
        if kind not in VAL_KINDS:
            raise DevInputError(f"kind {kind!r} is not a val evaluation kind {list(VAL_KINDS)}")
        self.precheck(kind)  # early: a refused fresh directory is not even created
        with self._lock():
            self.check_continuity()
            recs = self.records()
            self._check_once(kind, recs)
            seq = len(recs) + 1
            self._append(
                {
                    "seq": seq,
                    "event": "start",
                    "kind": kind,
                    "fold": "val",
                    "at": _now(),
                    "details": dict(details),
                }
            )
        return Ticket(seq, kind)

    def finish(self, ticket: Ticket, *, status: str, digest: str | None) -> None:
        """Append the ``finish`` record (``ok`` / ``failed``) of ``ticket``."""
        if status not in ("ok", "failed"):
            raise DevInputError(f"unknown status {status!r}")
        with self._lock():
            self._append(
                {
                    "seq": len(self.records()) + 1,
                    "event": "finish",
                    "kind": ticket.kind,
                    "of": ticket.seq,
                    "status": status,
                    "digest": digest,
                    "at": _now(),
                }
            )

    def record_defect(self, kind: str, note: str) -> None:
        """Record a defect that releases one further run of a once-only ``kind`` (refused, like
        :meth:`begin`, in a fresh ledger while another ledger counts evaluations)."""
        if kind not in VAL_KINDS:
            raise DevInputError(f"kind {kind!r} is not a val evaluation kind {list(VAL_KINDS)}")
        if not note.strip():
            raise DevInputError("a defect needs a note")
        self.check_continuity()
        with self._lock():
            self.check_continuity()
            self._append(
                {
                    "seq": len(self.records()) + 1,
                    "event": "defect",
                    "kind": kind,
                    "note": note.strip(),
                    "at": _now(),
                }
            )

    # ------------------------------------------------------------------------------ internals
    def _lock(self) -> FileLock:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DevInputError(
                f"the dev ledger directory cannot be created ({type(exc).__name__}); failing closed"
            ) from None
        return FileLock(str(self._path) + ".lock")

    def _append(self, record: Mapping[str, Any]) -> None:
        line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, line)
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            raise DevInputError(
                f"the dev ledger cannot be written ({type(exc).__name__}); failing closed"
            ) from None
