"""The append-only promotion ledger ``reports/p4-gate/ledger.jsonl`` (ADR-0013 D-9).

One JSON object per line: ``{schema, seq, at, kind, body}``. ``seq`` is 1, 2, ... without gaps.
Appends happen under a file lock, are written with one ``write`` and fsynced before returning.

Reading fails closed (:class:`LedgerUnreadableError`) on an unreadable file, a malformed or unknown
complete line, or a gap in ``seq``. ONE exception: a final fragment without a newline is what a
crash during an append leaves behind; that entry was never committed (``append`` had not returned),
so readers ignore it and the next append removes it. The ledger is an honesty control on one data
directory, not tamper protection.

An ABSENT ledger is empty only in a data directory without gate history. :meth:`Ledger.of` (used by
every command, the resolver's status report and the training build) also fails closed on a missing
ledger when a pointer refers to a gate run (or cannot be read) or ``reports/p4-gate/sets/`` is not
empty, and on an EMPTY one when a pointer refers to a gate run. Registration therefore creates the
empty ledger (:meth:`Ledger.create`) before it writes its first set record.

Everything D-9 and D-13 ask for is derived from the entries by :class:`LedgerView`: registrations,
looks (distinct look keys, started / resumed / ended runs), verdicts of record, closed sets and
the last runs per profile. A look's verdicts of record, demotions and closing travel INSIDE its one
``look_end`` entry, so they are recorded together or not at all.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from robosearch.ltr._export.fsio import fsync_dir
from robosearch.ltr._promotion.errors import LedgerUnreadableError, LedgerWriteError
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.pointer import Demotion, RestoredModel, read_pointer
from robosearch.schemas import RankingProfile

__all__ = [
    "LEDGER_SCHEMA",
    "BootstrapBody",
    "Ledger",
    "LedgerHistory",
    "LedgerModel",
    "LedgerRecord",
    "LedgerView",
    "Look",
    "LookEndBody",
    "LookResumeBody",
    "LookStartBody",
    "NegativeControlBody",
    "RecordedVerdict",
    "RegistrationBody",
    "RollbackBody",
    "RunRejectedBody",
    "ShareBody",
    "VerdictEntry",
    "VerdictOfRecord",
]

LEDGER_SCHEMA: Final[str] = "robosearch-gate-ledger-v1"
_LOCK_TIMEOUT_SEC: Final[float] = 30.0
ModelRole = Literal["candidate", "served", "control"]
Verdict = Literal["PASS", "FAIL", "CONDITIONAL", "not_evaluable"]
RecordedVerdict = Literal["PASS", "FAIL", "CONDITIONAL"]
CandidateDecision = Literal["promote", "refuse", "not_evaluable"]
PointerChange = Literal["promotion", "demotion", "none"]
_Count = Annotated[int, Field(ge=1)]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LedgerModel(_Frozen):
    """A model a run evaluated (identified by the sha256 of its text)."""

    role: ModelRole
    version: str
    model_sha256: str
    masked_model_sha256: str | None


class RegistrationBody(_Frozen):
    kind: Literal["registration"] = "registration"
    eval_set_id: str
    record_sha256: str
    corpus_name: str
    run_seed: int


class RunRejectedBody(_Frozen):
    kind: Literal["run_rejected"] = "run_rejected"
    profile: RankingProfile
    eval_set_id: str
    run_id: str
    candidate_version: str
    candidate_sha256: str | None
    negative_control: bool
    reasons: tuple[str, ...]


class _LookBody(_Frozen):
    profile: RankingProfile
    eval_set_id: str
    run_id: str
    look_no: _Count
    look_key: str
    rules_sha256: str
    candidate: LedgerModel
    served: tuple[LedgerModel, ...]
    pointer_sha256_before: str | None
    ab_share_bp: int


class LookStartBody(_LookBody):
    kind: Literal["look_start"] = "look_start"


class LookResumeBody(_LookBody):
    kind: Literal["look_resume"] = "look_resume"


class VerdictEntry(_Frozen):
    """One model's table verdict against RRF in one look."""

    role: ModelRole
    version: str
    model_sha256: str
    computed: Verdict
    effective: Verdict
    from_record: bool
    reasons: tuple[str, ...]


class VerdictOfRecord(_Frozen):
    model_sha256: str
    verdict: RecordedVerdict


class LookEndBody(_Frozen):
    kind: Literal["look_end"] = "look_end"
    profile: RankingProfile
    eval_set_id: str
    run_id: str
    look_no: _Count
    look_key: str
    report_sha256: str
    quality_digest: str
    qrels_sha256: str
    candidate_decision: CandidateDecision
    action: PointerChange
    verdicts: tuple[VerdictEntry, ...]
    verdicts_of_record: tuple[VerdictOfRecord, ...]
    demotions: tuple[Demotion, ...]
    closes_set: bool
    pointer_sha256_before: str | None
    pointer_sha256_after: str | None
    reasons: tuple[str, ...]
    recovered: bool = False


class NegativeControlBody(_Frozen):
    kind: Literal["negative_control"] = "negative_control"
    profile: RankingProfile
    eval_set_id: str
    run_id: str
    candidate: LedgerModel
    served: tuple[LedgerModel, ...]
    report_sha256: str
    quality_digest: str
    candidate_decision: CandidateDecision
    satisfies_promote_rule: bool
    pointer_sha256_before: str | None
    pointer_sha256_after: str | None


class BootstrapBody(_Frozen):
    kind: Literal["bootstrap"] = "bootstrap"
    profile: RankingProfile
    version: str
    model_sha256: str
    evidence_run: str
    pointer_sha256: str


class ShareBody(_Frozen):
    kind: Literal["share"] = "share"
    profile: RankingProfile
    share_bp: int
    experiment_id: str | None
    pointer_sha256_before: str | None
    pointer_sha256_after: str


class RollbackBody(_Frozen):
    kind: Literal["rollback"] = "rollback"
    profile: RankingProfile
    to_rrf: bool
    restore_demoted: bool
    restored: tuple[RestoredModel, ...]
    pointer_sha256_before: str | None
    pointer_sha256_after: str


Body = (
    RegistrationBody
    | RunRejectedBody
    | LookStartBody
    | LookResumeBody
    | LookEndBody
    | NegativeControlBody
    | BootstrapBody
    | ShareBody
    | RollbackBody
)
_BODIES: Final[dict[str, type[Body]]] = {
    "registration": RegistrationBody,
    "run_rejected": RunRejectedBody,
    "look_start": LookStartBody,
    "look_resume": LookResumeBody,
    "look_end": LookEndBody,
    "negative_control": NegativeControlBody,
    "bootstrap": BootstrapBody,
    "share": ShareBody,
    "rollback": RollbackBody,
}


@dataclass(frozen=True, slots=True)
class LedgerRecord:
    seq: int
    at: str
    body: Body


@dataclass(frozen=True, slots=True)
class Look:
    """One counted look: every start / resume of one look key and the ends of those runs."""

    look_no: int
    look_key: str
    eval_set_id: str
    profile: RankingProfile
    starts: tuple[LedgerRecord, ...]
    ends: tuple[LedgerRecord, ...]

    @property
    def last_start(self) -> LookStartBody | LookResumeBody:
        return cast("LookStartBody | LookResumeBody", self.starts[-1].body)

    @property
    def last_end(self) -> LookEndBody | None:
        return cast("LookEndBody", self.ends[-1].body) if self.ends else None

    @property
    def complete(self) -> bool:
        """The latest start / resume has its ``look_end``."""
        wanted = self.last_start.run_id
        return any(cast("LookEndBody", e.body).run_id == wanted for e in self.ends)

    @property
    def models(self) -> tuple[LedgerModel, ...]:
        body = self.last_start
        return (body.candidate, *body.served)

    @property
    def last_seq(self) -> int:
        return max(r.seq for r in (*self.starts, *self.ends))


@dataclass(frozen=True, slots=True)
class LedgerView:
    """The parsed ledger and the questions the gate asks it."""

    records: tuple[LedgerRecord, ...] = ()

    @property
    def next_seq(self) -> int:
        return len(self.records) + 1

    def registrations(self) -> dict[str, RegistrationBody]:
        out: dict[str, RegistrationBody] = {}
        for record in self.records:
            if isinstance(record.body, RegistrationBody):
                out.setdefault(record.body.eval_set_id, record.body)
        return out

    def looks(
        self, eval_set_id: str | None = None, profile: RankingProfile | None = None
    ) -> tuple[Look, ...]:
        """Counted looks in order of their first start (filtered by set / profile)."""
        grouped: dict[tuple[str, str, str], list[LedgerRecord]] = {}
        for record in self.records:
            body = record.body
            if not isinstance(body, LookStartBody | LookResumeBody | LookEndBody):
                continue
            if eval_set_id is not None and body.eval_set_id != eval_set_id:
                continue
            if profile is not None and body.profile is not profile:
                continue
            key = (body.eval_set_id, body.profile.value, body.look_key)
            grouped.setdefault(key, []).append(record)
        out: list[Look] = []
        for (set_id, name, key_), records in grouped.items():
            starts = tuple(r for r in records if isinstance(r.body, LookStartBody | LookResumeBody))
            ends = tuple(r for r in records if isinstance(r.body, LookEndBody))
            number = cast("LookStartBody", starts[0].body).look_no
            out.append(Look(number, key_, set_id, RankingProfile(name), starts=starts, ends=ends))
        return tuple(sorted(out, key=lambda look: look.starts[0].seq))

    def find_look(self, eval_set_id: str, profile: RankingProfile, look_key: str) -> Look | None:
        return next((x for x in self.looks(eval_set_id, profile) if x.look_key == look_key), None)

    def unfinished_runs(self) -> tuple[LookStartBody | LookResumeBody, ...]:
        """Every start / resume whose run has no ``look_end``."""
        ended = {r.body.run_id for r in self.records if isinstance(r.body, LookEndBody)}
        return tuple(
            r.body
            for r in self.records
            if isinstance(r.body, LookStartBody | LookResumeBody) and r.body.run_id not in ended
        )

    def verdict_of_record(
        self, eval_set_id: str, profile: RankingProfile, model_sha256: str
    ) -> RecordedVerdict | None:
        """The FIRST complete PASS / FAIL / CONDITIONAL of the model for this set and profile."""
        for record in self.records:
            body = record.body
            if (
                isinstance(body, LookEndBody)
                and body.eval_set_id == eval_set_id
                and body.profile is profile
            ):
                for entry in body.verdicts_of_record:
                    if entry.model_sha256 == model_sha256:
                        return entry.verdict
        return None

    def latest_verdict_of_record(
        self, profile: RankingProfile, model_sha256: str
    ) -> tuple[RecordedVerdict, str, str] | None:
        """``(verdict, eval_set_id, run_id)`` of the newest verdict of record on any set."""
        for record in reversed(self.records):
            body = record.body
            if isinstance(body, LookEndBody) and body.profile is profile:
                for entry in body.verdicts_of_record:
                    if entry.model_sha256 == model_sha256:
                        return entry.verdict, body.eval_set_id, body.run_id
        return None

    def is_closed(self, eval_set_id: str, profile: RankingProfile) -> bool:
        return any(
            isinstance(r.body, LookEndBody)
            and r.body.closes_set
            and r.body.eval_set_id == eval_set_id
            and r.body.profile is profile
            for r in self.records
        )

    def end_of_run(self, run_id: str) -> LookEndBody | NegativeControlBody | None:
        for record in self.records:
            body = record.body
            if isinstance(body, LookEndBody | NegativeControlBody) and body.run_id == run_id:
                return body
        return None

    def start_of_run(self, run_id: str) -> LookStartBody | LookResumeBody | None:
        for record in self.records:
            body = record.body
            if isinstance(body, LookStartBody | LookResumeBody) and body.run_id == run_id:
                return body
        return None

    def last_counted_look_including(
        self, profile: RankingProfile, model_sha256: str
    ) -> Look | None:
        """The most recent counted look (by its latest entry) that evaluated the model."""
        matches = [
            look
            for look in self.looks(profile=profile)
            if any(m.model_sha256 == model_sha256 for m in look.models)
        ]
        return max(matches, key=lambda look: look.last_seq) if matches else None

    def last_gate_record(self, profile: RankingProfile) -> LedgerRecord | None:
        """The newest look entry or rejected run of ``profile`` (negative controls excluded)."""
        for record in reversed(self.records):
            body = record.body
            if isinstance(body, LookStartBody | LookResumeBody | LookEndBody):
                if body.profile is profile:
                    return record
            elif (
                isinstance(body, RunRejectedBody)
                and body.profile is profile
                and not body.negative_control
            ):
                return record
        return None


def _parse_line(raw: bytes, expected_seq: int) -> LedgerRecord:
    try:
        loaded: object = json.loads(raw.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("not an object")
        entry = cast("dict[str, Any]", loaded)
        if set(entry) != {"schema", "seq", "at", "kind", "body"}:
            raise ValueError("unexpected keys")
        if entry["schema"] != LEDGER_SCHEMA:
            raise ValueError("unknown schema")
        seq = entry["seq"]
        if type(seq) is not int or seq != expected_seq:
            raise ValueError(f"sequence gap: expected {expected_seq}")
        model = _BODIES.get(str(entry["kind"]))
        if model is None:
            raise ValueError("unknown entry kind")
        body = model.model_validate_json(json.dumps(entry["body"]))
        if body.kind != entry["kind"]:
            raise ValueError("kind mismatch")
        return LedgerRecord(seq, str(entry["at"]), body)
    except (ValueError, ValidationError, RecursionError) as exc:
        detail = "invalid entry body" if isinstance(exc, ValidationError) else str(exc)
        raise LedgerUnreadableError(
            f"the ledger is unreadable at line {expected_seq}: {detail}"
        ) from None


def _check_ends(records: Sequence[LedgerRecord]) -> None:
    """Every ``look_end`` closes an earlier start / resume of the same look, once."""
    open_runs: dict[str, tuple[str, str, str]] = {}
    for record in records:
        body = record.body
        if isinstance(body, LookStartBody | LookResumeBody):
            open_runs[body.run_id] = (body.eval_set_id, body.profile.value, body.look_key)
        elif isinstance(body, LookEndBody):
            expected = open_runs.pop(body.run_id, None)
            if expected != (body.eval_set_id, body.profile.value, body.look_key):
                raise LedgerUnreadableError(
                    f"the ledger is inconsistent at line {record.seq}: a look_end without "
                    "its look_start"
                )


@dataclass(frozen=True, slots=True)
class LedgerHistory:
    """What shows that a data directory has had a ledger, so that an absent one was lost."""

    models: Path
    sets_dir: Path

    def pointer_trace(self) -> str | None:
        """A pointer that refers to a gate run, or one that cannot be read (it may)."""
        for profile in RankingProfile:
            read = read_pointer(self.models, profile)
            if read.status == "invalid":
                return f"the pointer of {profile.value} cannot be read (it may refer to gate runs)"
            if read.pointer is not None and read.pointer.names_gate_run():
                return f"the pointer of {profile.value} refers to gate runs"
        return None

    def sets_trace(self) -> str | None:
        """Anything under ``sets/``; a directory that cannot be listed counts."""
        try:
            found = next(iter(self.sets_dir.iterdir()), None)
        except FileNotFoundError:
            return None
        except OSError as exc:
            return f"reports/p4-gate/sets/ cannot be listed ({exc.strerror})"
        return None if found is None else "reports/p4-gate/sets/ is not empty"


class Ledger:
    """Reader and appender of one ledger file.

    ``history`` makes a missing ledger fail closed (see the module docstring); without it (a bare
    file, as in unit tests of the format) an absent file is an empty ledger.
    """

    def __init__(self, path: Path, *, history: LedgerHistory | None = None) -> None:
        self.path = Path(path)
        self.history = history

    @classmethod
    def of(cls, paths: PromotionPaths) -> Ledger:
        """The ledger of a data directory, guarded against having been lost."""
        return cls(paths.ledger, history=LedgerHistory(paths.models, paths.sets_dir))

    def _bytes(self) -> tuple[bytes, bool]:
        """``(content, absent)``."""
        try:
            return self.path.read_bytes(), False
        except FileNotFoundError:
            if os.path.lexists(self.path):
                raise LedgerUnreadableError("the ledger cannot be read") from None
            return b"", True
        except OSError as exc:
            raise LedgerUnreadableError(f"the ledger cannot be read ({exc.strerror})") from None

    def _load(self) -> tuple[bytes, tuple[LedgerRecord, ...], int]:
        """``(content, records, length of the committed prefix)``; fails closed on a lost ledger."""
        data, absent = self._bytes()
        records, end = self._parse(data)
        if not records and self.history is not None:
            why = self.history.pointer_trace()
            if why is None and absent:
                why = self.history.sets_trace()
            if why is not None:
                state = "missing" if absent else "empty"
                raise LedgerUnreadableError(
                    f"the ledger is {state} although {why}: restore reports/p4-gate/ledger.jsonl"
                )
        return data, records, end

    @staticmethod
    def _parse(data: bytes) -> tuple[tuple[LedgerRecord, ...], int]:
        """``(records, length of the committed prefix)``."""
        end = data.rfind(b"\n") + 1  # a fragment after the last newline was never committed
        lines: Sequence[bytes] = data[:end].split(b"\n")[:-1]
        records = tuple(_parse_line(line, i) for i, line in enumerate(lines, start=1))
        _check_ends(records)
        return records, end

    def read(self) -> LedgerView:
        """The parsed ledger (empty when the file does not exist and nothing says it should)."""
        return LedgerView(self._load()[1])

    def create(self) -> None:
        """Make an absent ledger an empty file; :class:`LedgerUnreadableError` if it was lost,
        :class:`LedgerWriteError` if that is impossible. An existing ledger is left as it is."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(self.path.with_name(f".{self.path.name}.lock"))).acquire(
                timeout=_LOCK_TIMEOUT_SEC
            ):
                self._load()
                if not self.path.exists():
                    fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    fsync_dir(self.path.parent)
        except LedgerUnreadableError:
            raise
        except (OSError, Timeout) as exc:
            raise LedgerWriteError(f"cannot create the ledger ({type(exc).__name__})") from None

    def append(self, body: Body, *, now: datetime | None = None) -> LedgerRecord:
        """Append one entry durably; :class:`LedgerWriteError` if that is impossible,
        :class:`LedgerUnreadableError` if the existing ledger cannot be read."""
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        stamp = moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock = FileLock(str(self.path.with_name(f".{self.path.name}.lock")))
            with lock.acquire(timeout=_LOCK_TIMEOUT_SEC):
                existed = self.path.exists()
                data, records, committed = self._load()
                seq = len(records) + 1
                payload = body.model_dump(mode="json", by_alias=True)
                line = json.dumps(
                    {
                        "schema": LEDGER_SCHEMA,
                        "seq": seq,
                        "at": stamp,
                        "kind": body.kind,
                        "body": payload,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                added = _parse_line(line.encode("utf-8"), seq)
                _check_ends((*records, added))  # never write what cannot be read back
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o644)
                try:
                    if committed < len(data):
                        os.ftruncate(fd, committed)
                    os.lseek(fd, committed, os.SEEK_SET)
                    view = memoryview((line + "\n").encode("utf-8"))
                    while view:
                        view = view[os.write(fd, view) :]
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if not existed:
                    fsync_dir(self.path.parent)
        except LedgerUnreadableError:
            raise
        except (OSError, Timeout) as exc:
            raise LedgerWriteError(f"cannot append to the ledger ({type(exc).__name__})") from None
        return LedgerRecord(seq, stamp, body)
