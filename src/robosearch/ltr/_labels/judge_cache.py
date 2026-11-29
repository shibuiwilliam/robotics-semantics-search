"""Tier 2 (Silver+) judgments: schema, append-only crash-safe cache, qrels view, agreement.

CLAUDE.md 4.6 (Tier 2 labels are cached by ``(query_hash, segment_id)``) and 2.2 (re-runs cost
nothing).

Layout: ``<root>/<partition>/judgments.jsonl`` where ``<partition>`` is derived from
:class:`JudgeIdentity` (provider, model, revision, prompt version, prompt options). A changed judge
or prompt therefore lands in a different directory and can never hit, or mix with, old labels; as a
second line of defence every line carries the identity and a reader skips foreign lines.

Durability: one line per judgment, appended in batches under an OS file lock (cross-process) plus
a thread lock. A batch is written with ``O_APPEND``, then ``fsync``-ed before ``append`` returns. A
crash can leave at most a torn final line; the reader skips it and reports it
(:class:`ScanReport`), and the next append first terminates the torn fragment with a newline so a
new record never fuses with it. Failed judgments are stored too (``status="failed"``, no grade).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import Counter
from collections.abc import ItemsView, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
from filelock import FileLock
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StrictInt,
    ValidationError,
    model_validator,
)

from robosearch.providers.base import ProviderInfo
from robosearch.schemas.episode import NonEmptyStr, Sha256Hex

__all__ = [
    "N_GRADES",
    "Agreement",
    "JudgeIdentity",
    "Judgment",
    "JudgmentCache",
    "PairKey",
    "ScanReport",
    "Tier2Qrels",
    "agreement",
    "cohen_kappa",
]

N_GRADES: Final = 5  # grades 0..4
JUDGMENTS_FILE: Final = "judgments.jsonl"
PARTITION_FILE: Final = "partition.json"
QRELS_FORMAT: Final = "tier2-qrels-v1"

PairKey = tuple[str, str]
"""``(query_hash, segment_id)``."""


# ----------------------------------------------------------------------------- identity
def _slug(text: str, limit: int = 48) -> str:
    out = re.sub(r"[^A-Za-z0-9._-]+", "-", text)
    out = re.sub(r"\.{2,}", ".", out).strip("-.")
    return (out or "x")[:limit]


class JudgeIdentity(BaseModel):
    """Who judged and with which prompt: the cache partition key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: NonEmptyStr
    model: NonEmptyStr
    revision: str | None = None
    prompt_version: NonEmptyStr
    options_hash: NonEmptyStr

    @classmethod
    def from_provider(
        cls, info: ProviderInfo, *, prompt_version: str, options_hash: str
    ) -> JudgeIdentity:
        return cls(
            provider=info.provider,
            model=info.model,
            revision=info.revision,
            prompt_version=prompt_version,
            options_hash=options_hash,
        )

    def partition_name(self) -> str:
        """Filesystem-safe directory name, unique per identity (slug + digest of all fields)."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
        revision = _slug(self.revision, 16) if self.revision else "norev"
        return (
            f"{_slug(self.model)}__{revision}__{_slug(self.prompt_version)}__"
            f"{_slug(self.options_hash, 12)}__{digest}"
        )


# ----------------------------------------------------------------------------- judgment
class Judgment(BaseModel):
    """One judged ``(query, segment)`` pair; ``status="failed"`` carries no grade, ever."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_hash: Sha256Hex
    segment_id: NonEmptyStr
    status: Literal["ok", "failed"]
    grade: StrictInt | None = None  # 0..4 when ok, else None; validated, never clamped
    rationale: str = ""
    error: str | None = None
    attempts: int = 1
    judge_model: NonEmptyStr
    judge_revision: str | None = None
    prompt_version: NonEmptyStr
    options_hash: NonEmptyStr
    timestamp: AwareDatetime
    stratum: str | None = None
    query_id: str | None = None

    @model_validator(mode="after")
    def _status_consistent(self) -> Self:
        if self.attempts < 1:
            raise ValueError("attempts must be >= 1")
        if self.status == "ok":
            if self.grade is None or not 0 <= self.grade < N_GRADES:
                raise ValueError(f"an ok judgment needs an integer grade in 0..4, got {self.grade}")
        else:
            if self.grade is not None:
                raise ValueError("a failed judgment must not carry a grade")
            if not self.error:
                raise ValueError("a failed judgment needs an error description")
        return self

    @property
    def key(self) -> PairKey:
        return (self.query_hash, self.segment_id)

    def matches(self, identity: JudgeIdentity) -> bool:
        return (
            self.judge_model == identity.model
            and self.judge_revision == identity.revision
            and self.prompt_version == identity.prompt_version
            and self.options_hash == identity.options_hash
        )

    @classmethod
    def ok(
        cls,
        *,
        query_hash: str,
        segment_id: str,
        grade: int,
        rationale: str,
        identity: JudgeIdentity,
        timestamp: datetime,
        attempts: int = 1,
        stratum: str | None = None,
        query_id: str | None = None,
    ) -> Judgment:
        return cls(
            query_hash=query_hash,
            segment_id=segment_id,
            status="ok",
            grade=grade,
            rationale=rationale,
            attempts=attempts,
            judge_model=identity.model,
            judge_revision=identity.revision,
            prompt_version=identity.prompt_version,
            options_hash=identity.options_hash,
            timestamp=timestamp,
            stratum=stratum,
            query_id=query_id,
        )

    @classmethod
    def failed(
        cls,
        *,
        query_hash: str,
        segment_id: str,
        error: str,
        attempts: int,
        identity: JudgeIdentity,
        timestamp: datetime,
        stratum: str | None = None,
        query_id: str | None = None,
    ) -> Judgment:
        return cls(
            query_hash=query_hash,
            segment_id=segment_id,
            status="failed",
            grade=None,
            error=error,
            attempts=attempts,
            judge_model=identity.model,
            judge_revision=identity.revision,
            prompt_version=identity.prompt_version,
            options_hash=identity.options_hash,
            timestamp=timestamp,
            stratum=stratum,
            query_id=query_id,
        )


def _merge(existing: Judgment | None, new: Judgment) -> Judgment:
    """Latest wins, except that a failed entry never replaces a graded one."""
    if existing is not None and existing.status == "ok" and new.status == "failed":
        return existing
    return new


# ----------------------------------------------------------------------------- cache
@dataclass(frozen=True, slots=True)
class ScanReport:
    """What a read of the judgments file found.

    ``torn_tail``: the final line had no newline and did not parse (a crash mid-append); it is
    skipped. ``n_corrupt``: complete lines that are not valid judgments (skipped).
    ``n_foreign``: valid judgments of another judge/prompt identity (skipped).
    """

    n_lines: int = 0
    n_valid: int = 0
    n_corrupt: int = 0
    n_foreign: int = 0
    torn_tail: bool = False


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platforms that cannot open directories
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover
        pass
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


class JudgmentCache:
    """Append-only judgments of ONE partition, keyed by ``(query_hash, segment_id)``.

    The constructor does no I/O. Call :meth:`refresh` to (re)read the file (the runner does);
    :meth:`append` updates the in-memory index with what it wrote. Safe for several threads and
    processes appending to the same partition.
    """

    def __init__(self, root: Path, identity: JudgeIdentity) -> None:
        self._root = root
        self._identity = identity
        self._dir = root / identity.partition_name()
        self._path = self._dir / JUDGMENTS_FILE
        self._index: dict[PairKey, Judgment] = {}
        self._guard = threading.RLock()
        self._scan = ScanReport()

    # -- properties
    @property
    def identity(self) -> JudgeIdentity:
        return self._identity

    @property
    def partition_dir(self) -> Path:
        return self._dir

    @property
    def path(self) -> Path:
        return self._path

    @property
    def lock_path(self) -> Path:
        return self._dir / f"{JUDGMENTS_FILE}.lock"

    @property
    def last_scan(self) -> ScanReport:
        return self._scan

    # -- reading
    def refresh(self) -> ScanReport:
        """Re-read the file from disk; returns what was found (also kept in ``last_scan``)."""
        try:
            data = self._path.read_bytes()
        except FileNotFoundError:
            data = b""
        index: dict[PairKey, Judgment] = {}
        n_lines = n_valid = n_corrupt = n_foreign = 0
        torn_tail = False
        parts = data.split(b"\n")
        tail = parts.pop()  # b"" when the file ends with a newline (or is empty)
        for i, raw in enumerate([*parts, tail]):
            is_tail = i == len(parts) and tail != b""
            if not raw.strip():
                continue
            n_lines += 1
            judgment = self._parse(raw)
            if judgment is None:
                if is_tail:
                    torn_tail = True
                else:
                    n_corrupt += 1
                continue
            if not judgment.matches(self._identity):
                n_foreign += 1
                continue
            n_valid += 1
            index[judgment.key] = _merge(index.get(judgment.key), judgment)
        report = ScanReport(
            n_lines=n_lines,
            n_valid=n_valid,
            n_corrupt=n_corrupt,
            n_foreign=n_foreign,
            torn_tail=torn_tail,
        )
        with self._guard:
            self._index = index
            self._scan = report
        return report

    @staticmethod
    def _parse(raw: bytes) -> Judgment | None:
        try:
            return Judgment.model_validate_json(raw)
        except (ValidationError, ValueError):
            return None

    def get(self, query_hash: str, segment_id: str) -> Judgment | None:
        with self._guard:
            return self._index.get((query_hash, segment_id))

    def entries(self) -> dict[PairKey, Judgment]:
        with self._guard:
            return dict(self._index)

    def __contains__(self, key: object) -> bool:
        with self._guard:
            return key in self._index

    def __len__(self) -> int:
        with self._guard:
            return len(self._index)

    # -- writing
    def append(self, judgments: Sequence[Judgment]) -> None:
        """Durably append a batch (one write, one fsync) under the partition's file lock."""
        if not judgments:
            return
        for j in judgments:
            if not j.matches(self._identity):
                raise ValueError(
                    f"judgment for {j.key} does not belong to partition "
                    f"{self._identity.partition_name()} (judge/prompt identity differs)"
                )
        payload = b"".join(j.model_dump_json().encode("utf-8") + b"\n" for j in judgments)
        self._dir.mkdir(parents=True, exist_ok=True)
        with self._guard, FileLock(str(self.lock_path)):
            fd = os.open(self._path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                size = os.fstat(fd).st_size
                prefix = b""
                if size > 0 and os.pread(fd, 1, size - 1) != b"\n":
                    prefix = b"\n"  # terminate a torn fragment so the new line stands alone
                _write_all(fd, prefix + payload)
                os.fsync(fd)
            finally:
                os.close(fd)
            if size == 0:
                _fsync_dir(self._dir)
            self._write_partition_meta()
            for j in judgments:
                self._index[j.key] = _merge(self._index.get(j.key), j)

    def _write_partition_meta(self) -> None:
        meta = self._dir / PARTITION_FILE
        if meta.exists():
            return
        tmp = self._dir / f".{PARTITION_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
        body = json.dumps(self._identity.model_dump(mode="json"), sort_keys=True, indent=2)
        tmp.write_text(body + "\n", encoding="utf-8")
        os.replace(tmp, meta)


# ----------------------------------------------------------------------------- qrels view
@dataclass(frozen=True, slots=True)
class Tier2Qrels:
    """Read-only view ``(query_hash, segment_id) -> grade`` of one partition.

    Failed pairs are listed in ``failed`` and are absent from ``grades`` (a failed pair has no
    grade, ever). ``strata`` maps graded pairs to their sampling stratum.
    """

    identity: JudgeIdentity
    grades: Mapping[PairKey, int] = field(default_factory=lambda: {})
    strata: Mapping[PairKey, str | None] = field(default_factory=lambda: {})
    failed: frozenset[PairKey] = frozenset()

    @classmethod
    def from_cache(cls, cache: JudgmentCache) -> Tier2Qrels:
        cache.refresh()
        grades: dict[PairKey, int] = {}
        strata: dict[PairKey, str | None] = {}
        failed: set[PairKey] = set()
        for key, j in sorted(cache.entries().items()):
            if j.status == "ok" and j.grade is not None:
                grades[key] = j.grade
                strata[key] = j.stratum
            else:
                failed.add(key)
        return cls(identity=cache.identity, grades=grades, strata=strata, failed=frozenset(failed))

    # -- queries
    @property
    def n_graded(self) -> int:
        return len(self.grades)

    @property
    def n_failed(self) -> int:
        return len(self.failed)

    def grade(self, query_hash: str, segment_id: str) -> int | None:
        return self.grades.get((query_hash, segment_id))

    def items(self) -> ItemsView[PairKey, int]:
        return self.grades.items()

    def by_query(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for (qh, seg), g in sorted(self.grades.items()):
            out.setdefault(qh, {})[seg] = g
        return out

    def strata_counts(self) -> dict[str, int]:
        counts = Counter(s for s in self.strata.values() if s is not None)
        return dict(counts)

    def coverage(self, expected: Iterable[PairKey]) -> dict[str, int | float]:
        """Coverage of an expected pair list: graded / failed / missing counts and the ratio."""
        want = set(expected)
        n_graded = sum(1 for k in want if k in self.grades)
        n_failed = sum(1 for k in want if k in self.failed and k not in self.grades)
        n_missing = len(want) - n_graded - n_failed
        return {
            "n_expected": len(want),
            "n_graded": n_graded,
            "n_failed": n_failed,
            "n_missing": n_missing,
            "coverage": n_graded / len(want) if want else 0.0,
        }

    # -- persistence
    def write(self, path: Path) -> None:
        """Atomically write a versioned JSONL: a header line, then one row per judged pair."""
        header = {
            "type": "header",
            "format": QRELS_FORMAT,
            "identity": self.identity.model_dump(mode="json"),
            "n_graded": self.n_graded,
            "n_failed": self.n_failed,
        }
        lines = [json.dumps(header, sort_keys=True)]
        for key in sorted({*self.grades, *self.failed}):
            graded = key in self.grades
            lines.append(
                json.dumps(
                    {
                        "type": "row",
                        "query_hash": key[0],
                        "segment_id": key[1],
                        "status": "ok" if graded else "failed",
                        "grade": self.grades.get(key),
                        "stratum": self.strata.get(key),
                    },
                    sort_keys=True,
                )
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with tmp.open("wb") as fh:
            fh.write(("\n".join(lines) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    @classmethod
    def read(cls, path: Path) -> Tier2Qrels:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot read qrels file {path.name}: {exc.strerror}") from exc
        lines = [ln for ln in text.splitlines() if ln.strip()]
        try:
            header = json.loads(lines[0])
            if header.get("format") != QRELS_FORMAT:
                raise ValueError(f"unsupported qrels format {header.get('format')!r}")
            identity = JudgeIdentity.model_validate(header["identity"])
            grades: dict[PairKey, int] = {}
            strata: dict[PairKey, str | None] = {}
            failed: set[PairKey] = set()
            for line in lines[1:]:
                row = json.loads(line)
                key = (str(row["query_hash"]), str(row["segment_id"]))
                if row["status"] == "ok":
                    grade = row["grade"]
                    if type(grade) is not int or not 0 <= grade < N_GRADES:
                        raise ValueError(f"bad grade {grade!r}")
                    grades[key] = grade
                    strata[key] = row.get("stratum")
                else:
                    failed.add(key)
        except (IndexError, KeyError, TypeError, ValueError, ValidationError) as exc:
            raise ValueError(f"invalid qrels file {path.name}: {exc}") from exc
        return cls(identity=identity, grades=grades, strata=strata, failed=frozenset(failed))


# ----------------------------------------------------------------------------- agreement
Weights = Literal["quadratic", "linear", "none"]


def _check_labels(name: str, values: Sequence[int]) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "iu" or arr.dtype == np.bool_:
        raise ValueError(f"{name} labels must be integers in the range 0..{N_GRADES - 1}")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= N_GRADES):
        raise ValueError(f"{name} labels out of range 0..{N_GRADES - 1}")
    return arr.astype(np.int64)


def cohen_kappa(a: Sequence[int], b: Sequence[int], *, weights: Weights = "quadratic") -> float:
    """Cohen's kappa of two integer rating lists over the 5 grades 0..4.

    ``weights="quadratic"`` (default) is the quadratic-weighted kappa
    ``1 - sum(w O) / sum(w E)`` with ``w_ij = (i - j)^2 / 4^2``; ``"linear"`` uses ``|i - j| / 4``
    and ``"none"`` the plain kappa. ``O`` is the observed and ``E`` the chance joint distribution.
    When both raters are constant on the same grade the chance disagreement is 0 and kappa is
    undefined; the value returned is 1.0 (identical ratings) so the result is never NaN.
    """
    if weights not in ("quadratic", "linear", "none"):
        raise ValueError(f"unknown weights {weights!r}")
    if len(a) != len(b):
        raise ValueError(f"rating lists differ in length: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("cannot compute kappa of empty rating lists")
    ra, rb = _check_labels("first", a), _check_labels("second", b)
    n = ra.size
    observed = np.zeros((N_GRADES, N_GRADES), dtype=np.float64)
    np.add.at(observed, (ra, rb), 1.0)
    observed /= n
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    idx = np.arange(N_GRADES, dtype=np.float64)
    dist = np.abs(idx[:, None] - idx[None, :])
    if weights == "quadratic":
        w = (dist / (N_GRADES - 1)) ** 2
    elif weights == "linear":
        w = dist / (N_GRADES - 1)
    else:
        w = (dist > 0).astype(np.float64)
    denominator = float((w * expected).sum())
    if denominator <= 0.0:
        return 1.0
    return float(1.0 - (w * observed).sum() / denominator)


@dataclass(frozen=True, slots=True)
class Agreement:
    """Agreement of two labelings on their overlapping pairs (``None`` when no overlap)."""

    n_overlap: int
    kappa: float | None
    exact: float | None
    within_one: float | None


def agreement(first: Mapping[PairKey, int], second: Mapping[PairKey, int]) -> Agreement:
    """Quadratic-weighted kappa, exact and within-one agreement on the shared keys."""
    keys = sorted(set(first) & set(second))
    if not keys:
        return Agreement(n_overlap=0, kappa=None, exact=None, within_one=None)
    a = [first[k] for k in keys]
    b = [second[k] for k in keys]
    diffs = np.abs(np.asarray(a) - np.asarray(b))
    return Agreement(
        n_overlap=len(keys),
        kappa=cohen_kappa(a, b),
        exact=float((diffs == 0).mean()),
        within_one=float((diffs <= 1).mean()),
    )
