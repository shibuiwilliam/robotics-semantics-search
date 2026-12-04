"""G4 item 1 (ADR-0013 D-10): replay the features of the rows a candidate trained on from feedback.

The rows are the ones the candidate's sealed lineage names (``tier3.training_rows``). For each of
them the LOGGED features are read from the search log and recomputed with
``ltr.features.compute_features`` from the document of the training index and the persisted query
vectors (``replay_features``). Features are NumPy on the CPU and no model is loaded.

The check fails closed: it passes only when at least one row was checked, EVERY named row was found
(log, query record, document), the logged rows are bit for bit the ones that were trained on (the
digest of the lineage) and no feature deviates by more than :data:`PARITY_TOLERANCE`. The Tier 1
rows of the mixed set are not covered (``verify_frames`` checks them when they are collected).

Opening the local index takes its writer lock: stop the server first. The index is always named
by the caller (no default from the lineage) and :data:`FROZEN_INDEX_NAMES` is refused before
anything is read: while gate G3 is open the original ``bench-medium`` index is frozen and must
never be opened (ADR-0019 D-1); use its clone (``bench-medium-i2``). The refusal compares folded
names and, with the data dir known, file identity (``frozen_index_refusal``), so a case variant
or an alias of the frozen directory is refused as well.
"""

from __future__ import annotations

import hashlib
import math
import os
import unicodedata
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final

import numpy as np

from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._export.lineage import Lineage, read_lineage
from robosearch.ltr._labels.tier3_rows import training_rows_sha256
from robosearch.ltr._logging.layout import scrub_message
from robosearch.ltr._logging.reader import read_feature_logs, read_query_log, replay_features
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr.exporter import load_manifest
from robosearch.schemas import (
    SCHEMA_VERSION,
    IndexManifest,
    RankingProfile,
    SegmentDocument,
    feature_names,
    feature_spec_hash,
    uri_from_local_path,
)
from robosearch.settings import Settings

__all__ = [
    "FROZEN_INDEX_NAMES",
    "PARITY_REPORT_FILE",
    "PARITY_SCHEMA",
    "PARITY_TOLERANCE",
    "IndexOpener",
    "ParityReport",
    "TrainingIndex",
    "frozen_index_refusal",
    "open_training_index",
    "verify_training_features",
    "write_parity_report",
]

PARITY_SCHEMA: Final[str] = "robosearch-ltr-feature-parity-v1"
PARITY_REPORT_FILE: Final[str] = "feature_parity.json"
PARITY_TOLERANCE: Final[float] = 1e-6
"""CLAUDE.md 1.3 and ADR-0013 D-10 item 1. Not configurable."""
_FETCH_CHUNK: Final[int] = 2000
FROZEN_INDEX_NAMES: Final[frozenset[str]] = frozenset({"bench-medium"})
"""Index names ``verify-features`` refuses (ADR-0019 D-1: frozen until gate G3 is closed; opening
an index takes its writer lock). The single place to lift the restriction once G3 is closed."""


def _fold(name: str) -> str:
    """``name`` as a case- and compatibility-insensitive volume would see it (NFKC casefold)."""
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", name).casefold())


def _identity(path: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of an existing path (symlinks followed); ``None`` if it cannot be
    stat'ed. A stat opens nothing and takes no lock."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino)


def _is_frozen(index_name: str, index_dir: Path | None) -> bool:
    """By folded name (any component), and with ``index_dir`` by file identity: the index
    directory ``index_dir / index_name`` (or one of its existing ancestors) IS a frozen index
    directory, or its folded resolved path lies under one (a case-sensitive volume)."""
    frozen = {_fold(n) for n in FROZEN_INDEX_NAMES}
    if any(_fold(part) in frozen for part in PurePosixPath(index_name).parts):
        return True
    if index_dir is None:
        return False
    root = Path(index_dir).expanduser().resolve(strict=False)
    candidate = (root / index_name).resolve(strict=False)
    frozen_dirs = [root / name for name in sorted(FROZEN_INDEX_NAMES)]
    parts = [_fold(p) for p in candidate.parts]
    for directory in frozen_dirs:
        prefix = [_fold(p) for p in directory.parts]
        if parts[: len(prefix)] == prefix:
            return True
    wanted = {i for d in frozen_dirs if (i := _identity(d)) is not None}
    return bool(wanted) and any(_identity(p) in wanted for p in (candidate, *candidate.parents))


def frozen_index_refusal(index_name: str, *, index_dir: Path | None = None) -> str | None:
    """Why ``index_name`` may not be opened (``None``: it may).

    The name is compared FOLDED with :data:`FROZEN_INDEX_NAMES` (the reference machine's APFS
    volume is case-insensitive: ``BENCH-MEDIUM`` opens ``bench-medium``; RV-5 F4). With
    ``index_dir`` (the data dir's index directory) the index directory the name addresses is also
    compared by FILE IDENTITY with every frozen index directory, so an alias (a symlink, a
    firmlink) is refused too. Only ``stat`` is used: nothing is opened or locked.
    """
    if not _is_frozen(index_name, index_dir):
        return None
    return (
        f"index {index_name!r} is frozen while gate G3 is open and must not be opened "
        "(ADR-0019 D-1); name its clone instead (for example 'bench-medium-i2')"
    )


@dataclass(frozen=True, slots=True)
class TrainingIndex:
    """What the check needs of the opened training index."""

    corpus_name: str
    manifest_sha256: str
    fetch: Callable[[Sequence[str]], Sequence[SegmentDocument]]


IndexOpener = Callable[[Settings, str], AbstractContextManager[TrainingIndex]]
"""``(settings, index_name)`` opens an index for the duration of the check."""


@contextmanager
def open_training_index(settings: Settings, index_name: str) -> Generator[TrainingIndex]:
    """The local index ``<data_dir>/index/<index_name>`` (no embedder is built)."""
    from robosearch.index.local_backend import LocalIndexBackendFactory

    if Path(index_name).name != index_name or index_name.startswith("."):
        raise ValueError("invalid index name")
    if frozen_index_refusal(index_name, index_dir=settings.index_dir) is not None:
        raise ValueError("the index is frozen while gate G3 is open (ADR-0019 D-1)")
    path = settings.index_dir / index_name
    blob = (path / "index_manifest.json").read_bytes()
    stored = IndexManifest.model_validate_json(blob)
    expected = stored.model_copy(
        update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
    )
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), expected)
    try:
        yield TrainingIndex(stored.corpus_name, hashlib.sha256(blob).hexdigest(), backend.fetch)
    finally:
        backend.close()


@dataclass(frozen=True, slots=True, eq=False)
class ParityReport:
    """The outcome of one check. ``ok`` iff ``problems`` is empty (which needs checked rows)."""

    profile: RankingProfile
    candidate: str
    problems: tuple[str, ...]
    lineage_sha256: str | None = None
    training_corpus: str | None = None
    index_name: str | None = None
    index_manifest_sha256: str | None = None
    queries_expected: int = 0
    queries_checked: int = 0
    queries_with_vectors: int = 0
    rows_expected: int = 0
    rows_checked: int = 0
    max_deviation: float | None = None
    """``None``: nothing was replayed, or a recomputed feature was not finite."""
    worst_feature: str | None = None
    """``None``: nothing was replayed, or every feature was reproduced exactly."""
    deviations: Mapping[str, float | None] = field(default_factory=lambda: {})

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": PARITY_SCHEMA,
            "ok": self.ok,
            "profile": self.profile.value,
            "candidate": self.candidate,
            "lineage_sha256": self.lineage_sha256,
            "training_corpus": self.training_corpus,
            "index_name": self.index_name,
            "index_manifest_sha256": self.index_manifest_sha256,
            "device": "cpu",
            "tolerance": PARITY_TOLERANCE,
            "queries_expected": self.queries_expected,
            "queries_checked": self.queries_checked,
            "queries_with_vectors": self.queries_with_vectors,
            "rows_expected": self.rows_expected,
            "rows_checked": self.rows_checked,
            "max_deviation": self.max_deviation,
            "worst_feature": self.worst_feature,
            "deviations": dict(self.deviations),
            "problems": list(self.problems),
        }

    def lines(self) -> tuple[str, ...]:
        """Human-readable summary (no absolute path)."""
        if self.rows_checked == 0:
            deviation = "n/a"
        elif self.max_deviation is None:
            deviation = "not finite"
        else:
            deviation = f"{self.max_deviation:.3g}"
        out = [
            f"feature parity {self.profile.value} {self.candidate}: "
            f"{'PASS' if self.ok else 'FAIL'}",
            f"  rows checked {self.rows_checked} of {self.rows_expected} "
            f"({self.queries_checked} of {self.queries_expected} queries, "
            f"{self.queries_with_vectors} with query vectors), device cpu",
            f"  max deviation {deviation} (tolerance {PARITY_TOLERANCE:g}), "
            f"worst feature {self.worst_feature or 'none'}",
        ]
        out += [f"  problem: {p}" for p in self.problems]
        return tuple(out)


def _reason(exc: BaseException) -> str:
    """The exception's type and scrubbed message (no path, no secret; invariant 14)."""
    if isinstance(exc, OSError) or not str(exc):
        return type(exc).__name__
    return f"{type(exc).__name__}: {scrub_message(str(exc), 300)}"


def _candidate_lineage(settings: Settings, profile: RankingProfile, candidate: str) -> Lineage:
    """The verified lineage of a candidate; ``ValueError`` says why there is none."""
    if Path(candidate).name != candidate or candidate.startswith("."):
        raise ValueError("invalid candidate version name")
    directory = PromotionPaths.from_settings(settings).candidates / profile.value / candidate
    if not directory.is_dir():
        raise ValueError(f"no candidate of this version for {profile.value}")
    manifest = load_manifest(directory)
    lineage = read_lineage(directory)
    if lineage is None:
        raise ValueError("the candidate has no lineage.json")
    if lineage.profile is not profile or lineage.model_sha256 != manifest.model_sha256:
        raise ValueError("the lineage does not belong to this profile and model")
    return lineage


def verify_training_features(
    settings: Settings,
    profile: RankingProfile,
    candidate: str,
    *,
    index_name: str,
    open_index: IndexOpener | None = None,
) -> ParityReport:
    """Check the candidate version ``candidate`` (module docstring). Read only.

    ``index_name`` is required (it must hold the training corpus of the lineage); a name of
    :data:`FROZEN_INDEX_NAMES` is refused before anything is read or opened. A failed or
    impossible check is reported in ``problems``; nothing is raised for it.
    """
    refusal = frozen_index_refusal(index_name, index_dir=settings.index_dir)
    if refusal is not None:
        return ParityReport(profile, candidate, (refusal,), index_name=index_name)
    try:
        lineage = _candidate_lineage(settings, profile, candidate)
    except Exception as exc:  # fail closed: whatever stops the check is a failure
        return ParityReport(
            profile, candidate, (f"the candidate cannot be checked ({_reason(exc)})",)
        )
    corpus = lineage.tier3.training_corpus
    name = index_name
    known: dict[str, Any] = {
        "lineage_sha256": lineage.lineage_sha256,
        "training_corpus": corpus,
        "index_name": name,
    }
    named = lineage.tier3.training_rows
    if named is None:
        reason = (
            "the lineage does not identify the training rows (tier3.training_rows is absent): "
            "nothing can be checked; retrain the candidate with the current code"
        )
        return ParityReport(profile, candidate, (reason,), **known)
    wanted = {(q, s) for q, segments in named.segment_ids.items() for s in segments}
    query_ids = sorted(named.segment_ids)
    known |= {"queries_expected": len(query_ids), "rows_expected": len(wanted)}
    problems: list[str] = []
    root = settings.search_logs_dir
    names = feature_names()
    try:
        records = read_query_log(root, query_ids=query_ids)
        logs = read_feature_logs(root, query_ids=query_ids, keys=wanted)
        if len(logs) != len(wanted):
            missing = len(wanted) - len(logs)
            problems.append(f"{missing} of {len(wanted)} training rows are not in the search log")
        else:
            digest = training_rows_sha256(
                names,
                (
                    (
                        r.query_id,
                        r.candidate_id,
                        np.asarray([r.features[n] for n in names], dtype=np.float64),
                    )
                    for r in logs
                ),
            )
            if digest != named.features_sha256:
                problems.append("the logged features differ from the ones that were trained on")
        recorded = {r.query_id for r in records}
        unrecorded = [q for q in query_ids if q not in recorded]
        if unrecorded:
            problems.append(f"{len(unrecorded)} training queries have no query record")
        with (open_index or open_training_index)(settings, name) as index:
            known["index_manifest_sha256"] = index.manifest_sha256
            if index.corpus_name != corpus:
                problems.append(
                    f"index {name!r} holds corpus {index.corpus_name!r}, not the training corpus "
                    f"{corpus!r}"
                )
                return ParityReport(profile, candidate, tuple(problems), **known)
            ids = sorted({s for _, s in wanted})
            documents: dict[str, SegmentDocument] = {}
            for lo in range(0, len(ids), _FETCH_CHUNK):
                for doc in index.fetch(ids[lo : lo + _FETCH_CHUNK]):
                    documents[doc.segment_id] = doc
        absent = [s for s in ids if s not in documents]
        if absent:
            problems.append(f"{len(absent)} candidate documents are not in the training index")
        usable = [r for r in logs if r.query_id in recorded and r.candidate_id in documents]
        deviations = (
            replay_features(records, usable, documents.__getitem__, log_root=root) if usable else {}
        )
    except Exception as exc:  # fail closed
        problems.append(f"the replay failed ({_reason(exc)})")
        return ParityReport(profile, candidate, tuple(problems), **known)

    if not usable:
        problems.append("no row was checked")
        return ParityReport(profile, candidate, tuple(problems), **known)
    # a NaN or infinite gap is the worst deviation there is
    ranked = {n: d if math.isfinite(d) else math.inf for n, d in deviations.items()}
    worst = max(names, key=lambda n: ranked[n])
    largest = ranked[worst]
    if not largest <= PARITY_TOLERANCE:
        over = [n for n in names if not ranked[n] <= PARITY_TOLERANCE]
        problems.append(
            f"{len(over)} feature(s) deviate by more than {PARITY_TOLERANCE:g}, worst {worst} "
            f"({largest:.3g})"
        )
    replayed = {r.query_id for r in usable}
    return ParityReport(
        profile,
        candidate,
        tuple(problems),
        queries_checked=len(replayed),
        queries_with_vectors=sum(
            1 for r in records if r.query_id in replayed and len(r.vector_keys) > 0
        ),
        rows_checked=len(usable),
        max_deviation=largest if math.isfinite(largest) else None,
        worst_feature=worst if largest > 0.0 else None,
        deviations={n: d if math.isfinite(d) else None for n, d in ranked.items()},
        **known,
    )


def write_parity_report(path: Path, report: ParityReport) -> None:
    atomic_write_bytes(path, (canonical_json(report.to_json(), indent=1) + "\n").encode("utf-8"))
