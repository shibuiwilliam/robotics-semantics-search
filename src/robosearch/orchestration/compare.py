"""Does one pipeline run reproduce another (ADR-0017)? Pure: it reads nothing.

Two runs are EQUAL iff (1) every stage of both exited 0 and every run-manifest shard is done,
(2) their corpus fingerprints are identical and (3) their indexes hold the same segment ids, in
equal counts, with equal documents (lake root normalised by the producer) and bit-exact vectors.
There is no numeric tolerance. When a vector field comes from a real model, condition (3) cannot
be asked bit for bit: the per-field maximum absolute differences are reported and NO equality is
claimed (everything model-independent still has to match).
"""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, cast

__all__ = [
    "DUMP_LAYOUT",
    "ComparisonReport",
    "IndexDocument",
    "IndexSnapshot",
    "RunEvidence",
    "ShardTally",
    "Verdict",
    "compare_runs",
    "snapshot_from_dump",
]

DUMP_LAYOUT: Final[int] = 1
"""Layout of ``robosearch corpus documents`` output."""
_STAGES: Final[tuple[str, ...]] = ("pass1", "pass2", "annotate", "index")
_MANIFEST_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "feature_spec_hash",
    "corpus_name",
    "vector_fields",
)
_MAX_LISTED: Final[int] = 5


@dataclass(frozen=True, slots=True)
class ShardTally:
    total: int
    done: int


@dataclass(frozen=True, slots=True)
class IndexDocument:
    fields: Mapping[str, Any]
    """Every document field except the vectors."""
    vectors: Mapping[str, tuple[float, ...] | None]


@dataclass(frozen=True, slots=True)
class IndexSnapshot:
    count: int
    manifest: Mapping[str, Any]
    documents: Mapping[str, IndexDocument]


@dataclass(frozen=True, slots=True)
class RunEvidence:
    exit_codes: Mapping[str, int]
    """``stage -> exit code`` of the commands that made the run."""
    shards: Mapping[str, ShardTally]
    """``stage -> shards of its run manifest(s)``."""
    fingerprint: str
    index: IndexSnapshot


class Verdict(StrEnum):
    EQUAL = "equal"
    UNEQUAL = "unequal"
    NO_CLAIM = "no_claim"


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    verdict: Verdict
    differences: tuple[str, ...]
    segments_a: int
    segments_b: int
    mock_embeddings: bool
    vector_max_abs_diff: Mapping[str, float]
    """Per vector field, over the segments both indexes hold."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "differences": list(self.differences),
            "segments_a": self.segments_a,
            "segments_b": self.segments_b,
            "mock_embeddings": self.mock_embeddings,
            "vector_max_abs_diff": dict(self.vector_max_abs_diff),
        }

    def lines(self) -> list[str]:
        out = [
            f"verdict: {self.verdict.value}",
            f"segments: A={self.segments_a} B={self.segments_b}; "
            f"mock embeddings: {str(self.mock_embeddings).lower()}",
        ]
        if self.verdict is Verdict.NO_CLAIM:
            out.append("no equality claim: the vectors come from real models")
        out += [
            f"max abs diff {name}: {value:g}"
            for name, value in sorted(self.vector_max_abs_diff.items())
        ]
        out += [f"difference: {line}" for line in self.differences]
        return out


def snapshot_from_dump(payload: object) -> IndexSnapshot:
    """The JSON of ``robosearch corpus documents``; ``ValueError`` for anything else."""
    if not isinstance(payload, dict):
        raise ValueError("an index dump must be a mapping")
    dump = cast("dict[str, Any]", payload)
    if dump.get("layout") != DUMP_LAYOUT:
        raise ValueError(f"unsupported index dump layout {dump.get('layout')!r}")
    try:
        documents = {
            str(segment_id): IndexDocument(
                fields=dict(entry["fields"]),
                vectors={
                    name: None if vector is None else tuple(float(v) for v in vector)
                    for name, vector in entry["vectors"].items()
                },
            )
            for segment_id, entry in dump["documents"].items()
        }
        return IndexSnapshot(int(dump["count"]), dict(dump["manifest"]), documents)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed index dump: {type(exc).__name__}") from None


def _bits(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}d", *vector)


def _listed(ids: Sequence[str]) -> str:
    more = f" and {len(ids) - _MAX_LISTED} more" if len(ids) > _MAX_LISTED else ""
    return ", ".join(ids[:_MAX_LISTED]) + more


def _stage_problems(name: str, run: RunEvidence) -> list[str]:
    out: list[str] = []
    for stage in _STAGES:
        code = run.exit_codes.get(stage)
        if code is None:
            out.append(f"run {name}: no exit code for stage {stage}")
        elif code != 0:
            out.append(f"run {name}: stage {stage} exited {code}")
        tally = run.shards.get(stage)
        if tally is None:
            out.append(f"run {name}: stage {stage} has no run manifest")
        elif tally.total < 1:
            out.append(f"run {name}: stage {stage} has no shard")
        elif tally.done != tally.total:
            out.append(f"run {name}: stage {stage} finished {tally.done} of {tally.total} shards")
    index = run.index
    if index.count != len(index.documents):
        out.append(
            f"run {name}: index count {index.count} but {len(index.documents)} documents fetched"
        )
    if not index.documents:
        out.append(f"run {name}: the index holds no document")
    return out


def _mock(snapshot: IndexSnapshot) -> bool:
    fields = cast("list[Mapping[str, Any]]", snapshot.manifest.get("vector_fields") or [])
    return bool(fields) and all(f.get("provider") == "mock" for f in fields)


def compare_runs(a: RunEvidence, b: RunEvidence) -> ComparisonReport:
    problems = _stage_problems("A", a) + _stage_problems("B", b)
    if a.fingerprint != b.fingerprint:
        problems.append(
            f"corpus fingerprint differs: A={a.fingerprint[:12]} B={b.fingerprint[:12]}"
        )
    if a.index.count != b.index.count:
        problems.append(f"index count differs: A={a.index.count} B={b.index.count}")
    for key in _MANIFEST_KEYS:
        if a.index.manifest.get(key) != b.index.manifest.get(key):
            problems.append(f"index manifest differs in {key}")
    left, right = a.index.documents, b.index.documents
    only_a, only_b = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    if only_a or only_b:
        problems.append(
            f"segment ids differ: only in A ({len(only_a)}): {_listed(only_a) or '-'}; "
            f"only in B ({len(only_b)}): {_listed(only_b) or '-'}"
        )

    mock = _mock(a.index) and _mock(b.index)
    worst: dict[str, float] = {}
    changed_fields: dict[str, list[str]] = {}
    changed_vectors: dict[str, list[str]] = {}
    for segment_id in sorted(set(left) & set(right)):
        one, two = left[segment_id], right[segment_id]
        for field in sorted(set(one.fields) | set(two.fields)):
            if repr(one.fields.get(field)) != repr(two.fields.get(field)):
                changed_fields.setdefault(field, []).append(segment_id)
        for name in sorted(set(one.vectors) | set(two.vectors)):
            u, v = one.vectors.get(name), two.vectors.get(name)
            if u is None and v is None:
                continue
            if u is None or v is None or len(u) != len(v):
                problems.append(f"{segment_id}: vector {name} is present or sized differently")
                continue
            diff = max((abs(x - y) for x, y in zip(u, v, strict=True)), default=0.0)
            worst[name] = max(diff, worst.get(name, 0.0))
            if _bits(u) != _bits(v):
                changed_vectors.setdefault(name, []).append(segment_id)
    problems += [
        f"document field {field} differs in {len(ids)} segment(s): {_listed(ids)}"
        for field, ids in changed_fields.items()
    ]
    if mock:
        problems += [
            f"vector {name} is not bit-exact in {len(ids)} segment(s): {_listed(ids)}"
            for name, ids in changed_vectors.items()
        ]

    unproven = Verdict.EQUAL if mock else Verdict.NO_CLAIM
    verdict = Verdict.UNEQUAL if problems else unproven
    return ComparisonReport(
        verdict, tuple(problems), len(left), len(right), mock, dict(sorted(worst.items()))
    )
