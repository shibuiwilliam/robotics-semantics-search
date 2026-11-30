"""Queries scoped to one index, with completeness checks, and the lexical statistics.

Every query names the index, disables soft timeouts, carries an explicit timeout and sorts by
``(rank score descending, segment_id in code-point order)``. An answer with fewer hits than the
server reports as matching is an error: a partial result is never returned.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future, wait
from dataclasses import dataclass
from typing import Any, Final, cast

from robosearch.schemas import IndexUnavailableError

from .client import VespaTransport
from .layout import (
    LEXICAL_FIELD_NAMES,
    MAX_HITS,
    PROFILE_UNRANKED,
    SUMMARY_IDS,
)
from .yql import quote

__all__ = [
    "Hit",
    "IndexQueries",
    "LexicalStatistics",
    "Statistics",
    "ann_score_error",
    "gather",
    "idf",
]

_SORTING: Final[str] = "-[rank] +raw(c_segment_id)"
_MAX_CACHED_TERMS: Final[int] = 100_000
_MIN_OVERFETCH: Final[int] = 32
_FLOAT32_ROUNDING: Final[float] = 2.0**-24


def ann_score_error(dims: int) -> float:
    """Bound on ``|server ANN score - float64 cosine|`` for a field of ``dims`` dimensions.

    The server computes in float32 (query rounded to float32, stored float16 values exact). The
    dot product is off by at most ``dims`` rounding units of ``|q| |v|`` and the norm by half of
    that, whatever the summation order; the constant covers the query rounding, the square root
    and the division. ``(2 dims + 16) * 2**-24`` bounds their sum with room to spare.
    """
    return (2 * dims + 16) * _FLOAT32_ROUNDING


def gather[T, R](pool: Executor, work: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """``work`` over ``items`` on the pool. Returns only when every call has ended (also when one
    failed or the caller was interrupted), then raises the first failure in item order."""
    futures: list[Future[R]] = [pool.submit(work, item) for item in items]
    try:
        wait(futures)
    finally:
        for future in futures:
            future.cancel()
        wait(futures)
    return [future.result() for future in futures]


@dataclass(frozen=True, slots=True)
class Hit:
    segment_id: str
    score: float
    fields: Mapping[str, Any]


def _total(root: Mapping[str, Any]) -> int:
    fields: object = root.get("fields")
    total: object = (
        cast("Mapping[str, Any]", fields).get("totalCount") if isinstance(fields, dict) else None
    )
    if not isinstance(total, int) or total < 0:
        raise IndexUnavailableError("query answer without a match count")
    return total


def _hit(child: Mapping[str, Any]) -> Hit:
    fields: object = child.get("fields")
    score: object = child.get("relevance")
    if isinstance(fields, dict):
        values = cast("Mapping[str, Any]", fields)
        segment_id: object = values.get("c_segment_id")
        scored = isinstance(score, (int, float)) and math.isfinite(score)
        if isinstance(segment_id, str) and scored:
            return Hit(segment_id, float(cast("float", score)), values)
    raise IndexUnavailableError("query answer with an incomplete hit")


class IndexQueries:
    """The queries of one index (one schema, one ``index_id``)."""

    def __init__(
        self, transport: VespaTransport, schema: str, index_id: str, timeout_sec: float
    ) -> None:
        self._transport = transport
        self._schema = schema
        self._index_id = index_id
        self._timeout = f"{max(1, round(timeout_sec * 1000))}ms"

    def _where(self, clauses: Sequence[str], condition: str | None) -> str:
        parts = [f"index_id contains {quote(self._index_id)}"]
        parts += [f"({c})" for c in clauses]
        if condition is not None:
            parts.append(f"({condition})")
        return " and ".join(parts)

    def _body(self, yql: str, hits: int, profile: str) -> dict[str, object]:
        return {
            "yql": yql,
            "hits": hits,
            "ranking.profile": profile,
            "ranking.softtimeout.enable": False,
            "timeout": self._timeout,
            "sorting": _SORTING,
            "presentation.summary": SUMMARY_IDS,
        }

    def top(
        self,
        clauses: Sequence[str] = (),
        condition: str | None = None,
        *,
        k: int,
        profile: str = PROFILE_UNRANKED,
        summary: str = SUMMARY_IDS,
        select: str = "c_segment_id",
        inputs: Mapping[str, object] | None = None,
    ) -> tuple[int, list[Hit]]:
        """``(number of matching documents, the best min(k, matching) of them)``."""
        asked = min(k, MAX_HITS)
        yql = f"select {select} from {self._schema} where {self._where(clauses, condition)}"
        body = self._body(yql, asked, profile)
        body["presentation.summary"] = summary
        body.update(inputs or {})
        root = self._transport.query(body)
        total = _total(root)
        children: object = root.get("children", [])
        if not isinstance(children, list):
            raise IndexUnavailableError("query answer with an unexpected hit list")
        found = cast("list[Mapping[str, Any]]", children)
        if k > asked and total > asked:
            raise IndexUnavailableError(
                f"{total} documents match but one answer holds at most {asked}"
            )
        if len(found) != min(asked, total):
            raise IndexUnavailableError(
                f"partial result: {len(found)} of {min(asked, total)} expected hits"
            )
        hits = [_hit(c) for c in found]
        if len({h.segment_id for h in hits}) != len(hits):
            raise IndexUnavailableError("query answer with a repeated hit")
        return total, hits

    def within_margin(
        self,
        clauses: Sequence[str],
        condition: str,
        *,
        k: int,
        margin: float,
        limit: int,
        profile: str,
        summary: str,
        select: str,
        inputs: Mapping[str, object],
    ) -> list[Hit]:
        """Every matching document whose rank score is at least ``k-th best score - margin``
        (every matching document when there are at most ``k``).

        Asks for more than ``k`` and doubles until the last hit falls below that threshold, so
        no unfetched document can be above it. More than ``limit`` documents (or than the first
        over-fetch of a larger ``k``) above the threshold raises: never a truncated candidate set.
        """
        first = k + max(_MIN_OVERFETCH, k // 4)
        bound = max(limit, first)
        asked = min(first, bound)
        while True:
            total, hits = self.top(
                clauses,
                condition,
                k=asked,
                profile=profile,
                summary=summary,
                select=select,
                inputs=inputs,
            )
            if len(hits) <= k:  # asked > k, so these are all the matching documents
                return hits
            threshold = hits[k - 1].score - margin
            if len(hits) == total or hits[-1].score < threshold:
                return [h for h in hits if h.score >= threshold]
            if asked >= bound:
                raise IndexUnavailableError(
                    f"more than {bound} documents score within the error margin of the "
                    f"{k}-th best (max_ann_candidates={limit}); narrow the filters or raise it"
                )
            asked = min(2 * asked, bound)

    def count(self, clauses: Sequence[str] = (), condition: str | None = None) -> int:
        total, _ = self.top(clauses, condition, k=0)
        return total

    def field_length_sums(self, fields: Sequence[str]) -> tuple[int, dict[str, float]]:
        """``(documents in the index, sum of len_<field> per field)`` from one grouping query."""
        outputs = ", ".join(f"sum(attribute(len_{f}))" for f in fields)
        yql = (
            f"select * from {self._schema} where {self._where((), None)} limit 0 "
            f"| all(output({outputs}))"
        )
        root = self._transport.query(self._body(yql, 0, PROFILE_UNRANKED))
        n = _total(root)
        if n == 0:
            return 0, {f: 0.0 for f in fields}
        for child in cast("list[Mapping[str, Any]]", root.get("children", [])):
            values: object = child.get("fields")
            if str(child.get("id", "")).startswith("group:") and isinstance(values, dict):
                sums = cast("Mapping[str, Any]", values)
                out: dict[str, float] = {}
                for name in fields:
                    value: object = sums.get(f"sum(attribute(len_{name}))")
                    if not isinstance(value, (int, float)):
                        break
                    out[name] = float(value)
                else:
                    return n, out
        raise IndexUnavailableError("grouping answer without the field length sums")


def idf(n_docs: int, df: int) -> float:
    """``ln(1 + (N - df + 0.5) / (df + 0.5))``."""
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


@dataclass(frozen=True, slots=True)
class Statistics:
    n_docs: int
    average: Mapping[str, float]
    """Average analysed length per lexical field; 1.0 for a field that is empty everywhere."""
    df: Mapping[tuple[str, str], int]
    """``(lexical field, encoded term) -> documents of this index holding it``."""


class LexicalStatistics:
    """BM25 statistics of THIS index only, unfiltered (A10), cached until this process writes.

    The caller holds the shared lock while collecting and the exclusive lock while
    invalidating, so a cached value always describes the current documents.
    """

    def __init__(self, queries: IndexQueries, pool: Executor) -> None:
        self._queries = queries
        self._pool = pool
        self._lock = threading.Lock()
        self._sizes: tuple[int, dict[str, float]] | None = None
        self._df: dict[tuple[str, str], int] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._sizes = None
            self._df = {}

    def collect(self, pairs: Sequence[tuple[str, str]]) -> Statistics:
        with self._lock:
            sizes = self._sizes
            known = {p: self._df[p] for p in pairs if p in self._df}
        if sizes is None:
            n, sums = self._queries.field_length_sums(LEXICAL_FIELD_NAMES)
            sizes = (n, {f: (s / n if s > 0.0 else 1.0) for f, s in sums.items()})
        n_docs, average = sizes
        missing = [p for p in dict.fromkeys(pairs) if p not in known]
        # an empty index needs no count queries
        counts = gather(self._pool, self._count, missing) if n_docs else [0] * len(missing)
        known.update(zip(missing, counts, strict=True))
        with self._lock:
            self._sizes = sizes
            if len(self._df) > _MAX_CACHED_TERMS:
                self._df = {}
            self._df.update(known)
        return Statistics(n_docs=n_docs, average=average, df=known)

    def _count(self, pair: tuple[str, str]) -> int:
        field, term = pair
        return self._queries.count((), f"lex_{field} contains {quote(term)}")
