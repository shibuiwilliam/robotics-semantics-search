"""Thin typed wrapper over tantivy for the local backend (ADR-0002 decisions 1, 2, 6, 8).

One tantivy document per index ordinal (``i64`` fast field, the key of every delete). Lexical
fields use the analyzers of :mod:`.text`; every filterable field is mirrored as a fast field so
hard filters compile into const-score (0.0) MUST clauses: filtering never changes a BM25 score
and the BM25 collection statistics are those of the whole index (addendum A10). Raw user text is
never parsed by tantivy: callers pass already analysed terms and this module builds term queries.

The list field ``mjcf_entities`` has no tantivy field (ADR-0021 D-8: the tantivy schema is
unchanged); its filter becomes a const-score term set over the ``ordinal`` field, computed from
the caller's snapshot of the exact entity membership (:mod:`.entities`). With the snapshot's alive
mask the cheaper exact form is used: no clause when every alive document matches, else a set of
the alive members or "all but the alive non-members", whichever set is smaller (a term set costs
time in proportion to its size; ``table_top`` is on every document of a legacy corpus).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from tantivy import (
    Document,
    FieldType,
    Index,
    IndexWriter,
    Occur,
    Query,
    Schema,
    SchemaBuilder,
    Searcher,
)

from robosearch.schemas import FilterKind, RangeFilter

from .columns import (
    FILTER_COLUMNS,
    ColumnValue,
    bool_of,
    check_hard_filter,
    number_of,
    string_of,
)
from .entities import EntityView, entity_mask, entity_ordinals
from .text import SAX_ANALYZER, TEXT_ANALYZER, TextFields, build_sax_analyzer, build_text_analyzer

ORDINAL: Final[str] = "ordinal"
TEXT_FIELDS: Final[tuple[str, ...]] = ("task", "events", "caption_en", "caption_ja", "entities")
SAX_FIELDS: Final[tuple[str, ...]] = ("sax_force", "sax_slip", "sax_torque", "sax_ee_vel")
LEXICAL_FIELDS: Final[tuple[str, ...]] = TEXT_FIELDS + SAX_FIELDS

_MARGIN_REL: Final[float] = 1e-5
"""Relative tolerance (>> float32 summation error) of the candidate margin around the k-th score."""


def _build_schema() -> Schema:
    sb = SchemaBuilder()
    sb.add_integer_field(ORDINAL, stored=False, indexed=True, fast=True)
    for name in TEXT_FIELDS:
        sb.add_text_field(name, stored=False, tokenizer_name=TEXT_ANALYZER, index_option="freq")
    for name in SAX_FIELDS:
        sb.add_text_field(name, stored=False, tokenizer_name=SAX_ANALYZER, index_option="freq")
    for col in FILTER_COLUMNS:
        if col.kind is FilterKind.numeric:
            sb.add_float_field(col.name, stored=False, indexed=False, fast=True)
        elif col.kind is FilterKind.boolean:
            sb.add_boolean_field(col.name, stored=False, indexed=True, fast=True)
        else:
            sb.add_text_field(
                col.name, stored=False, tokenizer_name="raw", fast=True, index_option="basic"
            )
    return sb.build()


def _or(queries: Sequence[Query]) -> Query:
    if len(queries) == 1:
        return queries[0]
    return Query.boolean_query([(Occur.Should, q) for q in queries])


def _const0(query: Query) -> Query:
    return Query.const_score_query(query, 0.0)


class TantivyStore:
    """The tantivy index of one local index directory (single writer, many searchers)."""

    def __init__(self, path: Path, heap_bytes: int) -> None:
        self._path = path
        self._schema = _build_schema()
        path.mkdir(parents=True, exist_ok=True)
        self._index = Index(self._schema, path=str(path), reuse=True)
        self._index.register_tokenizer(TEXT_ANALYZER, build_text_analyzer())
        self._index.register_tokenizer(SAX_ANALYZER, build_sax_analyzer())
        self._writer: IndexWriter | None = self._index.writer(heap_bytes, 1)

    # --------------------------------------------------------------------------- writing
    def _w(self) -> IndexWriter:
        if self._writer is None:
            raise RuntimeError("tantivy store is closed")
        return self._writer

    def add_batch(
        self,
        ordinals: Sequence[int],
        rows: Sequence[Sequence[ColumnValue]],
        texts: Sequence[TextFields],
    ) -> None:
        """Stage documents (not visible until :meth:`commit`)."""
        writer = self._w()
        for ordinal, row, t in zip(ordinals, rows, texts, strict=True):
            doc = Document()
            doc.add_integer(ORDINAL, ordinal)
            for name, value in (
                ("task", t.task),
                ("events", t.events),
                ("caption_en", t.caption_en),
                ("caption_ja", t.caption_ja),
                ("entities", t.entities),
                ("sax_force", t.sax_force),
                ("sax_slip", t.sax_slip),
                ("sax_torque", t.sax_torque),
                ("sax_ee_vel", t.sax_ee_vel),
            ):
                if value:
                    doc.add_text(name, value)
            for col, v in zip(FILTER_COLUMNS, row, strict=True):
                if v is None:
                    continue
                if col.kind is FilterKind.numeric:
                    assert isinstance(v, float)
                    doc.add_float(col.name, v)
                elif col.kind is FilterKind.boolean:
                    assert isinstance(v, bool)
                    doc.add_boolean(col.name, v)
                else:
                    assert isinstance(v, str)
                    doc.add_text(col.name, v)
            writer.add_document(doc)

    def delete_ordinals(self, ordinals: Sequence[int]) -> None:
        writer = self._w()
        for o in ordinals:
            writer.delete_documents_by_term(ORDINAL, o)

    def commit(self) -> None:
        """Durably commit staged changes and make them visible to new searchers."""
        self._w().commit()
        self._index.reload()

    def rollback(self) -> None:
        self._w().rollback()

    def searcher(self) -> Searcher:
        return self._index.searcher()

    def close(self) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.wait_merging_threads()

    # --------------------------------------------------------------------------- querying
    def term_queries(self, field: str, terms: Sequence[str]) -> Query:
        return _or([Query.term_query(self._schema, field, t, index_option="freq") for t in terms])

    def _list_clause(
        self, f: RangeFilter, entities: EntityView, alive: NDArray[np.bool_] | None
    ) -> Query | None:
        """The ordinal clause of a list-field filter (``None``: every alive document passes)."""
        s = self._schema
        if alive is None:
            ordinals: list[int] = entity_ordinals(entities, f).tolist()
            return Query.term_set_query(s, ORDINAL, ordinals) if ordinals else Query.empty_query()
        hit = entity_mask(entities, f)
        n = min(int(hit.shape[0]), int(alive.shape[0]))
        live = alive[:n]
        members = np.flatnonzero(hit[:n] & live)
        others = np.flatnonzero(~hit[:n] & live)
        if others.shape[0] == 0:
            return None
        if members.shape[0] <= others.shape[0]:
            if members.shape[0] == 0:
                return Query.empty_query()
            return Query.term_set_query(s, ORDINAL, members.tolist())
        excluded = Query.term_set_query(s, ORDINAL, others.tolist())
        return Query.boolean_query([(Occur.Must, Query.all_query()), (Occur.MustNot, excluded)])

    def filter_clauses(
        self,
        filters: Sequence[RangeFilter],
        entities: EntityView | None = None,
        alive: NDArray[np.bool_] | None = None,
    ) -> list[Query]:
        """Const-score (0.0) clauses whose conjunction equals the hard filters exactly.

        ``entities`` is the exact entity membership of the snapshot being searched; it is
        required when a filter targets the list field ``mjcf_entities`` (``ValueError`` without).
        ``alive`` is that snapshot's alive mask: with it, a list-field clause is exact on the
        alive documents (the only ones a snapshot's searcher holds) and as small as possible.
        """
        s = self._schema
        out: list[Query] = []
        for f in filters:
            col = check_hard_filter(f)
            parts: list[Query] = []
            if col is None:  # list field: the matching ordinals of this snapshot
                if entities is None:
                    raise ValueError(f"a filter on {f.field!r} needs the entity membership")
                clause = self._list_clause(f, entities, alive)
                if clause is not None:
                    out.append(_const0(clause))
                continue
            if col.kind is FilterKind.numeric:
                if f.gte is not None or f.lte is not None:
                    lo = None if f.gte is None else float(f.gte)
                    hi = None if f.lte is None else float(f.lte)
                    parts.append(Query.range_query(s, col.name, FieldType.Float, lo, hi))
                if f.eq is not None:
                    x = number_of(f.field, f.eq)
                    parts.append(Query.range_query(s, col.name, FieldType.Float, x, x))
                if f.in_ is not None:
                    xs = sorted({number_of(f.field, v) for v in f.in_})
                    ranges = [Query.range_query(s, col.name, FieldType.Float, x, x) for x in xs]
                    parts.append(_or(ranges) if ranges else Query.empty_query())
            elif col.kind is FilterKind.boolean:
                if f.eq is not None:
                    parts.append(Query.term_query(s, col.name, bool_of(f.field, f.eq)))
                if f.in_ is not None:
                    flags = sorted({bool_of(f.field, v) for v in f.in_})
                    terms = [Query.term_query(s, col.name, b) for b in flags]
                    parts.append(_or(terms) if terms else Query.empty_query())
            else:
                if f.eq is not None:
                    parts.append(
                        Query.term_query(
                            s, col.name, string_of(f.field, f.eq), index_option="basic"
                        )
                    )
                if f.in_ is not None:
                    values = sorted({string_of(f.field, v) for v in f.in_})
                    parts.append(
                        Query.term_set_query(s, col.name, values) if values else Query.empty_query()
                    )
            out.extend(_const0(p) for p in parts)
        return out

    def _hits(self, searcher: Searcher, query: Query, limit: int) -> list[tuple[int, float]]:
        res = searcher.search(query, limit=limit, count=False)
        hits = res.hits
        if not hits:
            return []
        values = searcher.fast_field_values(ORDINAL, [addr for _, addr in hits])
        out: list[tuple[int, float]] = []
        for (score, _), ordinal in zip(hits, values, strict=True):
            assert isinstance(ordinal, int)
            out.append((ordinal, float(score)))
        return out

    def ranked(
        self,
        searcher: Searcher,
        fields: Mapping[str, tuple[Sequence[str], float]],
        filters: Sequence[Query],
        k: int,
    ) -> list[tuple[int, dict[str, float]]]:
        """Candidates for the top ``k`` of a boosted multi-field OR query, with raw components.

        ``fields`` maps a tantivy field to ``(analysed terms, boost)``; fields without terms are
        ignored. Returns every document whose combined (boosted, float32) score is within a
        relative margin of the k-th best, each with the raw per-field BM25 scores (0.0 where the
        field did not match). The caller recombines the components in float64 and applies the
        exact ``(score, segment_id)`` order, so ties at the cut are never decided by tantivy.
        """
        active = {f: (terms, boost) for f, (terms, boost) in fields.items() if terms}
        if not active:
            return []
        shoulds = [
            Query.boost_query(self.term_queries(f, terms), boost)
            for f, (terms, boost) in active.items()
        ]
        text_q = _or(shoulds)
        query = (
            text_q
            if not filters
            else Query.boolean_query([(Occur.Must, text_q), *[(Occur.Must, c) for c in filters]])
        )
        limit = k + max(16, k // 4)
        while True:
            hits = self._hits(searcher, query, limit)
            if len(hits) < limit:
                break
            if len(hits) >= k:
                s_k = hits[k - 1][1]
                if hits[-1][1] < s_k - _MARGIN_REL * abs(s_k):
                    break
            limit *= 4
        if len(hits) > k:
            s_k = hits[k - 1][1]
            cutoff = s_k - _MARGIN_REL * abs(s_k)
            hits = [h for h in hits if h[1] >= cutoff]
        ordinals = [o for o, _ in hits]
        if not ordinals:
            return []
        restrict = _const0(Query.term_set_query(self._schema, ORDINAL, ordinals))
        comps: dict[int, dict[str, float]] = {o: {f: 0.0 for f in active} for o in ordinals}
        for f, (terms, _) in active.items():
            q = Query.boolean_query(
                [(Occur.Must, self.term_queries(f, terms)), (Occur.Must, restrict)]
            )
            for o, score in self._hits(searcher, q, len(ordinals)):
                comps[o][f] = score
        return [(o, comps[o]) for o in ordinals]
