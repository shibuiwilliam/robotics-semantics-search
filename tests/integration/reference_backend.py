"""Brute-force REFERENCE ``IndexBackend`` used to validate the backend contract suite.

Pure Python / NumPy, no index structures: every recall scans all documents. It exists so that
``tests/integration/test_backend_contract.py`` is validated against *an* implementation of the
contract that is simple enough to be obviously correct; it is NOT a production backend and it
deliberately shares no code with ``robosearch.index.local_backend``.

Behaviour (the contract, read conservatively; see the suite's module docstring):

* hard filters: exact, applied before top-k, ``ValueError`` on a field outside
  ``ALL_FILTERABLE_FIELDS`` (checked even on an empty index); the list field ``mjcf_entities``
  (ADR-0021 D-8): ``eq`` = the list contains the value, ``in`` = it contains one of them, exact
  and case-sensitive, a range (or a non-``str`` value) raises ``ValueError``; soft boosts are
  scalar only (a boost on a list field raises ``ValueError``);
* ``event_phrase``: recursive ordered match with a per-adjacent-pair gap bound;
* ``sax_ngram`` / ``bm25f``: textbook BM25 (k1=1.2, b=0.75, lucene idf); ``bm25f`` reports raw
  (unboosted) per-field scores in ``components`` and scores with ``sum(boost * component)``;
* ANN: exact cosine over L2-normalised float16-rounded stored vectors;
* ``param_only``: sum of the weights of matched soft boosts over the filtered documents;
* ordering: score descending then ``segment_id`` ascending; thread-safe via copy-on-write.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    SAX_COMPONENT_KEY,
    VECTOR_KEY_TARGET_FIELD,
    FeedReport,
    FilterKind,
    IndexManifest,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
    SegmentVectors,
    StorageURI,
    local_path_from_uri,
)

_INDEX_FILE = "reference_index.json"
_K1 = 1.2
_B = 0.75
_BM25F_BOOST: dict[str, float] = {"task": 3.0, "events": 2.0, "caption": 1.0, "entities": 1.5}
_VECTOR_FIELDS: tuple[str, ...] = tuple(SegmentVectors.model_fields)
_WORD = re.compile(r"[a-z0-9]+")

Vec = NDArray[np.float32]


def _tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _get_path(doc: SegmentDocument, path: str) -> object:
    obj: object = doc
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _check_filter_fields(filters: Iterable[RangeFilter], *, allow_lists: bool = True) -> None:
    for f in filters:
        kind = ALL_FILTERABLE_FIELDS.get(f.field)
        if kind is None:
            raise ValueError(f"unknown filter field {f.field!r}")
        if kind is FilterKind.string_list:
            if not allow_lists:
                raise ValueError(f"soft boosts are scalar; {f.field!r} is a list field")
            if f.gte is not None or f.lte is not None:
                raise ValueError(f"{f.field!r} is a list field: eq / in only")
            wanted = ([] if f.eq is None else [f.eq]) + list(f.in_ or ())
            if not wanted or not all(isinstance(v, str) for v in wanted):
                raise ValueError(f"{f.field!r} needs str values")


def _passes(doc: SegmentDocument, f: RangeFilter) -> bool:
    value = _get_path(doc, f.field)
    if value is None:
        return False
    kind = ALL_FILTERABLE_FIELDS[f.field]
    if kind is FilterKind.string_list:
        assert isinstance(value, tuple)
        held = {str(v) for v in cast("tuple[object, ...]", value)}
        eq_ok = f.eq is None or f.eq in held
        in_ok = f.in_ is None or not held.isdisjoint(f.in_)
        return eq_ok and in_ok
    if kind is FilterKind.numeric:
        assert isinstance(value, (int, float)) and not isinstance(value, bool)
        x = float(value)
        if f.gte is not None and x < f.gte:
            return False
        if f.lte is not None and x > f.lte:
            return False
        if f.eq is not None and x != float(f.eq):
            return False
        return f.in_ is None or x in {float(v) for v in f.in_}
    # boolean / enum / string: eq or in only; compare by value (StrEnum is a str)
    if f.eq is not None:
        return value == f.eq
    assert f.in_ is not None
    return value in f.in_


def _doc_passes(doc: SegmentDocument, filters: Iterable[RangeFilter]) -> bool:
    return all(_passes(doc, f) for f in filters)


def _phrase_ordered(tokens: Sequence[str], query: Sequence[str], slop: int) -> bool:
    def rec(qi: int, prev: int | None) -> bool:
        if qi == len(query):
            return True
        lo = 0 if prev is None else prev + 1
        hi = len(tokens) if prev is None else min(len(tokens), prev + 2 + slop)
        return any(tokens[p] == query[qi] and rec(qi + 1, p) for p in range(lo, hi))

    return rec(0, None)


def _phrase_match(tokens: Sequence[str], query: Sequence[str], slop: int, ordered: bool) -> bool:
    if ordered:
        return _phrase_ordered(tokens, query, slop)
    return any(_phrase_ordered(tokens, perm, slop) for perm in set(itertools.permutations(query)))


class _Stats:
    """Corpus statistics of one text field for BM25 (computed over the whole snapshot)."""

    def __init__(self, texts: Mapping[str, list[str]]) -> None:
        self.n_docs = len(texts)
        self.df: dict[str, int] = {}
        total = 0
        for toks in texts.values():
            total += len(toks)
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = total / self.n_docs if self.n_docs else 0.0

    def score(self, doc_tokens: list[str], terms: Iterable[str]) -> float:
        total = 0.0
        dl = len(doc_tokens)
        for term in terms:
            tf = doc_tokens.count(term)
            if tf == 0:
                continue
            df = self.df[term]
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            norm = _K1 * (1.0 - _B + _B * dl / self.avgdl) if self.avgdl else _K1
            total += idf * tf * (_K1 + 1.0) / (tf + norm)
        return total


class _Entry:
    __slots__ = ("doc", "vectors")

    def __init__(self, doc: SegmentDocument, vectors: dict[str, Vec]) -> None:
        self.doc = doc
        self.vectors = vectors


def _round16(values: Sequence[float]) -> list[float]:
    return [float(x) for x in np.asarray(values, dtype=np.float16).astype(np.float64)]


def _quantise(doc: SegmentDocument) -> SegmentDocument:
    """Round every stored vector to float16 (the contract's storage dtype)."""
    updates: dict[str, list[float] | None] = {}
    for name in _VECTOR_FIELDS:
        vec: list[float] | None = getattr(doc.vectors, name)
        updates[name] = None if vec is None else _round16(vec)
    return doc.model_copy(update={"vectors": SegmentVectors.model_validate(updates)})


def _normalised(values: Sequence[float]) -> Vec:
    arr = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm == 0.0:
        return np.zeros(len(arr), dtype=np.float32)
    return (arr / norm).astype(np.float32)


class ReferenceIndexBackend:
    """Brute-force ``IndexBackend`` (see module docstring)."""

    def __init__(self, path: Path | None, manifest: IndexManifest) -> None:
        self._path = path
        self._manifest = manifest
        self._dims: dict[str, int] = {v.field: v.dims for v in manifest.vector_fields}
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.RLock()
        self._closed = False

    # ------------------------------------------------------------------ persistence
    def _load(self, docs: Iterable[SegmentDocument]) -> None:
        self._entries = {d.segment_id: self._make_entry(d) for d in docs}

    def _persist(self, entries: Mapping[str, _Entry]) -> None:
        if self._path is None:
            return
        payload = {
            "manifest": json.loads(self._manifest.model_dump_json()),
            "docs": [json.loads(e.doc.model_dump_json()) for e in entries.values()],
        }
        tmp = self._path / (_INDEX_FILE + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self._path / _INDEX_FILE)

    @staticmethod
    def _make_entry(doc: SegmentDocument) -> _Entry:
        doc = _quantise(doc)
        vectors: dict[str, Vec] = {}
        for name in _VECTOR_FIELDS:
            vec: list[float] | None = getattr(doc.vectors, name)
            if vec is not None:
                vectors[name] = _normalised(vec)
        return _Entry(doc, vectors)

    # ------------------------------------------------------------------ write path
    def _validate_dims(self, doc: SegmentDocument) -> str | None:
        for name in _VECTOR_FIELDS:
            vec: list[float] | None = getattr(doc.vectors, name)
            if vec is None:
                continue
            expected = self._dims.get(name)
            if expected is None:
                return f"{doc.segment_id}: vector field {name!r} is not in the index manifest"
            if len(vec) != expected:
                return f"{doc.segment_id}: {name} has dims {len(vec)}, manifest says {expected}"
        return None

    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        n_ok = 0
        errors: list[str] = []
        with self._lock:
            new = dict(self._entries)
            for doc in docs:
                problem = self._validate_dims(doc)
                if problem is not None:
                    errors.append(problem)
                    continue
                new[doc.segment_id] = self._make_entry(doc)
                n_ok += 1
            self._persist(new)
            self._entries = new
        return FeedReport(n_docs=n_ok, n_failed=len(errors), errors=tuple(errors))

    def _remove(self, keep: Mapping[str, _Entry]) -> None:
        self._persist(keep)
        self._entries = dict(keep)

    def delete(self, segment_ids: Sequence[str]) -> int:
        with self._lock:
            doomed = {i for i in segment_ids if i in self._entries}
            self._remove({k: v for k, v in self._entries.items() if k not in doomed})
            return len(doomed)

    def delete_episode(self, episode_id: str) -> int:
        with self._lock:
            doomed = {k for k, v in self._entries.items() if v.doc.episode_id == episode_id}
            self._remove({k: v for k, v in self._entries.items() if k not in doomed})
            return len(doomed)

    # ------------------------------------------------------------------ read path
    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        snapshot = self._entries
        out: list[SegmentDocument] = []
        seen: set[str] = set()
        for sid in segment_ids:
            if sid in seen:
                continue
            seen.add(sid)
            entry = snapshot.get(sid)
            if entry is not None:
                out.append(entry.doc)
        return out

    def manifest(self) -> IndexManifest:
        return self._manifest.model_copy(update={"segment_count": len(self._entries)})

    def count(self) -> int:
        return len(self._entries)

    def close(self) -> None:
        self._closed = True

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        plan = request.plan
        _check_filter_fields(plan.hard_filters)
        snapshot = self._entries
        entries = [e for e in snapshot.values() if _doc_passes(e.doc, plan.hard_filters)]
        channel = request.channel
        hits: list[ScoredId]
        if channel is RecallChannel.param_only:
            _check_filter_fields((b.filter for b in plan.soft_boosts), allow_lists=False)
            hits = [
                ScoredId(
                    segment_id=e.doc.segment_id,
                    score=sum(b.weight for b in plan.soft_boosts if _passes(e.doc, b.filter)),
                )
                for e in entries
            ]
        elif channel is RecallChannel.event_phrase:
            hits = self._event_hits(request, entries)
        elif channel is RecallChannel.sax_ngram:
            hits = self._sax_hits(request, entries, snapshot)
        elif channel is RecallChannel.bm25f:
            hits = self._bm25f_hits(request, entries, snapshot)
        else:
            hits = self._ann_hits(request, entries)
        hits.sort(key=lambda h: (-h.score, h.segment_id))
        return hits[: request.k]

    # ------------------------------------------------------------------ channels
    @staticmethod
    def _event_hits(request: RecallRequest, entries: Sequence[_Entry]) -> list[ScoredId]:
        query = request.plan.event_query
        if query is None:
            raise ValueError("event_phrase requires plan.event_query")
        wanted = [str(t) for t in query.tokens]
        hits: list[ScoredId] = []
        for e in entries:
            tokens = e.doc.event_sequence_tokens.split()
            if _phrase_match(tokens, wanted, query.max_gap, query.ordered):
                hits.append(ScoredId(segment_id=e.doc.segment_id, score=1.0))
        return hits

    @staticmethod
    def _sax_hits(
        request: RecallRequest, entries: Sequence[_Entry], snapshot: Mapping[str, _Entry]
    ) -> list[ScoredId]:
        per_field: dict[str, tuple[_Stats, list[str]]] = {}
        for field, tokens in request.sax_tokens.items():
            attr = f"sax_tokens_{field.value}"
            texts = {sid: str(getattr(e.doc, attr)).split() for sid, e in snapshot.items()}
            per_field[field.value] = (_Stats(texts), sorted(set(tokens.split())))
        hits: list[ScoredId] = []
        for e in entries:
            comps: dict[str, float] = {}
            for field in request.sax_tokens:
                stats, terms = per_field[field.value]
                doc_tokens = str(getattr(e.doc, f"sax_tokens_{field.value}")).split()
                comps[SAX_COMPONENT_KEY[field]] = stats.score(doc_tokens, terms)
            total = sum(comps.values())
            if total > 0.0:
                hits.append(ScoredId(segment_id=e.doc.segment_id, score=total, components=comps))
        return hits

    @staticmethod
    def _field_texts(doc: SegmentDocument) -> dict[str, list[str]]:
        return {
            "task": _tokenize(doc.params.task_type),
            "events": _tokenize(doc.event_sequence_tokens),
            "caption": _tokenize(doc.auto_caption_en + " " + doc.auto_caption_ja),
            "entities": _tokenize(" ".join(doc.mjcf_entities)),
        }

    @classmethod
    def _bm25f_hits(
        cls, request: RecallRequest, entries: Sequence[_Entry], snapshot: Mapping[str, _Entry]
    ) -> list[ScoredId]:
        terms = sorted(set(_tokenize(request.plan.lexical_query or "")))
        all_texts = {sid: cls._field_texts(e.doc) for sid, e in snapshot.items()}
        stats = {f: _Stats({sid: t[f] for sid, t in all_texts.items()}) for f in _BM25F_BOOST}
        hits: list[ScoredId] = []
        for e in entries:
            texts = all_texts[e.doc.segment_id]
            comps = {f: stats[f].score(texts[f], terms) for f in _BM25F_BOOST}
            total = sum(_BM25F_BOOST[f] * c for f, c in comps.items())
            if total > 0.0:
                hits.append(ScoredId(segment_id=e.doc.segment_id, score=total, components=comps))
        return hits

    def _ann_hits(self, request: RecallRequest, entries: Sequence[_Entry]) -> list[ScoredId]:
        if request.vector_key is None or not request.vector:
            raise ValueError(f"{request.channel} needs a resolved query vector")
        field = VECTOR_KEY_TARGET_FIELD[request.vector_key]
        if len(request.vector) != self._dims[field]:
            raise ValueError(
                f"query vector has {len(request.vector)} dims, manifest says {self._dims[field]}"
            )
        q = _normalised(request.vector)
        if not q.any():
            raise ValueError("query vector has zero norm")
        hits: list[ScoredId] = []
        for e in entries:
            vec = e.vectors.get(field)
            if vec is not None:
                hits.append(ScoredId(segment_id=e.doc.segment_id, score=float(vec @ q)))
        return hits


class ReferenceBackendFactory:
    """``IndexBackendFactory`` for :class:`ReferenceIndexBackend` (persists as one JSON file)."""

    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> ReferenceIndexBackend:
        path = local_path_from_uri(location)
        index_file = path / _INDEX_FILE
        if not index_file.exists():
            if not create:
                raise FileNotFoundError(f"no index at {location}")
            path.mkdir(parents=True, exist_ok=True)
            backend = ReferenceIndexBackend(path, manifest)
            backend._persist({})  # pyright: ignore[reportPrivateUsage]
            return backend
        raw = json.loads(index_file.read_text(encoding="utf-8"))
        stored = IndexManifest.model_validate(raw["manifest"])
        stored.assert_compatible(manifest)
        backend = ReferenceIndexBackend(path, stored)
        backend._load(  # pyright: ignore[reportPrivateUsage]
            SegmentDocument.model_validate(d) for d in raw["docs"]
        )
        return backend
