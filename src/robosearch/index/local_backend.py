"""`LocalIndexBackend`: the default `IndexBackend` (DuckDB + tantivy + exact vectors).

Design (ADR-0002, ADR-0010 and its addendum; contract suite ``tests/integration``):

* **DuckDB** is the transactional source of truth (``docs`` keyed by an internal ordinal, a
  ``tombstones`` table, a ``meta.generation``). Every ``feed`` / ``delete`` is one DuckDB
  transaction, followed by a tantivy commit, followed by the ``tantivy_generation`` sidecar, so a
  crash at any point leaves either the old or the new state: if tantivy is behind DuckDB at open it
  is rebuilt from DuckDB (see ``_local/duck_store.py`` and ``_local/layout.py``).
* **tantivy** serves ``bm25f`` and ``sax_ngram`` (one query per field, boosts from
  :class:`LocalBackendConfig`, hard filters as const-score fast-field clauses, raw components).
* **In-memory columns** (the DuckDB columns, ``float64``) give exact boolean masks for the hard
  filters, ``param_only`` and the vector / event paths; **float16 vectors** are scanned exactly
  in float32 chunks and rescored in float64; **event order** is a vectorised minimum-total-gap DP
  over a token matrix (never tantivy slop).
* **Entity membership** (the list field ``mjcf_entities``, ADR-0021 D-8) is an in-memory
  ``entity -> ordinals`` index derived at open from the stored documents (``doc_z``) and extended
  on every feed; nothing new is persisted, so an index built before ADR-0021 opens unchanged and
  filters exactly. The mask paths AND its mask in; the tantivy paths add a const-score term set
  over the ``ordinal`` field.
* **Snapshots**: one immutable snapshot per publish (row-count watermark, alive-mask copy, column
  views, tantivy searcher). Every ``recall`` reads exactly one snapshot, lock-free; a single writer
  (``flock``) appends and publishes under a short lock, so a replaced document never disappears.

BM25 statistics after deletes (ADR-0002 decision 7, closed here). tantivy keeps deleted and replaced
documents in its document frequencies and field-length averages until a segment merge, and its
default merge policy does not merge for deletes alone; measured on the standard 320-document corpus
after deleting 30 % of the episodes, the scores of an incrementally maintained index differed from
a fresh build of the live documents by up to 9 % (relative; membership was identical). The backend
therefore rebuilds tantivy from DuckDB after a write that retired documents when at most
``exact_stats_max_docs`` (5,000) documents are alive: scores then equal a fresh build (tested to
1e-6). Above that size it rebuilds once the documents retired since the last rebuild reach
``stats_rebuild_dead_fraction`` (5 %) of the alive ones, so the drift of a BM25 score is bounded
to within twice the retired fraction (measured at most 1.75x; pinned by
``tests/unit/index/test_bm25_drift.py``); the retired count is
persisted in the ``tantivy_generation`` sidecar, so a reopen does not forget it. Ranking by id and
membership never depend on this: hard filters and the alive mask are exact in every case.
"""

from __future__ import annotations

import json
import shutil
import threading
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from tantivy import Searcher

from robosearch.schemas import (
    BM25F_COMPONENTS,
    LEXICAL_SCORER_TANTIVY,
    SAX_COMPONENT_KEY,
    VECTOR_KEY_TARGET_FIELD,
    FeedReport,
    IndexManifest,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
    SegmentVectors,
    StorageURI,
    VectorDType,
    local_path_from_uri,
)
from robosearch.schemas.raw import SaxField

from ._local.arrays import GrowArray
from ._local.columns import (
    ColumnStore,
    ColumnValue,
    ColumnView,
    check_filter,
    check_hard_filter,
    combine_filters,
    extract_row,
    filter_mask,
)
from ._local.config import LocalBackendConfig
from ._local.duck_store import (
    VECTOR_FIELDS,
    DuckStore,
    LoadedState,
    build_row_table,
)
from ._local.errors import (
    IndexClosedError,
    IndexCorruptedError,
    IndexLockedError,
    LocalIndexError,
)
from ._local.events import EVENT_CODE, EventMatrix, encode_events, event_scores
from ._local.hydrate import build_document
from ._local.layout import (
    DB_FILE,
    MANIFEST_FILE,
    TANTIVY_DIR,
    acquire_lock,
    read_sidecar,
    read_sidecar_retired,
    refuse_vespa_index,
    release_lock,
    remove_sidecar,
    reset_index_directory,
    wipe_partial_index,
    write_atomic,
    write_sidecar,
)
from ._local.ranking import top_k
from ._local.tantivy_store import TantivyStore
from ._local.text import TextFields, analyze_sax, analyze_text, japanese_field_text
from ._local.vectors import VectorColumn, VectorView, cosine_top_k

__all__ = [
    "IndexClosedError",
    "IndexCorruptedError",
    "IndexLockedError",
    "LocalBackendConfig",
    "LocalIndexBackend",
    "LocalIndexBackendFactory",
    "LocalIndexError",
    "make_local_backend",
    "reset_local_index",
]

BoolArray = NDArray[np.bool_]
I32Array = NDArray[np.int32]
I64Array = NDArray[np.int64]
F16Array = NDArray[np.float16]
U8Array = NDArray[np.uint8]

_REBUILD_BATCH: Final[int] = 20_000
_VECTOR_ATTRS: Final[tuple[str, ...]] = VECTOR_FIELDS


# ----------------------------------------------------------------------------------- snapshot
class _RankCache:
    """Lazy, per-snapshot position of every ordinal in ascending ``segment_id`` order (only needed
    to resolve very large tie groups at the top-k cut)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rank: I32Array | None = None

    def get(self, ids: Sequence[str], n: int) -> I32Array:
        with self._lock:
            if self._rank is None:
                order = sorted(range(n), key=ids.__getitem__)
                rank = np.empty(n, dtype=np.int32)
                rank[np.asarray(order, dtype=np.int64)] = np.arange(n, dtype=np.int32)
                self._rank = rank
            return self._rank


@dataclass(frozen=True, slots=True)
class _Snapshot:
    """Immutable state served to readers (ordinals ``>= n`` do not exist for this snapshot)."""

    generation: int
    n: int
    n_alive: int
    alive: BoolArray
    ids: list[str]  # shared append-only list, valid for [:n]
    columns: ColumnView
    vectors: dict[str, VectorView]
    events: U8Array
    searcher: Searcher
    ranks: _RankCache

    def rank_of(self) -> I32Array:
        return self.ranks.get(self.ids, self.n)


@dataclass(slots=True)
class _Prepared:
    """One validated document, ready to be written to every store."""

    segment_id: str
    row: list[ColumnValue]
    entities: tuple[str, ...]
    texts: TextFields
    events: list[int]
    vectors: dict[str, F16Array | None]
    blobs: dict[str, bytes | None]
    doc_z: bytes


class _Reject(Exception):
    """A document that must not be indexed (reported through ``FeedReport``)."""


def _unique(terms: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(terms))


# ------------------------------------------------------------------------------------ backend
class LocalIndexBackend:
    """Embedded `IndexBackend`; open it through :class:`LocalIndexBackendFactory`."""

    def __init__(
        self,
        *,
        path: Path,
        manifest: IndexManifest,
        config: LocalBackendConfig,
        lock_fd: int,
        duck: DuckStore,
        tantivy_store: TantivyStore,
        generation: int,
        tantivy_retired: int = 0,
    ) -> None:
        self._path = path
        self._manifest = manifest
        self._cfg = config
        self._lock_fd: int | None = lock_fd
        self._duck = duck
        self._tantivy = tantivy_store
        self._generation = generation
        self._tantivy_retired = tantivy_retired  # retired in tantivy since its last rebuild
        self._dims: dict[str, int] = {v.field: v.dims for v in manifest.vector_fields}
        self._write_lock = threading.RLock()
        self._pub_lock = threading.Lock()
        self._closed = False
        self._poison: str | None = None
        self._fault_hook: Callable[[str], None] | None = None  # crash-injection point (tests)
        self._cols = ColumnStore()
        self._vec: dict[str, VectorColumn] = {
            f: VectorColumn(f, d) for f, d in self._dims.items() if f in _VECTOR_ATTRS
        }
        self._events = EventMatrix()
        self._ids: list[str] = []
        self._alive: GrowArray[np.bool_] = GrowArray(np.bool_)
        self._alive_ord: dict[str, int] = {}
        self._n = 0
        self._n_alive = 0
        self._snap: _Snapshot
        self._load()

    @property
    def lexical_scorer_id(self) -> str:
        """The lexical scorer a model's training data must come from (ADR-0014)."""
        return LEXICAL_SCORER_TANTIVY

    # ------------------------------------------------------------------ opening
    def _load(self) -> None:
        state: LoadedState = self._duck.load_state()
        n = state.n
        for path, arr in state.numeric.items():
            self._cols.numeric[path].extend(arr)
        for path, flags in state.boolean.items():
            self._cols.boolean[path].extend(flags)
        for path, (codes, dictionary) in state.categorical.items():
            self._cols.categorical[path].load(codes, dictionary)
        self._cols.entities.load(n, self._duck.load_entities())
        self._cols.size = n
        for field, column in self._vec.items():
            column.load_with(
                n,
                lambda data, present, f=field, d=column.dims: self._duck.load_vectors(
                    f, d, data, present
                ),
            )
        self._events.load(state.event_matrix)
        alive = np.ones(n, dtype=np.bool_)
        alive[state.tombstones] = False
        self._alive.extend(alive)
        self._ids = state.ids
        self._n = n
        self._n_alive = int(alive.sum())
        self._alive_ord = {sid: o for o, sid in enumerate(self._ids) if alive[o]}
        self._snap = self._make_snapshot()

    def _make_snapshot(self) -> _Snapshot:
        n = self._n
        alive = self._alive.data[:n].copy()
        alive.flags.writeable = False
        return _Snapshot(
            generation=self._generation,
            n=n,
            n_alive=self._n_alive,
            alive=alive,
            ids=self._ids,
            columns=self._cols.view(n),
            vectors={f: c.view(n) for f, c in self._vec.items()},
            events=self._events.view(n),
            searcher=self._tantivy.searcher(),
            ranks=_RankCache(),
        )

    def _publish(self, set_ids: dict[str, int], removed_ids: Sequence[str]) -> None:
        snap = self._make_snapshot()
        with self._pub_lock:
            for sid in removed_ids:
                self._alive_ord.pop(sid, None)
            self._alive_ord.update(set_ids)
            self._snap = snap

    # ------------------------------------------------------------------ state guards
    def _current(self) -> _Snapshot:
        if self._closed:
            raise IndexClosedError("the index is closed")
        if self._poison is not None:
            raise IndexClosedError(
                f"the index is unusable after a failed write ({self._poison}); reopen it"
            )
        return self._snap

    def _fault(self, stage: str) -> None:
        if self._fault_hook is not None:
            self._fault_hook(stage)

    # ------------------------------------------------------------------ feed
    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        with self._write_lock:
            self._current()
            accepted: dict[str, _Prepared] = {}
            errors: list[str] = []
            for doc in docs:
                try:
                    accepted[doc.segment_id] = self._prepare(doc)
                except _Reject as reason:
                    errors.append(str(reason))
            if accepted:
                self._write_docs(list(accepted.values()))
            return FeedReport(n_docs=len(accepted), n_failed=len(errors), errors=tuple(errors))

    def _prepare(self, doc: SegmentDocument) -> _Prepared:
        sid = doc.segment_id
        vectors: dict[str, F16Array | None] = {}
        blobs: dict[str, bytes | None] = {}
        for name in _VECTOR_ATTRS:
            raw: list[float] | None = getattr(doc.vectors, name)
            if raw is None:
                vectors[name] = None
                blobs[name] = None
                continue
            expected = self._dims.get(name)
            if expected is None:
                raise _Reject(f"{sid}: vector field {name!r} is not in the index manifest")
            if len(raw) != expected:
                raise _Reject(f"{sid}: {name} has dims {len(raw)}, manifest says {expected}")
            with np.errstate(over="ignore"):  # overflow is caught by the isfinite check below
                arr = np.asarray(raw, dtype=np.float16)
            if not np.isfinite(arr).all():
                raise _Reject(f"{sid}: {name} is not representable in float16")
            vectors[name] = arr
            blobs[name] = arr.tobytes()
        texts = TextFields(
            task=doc.params.task_type,
            events=doc.event_sequence_tokens,
            caption_en=doc.auto_caption_en,
            caption_ja=japanese_field_text(doc.auto_caption_ja),
            entities=" ".join(doc.mjcf_entities),
            sax_force=doc.sax_tokens_force,
            sax_slip=doc.sax_tokens_slip,
            sax_torque=doc.sax_tokens_torque,
            sax_ee_vel=doc.sax_tokens_ee_vel,
        )
        doc_json = doc.model_dump_json(exclude={"vectors"})
        return _Prepared(
            segment_id=sid,
            row=extract_row(doc),
            entities=tuple(dict.fromkeys(doc.mjcf_entities)),
            texts=texts,
            events=encode_events(doc.event_sequence_tokens),
            vectors=vectors,
            blobs=blobs,
            doc_z=zlib.compress(doc_json.encode("utf-8"), 1),
        )

    def _write_docs(self, prepared: list[_Prepared]) -> None:
        m = len(prepared)
        base = self._n
        ordinals = list(range(base, base + m))
        replaced = [
            self._alive_ord[p.segment_id] for p in prepared if p.segment_id in self._alive_ord
        ]
        generation = self._generation + 1
        rows = [p.row for p in prepared]
        texts = [p.texts for p in prepared]
        table = build_row_table(
            ordinals,
            rows,
            texts,
            {f: [p.blobs[f] for p in prepared] for f in _VECTOR_ATTRS},
            [p.doc_z for p in prepared],
        )
        self._fault("pre_commit")
        self._duck.commit_batch(table, replaced, generation)  # failure => rolled back, no change
        try:
            self._fault("after_duckdb")
            self._sync_tantivy(generation, replaced, (ordinals, rows, texts))
        except BaseException as exc:
            self._poison = f"feed failed after the DuckDB commit: {exc!r}"
            raise
        # Durable everywhere; now the in-memory projection and the publish.
        try:
            self._cols.append_rows(rows, [p.entities for p in prepared])
            for field, column in self._vec.items():
                column.append([p.vectors[field] for p in prepared])
            self._events.append([p.events for p in prepared])
            self._ids.extend(p.segment_id for p in prepared)
            if replaced:
                self._alive.data[np.asarray(replaced, dtype=np.int64)] = False
            self._alive.extend(np.ones(m, dtype=np.bool_))
            self._n = base + m
            self._n_alive += m - len(replaced)
            self._generation = generation
            self._publish({p.segment_id: o for p, o in zip(prepared, ordinals, strict=True)}, ())
        except BaseException as exc:
            self._poison = f"in-memory update failed after a durable feed: {exc!r}"
            raise

    def _stats_stale(self, retired: int, alive_after: int) -> bool:
        """Whether the retired documents still in tantivy warrant a rebuild (exact statistics)."""
        if retired == 0:
            return False
        cfg = self._cfg
        return alive_after <= cfg.exact_stats_max_docs or retired >= (
            cfg.stats_rebuild_dead_fraction * max(alive_after, 1)
        )

    def _sync_tantivy(
        self,
        generation: int,
        retired: Sequence[int],
        added: tuple[list[int], list[list[ColumnValue]], list[TextFields]] | None,
    ) -> None:
        """Bring tantivy to ``generation``: incrementally, or rebuilt when its BM25 statistics
        (which keep retired documents) have drifted too far (see ``LocalBackendConfig``)."""
        n_added = 0 if added is None else len(added[0])
        pending = self._tantivy_retired + len(retired)
        if self._stats_stale(pending, self._n_alive + n_added - len(retired)):
            # DuckDB already holds the new state; readers on older snapshots keep their searcher.
            self._tantivy.close()
            self._tantivy = _rebuild_tantivy(self._path, self._duck, generation, self._cfg)
            self._tantivy_retired = 0
            self._fault("after_tantivy")
        else:
            self._tantivy.delete_ordinals(retired)
            if added is not None:
                self._tantivy.add_batch(*added)
            self._tantivy.commit()
            self._fault("after_tantivy")
            write_sidecar(self._path, generation, pending)
            self._tantivy_retired = pending
        self._fault("after_sidecar")

    # ------------------------------------------------------------------ delete
    def _retire(self, ordinals: Sequence[int], removed_ids: Sequence[str]) -> None:
        generation = self._generation + 1
        self._fault("pre_commit")
        self._duck.commit_batch(None, ordinals, generation)
        try:
            self._fault("after_duckdb")
            self._sync_tantivy(generation, ordinals, None)
        except BaseException as exc:
            self._poison = f"delete failed after the DuckDB commit: {exc!r}"
            raise
        self._alive.data[np.asarray(ordinals, dtype=np.int64)] = False
        self._n_alive -= len(ordinals)
        self._generation = generation
        self._publish({}, removed_ids)

    def delete(self, segment_ids: Sequence[str]) -> int:
        with self._write_lock:
            self._current()
            ids = list(dict.fromkeys(segment_ids))
            found = [(sid, self._alive_ord[sid]) for sid in ids if sid in self._alive_ord]
            if not found:
                return 0
            self._retire([o for _, o in found], [sid for sid, _ in found])
            return len(found)

    def delete_episode(self, episode_id: str) -> int:
        with self._write_lock:
            snap = self._current()
            code = snap.columns.lookups["episode_id"].get(episode_id)
            if code is None or snap.n == 0:
                return 0
            hit = np.flatnonzero((snap.columns.codes["episode_id"] == code) & snap.alive)
            if hit.shape[0] == 0:
                return 0
            ordinals: list[int] = hit.tolist()
            self._retire(ordinals, [snap.ids[o] for o in ordinals])
            return len(ordinals)

    # ------------------------------------------------------------------ fetch
    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        with self._pub_lock:
            snap = self._current()
            seen: set[str] = set()
            ordinals: list[int] = []
            for sid in segment_ids:
                if sid in seen:
                    continue
                seen.add(sid)
                o = self._alive_ord.get(sid)
                if o is not None:
                    ordinals.append(o)
        if not ordinals:
            return []
        blobs = self._duck.doc_blobs(ordinals)
        sel = np.asarray(ordinals, dtype=np.int64)
        per_field: dict[str, tuple[list[bool], list[list[float]]]] = {}
        for field, view in snap.vectors.items():
            present: list[bool] = view.present[sel].tolist()
            values: list[list[float]] = view.data[sel].astype(np.float64).tolist()
            per_field[field] = (present, values)
        out: list[SegmentDocument] = []
        for i, o in enumerate(ordinals):
            blob = blobs.get(o)
            if blob is None:
                raise IndexCorruptedError(f"document row {o} is missing from the index database")
            data: dict[str, Any] = json.loads(zlib.decompress(blob))
            vectors: dict[str, Any] = {
                f: (per_field[f][1][i] if f in per_field and per_field[f][0][i] else None)
                for f in _VECTOR_ATTRS
            }
            data["vectors"] = SegmentVectors.model_construct(**vectors)
            out.append(build_document(data))
        return out

    # ------------------------------------------------------------------ recall
    def recall(self, request: RecallRequest) -> list[ScoredId]:
        snap = self._current()
        plan = request.plan
        for f in plan.hard_filters:
            check_hard_filter(f)
        channel = request.channel
        if channel is RecallChannel.param_only:
            return self._recall_param(snap, request)
        if channel is RecallChannel.bm25f:
            return self._recall_bm25f(snap, request)
        if channel is RecallChannel.sax_ngram:
            return self._recall_sax(snap, request)
        if channel is RecallChannel.event_phrase:
            return self._recall_events(snap, request)
        return self._recall_ann(snap, request)

    def _top(
        self, snap: _Snapshot, ordinals: I64Array, scores: NDArray[np.float64], k: int
    ) -> list[tuple[int, float]]:
        return top_k(
            ordinals,
            scores,
            k,
            snap.ids,
            rank_of=snap.rank_of,
            large_tie_group=self._cfg.large_tie_group,
        )

    def _recall_param(self, snap: _Snapshot, request: RecallRequest) -> list[ScoredId]:
        plan = request.plan
        for b in plan.soft_boosts:
            check_filter(b.filter)
        mask = combine_filters(snap.columns, snap.alive, plan.hard_filters)
        rows = np.flatnonzero(mask).astype(np.int64)
        if rows.shape[0] == 0:
            return []
        scores = np.zeros(rows.shape[0], dtype=np.float64)
        for b in plan.soft_boosts:
            scores[filter_mask(snap.columns, b.filter)[rows]] += float(b.weight)
        return [
            ScoredId(segment_id=snap.ids[o], score=s)
            for o, s in self._top(snap, rows, scores, request.k)
        ]

    def _recall_events(self, snap: _Snapshot, request: RecallRequest) -> list[ScoredId]:
        query = request.plan.event_query
        if query is None:
            raise ValueError("event_phrase requires plan.event_query")
        codes = [EVENT_CODE[str(t)] for t in query.tokens]
        mask = combine_filters(snap.columns, snap.alive, request.plan.hard_filters)
        rows = np.flatnonzero(mask).astype(np.int64)
        if rows.shape[0] == 0:
            return []
        matched, scores = event_scores(
            snap.events[rows],
            codes,
            query.max_gap,
            ordered=query.ordered,
            max_unordered_tokens=self._cfg.max_unordered_event_tokens,
        )
        keep = np.flatnonzero(matched)
        return [
            ScoredId(segment_id=snap.ids[o], score=s)
            for o, s in self._top(snap, rows[keep], scores[keep], request.k)
        ]

    def _lexical(
        self,
        snap: _Snapshot,
        request: RecallRequest,
        fields: dict[str, tuple[Sequence[str], float]],
    ) -> list[tuple[int, dict[str, float]]]:
        filters = self._tantivy.filter_clauses(
            request.plan.hard_filters, snap.columns.entities, snap.alive
        )
        found = self._tantivy.ranked(snap.searcher, fields, filters, request.k)
        return [(o, c) for o, c in found if o < snap.n and bool(snap.alive[o])]

    def _recall_bm25f(self, snap: _Snapshot, request: RecallRequest) -> list[ScoredId]:
        text = request.plan.lexical_query
        if text is None or not text.strip():
            raise ValueError("bm25f requires a non-empty plan.lexical_query")
        boosts = self._cfg.field_boosts
        words = _unique(analyze_text(text))
        ja_words = _unique(analyze_text(japanese_field_text(text)))
        found = self._lexical(
            snap,
            request,
            {
                "task": (words, boosts["task"]),
                "events": (words, boosts["events"]),
                "caption_en": (words, boosts["caption"]),
                "caption_ja": (ja_words, boosts["caption"]),
                "entities": (words, boosts["entities"]),
            },
        )
        ordinals: list[int] = []
        scores: list[float] = []
        components: dict[int, dict[str, float]] = {}
        for o, raw in found:
            comp = {
                "task": raw.get("task", 0.0),
                "events": raw.get("events", 0.0),
                "caption": raw.get("caption_en", 0.0) + raw.get("caption_ja", 0.0),
                "entities": raw.get("entities", 0.0),
            }
            total = 0.0
            for name in BM25F_COMPONENTS:
                total += boosts[name] * comp[name]
            if total > 0.0:
                ordinals.append(o)
                scores.append(total)
                components[o] = comp
        return self._lexical_result(snap, ordinals, scores, components, request.k)

    def _recall_sax(self, snap: _Snapshot, request: RecallRequest) -> list[ScoredId]:
        if not request.sax_tokens:
            raise ValueError("sax_ngram requires non-empty sax_tokens")
        fields: dict[str, tuple[Sequence[str], float]] = {
            "sax_" + SaxField(field).value: (_unique(analyze_sax(tokens)), 1.0)
            for field, tokens in request.sax_tokens.items()
        }
        found = self._lexical(snap, request, fields)
        ordinals: list[int] = []
        scores: list[float] = []
        components: dict[int, dict[str, float]] = {}
        for o, raw in found:
            comp = {
                SAX_COMPONENT_KEY[SaxField(field)]: raw.get("sax_" + SaxField(field).value, 0.0)
                for field in request.sax_tokens
            }
            total = sum(comp.values())
            if total > 0.0:
                ordinals.append(o)
                scores.append(total)
                components[o] = comp
        return self._lexical_result(snap, ordinals, scores, components, request.k)

    def _lexical_result(
        self,
        snap: _Snapshot,
        ordinals: list[int],
        scores: list[float],
        components: dict[int, dict[str, float]],
        k: int,
    ) -> list[ScoredId]:
        if not ordinals:
            return []
        ranked = self._top(
            snap, np.asarray(ordinals, dtype=np.int64), np.asarray(scores, dtype=np.float64), k
        )
        return [
            ScoredId(segment_id=snap.ids[o], score=s, components=components[o]) for o, s in ranked
        ]

    def _recall_ann(self, snap: _Snapshot, request: RecallRequest) -> list[ScoredId]:
        if request.vector_key is None or not request.vector:
            raise ValueError(
                f"{request.channel} needs a resolved query vector (never embedded here)"
            )
        field = VECTOR_KEY_TARGET_FIELD[request.vector_key]
        dims = self._dims.get(field)
        if dims is None:
            raise ValueError(f"the index manifest does not declare the vector field {field!r}")
        if len(request.vector) != dims:
            raise ValueError(
                f"query vector has {len(request.vector)} dims, manifest says {dims} for {field}"
            )
        view = snap.vectors[field]
        if snap.n == 0:
            return []
        mask = combine_filters(snap.columns, snap.alive, request.plan.hard_filters)
        ranked = cosine_top_k(
            view,
            request.vector,
            mask,
            request.k,
            snap.ids,
            chunk_rows=self._cfg.vector_chunk_rows,
            rank_of=snap.rank_of,
            large_tie_group=self._cfg.large_tie_group,
        )
        return [ScoredId(segment_id=snap.ids[o], score=s) for o, s in ranked]

    # ------------------------------------------------------------------ misc protocol
    def manifest(self) -> IndexManifest:
        snap = self._current()
        return self._manifest.model_copy(update={"segment_count": snap.n_alive})

    def count(self) -> int:
        return self._current().n_alive

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._tantivy.close()
            finally:
                try:
                    self._duck.close()
                finally:
                    if self._lock_fd is not None:
                        release_lock(self._lock_fd)
                        self._lock_fd = None

    def __enter__(self) -> LocalIndexBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ------------------------------------------------------------------------------------ factory
def _rebuild_tantivy(
    path: Path, duck: DuckStore, generation: int, cfg: LocalBackendConfig
) -> TantivyStore:
    """Rebuild the derived tantivy index from DuckDB (recovery and compaction)."""
    remove_sidecar(path)
    shutil.rmtree(path / TANTIVY_DIR, ignore_errors=True)
    store = TantivyStore(path / TANTIVY_DIR, cfg.tantivy_heap_bytes)
    for ordinals, rows, texts in duck.iter_alive_batches(_REBUILD_BATCH):
        store.add_batch(ordinals, rows, texts)
    store.commit()
    write_sidecar(path, generation)
    return store


def _open_existing(
    path: Path, manifest: IndexManifest, cfg: LocalBackendConfig, lock_fd: int
) -> LocalIndexBackend:
    duck = DuckStore(path / DB_FILE, cfg.duckdb_threads, cfg.duckdb_memory_limit)
    store: TantivyStore | None = None
    try:
        duck.check_layout()
        generation = duck.generation()
        in_sync = read_sidecar(path) == generation and (path / TANTIVY_DIR / "meta.json").exists()
        total, dead = duck.n_rows(), duck.n_tombstones()
        if dead >= cfg.compact_min_dead_rows and dead >= cfg.compact_dead_fraction * max(total, 1):
            generation += 1
            duck.compact(generation)
            in_sync = False
        retired = 0
        if in_sync:
            try:
                store = TantivyStore(path / TANTIVY_DIR, cfg.tantivy_heap_bytes)
                recorded = read_sidecar_retired(path)
                retired = duck.n_tombstones() if recorded is None else recorded
            except (ValueError, OSError):  # unreadable tantivy files: it is derived data
                store = _rebuild_tantivy(path, duck, generation, cfg)
        else:
            store = _rebuild_tantivy(path, duck, generation, cfg)
        return LocalIndexBackend(
            path=path,
            manifest=manifest,
            config=cfg,
            lock_fd=lock_fd,
            duck=duck,
            tantivy_store=store,
            generation=generation,
            tantivy_retired=retired,
        )
    except BaseException:
        if store is not None:
            store.close()
        duck.close()
        raise


def _create(
    path: Path, manifest: IndexManifest, cfg: LocalBackendConfig, lock_fd: int
) -> LocalIndexBackend:
    for vf in manifest.vector_fields:
        if vf.dtype is not VectorDType.float16:
            raise ValueError(
                f"the local backend stores float16 vectors; manifest field {vf.field!r} "
                f"declares {vf.dtype.value}"
            )
    wipe_partial_index(path)  # only reached when no manifest exists: a crashed creation
    duck = DuckStore(path / DB_FILE, cfg.duckdb_threads, cfg.duckdb_memory_limit)
    try:
        duck.create_schema()
        store = TantivyStore(path / TANTIVY_DIR, cfg.tantivy_heap_bytes)
        try:
            store.commit()
            write_sidecar(path, 0)
        finally:
            store.close()
    finally:
        duck.close()
    write_atomic(path / MANIFEST_FILE, manifest.model_dump_json(indent=2))
    return _open_existing(path, manifest, cfg, lock_fd)


class LocalIndexBackendFactory:
    """`ResettableIndexBackendFactory` of the local backend (see ``robosearch.index.base``).

    ``location`` must be a ``file://`` URI; the index lives in that directory. The optional
    :class:`LocalBackendConfig` carries the BM25F field boosts and the memory/speed knobs.
    A directory holding a Vespa index is refused with ``ValueError``.
    """

    def __init__(self, config: LocalBackendConfig | None = None) -> None:
        self._config = config or LocalBackendConfig()

    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> LocalIndexBackend:
        path = local_path_from_uri(location)
        refuse_vespa_index(path)
        if not (path / MANIFEST_FILE).exists() and not create:
            raise FileNotFoundError(f"no index at {location}")
        path.mkdir(parents=True, exist_ok=True)
        lock_fd = acquire_lock(path)
        try:
            refuse_vespa_index(path)  # under the lock: nothing can appear after this
            manifest_file = path / MANIFEST_FILE
            if manifest_file.exists():
                try:
                    stored = IndexManifest.model_validate_json(
                        manifest_file.read_text(encoding="utf-8")
                    )
                except ValueError as exc:
                    raise IndexCorruptedError(f"unreadable {MANIFEST_FILE}: {exc}") from exc
                stored.assert_compatible(manifest)  # ManifestMismatchError, either `create`
                return _open_existing(path, stored, self._config, lock_fd)
            if not create:
                raise FileNotFoundError(f"no index at {location}")
            return _create(path, manifest, self._config, lock_fd)
        except BaseException:
            release_lock(lock_fd)
            raise

    def reset(self, location: StorageURI) -> None:
        """Wipe the index at ``location`` (:func:`reset_local_index`)."""
        reset_local_index(location)


def make_local_backend(
    location: StorageURI, manifest: IndexManifest, *, create: bool = False
) -> LocalIndexBackend:
    """Open or create a local index with the default :class:`LocalBackendConfig`."""
    return LocalIndexBackendFactory()(location, manifest, create=create)


def reset_local_index(location: StorageURI) -> None:
    """Wipe the local index at ``location`` so it can be rebuilt from the lake.

    Takes the same writer lock as opening the index, so it fails fast with
    :class:`IndexLockedError` while any backend (this or another process) has the index open and
    never deletes files under a live writer. Only what the backend owns is removed (manifest,
    database, tantivy directory, generation sidecar); unrelated files and the lock file stay. A
    missing directory is a no-op. The manifest goes first, so an interrupted reset leaves a
    directory that is not an index (a later ``create=True`` open wipes the rest). A directory
    holding a Vespa index raises ``ValueError`` and is left alone.
    """
    reset_index_directory(local_path_from_uri(location))
