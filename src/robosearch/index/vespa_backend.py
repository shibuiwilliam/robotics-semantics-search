"""`VespaIndexBackend`: the optional `IndexBackend` on a Vespa server (ADR-0014).

* **Exact retrieval, statistics of one index.** Hard filters are YQL on exact attributes; BM25 is
  a rank expression over term-frequency tensors with ``N``, ``df`` and average lengths of this
  index only, supplied by the client; soft boosts are an explicit weighted sum; event order is
  matched in Python by the DP of the local backend over every candidate. Text is analysed by the
  local backend's analyzers: Vespa linguistics sees only encoded terms. A partial or degraded
  answer raises :class:`IndexUnavailableError`.
* **ANN.** The server's brute-force cosine runs in float32, off by at most
  ``ann_score_error(dims)``. The client takes every document scoring within twice that of the
  k-th best, rescores those in float64 with the code of the local backend, and orders by
  ``(score, segment_id)``: membership, scores and order equal the local backend's. Guarded:
  a candidate whose server score breaks the bound raises, and so does a plateau of more than
  ``max_ann_candidates`` documents within the margin.
* **Location and ownership.** A local ``file://`` directory holds the writer lock, the pointer to
  the server data and the manifest (``_vespa/location.py``). One process opens an index at a
  time, and the server data belongs to that one directory (``owner_token``): a copy, or a
  directory moved elsewhere, is refused (:class:`IndexNotOwnedError`) and resetting it removes
  its local files only. Moving it back restores access; otherwise rebuild.
* **Current application.** Opening compares the deployed segment schema, meta schema and query
  profile with this code's rendering and refuses a stale deployment.
* **Empty answers.** A wiped or re-created server is detected at open, and later whenever a
  recall, count or fetch finds nothing: the meta document is read again and its absence raises.
  NOT detected: documents removed by something else while the meta document survives (an
  external deployment that drops and re-adds a segment schema, or deletions by another client).
* **Atomicity.** A replacing put is not atomic for Vespa search, so recalls and fetches share a
  fair lock that writes take exclusively, one chunk of documents at a time.
* **Feed is weaker than the local backend's transaction.** Documents are written one by one.
  When the server fails, :meth:`VespaIndexBackend.feed` raises and a prefix of the batch may be
  applied (a put that timed out may even be applied later); feeding the same batch again is
  idempotent and completes it.
* **Application.** Schemas and models are deployed explicitly (``scripts/vespa_deploy.py``);
  the backend never deploys.

The ``vespa`` extra is imported only when an index is opened.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import (
    BM25F_COMPONENTS,
    LEXICAL_SCORER_VESPA,
    NATIVE_FUNCTION_PREFIX,
    NATIVE_INPUT_PREFIX,
    NATIVE_MODEL_KEY_PATTERN,
    SAX_COMPONENT_KEY,
    VECTOR_KEY_TARGET_FIELD,
    FeedReport,
    IndexManifest,
    IndexUnavailableError,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
    StorageURI,
    VectorDType,
    feature_names,
    local_path_from_uri,
)
from robosearch.schemas.raw import SaxField
from robosearch.settings import Settings, get_settings

from ._local.errors import IndexClosedError, IndexCorruptedError
from ._local.events import EVENT_CODE, encode_events, event_scores
from ._local.layout import MANIFEST_FILE, acquire_lock, release_lock
from ._local.text import analyze_sax, analyze_text, japanese_field_text
from ._local.vectors import exact_cosines, unit_query
from ._vespa import deploy
from ._vespa.client import PyvespaTransport, VespaTransport
from ._vespa.config import VespaBackendConfig
from ._vespa.encoding import (
    PreparedDocument,
    RejectedDocument,
    decode_document,
    document_fields,
    enc,
    holds_segment_id,
    prepare_document,
    server_holds,
)
from ._vespa.layout import (
    BM25F_FIELDS,
    META_NAMESPACE,
    META_SCHEMA,
    PARAM_BOOST_SLOTS,
    PROFILE_BM25F,
    PROFILE_PARAM,
    PROFILE_SAX,
    PROFILE_UNRANKED,
    SUMMARY_EVENTS,
    VectorLayout,
    ann_profile,
    ann_query_name,
    native_profile,
    vector_summary,
)
from ._vespa.location import (
    LAYOUT_VERSION,
    REBUILD_HINT,
    IndexNotOwnedError,
    PointerTarget,
    VespaPointer,
    owner_token,
    read_manifest,
    read_pointer,
    read_pointer_target,
    refuse_local_index,
    remove_file,
    write_manifest,
    write_pointer,
)
from ._vespa.rwlock import FairRWLock
from ._vespa.search import (
    Hit,
    IndexQueries,
    LexicalStatistics,
    ann_score_error,
    gather,
    idf,
)
from ._vespa.yql import boost_inputs, filter_clauses, quote
from .base import VESPA_POINTER_FILE

__all__ = [
    "IndexNotOwnedError",
    "VespaBackendConfig",
    "VespaIndexBackend",
    "VespaIndexBackendFactory",
]

TransportFactory = Callable[[str, VespaBackendConfig], VespaTransport]
"""``(query url, config) -> transport``."""
_Leg = Callable[[Sequence[str]], list[ScoredId]]
"""One validated recall leg: ``hard filter conditions -> hits``."""

_ID_BATCH: Final[int] = 1_000
_LOG: Final[logging.Logger] = logging.getLogger(__name__)


def _unique(terms: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(terms))


def _batches[T](items: Sequence[T], size: int) -> Iterable[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _id_condition(segment_ids: Sequence[str]) -> str:
    return f"c_segment_id in ({', '.join(quote(s) for s in segment_ids)})"


def _cells(dimension: str, values: Mapping[str, float]) -> dict[str, object]:
    return {"cells": [{"address": {dimension: k}, "value": v} for k, v in values.items()]}


def _stored_vector(value: object, dims: int) -> NDArray[np.float16]:
    """The float16 vector of an ANN hit, from a ``hex-value`` tensor: ``dims`` big-endian
    float32 cells, each exactly the stored float16 value."""
    if isinstance(value, str) and len(value) == 8 * dims:
        try:
            raw = bytes.fromhex(value)
        except ValueError:
            raw = b""
        if len(raw) == 4 * dims:
            return np.frombuffer(raw, dtype=">f4").astype(np.float16)
    raise IndexUnavailableError("an ANN candidate came back without its stored vector")


def _match_features(hit: Hit) -> Mapping[str, Any]:
    found: object = hit.fields.get("matchfeatures")
    if not isinstance(found, dict):
        raise IndexUnavailableError("query answer without the match features of a hit")
    return cast("Mapping[str, Any]", found)


def _feature(values: Mapping[str, Any], name: str) -> float:
    value: object = values.get(name)
    if not isinstance(value, (int, float)):
        raise IndexUnavailableError(f"query answer without the match feature {name}")
    return float(value)


# ------------------------------------------------------------------------------------ backend
class VespaIndexBackend:
    """One index on a Vespa server; open it through :class:`VespaIndexBackendFactory`."""

    def __init__(
        self,
        *,
        manifest: IndexManifest,
        schema: str,
        index_id: str,
        owner: str,
        transport: VespaTransport,
        config: VespaBackendConfig,
        config_url: str,
        lock_fd: int,
    ) -> None:
        self._manifest = manifest
        self._schema = schema
        self._index_id = index_id
        self._owner = owner
        self._transport = transport
        self._cfg = config
        self._config_url = config_url
        self._lock_fd: int | None = lock_fd
        self._dims: dict[str, int] = {v.field: v.dims for v in manifest.vector_fields}
        self._writer = threading.RLock()  # one feed / delete / close at a time
        self._rw = FairRWLock()
        self._closed = False
        self._pool = ThreadPoolExecutor(
            max_workers=config.io_threads, thread_name_prefix="rs-vespa"
        )
        self._queries = IndexQueries(transport, schema, index_id, config.query_timeout_sec)
        self._stats = LexicalStatistics(self._queries, self._pool)

    @property
    def lexical_scorer_id(self) -> str:
        return LEXICAL_SCORER_VESPA

    def _check_open(self) -> None:
        if self._closed:
            raise IndexClosedError("the index is closed")

    def _confirm_present(self) -> None:
        """Before an empty answer is returned: the server must still hold this index."""
        meta = self._transport.get(META_NAMESPACE, META_SCHEMA, self._index_id)
        if meta is None or meta.get("owner") != self._owner:
            raise IndexUnavailableError(
                "the Vespa server no longer holds this index (wiped, re-created or taken over "
                "since it was opened), so an empty answer is not trusted; rebuild it from the "
                "data lake (index --rebuild)"
            )

    # ------------------------------------------------------------------ writes
    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        """Upsert ``docs``; see `IndexBackend.feed`.

        NOT a transaction (weaker than the local backend): documents are written in chunks of
        concurrent puts. A document the client or the server rejects is counted in ``n_failed``
        and never altered. Any other server failure raises :class:`IndexUnavailableError` after
        the puts in flight have ended; a prefix of the batch may then be applied. Feeding the
        same documents again is idempotent.
        """
        with self._writer:
            self._check_open()
            accepted: dict[str, PreparedDocument] = {}
            errors: list[str] = []
            for doc in docs:
                try:
                    accepted[doc.segment_id] = prepare_document(doc, self._dims)
                except RejectedDocument as reason:
                    errors.append(str(reason))
            rejected_by_server = 0
            for chunk in _batches(list(accepted.values()), self._cfg.write_chunk_docs):
                with self._rw.write():
                    try:
                        answers = gather(self._pool, self._put, chunk)
                    finally:
                        self._stats.invalidate()
                for prepared, reason in zip(chunk, answers, strict=True):
                    if reason is not None:
                        rejected_by_server += 1
                        errors.append(f"{prepared.segment_id}: rejected by the server: {reason}")
            return FeedReport(
                n_docs=len(accepted) - rejected_by_server,
                n_failed=len(errors),
                errors=tuple(errors),
            )

    def _put(self, prepared: PreparedDocument) -> str | None:
        return self._transport.put(
            self._index_id,
            self._schema,
            enc(prepared.segment_id),
            document_fields(prepared, self._index_id),
        )

    def _delete_one(self, segment_id: str) -> None:
        self._transport.delete(self._index_id, self._schema, enc(segment_id))

    def _remove(self, segment_ids: Sequence[str]) -> int:
        for chunk in _batches(segment_ids, self._cfg.write_chunk_docs):
            with self._rw.write():
                try:
                    gather(self._pool, self._delete_one, chunk)
                finally:
                    self._stats.invalidate()
        return len(segment_ids)

    def delete(self, segment_ids: Sequence[str]) -> int:
        with self._writer:
            self._check_open()
            wanted = [s for s in _unique(segment_ids) if holds_segment_id(s)]
            found: list[str] = []
            # no other writer exists, so what is found here is what gets removed
            for batch in _batches(wanted, _ID_BATCH):
                _, hits = self._queries.top((), _id_condition(batch), k=len(batch))
                found.extend(h.segment_id for h in hits)
            return self._remove(found)

    def delete_episode(self, episode_id: str) -> int:
        with self._writer:
            self._check_open()
            if not episode_id or not server_holds(episode_id):
                return 0
            condition = f"c_episode_id contains {quote(episode_id)}"
            total = self._queries.count((), condition)
            if total == 0:
                return 0
            _, hits = self._queries.top((), condition, k=total)
            return self._remove([h.segment_id for h in hits])

    # ------------------------------------------------------------------ fetch
    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        self._check_open()
        wanted = [s for s in _unique(segment_ids) if holds_segment_id(s)]
        with self._rw.read():
            self._check_open()
            found = gather(self._pool, self._fetch_one, wanted)
            docs = [doc for doc in found if doc is not None]
            if wanted and not docs:
                self._confirm_present()
        return docs

    def _fetch_one(self, segment_id: str) -> SegmentDocument | None:
        fields = self._transport.get(
            self._index_id, self._schema, enc(segment_id), f"{self._schema}:doc"
        )
        if fields is None:
            return None
        blob: object = fields.get("doc")
        if not isinstance(blob, str):
            raise IndexCorruptedError(f"{segment_id}: the stored document is missing")
        try:
            doc = decode_document(blob)
        except ValueError as exc:
            raise IndexCorruptedError(f"{segment_id}: {exc}") from None
        if doc.segment_id != segment_id:
            raise IndexCorruptedError(f"{segment_id}: the stored document has another id")
        return doc

    # ------------------------------------------------------------------ recall
    def recall(self, request: RecallRequest) -> list[ScoredId]:
        self._check_open()
        # every input is validated before the first request is sent
        clauses = filter_clauses(request.plan.hard_filters)
        leg = self._leg(request)
        if clauses is None:  # no document can satisfy the filters
            return []
        with self._rw.read():
            self._check_open()
            hits = leg(clauses)
            if not hits:
                self._confirm_present()
            return hits

    def _leg(self, request: RecallRequest) -> _Leg:
        channel = request.channel
        if channel is RecallChannel.param_only:
            return self._param_leg(request)
        if channel is RecallChannel.bm25f:
            return self._bm25f_leg(request)
        if channel is RecallChannel.sax_ngram:
            return self._sax_leg(request)
        if channel is RecallChannel.event_phrase:
            return self._event_leg(request)
        return self._ann_leg(request)

    def _bm25f_leg(self, request: RecallRequest) -> _Leg:
        text = request.plan.lexical_query
        if text is None or not text.strip():
            raise ValueError("bm25f requires a non-empty plan.lexical_query")
        words = _unique(analyze_text(text))
        ja_words = _unique(analyze_text(japanese_field_text(text)))
        terms = {
            name: [enc(w) for w in (ja_words if name == "caption_ja" else words)]
            for name in BM25F_FIELDS
        }
        boosts = {
            f"input.query(boost_{c})": float(self._cfg.field_boosts[c]) for c in BM25F_COMPONENTS
        }
        components = {c: f"comp_{c}" for c in BM25F_COMPONENTS}

        def run(clauses: Sequence[str]) -> list[ScoredId]:
            return self._lexical(clauses, request.k, PROFILE_BM25F, terms, boosts, components)

        return run

    def _sax_leg(self, request: RecallRequest) -> _Leg:
        if not request.sax_tokens:
            raise ValueError("sax_ngram requires non-empty sax_tokens")
        terms: dict[str, list[str]] = {}
        components: dict[str, str] = {}
        for raw, tokens in request.sax_tokens.items():
            field = SaxField(raw)
            name = f"sax_{field.value}"
            terms[name] = [enc(t) for t in _unique(analyze_sax(tokens))]
            components[SAX_COMPONENT_KEY[field]] = f"comp_{name}"

        def run(clauses: Sequence[str]) -> list[ScoredId]:
            return self._lexical(clauses, request.k, PROFILE_SAX, terms, {}, components)

        return run

    def _lexical(
        self,
        clauses: Sequence[str],
        k: int,
        profile: str,
        terms: Mapping[str, Sequence[str]],
        inputs: Mapping[str, object],
        components: Mapping[str, str],
    ) -> list[ScoredId]:
        """BM25 over ``terms`` (lexical field -> encoded terms); ``components`` maps the
        component keys to the match features that hold them."""
        pairs = [(name, term) for name, wanted in terms.items() for term in wanted]
        if not pairs:
            return []
        stats = self._stats.collect(pairs)
        matching = [p for p in pairs if stats.df[p] > 0]
        if not matching:
            return []
        query = dict(inputs)
        for name in terms:
            weights = {
                term: idf(stats.n_docs, stats.df[(field, term)])
                for field, term in matching
                if field == name
            }
            query[f"input.query(idf_{name})"] = _cells("t", weights)
            query[f"input.query(avg_{name})"] = stats.average[name]
        condition = " or ".join(f"lex_{name} contains {quote(term)}" for name, term in matching)
        _, hits = self._queries.top(clauses, condition, k=k, profile=profile, inputs=query)
        out: list[ScoredId] = []
        for hit in hits:
            features = _match_features(hit)
            if hit.score > 0.0:
                out.append(
                    ScoredId(
                        segment_id=hit.segment_id,
                        score=hit.score,
                        components={
                            key: _feature(features, name) for key, name in components.items()
                        },
                    )
                )
        return out

    def _event_leg(self, request: RecallRequest) -> _Leg:
        query = request.plan.event_query
        if query is None:
            raise ValueError("event_phrase requires plan.event_query")
        tokens = [str(t) for t in query.tokens]
        if not tokens or any(t not in EVENT_CODE for t in tokens):
            raise ValueError("event_phrase requires known physics event tokens")
        limit = self._cfg.max_unordered_event_tokens
        if not query.ordered and len(tokens) > limit:
            raise ValueError(
                f"an unordered event query supports at most {limit} tokens, got {len(tokens)}"
            )
        codes = [EVENT_CODE[t] for t in tokens]
        condition = " and ".join(f"lex_events contains {quote(enc(t))}" for t in _unique(tokens))

        def run(clauses: Sequence[str]) -> list[ScoredId]:
            total = self._queries.count(clauses, condition)
            if total > self._cfg.max_event_candidates:
                raise IndexUnavailableError(
                    f"event_phrase has {total} candidates, more than max_event_candidates "
                    f"({self._cfg.max_event_candidates}); narrow the filters or raise the limit"
                )
            if total == 0:
                return []
            _, hits = self._queries.top(
                clauses,
                condition,
                k=total,
                summary=SUMMARY_EVENTS,
                select="c_segment_id, events",
            )
            encoded: list[list[int]] = []
            for hit in hits:
                events: object = hit.fields.get("events")
                if not isinstance(events, str) or any(t not in EVENT_CODE for t in events.split()):
                    raise IndexUnavailableError("a candidate came back without its events")
                encoded.append(encode_events(events))
            rows = np.zeros(
                (len(encoded), max((len(r) for r in encoded), default=1) or 1), dtype=np.uint8
            )
            for i, row in enumerate(encoded):
                rows[i, : len(row)] = row
            matched, scores = event_scores(
                rows, codes, query.max_gap, ordered=query.ordered, max_unordered_tokens=limit
            )
            found = sorted(
                (-float(scores[i]), hits[i].segment_id) for i in np.flatnonzero(matched).tolist()
            )
            return [ScoredId(segment_id=s, score=-negated) for negated, s in found[: request.k]]

        return run

    def _ann_leg(self, request: RecallRequest) -> _Leg:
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
        q64 = unit_query(request.vector, dims)  # accepts and refuses what the local scan does
        inputs: dict[str, object] = {
            f"input.query({ann_query_name(field, dims)})": q64.tolist(),
            # the compact rendering of the stored vectors (half the time of the numeric lists)
            "presentation.format.tensors": "hex-value",
        }
        bound = ann_score_error(dims)

        def run(clauses: Sequence[str]) -> list[ScoredId]:
            hits = self._queries.within_margin(
                clauses,
                f"has_{field} = true",
                k=request.k,
                margin=2.0 * bound,  # twice: the k-th score is off too
                limit=self._cfg.max_ann_candidates,
                profile=ann_profile(field),
                summary=vector_summary(field),
                select=f"c_segment_id, vec_{field}",
                inputs=inputs,
            )
            if not hits:
                return []
            rows = np.stack([_stored_vector(h.fields.get(f"vec_{field}"), dims) for h in hits])
            exact = exact_cosines(rows, q64)
            server = np.asarray([h.score for h in hits], dtype=np.float64)
            worst = float(np.max(np.abs(server - exact)))
            if worst > bound:
                raise IndexUnavailableError(
                    f"a server ANN score differs from the float64 cosine by {worst:.3g}, beyond "
                    f"the error bound {bound:.3g}: the exact top-k cannot be guaranteed"
                )
            ranked = sorted(
                (-float(score), h.segment_id) for score, h in zip(exact, hits, strict=True)
            )
            return [ScoredId(segment_id=s, score=-negated) for negated, s in ranked[: request.k]]

        return run

    def _param_leg(self, request: RecallRequest) -> _Leg:
        boosts = request.plan.soft_boosts
        cells = [boost_inputs(b.filter) for b in boosts]
        if len(boosts) > PARAM_BOOST_SLOTS:
            raise ValueError(
                f"param_only supports at most {PARAM_BOOST_SLOTS} soft boosts, got {len(boosts)}"
            )
        for boost in boosts:
            if boost.weight < sys.float_info.min:
                raise ValueError(
                    f"soft boost weight {boost.weight!r} is subnormal: the server corrupts it "
                    "(use a weight of at least sys.float_info.min)"
                )
        inputs: dict[str, object] = {}
        for i, (boost, cell) in enumerate(zip(boosts, cells, strict=True)):
            inputs[f"input.query(w{i})"] = float(boost.weight)
            inputs[f"input.query(lo{i})"] = _cells("f", cell.lo)
            inputs[f"input.query(hi{i})"] = _cells("f", cell.hi)
            inputs[f"input.query(cat{i})"] = _cells("v", cell.cat)
        profile = PROFILE_PARAM if boosts else PROFILE_UNRANKED

        def run(clauses: Sequence[str]) -> list[ScoredId]:
            _, hits = self._queries.top(clauses, k=request.k, profile=profile, inputs=inputs)
            return [ScoredId(segment_id=h.segment_id, score=h.score) for h in hits]

        return run

    # ------------------------------------------------------------------ native model scoring
    def score_features(
        self,
        model_key: str,
        segment_ids: Sequence[str],
        features: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Raw scores of a deployed model, aligned with ``segment_ids``; see
        `NativeModelScorer`. ``-0.0`` is sent as ``0.0``.

        This is a parity path, not serving: it does NOT check which lexical scorer the model was
        trained on (it only receives a model key). A caller that ranks with these scores MUST
        first require ``schemas.model_may_score(model_scorer_id=...,
        backend_scorer_id=index.base.backend_scorer_id(backend))``; a model trained on the local
        backend's features (``tantivy-bm25-v1``) may not rank this backend's candidates.
        """
        self._check_open()
        ids = list(segment_ids)
        names = feature_names()
        values = np.asarray(features, dtype=np.float64)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("segment_ids must be a non-empty list without duplicates")
        if values.shape != (len(ids), len(names)):
            raise ValueError(
                f"features must have shape ({len(ids)}, {len(names)}), got {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError("features must be finite")
        if re.fullmatch(NATIVE_MODEL_KEY_PATTERN, model_key) is None:
            raise ValueError(f"invalid native model key {model_key!r}")
        unknown = [s for s in ids if not holds_segment_id(s)]
        if unknown:
            raise ValueError(f"ids not in this index: {[s[:80] for s in unknown[:5]]}")
        if model_key not in deploy.deployed_model_keys(config_url=self._config_url):
            raise ValueError(f"model {model_key} is not deployed (scripts/vespa_deploy.py --model)")
        values = values + 0.0  # -0.0 -> 0.0
        keys = [enc(s) for s in ids]
        inputs: dict[str, object] = {
            f"input.query({NATIVE_INPUT_PREFIX}{name})": _cells(
                "d", dict(zip(keys, values[:, j].tolist(), strict=True))
            )
            for j, name in enumerate(names)
        }
        with self._rw.read():
            self._check_open()
            total, hits = self._queries.top(
                (), _id_condition(ids), k=len(ids), profile=native_profile(model_key), inputs=inputs
            )
        by_id = {h.segment_id: h for h in hits}
        missing = [s for s in ids if s not in by_id]
        if missing:
            raise ValueError(f"ids not in this index: {missing[:5]}")
        if total != len(ids):
            raise IndexUnavailableError("the server scored documents that were not asked for")
        scores = np.empty(len(ids), dtype=np.float64)
        used = np.empty_like(values)
        for i, segment_id in enumerate(ids):
            hit = by_id[segment_id]
            reported = _match_features(hit)
            used[i] = [_feature(reported, NATIVE_FUNCTION_PREFIX + name) for name in names]
            scores[i] = hit.score
        differs = used.view(np.int64) != values.view(np.int64)
        if differs.any():
            i, j = (int(a[0]) for a in np.nonzero(differs))
            raise IndexUnavailableError(
                f"the model used {used[i, j]!r} for feature {names[j]} of {ids[i]}, "
                f"not the value sent ({values[i, j]!r})"
            )
        return scores

    # ------------------------------------------------------------------ misc protocol
    def manifest(self) -> IndexManifest:
        return self._manifest.model_copy(update={"segment_count": self.count()})

    def count(self) -> int:
        self._check_open()
        with self._rw.read():
            self._check_open()
            n = self._queries.count()
            if n == 0:
                self._confirm_present()
            return n

    def close(self) -> None:
        with self._writer:
            if self._closed:
                return
            with self._rw.write():  # waits for the recalls and fetches in flight
                self._closed = True
            try:
                self._pool.shutdown(wait=True)
                self._transport.close()
            finally:
                if self._lock_fd is not None:
                    release_lock(self._lock_fd)
                    self._lock_fd = None

    def __enter__(self) -> VespaIndexBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ------------------------------------------------------------------------------------ factory
def _pyvespa_transport(url: str, config: VespaBackendConfig) -> VespaTransport:
    return PyvespaTransport(url, connections=config.io_threads, retries=config.connection_retries)


def _choose_schema(schemas: frozenset[str], manifest: IndexManifest) -> str:
    """The deployed schema a new index uses: the exact layout, else the smallest covering one."""
    exact = VectorLayout.from_manifest(manifest)
    covering: list[VectorLayout] = []
    for name in schemas:
        try:
            layout = VectorLayout.from_schema_name(name)
        except ValueError:
            continue
        if layout.covers(manifest):
            covering.append(layout)
    if META_SCHEMA not in schemas or not covering:
        raise IndexUnavailableError(
            "no deployed Vespa schema covers the vector fields of this index; deploy it with: "
            + deploy.deploy_command([exact])
        )
    if exact in covering:
        return exact.schema_name
    return min(covering, key=lambda v: (sum(v.all_dims().values()), v)).schema_name


class VespaIndexBackendFactory:
    """`ResettableIndexBackendFactory` of the Vespa backend.

    ``location`` must be a ``file://`` URI. The server endpoints come from ``settings``
    (default ``get_settings()``, read when an index is opened) and are never stored.
    ``transport_factory`` replaces the pyvespa data plane (tests).
    """

    def __init__(
        self,
        config: VespaBackendConfig | None = None,
        *,
        settings: Settings | None = None,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        self._config = config or VespaBackendConfig()
        self._settings = settings
        self._connect = transport_factory or _pyvespa_transport

    def _endpoints(self) -> Settings:
        return self._settings or get_settings()

    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> VespaIndexBackend:
        path = local_path_from_uri(location)
        if path.is_dir():
            refuse_local_index(path)
        if not (path / MANIFEST_FILE).exists() and not create:
            raise FileNotFoundError(f"no index at {location}")
        path.mkdir(parents=True, exist_ok=True)
        lock_fd = acquire_lock(path)
        try:
            refuse_local_index(path)
            if (path / MANIFEST_FILE).exists():
                stored = read_manifest(path)
                stored.assert_compatible(manifest)  # ManifestMismatchError, either `create`
                return self._open(path, stored, lock_fd)
            if not create:
                raise FileNotFoundError(f"no index at {location}")
            return self._create(path, manifest, lock_fd)
        except BaseException:
            release_lock(lock_fd)
            raise

    def _backend(
        self,
        manifest: IndexManifest,
        pointer: VespaPointer,
        owner: str,
        transport: VespaTransport,
        lock_fd: int,
    ) -> VespaIndexBackend:
        return VespaIndexBackend(
            manifest=manifest,
            schema=pointer.schema_name,
            index_id=pointer.index_id,
            owner=owner,
            transport=transport,
            config=self._config,
            config_url=self._endpoints().vespa_config_url,
            lock_fd=lock_fd,
        )

    def _open(self, path: Path, stored: IndexManifest, lock_fd: int) -> VespaIndexBackend:
        if not (path / VESPA_POINTER_FILE).exists():
            raise IndexCorruptedError(
                f"index directory {path.name!r} has a manifest but no {VESPA_POINTER_FILE}"
            )
        pointer = read_pointer(path)
        try:
            layout = VectorLayout.from_schema_name(pointer.schema_name)
        except ValueError as exc:
            raise IndexCorruptedError(f"index {path.name!r}: {exc}; {REBUILD_HINT}") from None
        if not layout.covers(stored):
            raise IndexCorruptedError(
                f"index {path.name!r}: schema {pointer.schema_name} does not cover its manifest; "
                f"{REBUILD_HINT}"
            )
        settings = self._endpoints()
        schemas = deploy.deployed_schemas(config_url=settings.vespa_config_url)
        if pointer.schema_name not in schemas or META_SCHEMA not in schemas:
            raise IndexUnavailableError(
                f"the schema {pointer.schema_name} of this index is not deployed; deploy it with: "
                f"{deploy.deploy_command([layout])} (then rebuild the index from the data lake "
                "if the server was wiped)"
            )
        self._require_current(layout, settings.vespa_config_url)
        owner = owner_token(path)
        transport = self._connect(settings.vespa_url, self._config)
        try:
            meta = transport.get(META_NAMESPACE, META_SCHEMA, pointer.index_id)
            if meta is None:
                raise IndexUnavailableError(
                    f"the Vespa server does not hold the index {path.name!r} (it was wiped or "
                    "re-created); rebuild it from the data lake (index --rebuild)"
                )
            if meta.get("owner") != owner:
                raise IndexNotOwnedError(
                    f"index directory {path.name!r} does not own its data on the Vespa server: "
                    "the data belongs to the directory it was created in, and this one is a copy "
                    "of it, or was moved or restored since. Nothing on the server was touched. "
                    "If it was moved by mistake, move it back (this restores access when the move "
                    "stayed on one filesystem); otherwise rebuild this directory from the data "
                    "lake (index --rebuild): that removes only its local files and creates a new "
                    "index. The old documents stay on the server until the owning directory is "
                    "reset, and are orphaned if it no longer exists."
                )
            try:
                remote = IndexManifest.model_validate_json(str(meta.get("manifest", "")))
            except ValueError as exc:
                raise IndexCorruptedError(
                    f"index {path.name!r}: unreadable manifest on the server"
                ) from exc
            stored.assert_compatible(remote)
            if meta.get("schema_name") != pointer.schema_name:
                raise IndexCorruptedError(
                    f"index {path.name!r}: the server records another schema for it"
                )
            return self._backend(stored, pointer, owner, transport, lock_fd)
        except BaseException:
            transport.close()
            raise

    def _create(self, path: Path, manifest: IndexManifest, lock_fd: int) -> VespaIndexBackend:
        for field in manifest.vector_fields:
            if field.dtype is not VectorDType.float16:
                raise ValueError(
                    f"the Vespa backend stores float16 vectors; manifest field {field.field!r} "
                    f"declares {field.dtype.value}"
                )
        settings = self._endpoints()
        schemas = deploy.deployed_schemas(config_url=settings.vespa_config_url)
        schema = _choose_schema(schemas, manifest)
        self._require_current(VectorLayout.from_schema_name(schema), settings.vespa_config_url)
        owner = owner_token(path)
        transport = self._connect(settings.vespa_url, self._config)
        try:
            if (path / VESPA_POINTER_FILE).exists():  # an interrupted creation or reset
                old = read_pointer_target(path)
                if old is None:
                    _warn_unreadable(path)
                elif self._owns(path, transport, schemas, old):
                    self._purge(transport, schemas, old)
            pointer = VespaPointer.model_validate(
                {
                    "layout_version": LAYOUT_VERSION,
                    "index_id": secrets.token_hex(16),
                    "schema": schema,
                }
            )
            write_pointer(path, pointer)
            rejected = transport.put(
                META_NAMESPACE,
                META_SCHEMA,
                pointer.index_id,
                {
                    "index_id": pointer.index_id,
                    "schema_name": schema,
                    "owner": owner,
                    # ASCII JSON: the server holds it whatever the corpus name contains
                    "manifest": json.dumps(manifest.model_dump(mode="json")),
                },
            )
            if rejected is not None:
                raise IndexUnavailableError(f"the server rejected the manifest: {rejected}")
            write_manifest(path, manifest)  # last: from here on the directory is an index
            return self._backend(manifest, pointer, owner, transport, lock_fd)
        except BaseException:
            transport.close()
            raise

    def _require_current(self, layout: VectorLayout, config_url: str) -> None:
        stale = deploy.stale_files(layout, config_url=config_url)
        if stale:
            raise IndexUnavailableError(
                f"the deployed Vespa application differs from this code in {list(stale)}; "
                f"redeploy it with: {deploy.deploy_command([layout])}"
            )

    def _owns(
        self,
        path: Path,
        transport: VespaTransport,
        schemas: frozenset[str],
        target: PointerTarget,
    ) -> bool:
        """Whether ``path`` may delete the server data of ``target``: only when the meta document
        names it as the owner. Anything else is left alone and logged."""
        meta = None
        if META_SCHEMA in schemas:
            meta = transport.get(META_NAMESPACE, META_SCHEMA, target.index_id)
        if meta is None:
            _LOG.warning(
                "index %r: the server has no meta document for index id %s, so ownership cannot "
                "be proven; nothing is deleted on the server (its documents, if any, are "
                "orphaned)",
                path.name,
                target.index_id,
            )
            return False
        if meta.get("owner") != owner_token(path):
            _LOG.warning(
                "index %r: the server data of index id %s belongs to another directory (this one "
                "is a copy, or was moved or restored); only the local files are removed",
                path.name,
                target.index_id,
            )
            return False
        return True

    def _purge(
        self, transport: VespaTransport, schemas: frozenset[str], target: PointerTarget
    ) -> None:
        """Delete every document of ``target`` and its meta document (the meta document last, so
        that an interrupted purge can still prove ownership)."""
        schema, index_id = target.schema_name, target.index_id
        if schema in schemas:  # otherwise its documents went with the schema
            queries = IndexQueries(transport, schema, index_id, self._config.query_timeout_sec)

            def delete(segment_id: str) -> None:
                transport.delete(index_id, schema, enc(segment_id))

            previous: set[str] = set()
            with ThreadPoolExecutor(max_workers=self._config.io_threads) as pool:
                while True:
                    _, hits = queries.top(k=_ID_BATCH)
                    if not hits:
                        break
                    ids = [h.segment_id for h in hits]
                    if previous.intersection(ids):
                        raise IndexUnavailableError("deleted documents are still found")
                    gather(pool, delete, ids)
                    previous = set(ids)
        if META_SCHEMA in schemas:
            transport.delete(META_NAMESPACE, META_SCHEMA, index_id)

    def reset(self, location: StorageURI) -> None:
        """Remove the index at ``location``: manifest first, then the documents and the meta
        document on the server, then the pointer. Unrelated files stay.

        Server data is deleted only when this directory owns it. A copy (or a moved or restored
        directory), a directory whose meta document is gone, and one whose pointer cannot be read
        lose their local files only, with a warning that names what stays on the server. A
        pointer of another layout version is read for its index id and schema.

        Raises :class:`IndexLockedError` while the index is open, ``ValueError`` for a directory
        of another backend and :class:`IndexUnavailableError` when the server fails (an
        interrupted reset leaves no index; reset again or create over it).
        """
        path = local_path_from_uri(location)
        if not path.is_dir():
            return
        lock_fd = acquire_lock(path)
        try:
            refuse_local_index(path)
            if not (path / VESPA_POINTER_FILE).exists():
                if (path / MANIFEST_FILE).exists():
                    raise ValueError(f"index directory {path.name!r} is not a Vespa index")
                return
            target = read_pointer_target(path)
            if target is None:
                _warn_unreadable(path)
                remove_file(path, MANIFEST_FILE)
                remove_file(path, VESPA_POINTER_FILE)
                return
            settings = self._endpoints()
            # read the server before removing anything
            schemas = deploy.deployed_schemas(config_url=settings.vespa_config_url)
            transport = self._connect(settings.vespa_url, self._config)
            try:
                owned = self._owns(path, transport, schemas, target)
                remove_file(path, MANIFEST_FILE)
                if owned:
                    self._purge(transport, schemas, target)
                remove_file(path, VESPA_POINTER_FILE)
            finally:
                transport.close()
        finally:
            release_lock(lock_fd)


def _warn_unreadable(path: Path) -> None:
    _LOG.warning(
        "index %r: %s cannot be read, so the documents it fed are unknown; only the local files "
        "are replaced (documents on the Vespa server may be orphaned)",
        path.name,
        VESPA_POINTER_FILE,
    )
