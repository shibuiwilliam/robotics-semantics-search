"""`IndexBackend` Protocol (CLAUDE.md sections 3.2, 4.5, 4.6; ADR-0010).

Layer 2 module: imports only ``robosearch.schemas`` (besides the standard library and numpy). It
never imports ``providers`` (L2 sibling) nor anything above L2 (invariant 8). The value types
(``RecallChannel``, ``RecallRequest``, ``ScoredId``, ``TsMatch``, ``CandidatePayload``,
``FeedReport``) live in L1 ``robosearch.schemas`` and are re-exported here.

Both backends (``LocalIndexBackend`` default, ``VespaIndexBackend`` optional) implement this
Protocol and must pass the same backend contract tests
(``tests/integration/test_backend_contract.py``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import (
    BM25F_COMPONENTS,
    COMPONENT_KEYS,
    LEXICAL_SCORER_TANTIVY,
    LEXICAL_SCORER_VESPA,
    SAX_COMPONENT_KEY,
    CandidatePayload,
    FeedReport,
    IndexManifest,
    IndexUnavailableError,
    ManifestMismatchError,
    QueryVectorKey,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
    StorageURI,
    TsMatch,
)

__all__ = [
    "BM25F_COMPONENTS",
    "COMPONENT_KEYS",
    "LEXICAL_SCORER_TANTIVY",
    "LEXICAL_SCORER_VESPA",
    "SAX_COMPONENT_KEY",
    "VESPA_POINTER_FILE",
    "CandidatePayload",
    "FeedReport",
    "IndexBackend",
    "IndexBackendFactory",
    "IndexUnavailableError",
    "ManifestMismatchError",
    "NativeModelScorer",
    "QueryVectorKey",
    "RecallChannel",
    "RecallRequest",
    "ResettableIndexBackendFactory",
    "ScoredId",
    "ScorerIdentity",
    "TsMatch",
    "backend_scorer_id",
    "check_manifest_compatible",
]

VESPA_POINTER_FILE: Final[str] = "vespa_index.json"
"""File that marks an index directory as a Vespa index (ADR-0014). The local backend refuses to
open or reset a directory holding it; the Vespa backend refuses a local index directory."""


@runtime_checkable
class IndexBackend(Protocol):
    """Storage + recall for ``SegmentDocument`` s. Implementations: local (default), Vespa.

    Thread safety: ``recall`` and ``fetch`` are safe to call concurrently from several threads
    (the orchestrator runs the recall legs in parallel), also concurrently with ``feed``: each
    ``recall`` / ``fetch`` sees a consistent state, i.e. a document is either fully visible
    (all fields, all vectors) or not visible at all. ``feed``, ``delete`` and ``delete_episode``
    are not required to be concurrent with each other.
    """

    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        """Upsert documents by ``segment_id`` (idempotent; re-feeding replaces).

        Everything fed before this returns is durable AND visible to subsequent ``recall`` /
        ``fetch`` calls. A document whose vector fields or dimensions disagree with
        the index manifest (wrong length, or a vector field the manifest does not declare) is
        NOT indexed: it is counted in ``FeedReport.n_failed`` with one message in ``errors``
        (vectors are never silently truncated, padded or dropped), and a previously indexed
        document with the same id is left untouched (ADR-0010 addendum A9). Duplicate ids inside
        one batch: the last one wins (A11). The upsert is atomic per document: a concurrent
        ``recall`` sees the old or the new version of a replaced document, never neither.
        Vectors are stored as fed (float16) and ``fetch`` returns them as fed (A8).
        """
        ...

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        """Run ONE recall leg (``request.channel``) and return its top ``request.k`` hits.

        Contract (relied upon by the backend contract tests):

        * Hard filters: ``request.plan.hard_filters`` are applied EXACTLY on every channel. A
          document outside any filter is NEVER returned, however high its score (CLAUDE.md
          section 3.2 step 2). Filters are applied before top-k selection, not after. A filter
          on a field outside ``ALL_FILTERABLE_FIELDS`` raises ``ValueError`` (also when the
          ``RangeFilter`` validator was bypassed). ``gte`` / ``lte`` are inclusive; an exclusive
          bound is the router's job (``math.nextafter``). Filters never change BM25 collection
          statistics: a document scores the same with and without a filter (ADR-0010 addendum
          A10). All filters of a plan are ANDed.
        * List fields (``LIST_FILTERABLE_FIELDS``, kind ``string_list``; today only
          ``mjcf_entities``; ADR-0021 D-8): ``eq: v`` keeps a document whose list contains
          ``v``; ``in: [a, b]`` keeps one whose list contains at least one of them. Matching is
          exact and case-sensitive on whole entity names (``object_box`` never matches
          ``object_box_2`` or ``Object_box``); ``gte`` / ``lte`` on a list field raise
          ``ValueError``. Several filters on one list field are ANDed like any filters. List
          filters obey every rule above (exact on every channel, before top-k, no effect on
          scores). Only ``FILTERABLE_FIELDS`` are mirrored as filter columns; how a backend
          evaluates list membership is backend-specific (ADR-0021 D-8).
        * Result membership (addendum A3/A4): the lexical channels (``bm25f``, ``event_phrase``,
          ``sax_ngram``) return ONLY documents with a positive match; ANN channels return the
          top ``k`` of all filter-passing documents that have the vector; ``param_only`` returns
          the filter-passing documents ranked by (soft-boost score descending, ``segment_id``
          ascending), zero-score documents included (score 0.0).
        * ``event_phrase`` (A1/A2): ``EventQuery.max_gap`` bounds the intervening tokens between
          each ADJACENT pair of matched tokens; ``ordered=False`` accepts any order of the
          tokens; ``score = 1 / (1 + minimum total gap)`` over the valid matches.
        * Resolved inputs only: the ``RecallRequest`` validator guarantees the query vector
          (ANN channels) or the SAX tokens (``sax_ngram``). A backend MUST NOT embed text or
          encode waveforms; it only consumes what the request carries.
        * ANN score semantics: ``score`` is the cosine similarity between the request vector
          and the stored vector, computed as if the stored vector were L2-normalised (a zero
          stored vector scores 0.0, never NaN; ``fetch`` still returns vectors as fed, addendum
          A8). The request validator guarantees a non-zero-norm request vector. A request vector
          whose length differs from the manifest dims for that field, or that is missing on an
          ANN request (validator bypassed), raises ``ValueError`` (A13).
        * Ordering: sorted by descending ``score``, ties broken by ascending ``segment_id``;
          at most ``request.k`` items (fewer if fewer documents match). Deterministic.
        * ``ScoredId.components`` carries the raw per-field scores behind ``score`` and MUST be
          filled for ``bm25f`` and ``sax_ngram`` hits: ``bm25f`` uses the keys of
          ``BM25F_COMPONENTS`` (``task``, ``events``, ``caption``, ``entities``; all four present,
          0.0 where a field did not match); ``sax_ngram`` uses ``SAX_COMPONENT_KEY[field]`` for
          each SAX field present in the request (0.0 where that field did not match). Components
          are RAW per-field scores; ``bm25f`` ``score = sum(field boost * component)`` and
          ``sax_ngram`` ``score = sum(component)`` (A5, A7). The ``bm25f`` field mapping is
          ``task`` = ``params.task_type``, ``events`` = ``event_sequence_tokens``, ``caption`` =
          ``auto_caption_en`` + ``auto_caption_ja``, ``entities`` = ``mjcf_entities``. Other
          channels may leave it empty. The
          orchestrator copies it into ``CandidatePayload.channel_components[leg_id]``, from which
          ``ltr/features.py`` derives the lexical features.
        * Soft boosts: ``plan.soft_boosts`` are applied ONLY by the ``param_only`` channel, whose
          score is the sum of the weights of the boosts a document matches (over documents that
          pass the hard filters; ties by ``segment_id``). Every other channel ignores soft
          boosts; fusion happens in L4. Soft boosts are scalar (the ``SoftBoost`` validator
          refuses a list field).
        """
        ...

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        """Hydrate documents by id.

        Vectors are returned as stored (float16 as fed, not re-normalised). Order of
        ``segment_ids`` is preserved. Unknown ids are OMITTED (no error), because
        recall and fetch are separate calls and a concurrent re-index may drop a document; the
        caller detects loss by comparing lengths. Duplicate ids are returned once, at their first
        position.
        """
        ...

    def delete(self, segment_ids: Sequence[str]) -> int:
        """Remove documents by id; returns the number actually removed. Idempotent."""
        ...

    def delete_episode(self, episode_id: str) -> int:
        """Remove every segment of an episode; returns the number removed. Idempotent."""
        ...

    def manifest(self) -> IndexManifest:
        """Embedding-space manifest of the open index (CLAUDE.md section 4.5, invariant 12).

        ``segment_count`` in the returned manifest is advisory (it may lag behind concurrent
        ``feed`` / ``delete`` calls); use :meth:`count` for the exact number.
        """
        ...

    def count(self) -> int:
        """Number of documents currently in the index; exact at call time.

        (``manifest().segment_count`` is advisory and may lag behind.)
        """
        ...

    def close(self) -> None:
        """Release resources; the backend must not be used afterwards. Idempotent."""
        ...


@runtime_checkable
class IndexBackendFactory(Protocol):
    """Opens (or creates) an index at ``location``; the manifest check cannot be forgotten."""

    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> IndexBackend:
        """Open the index at ``location`` for the embedding spaces described by ``manifest``.

        Raises :class:`ManifestMismatchError` when an existing index disagrees with ``manifest``
        (invariant 12), with either value of ``create``. With ``create=True`` a missing index
        is created and stamped with ``manifest``, while an existing compatible index is opened
        and NEVER wiped (ADR-0010 addendum A12); with ``create=False`` a missing index is an
        error (``FileNotFoundError``).
        """
        ...


@runtime_checkable
class ResettableIndexBackendFactory(IndexBackendFactory, Protocol):
    """A factory that can also wipe its own index, for a rebuild from the lake (invariant 1)."""

    def reset(self, location: StorageURI) -> None:
        """Remove the index at ``location`` (its documents, manifest and backend-owned files).

        Takes the same writer lock as opening and fails, removing nothing, while the index is
        open. A missing index is a no-op. Never touches another index or a directory holding an
        index of another backend (``ValueError``). The manifest file goes first, so an
        interrupted reset leaves a location that is not an index and that ``create=True``
        completes.
        """
        ...


@runtime_checkable
class ScorerIdentity(Protocol):
    """A backend that names its lexical scorer (ADR-0014, ``schemas.model_may_score``)."""

    @property
    def lexical_scorer_id(self) -> str:
        """``LEXICAL_SCORER_TANTIVY`` or ``LEXICAL_SCORER_VESPA``; constant per backend."""
        ...


def backend_scorer_id(backend: object) -> str | None:
    """The declared lexical scorer of ``backend``; ``None`` when it declares none.

    ``None`` never allows a model to score (``schemas.model_may_score``).
    """
    return backend.lexical_scorer_id if isinstance(backend, ScorerIdentity) else None


@runtime_checkable
class NativeModelScorer(Protocol):
    """A backend that evaluates a deployed copy of a LightGBM model itself (ADR-0014).

    It computes no feature: the caller supplies the values produced by ``ltr/features.py``
    (invariant 6). The Python ranker stays the reference; this path is parity-tested against it
    and is not part of serving.
    """

    def score_features(
        self,
        model_key: str,
        segment_ids: Sequence[str],
        features: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Raw model scores of the given candidates, aligned with ``segment_ids``.

        ``model_key`` is ``schemas.native_model_key`` of a deployed model. ``features`` has
        shape ``(len(segment_ids), len(feature_names()))``: row ``i`` belongs to
        ``segment_ids[i]``, columns follow ``schemas.feature_names()``.

        Raises ``ValueError`` (nothing is scored) for an empty or duplicated id list, an id that
        is not in this index, a wrong shape, a non-finite value or a model that is not deployed.
        Raises :class:`IndexUnavailableError` when the service answers partially, or when the
        feature values it reports having used differ from the values sent (a feature that did
        not arrive must never be read as 0.0).
        """
        ...


def check_manifest_compatible(backend: IndexBackend, expected: IndexManifest) -> None:
    """Refuse to run on a mismatched index (invariant 12).

    ``expected`` is the manifest derived from the current configuration (providers config +
    ``FEATURE_SPEC``). Raises :class:`ManifestMismatchError` when the backend's on-disk manifest
    differs in schema version, feature spec hash or any vector space.
    """
    backend.manifest().assert_compatible(expected)
