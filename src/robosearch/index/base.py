"""`IndexBackend` Protocol (CLAUDE.md sections 3.2, 4.5, 4.6; ADR-0010).

Layer 2 module: imports only ``robosearch.schemas`` (and the standard library). It never imports
``providers`` (L2 sibling) nor anything above L2 (invariant 8). The value types
(``RecallChannel``, ``RecallRequest``, ``ScoredId``, ``TsMatch``, ``CandidatePayload``,
``FeedReport``) live in L1 ``robosearch.schemas`` and are re-exported here.

Both backends (``LocalIndexBackend`` default, ``VespaIndexBackend`` optional) implement this
Protocol and must pass the same backend contract tests
(``tests/integration/test_backend_contract.py``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from robosearch.schemas import (
    BM25F_COMPONENTS,
    COMPONENT_KEYS,
    SAX_COMPONENT_KEY,
    CandidatePayload,
    FeedReport,
    IndexManifest,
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
    "SAX_COMPONENT_KEY",
    "CandidatePayload",
    "FeedReport",
    "IndexBackend",
    "IndexBackendFactory",
    "ManifestMismatchError",
    "QueryVectorKey",
    "RecallChannel",
    "RecallRequest",
    "ScoredId",
    "TsMatch",
    "check_manifest_compatible",
]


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
        the index manifest is NOT indexed: it is counted in ``FeedReport.n_failed`` with one
        message in ``errors`` (vectors are never silently truncated, padded or dropped).
        """
        ...

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        """Run ONE recall leg (``request.channel``) and return its top ``request.k`` hits.

        Contract (relied upon by the backend contract tests):

        * Hard filters: ``request.plan.hard_filters`` are applied EXACTLY on every channel. A
          document outside any filter is NEVER returned, however high its score (CLAUDE.md
          section 3.2 step 2). Filters are applied before top-k selection, not after. A filter
          on an unknown field raises ``ValueError``.
        * Resolved inputs only: the ``RecallRequest`` validator guarantees the query vector
          (ANN channels) or the SAX tokens (``sax_ngram``). A backend MUST NOT embed text or
          encode waveforms; it only consumes what the request carries.
        * ANN score semantics: ``score`` is the cosine similarity between the request vector
          and the stored vector; the backend normalises stored vectors (the request validator
          guarantees a non-zero-norm request vector). A request vector whose length differs from
          the manifest dims for that field raises ``ValueError``.
        * Ordering: sorted by descending ``score``, ties broken by ascending ``segment_id``;
          at most ``request.k`` items (fewer if fewer documents match). Deterministic.
        * ``ScoredId.components`` carries the raw per-field scores behind ``score`` and MUST be
          filled for ``bm25f`` and ``sax_ngram`` hits: ``bm25f`` uses the keys of
          ``BM25F_COMPONENTS`` (``task``, ``events``, ``caption``, ``entities``; all four present,
          0.0 where a field did not match); ``sax_ngram`` uses ``SAX_COMPONENT_KEY[field]`` for
          each SAX field present in the request. Other channels may leave it empty. The
          orchestrator copies it into ``CandidatePayload.channel_components[leg_id]``, from which
          ``ltr/features.py`` derives the lexical features.
        * Soft boosts: ``plan.soft_boosts`` are applied ONLY by the ``param_only`` channel, whose
          score is the sum of the weights of the boosts a document matches (over documents that
          pass the hard filters; ties by ``segment_id``). Every other channel ignores soft
          boosts; fusion happens in L4.
        """
        ...

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        """Hydrate documents by id.

        Order of ``segment_ids`` is preserved. Unknown ids are OMITTED (no error), because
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
        (invariant 12). With ``create=True`` a missing index is created and stamped with
        ``manifest``; with ``create=False`` a missing index is an error (``FileNotFoundError``).
        """
        ...


def check_manifest_compatible(backend: IndexBackend, expected: IndexManifest) -> None:
    """Refuse to run on a mismatched index (invariant 12).

    ``expected`` is the manifest derived from the current configuration (providers config +
    ``FEATURE_SPEC``). Raises :class:`ManifestMismatchError` when the backend's on-disk manifest
    differs in schema version, feature spec hash or any vector space.
    """
    backend.manifest().assert_compatible(expected)
