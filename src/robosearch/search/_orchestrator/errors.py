"""Errors of the search orchestrator."""

from __future__ import annotations

from collections.abc import Sequence


class SearchError(RuntimeError):
    """Base class of orchestrator failures (invalid input excepted: that is ``ValueError``)."""


class AllLegsFailedError(SearchError):
    """Every recall leg that was attempted failed (``reasons``: one ``"leg: message"`` each)."""

    def __init__(self, reasons: Sequence[str]) -> None:
        self.reasons: tuple[str, ...] = tuple(reasons)
        super().__init__("every recall leg failed: " + "; ".join(self.reasons))


class ExampleSegmentNotFoundError(SearchError, LookupError):
    """The example segment id is not in the index."""

    def __init__(self, segment_id: str) -> None:
        self.segment_id = segment_id
        super().__init__(f"example segment {segment_id!r} is not in the index")


class RerankerContractError(SearchError):
    """The injected reranker broke the ``Reranker`` Protocol.

    Dropped, added or repeated ids, or more than one ``model_version`` in one ``rerank`` call.
    """
