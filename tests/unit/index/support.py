"""Shared helpers of the local-index unit tests (documents come from the contract suite)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from robosearch.index.local_backend import (
    LocalBackendConfig,
    LocalIndexBackend,
    LocalIndexBackendFactory,
)
from robosearch.schemas import (
    ParsedSearchPlan,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
    uri_from_local_path,
)
from tests.integration.contract_support import base_manifest, make_doc, make_plan, make_request

__all__ = ["bm25", "docs_n", "ids_of", "make_doc", "make_plan", "make_request", "open_index"]


def open_index(
    path: Path, *, create: bool = True, config: LocalBackendConfig | None = None
) -> LocalIndexBackend:
    factory = LocalIndexBackendFactory(config)
    return factory(uri_from_local_path(path), base_manifest(), create=create)


def ids_of(hits: Sequence[ScoredId]) -> list[str]:
    return [h.segment_id for h in hits]


def docs_n(n: int, *, offset: int = 0, caption: str = "alpha beta gamma") -> list[SegmentDocument]:
    return [make_doc(offset + i, overrides={"auto_caption_en": caption}) for i in range(n)]


def bm25(query: str, k: int = 1000, plan: ParsedSearchPlan | None = None) -> RecallRequest:
    return RecallRequest(
        channel=RecallChannel.bm25f, k=k, plan=plan or make_plan(lexical_query=query)
    )
