"""Helpers of the Japanese-baseline switch tests (ADR-0019 D-5; no tests in this module).

``plans_digest`` / ``requests_digest`` fingerprint what the router and the orchestrator produce
for the committed gold queries; the pinned values in the tests were computed from the tree BEFORE
the switches existed, so they prove that the default (C0) is byte-for-byte the old behaviour.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Final, cast

import numpy as np

from robosearch.schemas import ParsedSearchPlan, RecallChannel, ScoredId
from robosearch.search._orchestrator.config import ProfilesConfig
from robosearch.search.query_router import QueryRouter
from tests.unit.search.gold_support import GoldQuery, load_gold
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    FakeBackend,
    doc,
    make_backend,
    make_orchestrator,
)

__all__ = [
    "CJK",
    "gold_texts",
    "plans_digest",
    "rankings",
    "requests_digest",
    "round_floats",
    "with_cjk_weights",
]

CJK: Final = re.compile(r"[぀-ヿ㐀-鿿]")  # the router's pattern, restated on purpose


def gold_texts() -> list[str]:
    """Every gold query text (Japanese, English and neutral), in file order."""
    queries: Sequence[GoldQuery] = load_gold()
    return [q.text for q in queries]


def _sha(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def plans_digest(router: QueryRouter, texts: Sequence[str]) -> str:
    """sha256 of the routed plans (JSON) of ``texts``."""
    plans: list[ParsedSearchPlan] = [router.route(t) for t in texts]
    return _sha([p.model_dump(mode="json") for p in plans])


def round_floats(value: object, ndigits: int = 5) -> object:
    """JSON-like ``value`` with every float rounded (embedding noise across BLAS builds)."""
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {str(k): round_floats(v, ndigits) for k, v in mapping.items()}
    if isinstance(value, (list, tuple)):
        items = cast("Sequence[object]", value)
        return [round_floats(v, ndigits) for v in items]
    return value


def with_cjk_weights(
    profiles: ProfilesConfig, weights: Mapping[RecallChannel, float]
) -> ProfilesConfig:
    """``profiles`` with ``cjk_rrf_weights=weights`` on EVERY profile (the J3 configuration)."""
    updated = {
        p: s.model_copy(update={"cjk_rrf_weights": dict(weights)})
        for p, s in profiles.profiles.items()
    }
    return profiles.model_copy(update={"profiles": updated})


def requests_digest(
    router: QueryRouter, texts: Sequence[str], profiles: ProfilesConfig | None = None
) -> str:
    """sha256 of every ``RecallRequest`` the orchestrator sends for ``texts`` (mock embedders).

    Each text gets a fresh scripted-empty backend; the requests of a query are sorted by leg id.
    """
    out: list[object] = []
    for text in texts:
        backend = make_backend([])
        with make_orchestrator(
            backend,
            router=router,
            profiles=profiles,
            text_embedder=AlignedText(),
            image_embedder=AlignedImageText(),
        ) as orchestrator:
            try:
                orchestrator.search(text)
            except Exception as exc:  # all legs empty is fine; failures are part of the digest
                out.append([text, type(exc).__name__])
                continue
        requests = sorted(backend.requests, key=lambda r: r.leg_id)
        out.append([text, [round_floats(r.model_dump(mode="json")) for r in requests]])
    return _sha(out)


_LEGS: Final = (
    "bm25f",
    "event_phrase",
    "sax_ngram",
    "param_only",
    "ann_text:text_to_text_emb",
    "ann_video_wrist:text_to_video_wrist",
    "ann_video_third:text_to_video_third",
)


def rankings(
    router: QueryRouter, profiles: ProfilesConfig, texts: Sequence[str]
) -> list[list[tuple[str, float]]]:
    """``[(segment_id, rrf_score)]`` of the response of each text over scripted legs.

    Every leg returns the same 9 documents (one per episode) in a leg-specific, seeded order, so
    the fused ranking depends on which legs a plan runs and on the RRF weights.
    """
    docs = [doc(i, episode=i) for i in range(9)]
    out: list[list[tuple[str, float]]] = []
    for text in texts:
        script: dict[str, list[ScoredId]] = {}
        for n, leg in enumerate(_LEGS):
            order = np.random.default_rng(1000 + n).permutation(len(docs))
            script[leg] = [
                ScoredId(segment_id=docs[int(j)].segment_id, score=1.0 - 0.01 * rank)
                for rank, j in enumerate(order)
            ]
        backend: FakeBackend = make_backend(docs, script=script)
        with make_orchestrator(
            backend,
            router=router,
            profiles=profiles,
            text_embedder=AlignedText(),
            image_embedder=AlignedImageText(),
        ) as orchestrator:
            try:
                response = orchestrator.search(text, top_k=9)
            except Exception as exc:
                out.append([(type(exc).__name__, 0.0)])
                continue
        out.append([(c.segment_id, c.rrf_score) for c in response.candidates])
    return out
