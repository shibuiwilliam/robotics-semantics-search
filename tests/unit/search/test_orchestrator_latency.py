"""Latency of a full ``SearchOrchestrator.search`` with 6 legs on a synthetic index.

``ROBOSEARCH_LATENCY_DOCS`` sets the corpus size (default 2000 so that the unit suite stays fast;
the P2-15 measurement used 20000). The default assertion only guards against order-of-magnitude
regressions (``ROBOSEARCH_LATENCY_P95_MS``, default 250); the target of the task is p95 < 100 ms
at 20k documents, enforced with ``ROBOSEARCH_LATENCY_P95_MS=100``. Run with ``-s`` to see the table.

The corpus is synthetic and seeded (an explicit ``np.random.Generator``): random captions from a
200-word vocabulary, event tokens, parameters, SAX strings and unit vectors, with 20% of segments
rendered (video vectors). Query embedding uses the hashed mock embedders (microseconds), so the
numbers are the orchestrator + local backend, excluding model inference.
"""

from __future__ import annotations

import hashlib
import os
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.providers.base import EmbedRole
from robosearch.schemas import (
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    SegmentDocument,
    SoftBoost,
    VectorQuery,
    uri_from_local_path,
)
from robosearch.search.orchestrator import SearchOrchestrator
from tests.integration.contract_support import make_doc, unit_vector
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    contract_manifest,
)

N_DOCS = int(os.environ.get("ROBOSEARCH_LATENCY_DOCS", "2000"))
P95_LIMIT_MS = float(os.environ.get("ROBOSEARCH_LATENCY_P95_MS", "250"))
N_QUERIES = 200
VOCAB = [f"w{i:03d}" for i in range(200)]
EVENTS = [
    "CONTACT_START",
    "FORCE_SPIKE_Z",
    "TANGENTIAL_SLIP",
    "GRASP_ACQUIRED",
    "GRASP_LOSS",
    "OBJECT_DROP",
    "CONTACT_END",
]
ROBOTS = ["franka_panda", "ur5e_2f85", "kuka_iiwa"]


def synthetic_docs(n: int, seed: int = 7) -> list[SegmentDocument]:
    rng = np.random.default_rng(seed)
    docs: list[SegmentDocument] = []
    for i in range(n):
        words = " ".join(rng.choice(VOCAB, size=6))
        events = " ".join(rng.choice(EVENTS, size=int(rng.integers(0, 6))))
        overrides: dict[str, object] = {
            "auto_caption_en": words,
            "event_sequence_tokens": events,
            "params.object_mass_kg": float(rng.uniform(0.1, 5.0)),
            "params.surface_friction": float(rng.uniform(0.05, 1.0)),
            "params.robot_model": str(rng.choice(ROBOTS)),
            "params.task_success": bool(rng.random() < 0.7),
            "sensor_stats.anomaly_score": float(rng.random()),
            "mjcf_entities": [str(rng.choice(VOCAB)), "table"],
        }
        if rng.random() < 0.2:
            overrides["vectors.video_emb_wrist"] = unit_vector(rng, 8)
            overrides["vectors.video_emb_third_person"] = unit_vector(rng, 8)
        docs.append(make_doc(i, overrides=overrides, seed=seed * 1_000_003 + i))
    return docs


def _seeded_rows(texts: Sequence[str], dims: int) -> NDArray[np.float32]:
    """Unit Gaussian vector per text, seeded by the text (never zero, unlike tiny hashed BoW)."""
    rows = np.zeros((len(texts), dims), dtype=np.float32)
    for i, text in enumerate(texts):
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        v = np.random.default_rng(seed).normal(size=dims)
        rows[i] = v / np.linalg.norm(v)
    return rows


class SeededText(AlignedText):
    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        return _seeded_rows(texts, 16)


class SeededImageText(AlignedImageText):
    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        return _seeded_rows(texts, 8)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory: pytest.TempPathFactory) -> tuple[SearchOrchestrator, float]:
    path: Path = tmp_path_factory.mktemp("latency") / "idx"
    manifest = contract_manifest()
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=True)
    docs = synthetic_docs(N_DOCS)
    t0 = time.perf_counter()
    report = backend.feed(docs)
    feed_s = time.perf_counter() - t0
    assert report.n_failed == 0 and report.n_docs == N_DOCS, report.errors
    orchestrator = SearchOrchestrator(
        backend, text_embedder=SeededText(manifest), image_embedder=SeededImageText(manifest)
    )
    return orchestrator, feed_s


def six_leg_plan(rng: np.random.Generator) -> ParsedSearchPlan:
    a, b, c = (str(w) for w in rng.choice(VOCAB, size=3))
    first, second = (PhysicsEventType(str(e)) for e in rng.choice(EVENTS, size=2, replace=False))
    return ParsedSearchPlan(
        hard_filters=(RangeFilter(field="params.task_success", eq=True),),
        soft_boosts=(SoftBoost(filter=RangeFilter(field="params.object_mass_kg", gte=1, lte=3)),),
        lexical_query=f"{a} {b}",
        event_query=EventQuery(tokens=(first, second), max_gap=2),
        vector_queries=(
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text=f"{a} {b} {c}"),
            VectorQuery(key=QueryVectorKey.text_to_video_wrist, embed_text=f"{b} {c}"),
            VectorQuery(key=QueryVectorKey.text_to_video_third, embed_text=f"{a} {c}"),
        ),
    )


def test_full_search_latency_with_six_legs(loaded: tuple[SearchOrchestrator, float]) -> None:
    orchestrator, feed_s = loaded
    rng = np.random.default_rng(11)
    for _ in range(10):  # warm-up: pools, caches, lazy snapshot structures
        orchestrator.search(plan=six_leg_plan(rng), top_k=20)
    totals: list[float] = []
    stages: dict[str, list[float]] = {}
    legs_seen: set[int] = set()
    for _ in range(N_QUERIES):
        t0 = time.perf_counter()
        response = orchestrator.search(plan=six_leg_plan(rng), top_k=20)
        totals.append((time.perf_counter() - t0) * 1000.0)
        legs_seen.add(sum(d.status == "ok" for d in response.legs))
        for name in ("vectors_ms", "recall_ms", "fusion_ms", "hydrate_ms", "rerank_ms"):
            stages.setdefault(name, []).append(getattr(response.timings, name))
        assert len(response.candidates) > 0
    assert legs_seen == {6}, f"expected 6 ok legs on every query, saw {legs_seen}"
    totals.sort()
    p50, p95, p99 = (totals[int(len(totals) * q) - 1] for q in (0.50, 0.95, 0.99))
    print(
        f"\n[latency] docs={N_DOCS} legs=6 queries={N_QUERIES} feed={feed_s:.1f}s  "
        f"p50={p50:.1f}ms p95={p95:.1f}ms p99={p99:.1f}ms max={totals[-1]:.1f}ms  "
        + " ".join(f"{k[:-3]}={statistics.median(v):.1f}" for k, v in stages.items())
    )
    assert p95 < P95_LIMIT_MS, f"p95 {p95:.1f} ms >= {P95_LIMIT_MS} ms"
