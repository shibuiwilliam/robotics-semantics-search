"""Shared doubles of the orchestrator tests (no tests in this module).

* :class:`FakeBackend`: a scripted ``IndexBackend`` (per-leg hits, errors and delays, records every
  request) over documents built with ``tests.integration.contract_support.make_doc``;
* embedders whose ``info`` equals the contract manifest (the plain mocks report ``mock`` / ``mock``
  and would be refused by the manifest check), recording their calls.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from robosearch.providers.base import (
    EmbedRole,
    ImageTextEmbedder,
    ProviderInfo,
    TextEmbedder,
    TSEmbedder,
)
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas import (
    FeedReport,
    IndexManifest,
    RecallRequest,
    ScoredId,
    SegmentDocument,
)
from robosearch.search._orchestrator.config import ProfilesConfig, load_profiles_config
from robosearch.search.orchestrator import DtwAttach, SearchOrchestrator
from robosearch.search.query_router import QueryRouter
from robosearch.search.ranker import Reranker
from robosearch.settings import Tier
from tests.integration.contract_support import (
    base_manifest,
    make_doc,
    replace_vector_field,
)

__all__ = [
    "AlignedImageText",
    "AlignedTS",
    "AlignedText",
    "FakeBackend",
    "contract_manifest",
    "doc",
    "hits",
    "info_for",
    "make_backend",
    "make_orchestrator",
    "profiles_with",
    "unify_models",
]

_TASK_OF_FIELD = {
    "text_emb": "text_embed",
    "video_emb_wrist": "video_embed",
    "video_emb_third_person": "video_embed",
    "motion_sensor_emb_canonical": "ts_embed",
    "motion_sensor_emb_robot": "ts_embed",
}


def unify_models(manifest: IndexManifest) -> IndexManifest:
    """``manifest`` with ONE model per task, like a real providers config.

    The contract fixtures name a different model for every vector field; a real index has one
    ``video_embed`` model for both cameras and one ``ts_embed`` model for both motion fields,
    which is what a single query-side embedder can be checked against.
    """
    by = {v.field: v for v in manifest.vector_fields}
    wrist, canon = by["video_emb_wrist"], by["motion_sensor_emb_canonical"]
    out = replace_vector_field(
        manifest, "video_emb_third_person", provider=wrist.provider, model=wrist.model
    )
    return replace_vector_field(
        out, "motion_sensor_emb_robot", provider=canon.provider, model=canon.model
    )


def contract_manifest() -> IndexManifest:
    """The contract fixture manifest (dims 16 / 8 / 8 / 8 / 8) with one model per task."""
    return unify_models(base_manifest())


def info_for(manifest: IndexManifest, vector_field: str) -> ProviderInfo:
    """The ``ProviderInfo`` an embedder must report to match ``vector_field`` of ``manifest``."""
    vf = next(v for v in manifest.vector_fields if v.field == vector_field)
    return ProviderInfo(
        provider=vf.provider,
        model=vf.model,
        revision=vf.revision,
        dims=vf.dims,
        tier=Tier.MOCK,
        task=_TASK_OF_FIELD[vector_field],
    )


class AlignedText(MockTextEmbedder):
    """Mock text embedder reporting the manifest identity; records ``(texts, role)``."""

    def __init__(self, manifest: IndexManifest | None = None, *, info: ProviderInfo | None = None):
        m = manifest or contract_manifest()
        self._aligned = info or info_for(m, "text_emb")
        assert self._aligned.dims is not None
        super().__init__(self._aligned.dims)
        self.calls: list[tuple[tuple[str, ...], str]] = []

    @property
    def info(self) -> ProviderInfo:
        return self._aligned

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        self.calls.append((tuple(texts), role))
        return super().embed_texts(texts, role=role)


class AlignedImageText(MockImageTextEmbedder):
    def __init__(self, manifest: IndexManifest | None = None, *, info: ProviderInfo | None = None):
        m = manifest or contract_manifest()
        self._aligned = info or info_for(m, "video_emb_wrist")
        assert self._aligned.dims is not None
        super().__init__(self._aligned.dims)
        self.calls: list[tuple[tuple[str, ...], str]] = []

    @property
    def info(self) -> ProviderInfo:
        return self._aligned

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        self.calls.append((tuple(texts), role))
        return super().embed_texts(texts, role=role)


class AlignedTS(MockTSEmbedder):
    def __init__(self, manifest: IndexManifest | None = None, *, info: ProviderInfo | None = None):
        m = manifest or contract_manifest()
        self._aligned = info or info_for(m, "motion_sensor_emb_canonical")
        assert self._aligned.dims is not None
        super().__init__(self._aligned.dims)
        self.windows_seen: list[tuple[int, ...]] = []

    @property
    def info(self) -> ProviderInfo:
        return self._aligned

    def embed_windows(self, windows: NDArray[np.float32]) -> NDArray[np.float32]:
        self.windows_seen.append(tuple(windows.shape))
        return super().embed_windows(windows)


def doc(n: int, **overrides: object) -> SegmentDocument:
    """A neutral document; dotted-path overrides (``params.task_type="x"``) via a dict spread.

    Keyword names containing ``__`` stand for dots (``params__task_type``); ``episode`` and
    ``start_sec`` are passed through to ``make_doc``.
    """
    episode = overrides.pop("episode", None)
    start = overrides.pop("start_sec", None)
    dotted = {k.replace("__", "."): v for k, v in overrides.items()}
    return make_doc(
        n,
        episode=episode if isinstance(episode, int) else None,
        start_sec=start if isinstance(start, float) else None,
        overrides=dotted,
    )


def hits(*items: str | tuple[str, float]) -> list[ScoredId]:
    """``hits("a", ("b", 0.5))`` -> ScoredIds in the given order (score defaults to descending)."""
    out: list[ScoredId] = []
    for i, item in enumerate(items):
        sid, score = (item, 1.0 - 0.01 * i) if isinstance(item, str) else item
        out.append(ScoredId(segment_id=sid, score=score))
    return out


@dataclass
class FakeBackend:
    """Scripted ``IndexBackend``: ``script[leg_id]`` is what that leg returns (cut at ``k``)."""

    docs: Mapping[str, SegmentDocument]
    script: Mapping[str, Sequence[ScoredId]] = field(default_factory=lambda: {})
    errors: Mapping[str, Exception] = field(default_factory=lambda: {})
    delays: Mapping[str, float] = field(default_factory=lambda: {})
    manifest_value: IndexManifest = field(default_factory=contract_manifest)
    requests: list[RecallRequest] = field(default_factory=lambda: [])
    fetched: list[tuple[str, ...]] = field(default_factory=lambda: [])
    missing_on_fetch: frozenset[str] = frozenset()
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        with self._lock:
            self.requests.append(request)
        leg = request.leg_id
        delay = self.delays.get(leg, 0.0)
        if delay:
            time.sleep(delay)
        if leg in self.errors:
            raise self.errors[leg]
        return list(self.script.get(leg, ()))[: request.k]

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        with self._lock:
            self.fetched.append(tuple(segment_ids))
        seen: set[str] = set()
        out: list[SegmentDocument] = []
        for sid in segment_ids:
            if sid in self.docs and sid not in seen and sid not in self.missing_on_fetch:
                seen.add(sid)
                out.append(self.docs[sid])
        return out

    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        raise NotImplementedError

    def delete(self, segment_ids: Sequence[str]) -> int:
        raise NotImplementedError

    def delete_episode(self, episode_id: str) -> int:
        raise NotImplementedError

    def manifest(self) -> IndexManifest:
        return self.manifest_value

    def count(self) -> int:
        return len(self.docs)

    def close(self) -> None:
        return None

    def legs_requested(self) -> list[str]:
        return sorted(r.leg_id for r in self.requests)


def profiles_with(**overrides: object) -> ProfilesConfig:
    """The repository profiles with ``defaults``-level overrides applied to EVERY profile.

    ``profiles_with(mmr_lambda=0.5, top_k=3)`` rebuilds the config with those settings.
    """
    base = load_profiles_config()
    updated = {p: s.model_copy(update=overrides) for p, s in base.profiles.items()}
    return base.model_copy(update={"profiles": updated})


def make_backend(
    docs: Iterable[SegmentDocument],
    *,
    script: Mapping[str, Sequence[ScoredId]] | None = None,
    errors: Mapping[str, Exception] | None = None,
    delays: Mapping[str, float] | None = None,
    missing_on_fetch: Iterable[str] = (),
) -> FakeBackend:
    return FakeBackend(
        docs={d.segment_id: d for d in docs},
        script=script or {},
        errors=errors or {},
        delays=delays or {},
        missing_on_fetch=frozenset(missing_on_fetch),
    )


def make_orchestrator(
    backend: FakeBackend,
    *,
    router: QueryRouter | None = None,
    text_embedder: TextEmbedder | None = None,
    image_embedder: ImageTextEmbedder | None = None,
    ts_embedder: TSEmbedder | None = None,
    reranker: Reranker | None = None,
    profiles: ProfilesConfig | None = None,
    executor: Executor | None = None,
    dtw: DtwAttach | None = None,
) -> SearchOrchestrator:
    """An orchestrator over ``backend`` (repository profiles unless ``profiles`` is given)."""
    return SearchOrchestrator(
        backend,
        router=router,
        text_embedder=text_embedder,
        image_embedder=image_embedder,
        ts_embedder=ts_embedder,
        reranker=reranker,
        profiles=profiles,
        executor=executor,
        dtw=dtw,
    )
