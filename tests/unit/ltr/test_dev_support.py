"""Shared builders of the ``test_dev_*`` modules (no tests live here).

A synthetic corpus over the scripted ``FakeBackend``: episodes of the train, val and test folds
with two segments each, four relevant "blocks" (one per profile), a global ranking per variant and
Japanese text queries. Nothing is opened from ``data/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from robosearch.ltr._collect.calls import WaveformMaker
from robosearch.ltr._dev.variants import Variant
from robosearch.ltr._eval.metrics import episode_of
from robosearch.ltr._eval.runner import PoolCapture
from robosearch.ltr._labels.queries import LabeledQuery, QueryIntent
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.schemas import (
    CandidatePayload,
    RankingProfile,
    RecallRequest,
    ScoredId,
    SegmentDocument,
)
from robosearch.search._orchestrator.config import SimilarConfig
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.query_router import QueryRouter, default_router
from robosearch.search.ranker import QueryContext
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    hits,
    make_backend,
    make_orchestrator,
    profiles_with,
)

N_FOLDS, FOLD_SEED = 5, 0
PROFILES = list(RankingProfile)
JA_TEXTS = (
    "把持して持ち上げたあと落下した動作",
    "力覚スパイクの直後に滑りが起きた",
    "二本指グリッパで箱を掴んで運ぶ",
    "トルク飽和が起きた失敗エピソード",
    "円柱を傾けて把持した場面",
    "静かに置いて解放する動作",
)
EN_TEXTS = ("franka lifts a box and drops it", "ur5e places a cylinder gently")


def split_of(n: int) -> str:
    return episode_split(episode_id_of(n), N_FOLDS, FOLD_SEED)


def eps_of_split(split: str, count: int, *, start: int = 1) -> list[int]:
    return [n for n in range(start, 1000) if split_of(n) == split][:count]


TRAIN_EPS = eps_of_split("train", 20)
VAL_EPS = eps_of_split("val", 20)
TEST_EPS = eps_of_split("test", 6)


def seg(episode: int, k: int) -> str:
    return f"{episode_id_of(episode)}:sliding_2s:{episode * 10 + k:04d}"


def docs_for(eps: Sequence[int]) -> list[SegmentDocument]:
    return [make_doc(e * 10 + k, episode=e, start_sec=10.0 * k) for e in eps for k in (0, 1)]


@dataclass(frozen=True)
class Fold:
    """The episodes of one fold, partitioned into a relevant block per profile and fillers."""

    split: str
    blocks: dict[RankingProfile, list[int]]
    fillers: list[int]

    @property
    def all_eps(self) -> list[int]:
        return [e for b in self.blocks.values() for e in b] + self.fillers


def make_fold(split: str, eps: list[int]) -> Fold:
    blocks = {p: [eps[i]] for i, p in enumerate(PROFILES)}  # one relevant episode per profile
    return Fold(split, blocks, eps[len(PROFILES) :])


def ranking(fold: Fold, order: Sequence[RankingProfile], *, fillers_first: int = 0) -> list[str]:
    """A global ranking of the fold's segments: ``fillers_first`` fillers, then the blocks in
    ``order``, then the remaining fillers. Segment-level, best first."""
    fill = [seg(e, k) for e in fold.fillers for k in (0, 1)]
    out = fill[:fillers_first]
    for p in order:
        out += [seg(e, k) for e in fold.blocks[p] for k in (0, 1)]
    return out + fill[fillers_first:]


def grades_for(fold: Fold, profile: RankingProfile) -> dict[str, int]:
    return {seg(e, k): 4 for e in fold.blocks[profile] for k in (0, 1)}


def make_query(
    profile: RankingProfile,
    seed_ep: int,
    ordinal: int,
    split: str,
    *,
    text: str | None,
    lang: str | None = "ja",
    kind: str = "text",
) -> LabeledQuery:
    return LabeledQuery.build(
        profile=profile,
        kind=kind,
        intent=QueryIntent(failure_mode="drop"),
        seed_episode_id=episode_id_of(seed_ep),
        seed_segment_id=seg(seed_ep, 0),
        split=split,  # type: ignore[arg-type]
        fold=N_FOLDS - 1 if split == "test" else (N_FOLDS - 2 if split == "val" else 0),
        ordinal=ordinal,
        lang=lang,  # type: ignore[arg-type]
        text=text,
    )


def make_qrels(queries: Sequence[LabeledQuery], grades: Mapping[str, Mapping[str, int]]) -> Qrels:
    rows = sorted((q.query_id, s, g) for q in queries for s, g in grades[q.query_id].items())
    return Qrels(
        corpus="bench-medium",
        fingerprint="f" * 64,
        seed=42,
        config_sha256="c" * 64,
        n_folds=N_FOLDS,
        fold_seed=FOLD_SEED,
        pool_scope="split",
        exclude_seed_episode=True,
        n_episodes=0,
        n_segments=0,
        episodes_per_split={},
        queries=tuple(sorted(queries, key=lambda q: q.query_id)),
        query_ids=np.array([r[0] for r in rows], dtype=np.str_),
        segment_ids=np.array([r[1] for r in rows], dtype=np.str_),
        episode_ids=np.array([episode_of(r[1]) for r in rows], dtype=np.str_),
        grades=np.array([r[2] for r in rows], dtype=np.int8),
        stats={},
    )


@dataclass
class FakeStack:
    orchestrator: SearchOrchestrator
    capture: PoolCapture
    router: QueryRouter
    similar: SimilarConfig
    waveform_maker: WaveformMaker | None = None


def fake_stack(
    docs: Sequence[SegmentDocument], script: Mapping[str, Sequence[str]]
) -> tuple[FakeStack, FakeBackend]:
    backend = make_backend(docs, script={leg: hits(*ids) for leg, ids in script.items()})
    capture = PoolCapture()
    orch = make_orchestrator(backend, reranker=capture, profiles=profiles_with(mmr_lambda=1.0))
    return FakeStack(orch, capture, default_router(), orch.profiles.similar), backend


class GradeScorer:
    """A planted model: scores a candidate with its Tier 1 grade (it knows the labels)."""

    def __init__(self, grades: Mapping[str, Mapping[str, int]], by_ctx: Callable[[str], str]):
        self._grades = grades
        self._key = by_ctx
        self.profile = RankingProfile.sensor_anomaly_debug

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        g = self._grades[self._key(ctx.query_id)]
        return {c.segment_id: float(g.get(c.segment_id, 0)) for c in candidates}

    def close(self) -> None:
        return None


@dataclass
class World:
    """Everything the command tests need: qrels, queries, per-variant stack provider."""

    qrels: Qrels
    queries: list[LabeledQuery]
    folds: dict[str, Fold]
    grades: dict[str, dict[str, int]] = field(default_factory=lambda: {})


# ----------------------------------------------------------------------- planted-effect provider
class ProfileScriptBackend(FakeBackend):
    """A scripted backend whose ``bm25f`` leg ranks by the request's profile (planted effects)."""

    by_profile: dict[RankingProfile, list[str]]
    searches: int = 0

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        with self._lock:
            self.requests.append(request)
        if str(request.channel) != "bm25f":
            return []
        self.searches += 1
        ids = self.by_profile[request.plan.ranking_profile]
        return hits(*ids)[: request.k]


def block_at(fold: Fold, profile: RankingProfile, pos: int) -> list[str]:
    """The fold's segments with ``profile``'s relevant block after ``pos`` fillers."""
    fill = [seg(e, k) for e in fold.fillers for k in (0, 1)]
    blocks = [
        seg(e, k) for p in PROFILES if p is not profile for e in fold.blocks[p] for k in (0, 1)
    ]
    own = [seg(e, k) for e in fold.blocks[profile] for k in (0, 1)]
    return fill[:pos] + own + fill[pos:] + blocks


class FakeProvider:
    """A ``StackProvider`` whose candidate ``vid`` places each profile's relevant block at
    ``positions[vid][profile]`` (default 6) in every fold; ``on_stack`` runs when a stack is
    first requested (to observe the ledger before any scoring)."""

    index_manifest_sha256 = "b" * 64

    def __init__(
        self,
        positions: Mapping[str, Mapping[RankingProfile, int]],
        *,
        on_stack: Callable[[], None] | None = None,
    ) -> None:
        self.train = make_fold("train", TRAIN_EPS)
        self.val = make_fold("val", VAL_EPS)
        self.positions = positions
        self.on_stack = on_stack
        self.stacks: dict[str, FakeStack] = {}
        self.backends: dict[str, ProfileScriptBackend] = {}
        self.closed = False

    def stack_for(self, variant: Variant) -> FakeStack:
        if variant.id in self.stacks:
            return self.stacks[variant.id]
        if self.on_stack is not None:
            self.on_stack()
        pos = self.positions.get(variant.id, {})
        docs = docs_for(self.train.all_eps + self.val.all_eps)
        backend = ProfileScriptBackend(
            docs={d.segment_id: d for d in docs}, manifest_value=make_backend([]).manifest_value
        )
        backend.by_profile = {
            p: block_at(self.train, p, pos.get(p, 6)) + block_at(self.val, p, pos.get(p, 6))
            for p in PROFILES
        }
        capture = PoolCapture()
        orch = make_orchestrator(backend, reranker=capture, profiles=profiles_with(mmr_lambda=1.0))
        stack = FakeStack(orch, capture, default_router(), orch.profiles.similar)
        self.stacks[variant.id] = stack
        self.backends[variant.id] = backend
        return stack

    def close(self) -> None:
        self.closed = True


def queries_for(
    split: str,
    *,
    per_profile: int,
    profiles: Sequence[RankingProfile] = tuple(PROFILES),
    kind: str = "text",
    texts: Sequence[tuple[str, str]] = tuple(zip(JA_TEXTS, ["ja"] * len(JA_TEXTS), strict=True)),
    first_ordinal: int = 0,
) -> tuple[list[LabeledQuery], dict[str, dict[str, int]]]:
    """Queries of ``split`` (seeds are the fold's fillers) and the grades of their profile block."""
    fold = make_fold(split, TRAIN_EPS if split == "train" else VAL_EPS)
    out: list[LabeledQuery] = []
    grades: dict[str, dict[str, int]] = {}
    for pi, profile in enumerate(profiles):
        for i in range(per_profile):
            seed = fold.fillers[(pi * per_profile + i) % len(fold.fillers)]
            text, lang = texts[(pi + i) % len(texts)]
            q = make_query(
                profile, seed, first_ordinal + pi * 100 + i, split, text=text, lang=lang, kind=kind
            )
            out.append(q)
            grades[q.query_id] = grades_for(fold, profile)
    return out, grades
