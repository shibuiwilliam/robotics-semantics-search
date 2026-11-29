"""Shared builders for the ``test_collect*`` modules (no tests live here).

A tiny synthetic corpus (``test_labeler_tier1_corpus.make_table``: 40 episodes, 3 splits), real
Tier 1
queries and qrels, and a ``FakeOrchestrator`` that mimics what ``SearchOrchestrator.search`` does to
the reranker (plan, query vectors, hydrated payloads, ``rerank``, ``finalize``) so the REAL
``LTRReranker`` + ``FeatureLogger`` + collection loop run end to end without an index.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._collect.calls import CollectCall, WaveformMaker, plan_call
from robosearch.ltr._collect.config import CollectConfig, load_collect_config
from robosearch.ltr._collect.frames import BuiltFrames
from robosearch.ltr._collect.journal import Journal, JournalEntry, RunDescriptor
from robosearch.ltr._collect.tier1 import Tier1Dir, ensure_tier1
from robosearch.ltr._labels.queries import LabeledQuery, WaveformSpec
from robosearch.ltr._labels.tier1_config import Tier1Config, load_tier1_config
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig
from robosearch.ltr.ranker import LTRReranker, RankerConfig
from robosearch.schemas import (
    CandidatePayload,
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    SegmentDocument,
    TsMatch,
)
from robosearch.schemas.search import Waveform
from robosearch.search._orchestrator.config import SimilarConfig
from robosearch.search._orchestrator.params import derive_param_targets
from robosearch.search.orchestrator import SearchResponse, SearchTimings
from robosearch.search.query_by_example import ExampleLimits
from robosearch.search.query_router import RouterDiagnostics
from robosearch.search.ranker import QueryContext

from .test_features_builders import make_segment
from .test_labeler_tier1_corpus import make_table

K = QueryVectorKey
P = RankingProfile
FORCE = "total_normal_force_n"
LIMITS = ExampleLimits(
    max_frames=1, max_clip_bytes=1, min_waveform_samples=10, max_waveform_samples=200
)
SIMILAR = SimilarConfig(
    default_profile=P.scene_discovery,
    robot_weight=1.0,
    task_weight=0.5,
    ctrl_weight=0.5,
    mass_weight=0.5,
    friction_weight=0.5,
    mass_rel_tol=0.1,
    friction_rel_tol=0.1,
    abs_floor=0.01,
)


class Crash(BaseException):
    """Simulates the process dying (not an ``Exception``: the loop must not swallow it)."""


def cfg() -> CollectConfig:
    return load_collect_config()


def tier1cfg() -> Tier1Config:
    return load_tier1_config()


def make_tier1(
    root: Path, *, n_episodes: int = 40, per_profile: int = 8, seed: int = 11
) -> tuple[Tier1Dir, SegmentTable]:
    table = make_table(n_episodes)
    t1 = ensure_tier1(
        table,
        root,
        seed=seed,
        cfg=tier1cfg(),
        per_profile={p: per_profile for p in P},
        with_leakage=False,
    )
    return t1, table


def source_reader(rows: int = 100) -> Callable[[WaveformSpec], NDArray[np.float32]]:
    """A waveform source: deterministic ``(rows, 16)`` cut per spec."""

    def read(spec: WaveformSpec) -> NDArray[np.float32]:
        rng = np.random.default_rng(spec.seed)
        return rng.normal(size=(rows, 16)).astype(np.float32)

    return read


def waveform_maker(rows: int = 100) -> WaveformMaker:
    return WaveformMaker(source_reader(rows), LIMITS)


class FakeRouter:
    """Router stand-in: lexical query = text; one router-made mass filter on parameter-ish text."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def route_with_diagnostics(
        self, text: str, *, waveform: Waveform | None = None
    ) -> tuple[ParsedSearchPlan, RouterDiagnostics]:
        self.texts.append(text)
        filters = (
            (RangeFilter(field="params.object_mass_kg", gte=0.0, lte=9.0),)
            if "mass" in text
            else ()
        )
        plan = ParsedSearchPlan(
            lexical_query=text,
            hard_filters=filters,
            ts_query_waveform=waveform,
            ranking_profile=P.scene_discovery,
        )
        return plan, RouterDiagnostics()


def _vec(key: str, n: int) -> list[float]:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).normal(size=n).tolist()


@dataclass
class FakeOrchestrator:
    """``search`` runs the reranker like the real orchestrator (see the module docstring)."""

    table: SegmentTable
    queries: Mapping[str, LabeledQuery]
    reranker: LTRReranker
    n_candidates: int = 30
    crash_at: int | None = None  # 1-based call number that raises Crash (before any logging)
    fail_ids: set[str] = field(default_factory=lambda: set())
    empty_ids: set[str] = field(default_factory=lambda: set())
    calls: list[dict[str, object]] = field(default_factory=lambda: [])
    docs: dict[str, SegmentDocument] = field(default_factory=lambda: {})

    def doc(self, sid: str) -> SegmentDocument:
        got = self.docs.get(sid)
        if got is None:
            got = make_segment(
                sid,
                text_emb=_vec("t" + sid, 4),
                motion=_vec("m" + sid, 3),
                events="CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP",
                params={"object_mass_kg": 0.2 + (len(sid) % 7) * 0.1},
            )
            self.docs[sid] = got
        return got

    def fetch(self, ids: Sequence[str]) -> list[SegmentDocument]:
        return [self.doc(i) for i in ids]

    def search(
        self,
        text: str | None = None,
        *,
        plan: ParsedSearchPlan | None = None,
        profile: RankingProfile | str | None = None,
        waveform: Waveform | None = None,
        query_id: str | None = None,
    ) -> SearchResponse:
        self.calls.append(
            {
                "text": text,
                "plan": plan,
                "profile": profile,
                "waveform": waveform,
                "query_id": query_id,
            }
        )
        if self.crash_at is not None and len(self.calls) == self.crash_at:
            raise Crash
        assert query_id is not None
        if query_id in self.fail_ids:
            raise ValueError(f"boom {query_id}")
        if plan is None:
            plan = ParsedSearchPlan(lexical_query=text, ts_query_waveform=waveform)
        if profile is not None and RankingProfile(profile) is not plan.ranking_profile:
            plan = plan.model_copy(update={"ranking_profile": RankingProfile(profile)})
        vectors: dict[QueryVectorKey, NDArray[np.float32]] = {}
        if text is not None:
            vectors[K.text_to_text_emb] = np.asarray(_vec("q" + query_id, 4), dtype=np.float32)
        if plan.ts_query_waveform is not None:
            vectors[K.motion_to_canonical] = np.asarray(_vec("w" + query_id, 3), dtype=np.float32)
        ctx = QueryContext(
            query_id=query_id,
            plan=plan,
            query_vectors=vectors,
            param_targets=derive_param_targets(plan),
            query_text=text,
        )
        payloads = [] if query_id in self.empty_ids else self._payloads(query_id, plan)
        pre: dict[str, int] = {}
        if payloads:
            ranked = self.reranker.rerank(ctx, payloads)
            pre = {r.candidate_id: i for i, r in enumerate(ranked, start=1)}
            self.reranker.finalize(ctx, [r.candidate_id for r in ranked[:5]])
        return SearchResponse(
            query_id=query_id,
            plan=plan,
            ranking_profile=plan.ranking_profile,
            context=ctx,
            candidates=(),
            scores=(),
            legs=(),
            timings=SearchTimings(),
            rank_pre_postprocess=pre,
            n_fused=len(payloads),
        )

    def _payloads(self, query_id: str, plan: ParsedSearchPlan) -> list[CandidatePayload]:
        q = self.queries[query_id]
        ids = [str(s) for s in self.table.segment_ids]
        order = sorted(ids, key=lambda s: hashlib.sha256(f"{query_id}|{s}".encode()).digest())
        picked = [q.seed_segment_id] + [s for s in order if s != q.seed_segment_id]
        picked = picked[: self.n_candidates]
        out: list[CandidatePayload] = []
        for rank, sid in enumerate(picked, start=1):
            ts = None
            if plan.ts_query_waveform is not None and rank % 2 == 0:
                ts = TsMatch(
                    distance=0.1 * rank,
                    match_start_sec=1.0,
                    match_end_sec=3.0,
                    channel_distances={FORCE: 0.05 * rank},
                    xcorr_peak={FORCE: 0.5},
                )
            out.append(
                CandidatePayload(
                    segment=self.doc(sid),
                    channel_scores={"bm25f": 1.0 / rank},
                    channel_ranks={"bm25f": rank},
                    channel_components={"bm25f": {"caption": 1.0 / rank, "entities": 0.5}},
                    rrf_score=1.0 / (60 + rank),
                    ts_match=ts,
                )
            )
        return out


@dataclass
class FakeStack:
    """A ``StackLike`` over a ``FakeOrchestrator`` with a REAL reranker and logger."""

    orchestrator_: FakeOrchestrator
    reranker_: LTRReranker
    logger_: FeatureLogger
    root: Path
    router_: FakeRouter = field(default_factory=FakeRouter)
    closed: bool = False
    wave_rows: int = 100

    @property
    def orchestrator(self) -> FakeOrchestrator:
        return self.orchestrator_

    @property
    def reranker(self) -> LTRReranker:
        return self.reranker_

    @property
    def logger(self) -> FeatureLogger:
        return self.logger_

    @property
    def router(self) -> FakeRouter:
        return self.router_

    @property
    def similar(self) -> SimilarConfig:
        return SIMILAR

    @property
    def waveform_maker(self) -> WaveformMaker:
        return waveform_maker(self.wave_rows)

    @property
    def log_root(self) -> Path:
        return self.root

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        return self.orchestrator_.fetch(segment_ids)

    def recall_settings(self) -> dict[str, dict[str, int]]:
        return {p.value: {"recall_k": 200, "fuse_top_n": 300, "dtw_top_n": 300} for p in P}

    def close_logging(self) -> None:
        self.reranker_.close()
        self.logger_.close()

    def close(self) -> None:
        self.close_logging()
        self.closed = True


def make_stack(tier1: Tier1Dir, table: SegmentTable, root: Path, **fake: Any) -> FakeStack:
    logger = FeatureLogger(
        root,
        FeatureLoggerConfig.model_validate({"queue_max_items": 4096, "flush_interval_sec": 0.2}),
    )
    reranker = LTRReranker(None, logger, RankerConfig(log_only=True))
    queries = {q.query_id: q for q in tier1.qrels.queries}
    orch = FakeOrchestrator(table, queries, reranker, **fake)
    return FakeStack(orch, reranker, logger, root)


def descriptor(tier1: Tier1Dir, run_id: str = "t") -> RunDescriptor:
    from robosearch.ltr._collect.config import identity_sha256
    from robosearch.schemas import feature_spec_hash

    return RunDescriptor(
        run_id, "synthetic", tier1.version, tier1.manifest_sha256, feature_spec_hash(),
        identity_sha256(cfg()),
    )  # fmt: skip


def planner(stack: FakeStack) -> Callable[[LabeledQuery], CollectCall]:
    def plan_of(q: LabeledQuery) -> CollectCall:
        return plan_call(
            q, router=stack.router, similar=SIMILAR, waveform_maker=stack.waveform_maker
        )

    return plan_of


class FlakyJournal(Journal):
    """A journal whose ``n``-th append raises ``Crash`` (the process dies before it is written)."""

    def __init__(self, root: Path, crash_on_append: int) -> None:
        super().__init__(root)
        self.n = 0
        self.crash_on = crash_on_append

    def append(self, entries: list[JournalEntry]) -> None:
        self.n += 1
        if self.n == self.crash_on:
            raise Crash
        super().append(entries)


@dataclass(frozen=True, eq=False)
class Collected:
    """A finished synthetic collection (the ``verify`` tests' fixture value)."""

    tier1: Tier1Dir
    stack: FakeStack
    built: BuiltFrames
    queries: list[LabeledQuery]
