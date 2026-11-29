"""Shared builders of the ``test_simulation*`` modules (no tests live here).

* the synthetic labelled corpus of the Tier 1 tests (40 episodes, ground-truth facts) as the
  simulator's table, and the same segments as index documents for the REAL API app (mock-tier
  embedders, no DTW);
* ``FakeServer``: an in-memory API transport whose ranking knows the true grades (plus noise), so
  large session counts stay fast; with ``logs`` it writes real search and feedback logs through the
  production reranker, feature logger and feedback sink.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any, Final

import numpy as np
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, DtwServingConfig, LtrServingConfig
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr._collect.calls import CollectCall, WaveformMaker, plan_call
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr._labels.tier1_rules import label_vector
from robosearch.ltr._labels.tier1_table import SegmentRow, SegmentTable
from robosearch.ltr._simulation.transport import ApiTransport
from robosearch.ltr._simulation.world import build_query_pool, search_body
from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig
from robosearch.ltr.feedback_log import FeedbackLogSink
from robosearch.ltr.ranker import LTRReranker, RankerConfig
from robosearch.ltr.simulation import SimulationSetup, SimulatorConfig, build_setup
from robosearch.schemas import (
    CandidatePayload,
    FeedbackEvent,
    ImpressionItem,
    ImpressionRecord,
    ParsedSearchPlan,
    QueryVectorKey,
    RankingProfile,
    SegmentDocument,
    feature_spec_hash,
    uri_from_local_path,
)
from robosearch.search._orchestrator.config import load_profiles_config
from robosearch.search._orchestrator.params import derive_param_targets
from robosearch.search.query_by_example import ExampleLimits
from robosearch.search.query_router import default_router
from robosearch.search.ranker import QueryContext
from robosearch.settings import Settings
from tests.integration.contract_support import make_doc
from tests.unit.api.phase3_support import PROVIDERS_YAML, mock_manifest

from .test_collect_support import source_reader
from .test_labeler_tier1_corpus import make_rows, make_table

ANOMALY: Final = RankingProfile.sensor_anomaly_debug
MINING: Final = RankingProfile.training_data_mining
CORPUS: Final[str] = "synthetic"
URL: Final[str] = "http://127.0.0.1:8000"

BASE: Final[dict[str, Any]] = {
    "version": 1,
    "adr": "0008",
    "corpus": CORPUS,
    "index_name": "default",
    "seed": 8,
    "query_seed": 20260,
    "queries_per_profile": 60,
    "top_k": 10,
    "max_failed_share": 0.02,
    "verify_timeout_sec": 30.0,
    "output_root": "reports/p4/sim",
    "eta_report_root": "reports/p4/eta",
    "feedback": {
        "profiles": ["sensor_anomaly_debug", "training_data_mining"],
        "sessions_per_profile": 12,
        "long_play_max_sec": 10.0,
    },
    "swap": {
        "profiles": ["sensor_anomaly_debug", "training_data_mining"],
        "impressions": 30,
        "max_rank": 10,
        "require_full_depth": True,
        "max_attempts_factor": 2.0,
    },
    "eta": {
        "min_impressions": 20000,
        "min_per_rank": 1000,
        "eta_min": 0.0,
        "eta_max": 3.0,
        "bootstrap": 200,
        "tolerance": 0.10,
        "acceptance_eta_true": [0.5, 1.0, 1.5],
    },
}


def sim_config(**sections: Mapping[str, Any] | Any) -> SimulatorConfig:
    """A small simulator configuration; ``section={...}`` updates a block, scalars replace."""
    raw: dict[str, Any] = json.loads(json.dumps(BASE))
    for key, value in sections.items():
        if isinstance(value, Mapping):
            raw[key].update(value)
        else:
            raw[key] = value
    return SimulatorConfig.model_validate(raw)


def table() -> SegmentTable:
    return make_table(40)


@cache
def _planner() -> Callable[[LabeledQuery], CollectCall]:
    router = default_router()
    similar = load_profiles_config().similar
    limits = ExampleLimits(
        max_frames=1, max_clip_bytes=1, min_waveform_samples=10, max_waveform_samples=200
    )
    maker = WaveformMaker(source_reader(100), limits)

    def planned(query: LabeledQuery) -> CollectCall:
        return plan_call(query, router=router, similar=similar, waveform_maker=maker)

    return planned


_PLANS: dict[str, CollectCall] = {}


def plan_of(query: LabeledQuery) -> CollectCall:
    """The production planner over the repository router, with a synthetic waveform source
    (cached per query: planning is deterministic)."""
    got = _PLANS.get(query.query_id)
    if got is None:
        got = _PLANS[query.query_id] = _planner()(query)
    return got


def settings_at(root: Path) -> Settings:
    root.mkdir(parents=True, exist_ok=True)
    providers = root / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    return Settings(data_dir=root / "data", providers_config_path=providers)


def setup_for(
    root: Path,
    config: SimulatorConfig | None = None,
    *,
    eta_true: float | None = None,
    run_id: str | None = None,
    planner: Callable[[LabeledQuery], CollectCall] = plan_of,
) -> SimulationSetup:
    return build_setup(
        settings_at(root),
        config or sim_config(),
        eta_true,
        run_id,
        table=table(),
        plan_of=planner,
    )


# ------------------------------------------------------------------------------ real app
def _doc(n: int, row: SegmentRow) -> SegmentDocument:
    tokens = " ".join(row.event_tokens)
    over: dict[str, object] = {
        "segment_id": row.segment_id,
        "episode_id": row.episode_id,
        "segment_type": row.segment_type,
        "start_sec": row.start_sec,
        "end_sec": row.end_sec,
        "phase_label": row.phase_label,
        "params.robot_model": row.robot_model,
        "params.task_type": row.task_type,
        "params.object_mass_kg": row.object_mass_kg,
        "params.surface_friction": row.surface_friction,
        "params.task_success": row.task_success,
        "params.failure_mode": row.failure_mode,
        "params.physics_stability_score": row.physics_stability_score,
        "event_sequence_tokens": tokens,
        "mjcf_entities": [str(row.robot_model), f"object_{row.object_shape}"],
        "auto_caption_en": (
            f"{row.robot_model} {row.object_shape} {row.failure_mode} "
            f"{tokens.lower().replace('_', ' ')}"
        ),
        "uris.zarr_uri": f"file:///lake/episodes/{row.episode_id}/telemetry.zarr",
    }
    return make_doc(n, overrides=over)


def documents() -> dict[str, SegmentDocument]:
    return {r.segment_id: _doc(n, r) for n, r in enumerate(make_rows(40))}


def build_index(root: Path) -> Settings:
    """The synthetic corpus indexed under ``<root>/data/index/default`` (writer lock released)."""
    settings = settings_at(root)
    manifest = mock_manifest().model_copy(update={"corpus_name": CORPUS})
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(settings.data_dir / "index" / "default"), manifest, create=True
    )
    report = backend.feed(list(documents().values()))
    assert report.n_failed == 0, report.errors
    backend.close()
    return settings


@contextmanager
def open_app(settings: Settings, index_name: str) -> Generator[TestClient]:
    """The thin in-process wiring: the real app (default services) as an API transport."""
    config = ApiConfig(ltr=LtrServingConfig(enabled=True), dtw=DtwServingConfig(enabled=False))
    app = create_app(settings, media_roots=[], config=config, index_name=index_name)
    with TestClient(app, base_url=URL) as client:
        yield client


def as_transport(client: TestClient) -> ApiTransport:
    return client  # pyright checks that a TestClient satisfies the protocol


# ------------------------------------------------------------------------------ fake server
class Reply:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        return self._body


class ServerDied(BaseException):
    """Stands for the process dying (not an ``Exception``: nothing may swallow it)."""


@dataclass
class ServerLogs:
    """Real log writers of a fake server."""

    logger: FeatureLogger
    sink: FeedbackLogSink
    reranker: LTRReranker
    search_root: Path
    feedback_root: Path

    @classmethod
    def open(cls, settings: Settings) -> ServerLogs:
        search_root = settings.data_dir / "logs" / "search"
        logger = FeatureLogger(search_root, FeatureLoggerConfig(flush_interval_sec=3600.0))
        return cls(
            logger=logger,
            sink=FeedbackLogSink(settings.feedback_logs_dir, flush_interval_sec=3600.0),
            reranker=LTRReranker(models=None, logger=logger, config=RankerConfig(log_only=True)),
            search_root=search_root,
            feedback_root=settings.feedback_logs_dir,
        )

    def close(self) -> None:
        self.reranker.close()
        self.logger.close()
        self.sink.close()


@dataclass
class FakeServer:
    """``/v1/health``, ``/v1/search`` and ``/v1/feedback`` over the synthetic table.

    The list of a request is a function of the request body alone: segments sorted by
    ``grade / 4 + noise`` (``noise`` seeded by the body). ``fail_searches`` answers 503 to those
    1-based search numbers; ``die_on_search`` / ``die_on_feedback`` raise ``ServerDied``;
    ``refuse`` answers every event with that status; ``short_every`` truncates every n-th list.
    """

    table: SegmentTable
    config: SimulatorConfig
    nonce: str = "a"
    logs: ServerLogs | None = None
    corpus: str = CORPUS
    usable: bool = True
    noise: float = 0.35
    fail_searches: set[int] = field(default_factory=lambda: set())
    die_on_search: int | None = None
    die_on_feedback: int | None = None
    refuse: str | None = None
    short_every: int | None = None
    impression_errors: int = 0
    searches: int = 0
    feedback_posts: int = 0
    events: dict[str, dict[str, Any]] = field(default_factory=lambda: {})
    shown: dict[str, tuple[str, ...]] = field(default_factory=lambda: {})
    served: str | None = None
    _queries: dict[str, LabeledQuery] = field(default_factory=lambda: {})
    _ranked: dict[str, tuple[str, ...]] = field(default_factory=lambda: {})
    _docs: dict[str, SegmentDocument] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        pool = build_query_pool(
            self.table,
            load_tier1_config(),
            profiles=(ANOMALY, MINING),
            per_profile=self.config.queries_per_profile,
            seed=self.config.query_seed,
            n_folds=5,
            fold_seed=0,
        )
        for queries in pool.values():
            for query in queries:
                key = self._key(search_body(plan_of(query), self.config.top_k))
                self._queries.setdefault(key, query)

    @staticmethod
    def _key(body: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    # -------------------------------------------------------------- transport
    def get(self, url: str) -> Reply:
        assert url == "/v1/health"
        profiles = [
            {"profile": p.value, "mode": "rrf", "model_version": self.served}
            for p in RankingProfile
        ]
        return Reply(
            200,
            {
                "status": "ok",
                "index": {
                    "corpus_name": self.corpus,
                    "segment_count": self.table.n_segments,
                    "schema_version": 1,
                    "feature_spec_hash": feature_spec_hash(),
                },
                "serving": {
                    "reranker": {"profiles": profiles},
                    "logger": {"enabled": self.usable, "dropped": 0, "errors": 0},
                    "feedback": {
                        "enabled": True,
                        "usable_for_training": self.usable,
                        "stats": {"impressions_dropped": 0},
                        "impression_errors": self.impression_errors,
                    },
                },
            },
        )

    def post(self, url: str, *, json: Any = None) -> Reply:
        if url == "/v1/search":
            return self._search(json)
        assert url == "/v1/feedback"
        return self._feedback(json)

    # -------------------------------------------------------------- routes
    def _order(self, key: str, query: LabeledQuery) -> tuple[str, ...]:
        got = self._ranked.get(key)
        if got is None:
            grades = label_vector(query, self.table, load_tier1_config()).astype(np.float64)
            rng = np.random.default_rng(int(key[:15], 16))
            draws: NDArray[np.float64] = rng.standard_normal(self.table.n_segments)
            score: NDArray[np.float64] = grades.astype(np.float64) / 4.0 + self.noise * draws
            order = np.argsort(-score, kind="stable")[: self.config.top_k]
            got = self._ranked[key] = tuple(str(self.table.segment_ids[i]) for i in order)
        return got

    def _search(self, body: Mapping[str, Any]) -> Reply:
        self.searches += 1
        if self.die_on_search == self.searches:
            raise ServerDied
        if self.searches in self.fail_searches:
            return Reply(503, {"code": "recall_failed"})
        key = self._key(body)
        query = self._queries[key]
        query_id = f"{self.nonce}-{self.searches:08d}"
        if self.logs is None:
            ids = self._order(key, query)
        else:
            ids = self._logged_search(query_id, key, query)
        if self.short_every is not None and self.searches % self.short_every == 0:
            ids = ids[:4]
        self.shown[query_id] = ids
        hits = [
            {"segment_id": s, "episode_id": s.split(":")[0], "rank": i}
            for i, s in enumerate(ids, start=1)
        ]
        return Reply(
            200,
            {
                "query_id": query_id,
                "ranking_profile": body["profile"],
                "model_version": self.served,
                "hits": hits,
            },
        )

    def _logged_search(self, query_id: str, key: str, query: LabeledQuery) -> tuple[str, ...]:
        """24 random candidates; the caption feature is informative, the RRF order weakly so."""
        assert self.logs is not None
        if not self._docs:
            self._docs = documents()
        grades = label_vector(query, self.table, load_tier1_config())
        rng = np.random.default_rng([int(key[:15], 16), self.searches])
        positive = np.flatnonzero(grades >= 1)
        some = rng.choice(positive, size=min(8, positive.size), replace=False)
        rest = rng.choice(np.setdiff1d(np.arange(grades.size), some), 24 - some.size, replace=False)
        payloads: list[CandidatePayload] = []
        for index in np.concatenate([some, rest]):
            segment_id = str(self.table.segment_ids[index])
            payloads.append(planted_payload(self._docs[segment_id], int(grades[index]), rng))
        ctx = query_context(query_id, query, self._docs)
        ranked = self.logs.reranker.rerank(ctx, payloads)
        ids = tuple(r.candidate_id for r in ranked[: self.config.top_k])
        self.logs.reranker.finalize(ctx, ids)
        self.logs.sink.record_impression(
            ImpressionRecord(
                query_id=query_id,
                timestamp=datetime.now(UTC),
                entry_point="search",  # pyright: ignore[reportArgumentType]
                ranking_profile=query.profile,
                model_version=None,
                corpus_name=self.corpus,
                items=tuple(
                    ImpressionItem(segment_id=s, episode_id=s.split(":")[0], rank=i)
                    for i, s in enumerate(ids, start=1)
                ),
            )
        )
        return ids

    def _feedback(self, body: Mapping[str, Any]) -> Reply:
        self.feedback_posts += 1
        if self.die_on_feedback == self.feedback_posts:
            raise ServerDied
        submitted: list[dict[str, Any]] = body["events"]
        if self.refuse is not None:
            return Reply(
                200,
                {
                    "outcomes": [
                        {"event_id": e["event_id"], "status": self.refuse} for e in submitted
                    ]
                },
            )
        if self.logs is not None:
            now = datetime.now(UTC)
            outcomes = self.logs.sink.record_events(
                [FeedbackEvent.model_validate({**e, "received_at": now}) for e in submitted]
            )
            return Reply(200, {"outcomes": [o.model_dump(mode="json") for o in outcomes]})
        answers: list[dict[str, str]] = []
        for event in submitted:
            known = event["event_id"] in self.events
            if event["query_id"] not in self.shown:
                status = "unknown_query"
            elif event["segment_id"] not in self.shown[event["query_id"]]:
                status = "not_displayed"
            else:
                status = "duplicate" if known else "accepted"
                self.events[event["event_id"]] = event
            answers.append({"event_id": event["event_id"], "status": status})
        return Reply(200, {"outcomes": answers})


def planted_payload(doc: SegmentDocument, grade: int, rng: np.random.Generator) -> CandidatePayload:
    """``bm25_caption`` ~ grade / 4 + N(0, 0.35); the RRF score ~ 0.3 grade / 4 + N(0, 0.5)."""
    caption = float(max(0.0, 1.0 + grade / 4.0 + 0.35 * rng.standard_normal()))
    weak = float(0.3 * grade / 4.0 + 0.5 * rng.standard_normal())
    return CandidatePayload(
        segment=doc,
        channel_scores={"bm25f": caption},
        channel_ranks={"bm25f": 1},
        channel_components={"bm25f": {"caption": caption, "entities": 0.0}},
        rrf_score=1.0 / (1.0 + float(np.exp(-weak))),
    )


def query_context(
    query_id: str, query: LabeledQuery, docs: Mapping[str, SegmentDocument]
) -> QueryContext:
    """The reranker context of a planned query. A text-embedding query vector (noise) is present,
    so the lexical features of the planted payloads are live (``has_query_text``)."""
    call = plan_of(query)
    plan = call.plan or ParsedSearchPlan(lexical_query=call.text)
    plan = plan.model_copy(update={"ranking_profile": query.profile})
    dims = len(next(iter(docs.values())).vectors.text_emb)
    rng = np.random.default_rng(int(query.content_hash[:15], 16))
    return QueryContext(
        query_id=query_id,
        plan=plan,
        query_vectors={QueryVectorKey.text_to_text_emb: rng.normal(size=dims).astype(np.float32)},
        param_targets=derive_param_targets(plan),
        query_text=call.text or "planted",
    )


def fake_server(setup: SimulationSetup, **kwargs: Any) -> FakeServer:
    return FakeServer(setup.table, setup.config, **kwargs)


def rerun(setup: SimulationSetup, root: Path) -> SimulationSetup:
    """The same run in another directory (for determinism comparisons)."""
    return replace(
        setup, run_dir=root / "run", eta_report_path=root / "eta" / f"{setup.run_id}.json"
    )
