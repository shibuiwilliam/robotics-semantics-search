"""Independent training-serving skew test (P3-13; CLAUDE.md 1.3, 4.6, invariant 6; device cpu).

Three lines of defence, all comparing the features TRAINING reads (the logged ``FeatureLog``)
with what serving computed or what an independent recomputation gives:

1. END-TO-END: real queries through ``SearchOrchestrator`` + ``LTRReranker(logger=FeatureLogger)``,
   in the log-only RRF mode and in model mode (a small real LambdaMART per profile trained with
   ``ltr.trainer.train_profile`` on synthetic data over the real FEATURE_SPEC columns); the
   reranker and then the logger are closed, the logs are read back and every (query, candidate)
   row is compared three ways: against the online features, against ``replay_features`` and against
   the independent reference; the online score must equal ``model.predict`` of the logged matrix.
2. INDEPENDENT REFERENCE: ``skew_support.reference_features`` re-implements the feature mapping
   from the normative definitions without importing ``robosearch.ltr.features``.
3. SENSITIVITY SELF-TESTS: deviations are injected into the checker's inputs and it must raise
   ``AssertionError`` naming the feature, so a no-op checker cannot pass.

Default run: the planted corpus of ``tests/integration/scenarios`` in a real ``LocalIndexBackend``
(plus a few zero-vector documents so the zero-norm guard is exercised). The real-data test over
``data/index/bench-medium`` is ``ranking_eval`` + ``models`` (excluded by default; it loads the real
e5 / SigLIP2 embedders). Run it, EXCLUSIVELY, as::

    uv run --no-sync python scripts/heavy_lock.py --timeout 1800 -- \\
        env HF_HUB_OFFLINE=1 ROBOSEARCH_WORKERS=2 OMP_NUM_THREADS=1 \\
        uv run --no-sync pytest tests/ranking_eval/test_feature_skew.py \\
        -m "ranking_eval and models" -s
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import os
import re
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import make_local_backend
from robosearch.ltr.feature_logger import FeatureLogger
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    CandidatePayload,
    FeatureLog,
    FrozenFeatures,
    IndexManifest,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    SaxField,
    SegmentDocument,
    SegmentVectors,
    TsMatch,
    VectorQuery,
    uri_from_local_path,
)
from robosearch.schemas.search import EventQuery
from robosearch.search.orchestrator import ExampleQuery, SearchOrchestrator, SearchResponse
from robosearch.search.ranker import QueryContext
from tests.integration.contract_support import dims_of
from tests.integration.scenarios.planted import build_planted_corpus, load_scenarios
from tests.integration.scenarios.specs import LANGS
from tests.ranking_eval import skew_support as sk
from tests.ranking_eval.skew_support import (
    LINE_COVERAGE,
    LINE_ONLINE,
    LINE_REFERENCE,
    LINE_REPLAY,
    LINE_SCORE,
    NAMES,
    SkewData,
    check_skew,
    collect,
    fake_dtw_attach,
    new_reranker,
    train_models,
)
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    AlignedTS,
    unify_models,
)

pytestmark = pytest.mark.ranking_eval

Query = tuple[str, Callable[[SearchOrchestrator, str], SearchResponse]]
F32 = NDArray[np.float32]
ALL_PROFILES = tuple(RankingProfile)
THREE_LINES = (LINE_ONLINE, LINE_REPLAY, LINE_REFERENCE)
STATIC = frozenset(  # columns that are (almost) never exactly zero by construction
    {
        "physics_stability_score",
        "sensor_snr_db",
        "anomaly_score",
        "segment_entropy",
        "channel_hit_count",
        "rrf_rank_score",
    }
)


@pytest.fixture(scope="module", autouse=True)
def _pin_cpu() -> Iterator[None]:
    """ROBOSEARCH_DEVICE=cpu (CLAUDE.md 1.3) for everything built in this module; restored."""
    from robosearch.settings import clear_settings_cache

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ROBOSEARCH_DEVICE", "cpu")
        mp.setenv("HF_HUB_OFFLINE", "1")
        clear_settings_cache()
        yield
    clear_settings_cache()


@pytest.fixture(autouse=True)
def _device_cpu_per_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-test hermetic fixture strips ROBOSEARCH_*: re-pin the device after it."""
    monkeypatch.setenv("ROBOSEARCH_DEVICE", "cpu")


# ---- query catalogues
def _all_text_keys(text: str, profile: RankingProfile) -> ParsedSearchPlan:
    """A plan that asks for the text, wrist-video AND third-person-video vectors at once."""
    return ParsedSearchPlan(
        lexical_query=text,
        vector_queries=(
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text=text),
            VectorQuery(key=QueryVectorKey.text_to_video_wrist, embed_text=text),
            VectorQuery(key=QueryVectorKey.text_to_video_third, embed_text=text),
        ),
        ranking_profile=profile,
    )


def _wave(rows: int, seed: int) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, 16)).astype(np.float32).astype(np.float64).tolist()


def _text(
    text: str, *, profile: RankingProfile | None = None, top_k: int = 60, **kw: object
) -> Callable[[SearchOrchestrator, str], SearchResponse]:
    def run(orch: SearchOrchestrator, qid: str) -> SearchResponse:
        return orch.search(text, profile=profile, top_k=top_k, query_id=qid, **kw)  # type: ignore[arg-type]

    return run


def _plan(plan: ParsedSearchPlan) -> Callable[[SearchOrchestrator, str], SearchResponse]:
    def run(orch: SearchOrchestrator, qid: str) -> SearchResponse:
        return orch.search(plan=plan, top_k=60, query_id=qid)

    return run


def _sax(
    tokens: str, plan: ParsedSearchPlan
) -> Callable[[SearchOrchestrator, str], SearchResponse]:
    def run(orch: SearchOrchestrator, qid: str) -> SearchResponse:
        return orch.search(plan=plan, sax_tokens={SaxField.force: tokens}, top_k=60, query_id=qid)

    return run


def _similar(segment_id: str, profile: RankingProfile | None = None):
    def run(orch: SearchOrchestrator, qid: str) -> SearchResponse:
        return orch.similar_to_segment(segment_id, top_k=60, profile=profile, query_id=qid)

    return run


def _by_example(segment_id: str, wave: list[list[float]] | None, profile: RankingProfile | None):
    def run(orch: SearchOrchestrator, qid: str) -> SearchResponse:
        return orch.search_by_example(
            ExampleQuery(
                segment_id=segment_id,
                waveform=None if wave is None else np.asarray(wave, dtype=np.float32),
                use_segment_waveform=wave is None,
                profile=profile,
                top_k=60,
                query_id=qid,
            )
        )

    return run


def _eq(field: str, value: str | float | bool) -> RangeFilter:
    return RangeFilter(field=field, eq=value)


def _band(field: str, lo: float, hi: float) -> RangeFilter:
    return RangeFilter(field=field, gte=lo, lte=hi)


def planted_queries(docs: Sequence[SegmentDocument]) -> list[Query]:
    """~70 queries over every profile: EN/JA text, overrides, waveform, example, params, events."""
    out: list[Query] = []
    scenarios = [s for s in load_scenarios().values() if s.kind == "retrieval"]
    for s in scenarios:
        for lang in LANGS:
            out.append((f"{s.id}-{lang}", _text(s.queries[lang])))
    for i, text in enumerate(
        (
            "force spike immediately followed by tangential slip",
            "mass between 1 and 3 kg and friction between 0.2 and 0.6",
            "wrist camera footage of the gripper",
            "diverse clean successful episodes for imitation learning",
        )
    ):
        for profile in ALL_PROFILES:
            out.append((f"override{i}-{profile.value}", _text(text, profile=profile)))
    for t, seed in ((100, 1), (50, 2), (150, 3)):
        out.append((f"wave{t}-text", _text("force spike then slip", waveform=_wave(t, seed))))
    out.append(("wave-only", _text_less_waveform(_wave(100, 4))))
    out.append(("third-person", _text("third person camera view of the robot arm")))
    for profile in (RankingProfile.scene_discovery, RankingProfile.training_data_mining):
        out.append(
            (
                f"all-keys-{profile.value}",
                _plan(_all_text_keys("gripper grasping a cylinder", profile)),
            )
        )
    both = [d for d in docs if d.vectors.video_emb_wrist and d.vectors.video_emb_third_person]
    wrist = [d for d in docs if d.vectors.video_emb_wrist and not d.vectors.video_emb_third_person]
    third = [d for d in docs if d.vectors.video_emb_third_person and not d.vectors.video_emb_wrist]
    robot = [d for d in docs if d.vectors.motion_sensor_emb_robot and not d.vectors.video_emb_wrist]
    plain = [
        d for d in docs if not d.vectors.motion_sensor_emb_robot and not d.vectors.video_emb_wrist
    ]
    pools = {"both": both, "wrist": wrist, "third": third, "robot": robot, "plain": plain}
    for name, pool in pools.items():
        for k in (0, len(pool) // 2):
            seg = pool[k].segment_id
            out.append((f"similar-{name}{k}", _similar(seg)))
            out.append(
                (f"similar-{name}{k}-tdm", _similar(seg, RankingProfile.training_data_mining))
            )
    for k, seg in enumerate([both[1].segment_id, wrist[1].segment_id, third[1].segment_id]):
        out.append((f"byex{k}-wave", _by_example(seg, _wave(100, 10 + k), None)))
        out.append(
            (f"byex{k}-segwave-sim", _by_example(seg, None, RankingProfile.sim_config_match))
        )
    for k, seg in enumerate([both[2].segment_id, robot[1].segment_id]):
        out.append(
            (
                f"textex{k}",
                _text("red cylinder grasp", example_segment_id=seg, profile=ALL_PROFILES[k]),
            )
        )
        out.append((f"textex{k}-sc", _text("tilted metal cylinder", example_segment_id=seg)))
    tokens = {"force_slip": (PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP)}
    for ordered in (True, False):
        for gap in (0, 2, 5):
            ev = EventQuery(tokens=tokens["force_slip"], max_gap=gap, ordered=ordered)
            out.append(
                (
                    f"event-o{int(ordered)}-g{gap}",
                    _plan(
                        ParsedSearchPlan(
                            event_query=ev, ranking_profile=RankingProfile.sensor_anomaly_debug
                        )
                    ),
                )
            )
    out.append(
        (
            "plan-params",
            _plan(
                ParsedSearchPlan(
                    hard_filters=(
                        _band("params.object_mass_kg", 0.5, 3.5),
                        _band("params.surface_friction", 0.1, 0.9),
                        _eq("params.robot_model", "franka_panda"),
                    ),
                    ranking_profile=RankingProfile.sim_config_match,
                )
            ),
        )
    )
    out.append(
        (
            "plan-ctrl-task",
            _plan(
                ParsedSearchPlan(
                    hard_filters=(
                        _eq("params.ctrl_mode", "position"),
                        _eq("params.task_type", "pick_and_place"),
                    ),
                    ranking_profile=RankingProfile.training_data_mining,
                )
            ),
        )
    )
    sax = next(d.sax_tokens_force for d in docs if d.sax_tokens_force != "FLAT_0")
    sax_query = " ".join(sax.split()[:4])
    for profile in (RankingProfile.sensor_anomaly_debug, RankingProfile.scene_discovery):
        out.append(
            (
                f"sax-force-{profile.value}",
                _sax(sax_query, ParsedSearchPlan(ranking_profile=profile)),
            )
        )
    out.append(
        (
            "sax-force-text",
            _sax(
                sax_query,
                ParsedSearchPlan(
                    lexical_query="gripper", ranking_profile=RankingProfile.scene_discovery
                ),
            ),
        )
    )
    return out


def _text_less_waveform(
    wave: list[list[float]],
) -> Callable[[SearchOrchestrator, str], SearchResponse]:
    def run(orch: SearchOrchestrator, qid: str) -> SearchResponse:
        return orch.search(waveform=wave, top_k=60, query_id=qid)

    return run


# ---- planted world
@dataclasses.dataclass
class World:
    backend: IndexBackend
    docs: tuple[SegmentDocument, ...]
    text: AlignedText
    image: AlignedImageText
    ts: AlignedTS
    zero_ids: tuple[str, ...]

    def fetch(self, ids: Sequence[str]) -> list[SegmentDocument]:
        return self.backend.fetch(list(ids))


def _zero_variants(docs: Sequence[SegmentDocument]) -> list[SegmentDocument]:
    """Copies of real planted docs whose vectors are ALL-ZERO in turn (degenerate input)."""

    def zeros(v: list[float] | None) -> list[float] | None:
        return None if v is None else [0.0] * len(v)

    rich = [d for d in docs if d.vectors.video_emb_wrist and d.vectors.motion_sensor_emb_robot]
    out: list[SegmentDocument] = []
    for k, src in enumerate(rich[:: max(1, len(rich) // 4)][:4]):
        v = src.vectors
        variants: dict[str, SegmentVectors] = {
            "text": v.model_copy(update={"text_emb": zeros(v.text_emb)}),
            "video": v.model_copy(
                update={
                    "video_emb_wrist": zeros(v.video_emb_wrist),
                    "video_emb_third_person": zeros(v.video_emb_third_person),
                }
            ),
            "motion": v.model_copy(
                update={
                    "motion_sensor_emb_canonical": zeros(v.motion_sensor_emb_canonical),
                    "motion_sensor_emb_robot": zeros(v.motion_sensor_emb_robot),
                }
            ),
        }
        # the planted corpus has torque_sat_ratio == 0 everywhere: give the copies real values
        stats = src.sensor_stats.model_copy(
            update={"torque_sat_ratio": 0.15 * (k + 1), "sensor_snr_db": -3.5 * (k + 1)}
        )
        for kind, vectors in variants.items():
            out.append(
                src.model_copy(
                    update={
                        "segment_id": f"{src.segment_id}:zero-{kind}-{k}",
                        "vectors": vectors,
                        "sensor_stats": stats,
                    }
                )
            )
    return out


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    planted = build_planted_corpus(dims_of())
    manifest: IndexManifest = unify_models(planted.manifest)
    zero = _zero_variants(planted.docs)
    docs = (*planted.docs, *zero)
    path = tmp_path_factory.mktemp("skew_index") / "idx"
    backend = make_local_backend(uri_from_local_path(path), manifest, create=True)
    report = backend.feed(docs)
    assert report.n_failed == 0 and report.n_docs == len(docs), report.errors
    try:
        yield World(
            backend,
            docs,
            AlignedText(manifest),
            AlignedImageText(manifest),
            AlignedTS(manifest),
            tuple(d.segment_id for d in zero),
        )
    finally:
        backend.close()


@pytest.fixture(scope="module")
def models() -> dict[RankingProfile, TrainedModel]:
    return train_models()


def serve(
    world: World,
    root: Path,
    *,
    log_only: bool,
    models: dict[RankingProfile, TrainedModel] | None,
    queries: Sequence[Query],
    prefix: str,
) -> SkewData:
    recording, logger = new_reranker(root, models, log_only=log_only)
    try:
        with SearchOrchestrator(
            world.backend,
            text_embedder=world.text,
            image_embedder=world.image,
            ts_embedder=world.ts,
            reranker=recording,
            dtw=fake_dtw_attach,
        ) as orch:
            for label, run in queries:
                run(orch, f"{prefix}:{label}")
        return collect(recording, logger, root, world.fetch, None if log_only else models)
    finally:
        recording.inner.close()
        logger.close()


@pytest.fixture(scope="module")
def queries(world: World) -> list[Query]:
    return planted_queries(world.docs)


@pytest.fixture(scope="module")
def rrf_data(
    world: World, queries: list[Query], tmp_path_factory: pytest.TempPathFactory
) -> SkewData:
    root = tmp_path_factory.mktemp("skew_logs_rrf")
    return serve(world, root, log_only=True, models=None, queries=queries, prefix="rrf")


@pytest.fixture(scope="module")
def model_data(
    world: World,
    queries: list[Query],
    models: dict[RankingProfile, TrainedModel],
    tmp_path_factory: pytest.TempPathFactory,
) -> SkewData:
    root = tmp_path_factory.mktemp("skew_logs_model")
    return serve(world, root, log_only=False, models=models, queries=queries, prefix="mdl")


# ---- 1. end-to-end
def _announce(title: str, report: sk.SkewReport) -> None:
    print(f"\n== {title} ==\n{report.table()}")


def test_rrf_mode_has_no_training_serving_skew(rrf_data: SkewData) -> None:
    report = check_skew(rrf_data)
    _announce("planted corpus, log-only RRF mode", report)
    assert report.n_queries >= 60 and report.n_rows >= 3000
    assert report.max_score_gap == 0.0  # the score IS the rrf_score
    assert {r.model_version for r in rrf_data.logs} == {None}


def test_model_mode_has_no_training_serving_skew(model_data: SkewData) -> None:
    report = check_skew(model_data)
    _announce("planted corpus, model mode", report)
    assert report.n_queries >= 60 and report.n_rows >= 3000
    assert report.max_score_gap is not None and report.max_score_gap <= sk.SCORE_TOL
    versions = {r.model_version for r in model_data.logs}
    assert None not in versions and len(versions) == len(ALL_PROFILES)  # every profile served
    assert {r.ranking_profile for r in model_data.logs} == set(ALL_PROFILES)


def test_both_modes_log_the_same_features(rrf_data: SkewData, model_data: SkewData) -> None:
    """Features do not depend on the reranking mode: same queries => same logged features."""
    by_key = {(r.query_id.split(":", 1)[1], r.candidate_id): r.features for r in rrf_data.logs}
    n = 0
    for r in model_data.logs:
        other = by_key[(r.query_id.split(":", 1)[1], r.candidate_id)]
        n += 1
        assert all(abs(other[name] - r.features[name]) <= sk.FEATURE_TOL for name in NAMES)
    assert n == len(rrf_data.logs)


def test_the_corpus_exercises_every_feature_and_flag(
    rrf_data: SkewData, model_data: SkewData
) -> None:
    """A skew test over constant columns proves nothing: features must vary, flags both ways."""
    rows = [*rrf_data.logs, *model_data.logs]
    constant = [n for n in NAMES if len({float(r.features[n]) for r in rows}) <= 1]
    assert not constant, f"constant columns make the skew test vacuous for them: {constant}"
    for name in (n for n in NAMES if n.startswith("has_")):
        assert {float(r.features[name]) for r in rows} == {0.0, 1.0}, name
    # degenerate inputs reached the features: a present video / text / motion vector of norm 0
    zero_rows = [r for r in rows if ":zero-" in r.candidate_id]
    assert zero_rows, "no zero-vector document was recalled"
    assert any(
        r.features["has_video_emb"] == 1.0 and r.features["cos_text_video_wrist"] == 0.0
        for r in zero_rows
    )


def test_every_leg_multiplicity_reaches_the_channel_hit_count(model_data: SkewData) -> None:
    """Legs of one channel count once: a doc hit by two ann_text legs has hit count <= channels."""
    multi = [
        r
        for r in model_data.logs
        if len(r.candidate.channel_ranks)
        > len({k.split(":")[0] for k in r.candidate.channel_ranks})
    ]
    assert multi, "no candidate was returned by two legs of one channel: the test is vacuous"
    for r in multi:
        assert r.features["channel_hit_count"] == len(
            {k.split(":")[0] for k in r.candidate.channel_ranks}
        )
        assert r.features["channel_hit_count"] < len(r.candidate.channel_ranks)


# ---- 2. the reference itself
def test_the_reference_does_not_import_the_implementation() -> None:
    tree = ast.parse(Path(sk.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert "robosearch.ltr.features" not in imported
    assert not any(m.startswith("robosearch.ltr._features") for m in imported)


def test_the_reference_covers_exactly_feature_spec(model_data: SkewData) -> None:
    row = model_data.logs[0]
    rec = {r.query_id: r for r in model_data.records}[row.query_id]
    doc = model_data.fetch([row.candidate_id])[0]
    qv = sk.vectors_by_value(rec, model_data.log_root)
    assert tuple(sk.reference_features(rec, qv, doc, row.candidate)) == NAMES


def test_ref_cosine_guards_and_values() -> None:
    q = np.asarray([3.0, 4.0], dtype=np.float32)
    assert sk.ref_cosine(q, [3.0, 4.0]) == pytest.approx(1.0, abs=1e-15)
    assert sk.ref_cosine(q, [4.0, -3.0]) == pytest.approx(0.0, abs=1e-15)
    assert sk.ref_cosine(q, [-3.0, -4.0]) == pytest.approx(-1.0, abs=1e-15)
    assert sk.ref_cosine(q, [0.0, 0.0]) == 0.0  # zero-norm document
    assert sk.ref_cosine(np.zeros(2, dtype=np.float32), [1.0, 2.0]) == 0.0  # zero-norm query
    assert sk.ref_cosine(q, None) == 0.0
    with pytest.raises(AssertionError, match="dims"):
        sk.ref_cosine(q, [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("q", "d", "gap", "ordered", "expected"),
    [
        (["A", "B"], ["A", "B"], 0, True, True),
        (["A", "B"], ["A", "X", "B"], 0, True, False),
        (["A", "B"], ["A", "X", "B"], 1, True, True),
        (["A", "B"], ["B", "A"], 5, True, False),
        (["A", "B"], ["B", "A"], 0, False, True),
        (["A", "B", "C"], ["A", "X", "X", "B", "C"], 1, True, False),
        (["A", "B", "C"], ["A", "X", "B", "X", "C"], 1, True, True),
        (["A", "A"], ["A"], 3, True, False),  # distinct positions
        (["A", "A"], ["A", "X", "A"], 1, True, True),
    ],
)
def test_reference_event_matcher(
    q: list[str], d: list[str], gap: int, ordered: bool, expected: bool
) -> None:
    assert sk.event_match(q, d, gap, ordered) is expected


def test_event_matchers_agree_with_the_brute_force_reference() -> None:
    """3000 random (query, document, gap) cases: the shipped matchers equal the brute force."""
    from robosearch.ltr._features.events import levenshtein, ordered_match, unordered_match

    rng = np.random.default_rng(13)
    alphabet = ["A", "B", "C"]
    for _ in range(3000):
        q = [alphabet[int(i)] for i in rng.integers(0, 3, size=int(rng.integers(1, 5)))]
        d = [alphabet[int(i)] for i in rng.integers(0, 3, size=int(rng.integers(0, 9)))]
        gap = int(rng.integers(0, 4))
        assert ordered_match(q, d, gap) is sk.event_match(q, d, gap, True), (q, d, gap)
        assert unordered_match(q, d, gap) is sk.event_match(q, d, gap, False), (q, d, gap)
        assert levenshtein(q, d) == sk.reference_levenshtein(q, d), (q, d)


def _random_case(
    rng: np.random.Generator, docs: Sequence[SegmentDocument], n: int
) -> tuple[QueryContext, CandidatePayload]:
    """One random (context, payload) pair that reaches the corners of the feature mapping."""
    doc = docs[int(rng.integers(len(docs)))]
    dims = {
        QueryVectorKey.text_to_text_emb: 16,
        QueryVectorKey.example_text_to_text_emb: 16,
        QueryVectorKey.text_to_video_wrist: 8,
        QueryVectorKey.text_to_video_third: 8,
        QueryVectorKey.example_video_to_video_wrist: 8,
        QueryVectorKey.example_video_to_video_third: 8,
        QueryVectorKey.motion_to_canonical: 8,
        QueryVectorKey.motion_to_robot: 8,
    }
    qvecs: dict[QueryVectorKey, F32] = {}
    for key, dim in dims.items():
        if rng.random() < 0.55:
            vec = rng.normal(size=dim).astype(np.float32)
            qvecs[key] = np.zeros(dim, dtype=np.float32) if rng.random() < 0.1 else vec
    v = doc.vectors
    if rng.random() < 0.1:  # a degenerate stored vector
        field = ("text_emb", "motion_sensor_emb_canonical")[int(rng.integers(2))]
        v = v.model_copy(update={field: [0.0] * len(getattr(v, field))})
    tokens = list(PhysicsEventType)[:4]
    doc = doc.model_copy(
        update={
            "vectors": v,
            "event_sequence_tokens": " ".join(
                tokens[int(i)].value for i in rng.integers(0, 4, size=int(rng.integers(0, 7)))
            ),
        }
    )
    event_query = None
    if rng.random() < 0.7:
        event_query = EventQuery(
            tokens=tuple(tokens[int(i)] for i in rng.integers(0, 4, size=int(rng.integers(1, 4)))),
            max_gap=int(rng.integers(0, 4)),
            ordered=bool(rng.integers(2)),
        )
    wave = None
    if rng.random() < 0.6:
        wave = rng.normal(size=(int(rng.integers(10, 200)), 16)).astype(np.float32).tolist()
    plan = ParsedSearchPlan(
        event_query=event_query,
        ts_query_waveform=wave,
        ranking_profile=ALL_PROFILES[int(rng.integers(4))],
    )
    targets: dict[str, float | str] = {}
    p = doc.params
    for key, own, other in (
        ("object_mass_kg", p.object_mass_kg, float(rng.uniform(0.1, 5.0))),
        ("surface_friction", p.surface_friction, float(rng.uniform(0.0, 1.0))),
        ("robot_model", p.robot_model, "some_other_robot"),
        ("ctrl_mode", p.ctrl_mode.value, "torque" if p.ctrl_mode.value != "torque" else "position"),
        ("task_type", p.task_type, "some_other_task"),
    ):
        if rng.random() < 0.4:
            targets[key] = own if rng.random() < 0.4 else other
    ts = None
    if rng.random() < 0.6:
        start = float(rng.uniform(0.0, 3.0))
        ts = TsMatch(
            distance=float(rng.uniform(0.0, 4.0)),
            match_start_sec=start,
            match_end_sec=start + float(rng.uniform(0.1, 4.0)),
            channel_distances={
                k: float(rng.uniform(0.0, 3.0))
                for k in (sk.FORCE, "max_slip_vel_mps")
                if rng.random() < 0.7
            },
            xcorr_peak={
                k: float(rng.uniform(-1.0, 1.0))
                for k in (sk.FORCE, "max_slip_vel_mps")
                if rng.random() < 0.7
            },
        )
    legs = [
        "bm25f",
        "event_phrase",
        "sax_ngram",
        "param_only",
        "ann_text:text_to_text_emb",
        "ann_text:example_text_to_text_emb",
        "ann_video_wrist:text_to_video_wrist",
        "ann_video_wrist:example_video_to_video_wrist",
        "ann_video_third:text_to_video_third",
        "ann_video_third:example_video_to_video_third",
        "ann_motion_canonical:motion_to_canonical",
        "ann_motion_robot:motion_to_robot",
    ]
    chosen = [leg for leg in legs if rng.random() < 0.45]
    scores = {leg: float(rng.uniform(0.0, 30.0)) for leg in chosen}
    components: dict[str, dict[str, float]] = {}
    if "bm25f" in chosen:
        components["bm25f"] = {
            k: float(rng.uniform(0.0, 12.0)) for k in ("task", "events", "caption", "entities")
        }
    if "sax_ngram" in chosen:
        components["sax_ngram"] = {
            k: float(rng.uniform(0.0, 9.0)) for k in ("sax_force", "sax_slip") if rng.random() < 0.8
        }
    payload = CandidatePayload(
        segment=doc,
        channel_scores=scores,
        channel_ranks={leg: int(rng.integers(1, 300)) for leg in chosen},
        channel_components=components,
        rrf_score=float(rng.uniform(0.0, 0.1)),
        ts_match=ts,
    )
    ctx = QueryContext(query_id=f"rnd{n}", plan=plan, query_vectors=qvecs, param_targets=targets)
    return ctx, payload


def test_random_edge_cases_agree_with_the_independent_reference(world: World) -> None:
    """600 random corners (absent / zero / example-only query vectors, partial param targets,
    DTW without a waveform, ANN legs of one channel, degenerate stored vectors): the shipped
    ``compute_features`` equals the reference within the float64 tolerance."""
    from robosearch.ltr.features import compute_features
    from robosearch.schemas import feature_spec_hash

    rng = np.random.default_rng(2026)
    seen: dict[str, set[bool]] = {}
    stamp = datetime(2026, 11, 28, tzinfo=UTC)
    for n in range(600):
        ctx, payload = _random_case(rng, world.docs, n)
        record = ctx.to_log_record(
            timestamp=stamp,
            manifest_feature_spec_hash=feature_spec_hash(),
            model_version=None,
            query_vectors_ref=FeatureLogger.ref_for(ctx.query_id) if ctx.query_vectors else None,
        )
        qvecs = {k.value: v for k, v in ctx.query_vectors.items()}
        got = compute_features(ctx, payload)
        want = sk.reference_features(record, qvecs, payload.segment, payload.inputs())
        bad = {k: (got[k], want[k]) for k in NAMES if not abs(got[k] - want[k]) <= sk.REFERENCE_TOL}
        assert not bad, f"case {n}: {bad}"
        for name in NAMES:
            seen.setdefault(name, set()).add(got[name] != 0.0)
    one_sided = sorted(k for k, v in seen.items() if v != {True, False} and k not in STATIC)
    assert not one_sided, f"the random cases never vary: {one_sided}"


# ---- 3. sensitivity
@pytest.fixture(scope="module")
def rich_data(model_data: SkewData) -> SkewData:
    """A small, rich subset (waveform + text + example + events + params) for fast self-tests."""
    wanted = (
        "wave100-text",
        "textex0",
        "byex0-wave",
        "event-o0-g2",
        "plan-params",
        "sax-force-scene_discovery",
        "all-keys-scene_discovery",
    )
    qids = {f"mdl:{w}" for w in wanted}
    return subset(model_data, qids)


def subset(data: SkewData, qids: set[str]) -> SkewData:
    return dataclasses.replace(
        data,
        records=tuple(r for r in data.records if r.query_id in qids),
        logs=tuple(r for r in data.logs if r.query_id in qids),
        served={k: v for k, v in data.served.items() if k in qids},
    )


def with_row(data: SkewData, index: int, **features: float) -> SkewData:
    """``data`` whose ``index``-th log row has the given logged features replaced."""
    rows = list(data.logs)
    row = rows[index]
    rows[index] = row.model_copy(update={"features": FrozenFeatures({**row.features, **features})})
    return dataclasses.replace(data, logs=tuple(rows))


def first_row(data: SkewData, pred: Callable[[FeatureLog], bool]) -> int:
    for i, row in enumerate(data.logs):
        if pred(row):
            return i
    raise AssertionError("no row satisfies the precondition: the corpus no longer exercises it")


def test_sensitivity_clean_subset_passes(rich_data: SkewData) -> None:
    report = check_skew(rich_data)
    assert report.n_queries == 7 and report.n_rows > 200


@pytest.mark.parametrize("line", THREE_LINES)
def test_sensitivity_two_micro_units_on_any_feature_is_flagged_by_name(
    rich_data: SkewData, line: str
) -> None:
    index = first_row(rich_data, lambda r: r.features["has_dtw"] == 1.0)
    row = rich_data.logs[index]
    few = dataclasses.replace(
        rich_data,
        records=tuple(r for r in rich_data.records if r.query_id == row.query_id),
        logs=(row,),
        served={row.query_id: rich_data.served[row.query_id]},
    )
    check_skew(few, lines=(line,))  # the single row is clean
    for name in NAMES:
        bumped = with_row(few, 0, **{name: row.features[name] + 2e-6})
        with pytest.raises(AssertionError, match=re.escape(f"feature '{name}'")):
            check_skew(bumped, lines=(line,))


@pytest.mark.parametrize("line", [LINE_ONLINE, LINE_REPLAY])
def test_sensitivity_inside_the_tolerance_is_not_flagged(rich_data: SkewData, line: str) -> None:
    """The contract is 1e-6: 5e-7 must pass (the checker is not over-sensitive)."""
    index = first_row(rich_data, lambda r: r.features["has_dtw"] == 1.0)
    row = rich_data.logs[index]
    bumped = with_row(rich_data, index, cos_text_caption=row.features["cos_text_caption"] + 5e-7)
    check_skew(bumped, lines=(line,))


@pytest.mark.parametrize("line", THREE_LINES)
def test_sensitivity_swapped_wrist_and_third_cosines(rich_data: SkewData, line: str) -> None:
    index = first_row(
        rich_data,
        lambda r: (
            abs(r.features["cos_text_video_wrist"] - r.features["cos_text_video_third"]) > 1e-3
            and r.features["cos_text_video_wrist"] != 0.0
            and r.features["cos_text_video_third"] != 0.0
        ),
    )
    f = rich_data.logs[index].features
    swapped = with_row(
        rich_data,
        index,
        cos_text_video_wrist=f["cos_text_video_third"],
        cos_text_video_third=f["cos_text_video_wrist"],
    )
    with pytest.raises(AssertionError, match=r"feature 'cos_text_video_(wrist|third)'"):
        check_skew(swapped, lines=(line,))


@pytest.mark.parametrize("line", THREE_LINES)
@pytest.mark.parametrize(
    "name",
    [
        "has_video_emb",
        "has_robot_emb",
        "has_dtw",
        "has_query_text",
        "has_param_targets",
        "has_example_video",
    ],
)
def test_sensitivity_dropped_presence_flag(rich_data: SkewData, line: str, name: str) -> None:
    index = first_row(rich_data, lambda r: r.features[name] == 1.0)
    dropped = with_row(rich_data, index, **{name: 0.0})
    with pytest.raises(AssertionError, match=re.escape(f"feature '{name}'")):
        check_skew(dropped, lines=(line,))
    index0 = first_row(rich_data, lambda r: r.features[name] == 0.0)
    raised = with_row(rich_data, index0, **{name: 1.0})
    with pytest.raises(AssertionError, match=re.escape(f"feature '{name}'")):
        check_skew(raised, lines=(line,))


@pytest.mark.parametrize("line", THREE_LINES)
def test_sensitivity_feature_from_a_reencoded_query_vector(rich_data: SkewData, line: str) -> None:
    """A feature logged from a slightly different (re-encoded) query vector is flagged."""
    index = first_row(
        rich_data,
        lambda r: r.features["has_query_text"] == 1.0 and r.features["cos_text_caption"] != 0.0,
    )
    row = rich_data.logs[index]
    record = {r.query_id: r for r in rich_data.records}[row.query_id]
    q = sk.vectors_by_value(record, rich_data.log_root)["text_to_text_emb"]
    doc = rich_data.fetch([row.candidate_id])[0]
    rng = np.random.default_rng(7)
    reencoded = (q + 5e-3 * rng.normal(size=q.shape)).astype(np.float32)
    wrong = sk.ref_cosine(reencoded, doc.vectors.text_emb)
    assert abs(wrong - row.features["cos_text_caption"]) > 1e-6  # the perturbation is not vacuous
    bad = with_row(rich_data, index, cos_text_caption=wrong)
    with pytest.raises(AssertionError, match="feature 'cos_text_caption'"):
        check_skew(bad, lines=(line,))


def _one_ulp_worse(data: SkewData) -> tuple[SkewData, str]:
    """``data`` whose ``fetch`` returns one document with ONE float16 ulp changed (text_emb)."""
    index = first_row(
        data,
        lambda r: r.features["has_query_text"] == 1.0 and r.features["cos_text_caption"] != 0.0,
    )
    row = data.logs[index]
    record = {r.query_id: r for r in data.records}[row.query_id]
    q = sk.vectors_by_value(record, data.log_root)["text_to_text_emb"]
    doc = data.fetch([row.candidate_id])[0]
    base = np.asarray(doc.vectors.text_emb, dtype=np.float16)
    best: tuple[float, int, np.float16] | None = None
    for i in range(base.size):
        for toward in (np.inf, -np.inf):
            bumped = np.nextafter(base[i], np.float16(toward))
            trial = base.copy()
            trial[i] = bumped
            delta = abs(
                sk.ref_cosine(q, trial.astype(np.float32).tolist())
                - sk.ref_cosine(q, base.astype(np.float32).tolist())
            )
            if best is None or delta > best[0]:
                best = (delta, i, bumped)
    assert best is not None and best[0] > 1e-6, "one float16 ulp is below the tolerance here"
    mutated = base.copy()
    mutated[best[1]] = best[2]
    bad_doc = doc.model_copy(
        update={
            "vectors": doc.vectors.model_copy(
                update={"text_emb": mutated.astype(np.float32).astype(np.float64).tolist()}
            )
        }
    )

    def fetch(ids: Sequence[str]) -> list[SegmentDocument]:
        return [bad_doc if d.segment_id == bad_doc.segment_id else d for d in data.fetch(ids)]

    return dataclasses.replace(data, fetch=fetch), row.candidate_id


@pytest.mark.parametrize("line", [LINE_REPLAY, LINE_REFERENCE])
def test_sensitivity_one_float16_ulp_in_a_stored_vector(rich_data: SkewData, line: str) -> None:
    bad, _ = _one_ulp_worse(rich_data)
    with pytest.raises(AssertionError, match=r"feature 'cos_text_caption'"):
        check_skew(bad, lines=(line,))
    # the ONLINE features were computed from the true document: that line must not move
    check_skew(bad, lines=(LINE_ONLINE,))


def test_sensitivity_online_score_off_by_a_tenth_of_a_micro_unit(rich_data: SkewData) -> None:
    qid = next(iter(rich_data.served))
    served = rich_data.served[qid]
    ranked = list(served.ranked)
    ranked[3] = dataclasses.replace(ranked[3], score=ranked[3].score + 1e-7)
    bad = dataclasses.replace(
        rich_data,
        served={**rich_data.served, qid: dataclasses.replace(served, ranked=tuple(ranked))},
    )
    with pytest.raises(AssertionError, match=r"\[score\].*online score"):
        check_skew(bad, lines=(LINE_SCORE,))


def test_sensitivity_logged_feature_matrix_changed_under_a_model(rich_data: SkewData) -> None:
    """A model applied to logged features that differ from the served ones disagrees with the
    served score (what training would then learn from)."""
    qid = next(iter(rich_data.served))
    rows = [i for i, r in enumerate(rich_data.logs) if r.query_id == qid]
    data = rich_data
    for i in rows:
        data = with_row(data, i, cos_text_caption=data.logs[i].features["cos_text_caption"] + 0.9)
    with pytest.raises(AssertionError, match=r"\[score\]"):
        check_skew(data, lines=(LINE_SCORE,))


def test_sensitivity_a_missing_or_foreign_log_row_is_flagged(rich_data: SkewData) -> None:
    dropped = dataclasses.replace(rich_data, logs=rich_data.logs[1:])
    with pytest.raises(AssertionError, match=r"\[coverage\].*candidates served"):
        check_skew(dropped, lines=(LINE_COVERAGE,))
    swapped_inputs = rich_data.logs[0].candidate.model_copy(update={"rrf_score": 123.0})
    rows = list(rich_data.logs)
    rows[0] = rows[0].model_copy(update={"candidate": swapped_inputs})
    with pytest.raises(AssertionError, match=r"\[coverage\].*candidate inputs differ"):
        check_skew(dataclasses.replace(rich_data, logs=tuple(rows)), lines=(LINE_COVERAGE,))


def test_sensitivity_a_changed_persisted_query_vector_is_flagged(
    rich_data: SkewData, tmp_path: Path
) -> None:
    import shutil

    root = tmp_path / "logs-copy"
    shutil.copytree(rich_data.log_root, root)
    qid = next(iter(rich_data.served))
    record = next(r for r in rich_data.records if r.query_id == qid)
    from robosearch.ltr._logging.layout import vectors_path

    assert record.query_vectors_ref is not None
    target = vectors_path(root, record.query_vectors_ref)
    with np.load(target) as z:
        arrays = {k: z[k].copy() for k in z.files}
    key = sorted(arrays)[0]
    arrays[key][0] = np.nextafter(arrays[key][0], np.float32(np.inf))  # one float32 ulp
    np.savez(target, **arrays)
    tampered = dataclasses.replace(rich_data, log_root=root)
    with pytest.raises(AssertionError, match=r"\[coverage\].*persisted query vectors"):
        check_skew(tampered, lines=(LINE_COVERAGE,))


def test_the_checker_is_the_only_thing_standing_between_a_mutated_log_and_green(
    rich_data: SkewData,
) -> None:
    """Every injected deviation above is an AssertionError of ``check_skew``; this ties the two
    ends: the same data passes untouched and fails after ONE changed value in ANY line."""
    check_skew(rich_data)
    index = first_row(rich_data, lambda r: r.features["has_dtw"] == 1.0)
    value = rich_data.logs[index].features["duration_ratio"]
    for line in THREE_LINES:
        with pytest.raises(AssertionError, match="duration_ratio"):
            check_skew(with_row(rich_data, index, duration_ratio=value + 1e-5), lines=(line,))


# ---- real bench-medium
DATA = Path(__file__).resolve().parents[2] / "data"
INDEX = DATA / "index" / "bench-medium"
LAKE = DATA / "lake" / "episodes"
MIN_REAL_QUERIES = 40

REAL_TEXTS: tuple[tuple[str, RankingProfile | None], ...] = (
    ("red cylinder grasped from the wrist camera", None),
    ("a tilted metal cylinder being lifted", None),
    ("heavy box dropped during lift with low friction", None),
    ("赤い円柱をつかむ手首カメラの映像", None),
    ("傾いた金属の円柱", None),
    ("Franka pick and place third person view", RankingProfile.scene_discovery),
    ("UR5e unexpected collision", None),
    ("force spike immediately followed by tangential slip", None),
    ("力覚スパイク直後に滑った", None),
    ("grasp loss followed by object drop", RankingProfile.sensor_anomaly_debug),
    ("torque saturation then joint limit hit", RankingProfile.sensor_anomaly_debug),
    ("mass between 1 and 3 kg and friction between 0.2 and 0.6", None),
    ("質量1〜3kg 摩擦0.2〜0.6", None),
    ("Franka position control mass 2 kg friction 0.5", RankingProfile.sim_config_match),
    ("UR5e impedance control pick and place", RankingProfile.sim_config_match),
    ("diverse clean successful episodes for imitation learning", None),
    ("学習データ用に成功した安定したエピソード", None),
    ("successful stable pick and place rollouts", RankingProfile.training_data_mining),
    ("wrist camera footage of the gripper", None),
    ("手首カメラのグリッパの映像", None),
)


class RealWorld:
    """bench-medium opened read-only (one writer lock!) with the real embedders and DTW hook."""

    def __init__(self) -> None:
        from robosearch.index._local.errors import IndexLockedError
        from robosearch.providers.base import ImageTextEmbedder, TextEmbedder, TSEmbedder
        from robosearch.providers.factory import build_provider
        from robosearch.schemas import local_path_from_uri
        from robosearch.search.dtw_reranker import make_dtw_attach
        from robosearch.settings import DeviceChoice, load_providers_config

        cpu = DeviceChoice.CPU

        manifest = IndexManifest.model_validate_json(
            (INDEX / "index_manifest.json").read_text(encoding="utf-8")
        )
        try:
            self.backend = make_local_backend(uri_from_local_path(INDEX), manifest)
        except IndexLockedError as exc:
            pytest.skip(f"bench-medium is open in another process: {exc}")
        self._closers: list[Callable[[], None]] = [self.backend.close]
        try:
            cfg = load_providers_config(
                Path(__file__).resolve().parents[2] / "configs" / "providers.yaml"
            )
            self.text = cast(
                TextEmbedder, build_provider("text_embed", cfg.get("text_embed"), device=cpu)
            )
            self.image = cast(
                ImageTextEmbedder, build_provider("video_embed", cfg.get("video_embed"), device=cpu)
            )
            self.ts = cast(TSEmbedder, build_provider("ts_embed", cfg.get("ts_embed"), device=cpu))
            for p in (self.text, self.image, self.ts):
                self._closers.append(p.close)
            self.dtw = make_dtw_attach(workers=int(os.environ.get("ROBOSEARCH_WORKERS", "2")))
            ids = self._enumerate()
            self.docs = self._sample(ids)
            if not local_path_from_uri(str(self.docs["both"][0].uris.zarr_uri)).exists():
                pytest.skip("the lake of bench-medium is absent")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for closer in reversed(self._closers):
            with contextlib.suppress(Exception):  # best effort teardown
                closer()
        self._closers = []

    def fetch(self, ids: Sequence[str]) -> list[SegmentDocument]:
        return self.backend.fetch(list(ids))

    def _enumerate(self) -> list[str]:
        from robosearch.schemas import RecallChannel, RecallRequest

        return [
            h.segment_id
            for h in self.backend.recall(
                RecallRequest(
                    channel=RecallChannel.param_only,
                    k=int(self.backend.count()),
                    plan=ParsedSearchPlan(),
                )
            )
        ]

    def _sample(self, ids: list[str]) -> dict[str, list[SegmentDocument]]:
        """Seeded sample: rendered (both cameras) and unrendered, sliding and event-phase."""
        rng = np.random.default_rng(20261128)
        picks = rng.permutation(len(ids))[:3000]
        pools: dict[str, list[SegmentDocument]] = {"both": [], "plain": [], "event": []}
        for lo in range(0, len(picks), 500):
            for d in self.fetch([ids[int(i)] for i in picks[lo : lo + 500]]):
                if d.vectors.video_emb_wrist is not None and d.vectors.video_emb_third_person:
                    pools["both"].append(d)
                elif d.vectors.video_emb_wrist is None:
                    (
                        pools["event"] if d.segment_type.value == "event_phase" else pools["plain"]
                    ).append(d)
        for name, need in (("both", 6), ("plain", 8), ("event", 3)):
            if len(pools[name]) < need:
                pytest.skip(f"bench-medium sample has too few {name} segments")
        return pools


def real_queries(rw: RealWorld) -> list[Query]:
    from robosearch.search.query_by_example import read_segment_waveform

    out: list[Query] = []
    for i, (text, profile) in enumerate(REAL_TEXTS):
        out.append((f"text{i}", _text(text, profile=profile, top_k=30)))
    for profile in ALL_PROFILES:
        out.append(
            (f"ovr-{profile.value}", _text("successful stable force spike slip", profile=profile))
        )
        out.append(
            (f"allkeys-{profile.value}", _plan(_all_text_keys("red cylinder grasp", profile)))
        )
    out.append(("third-person", _text("third person camera view of the robot arm")))
    both = rw.docs["both"]
    plain = rw.docs["plain"]
    event = rw.docs["event"]
    for k, d in enumerate([*both[:4], *plain[:3], *event[:1]]):
        out.append((f"similar{k}", _similar(d.segment_id)))
    for k, d in enumerate([*both[:5], *plain[:5], *event[:2]]):
        out.append((f"byex{k}", _by_example(d.segment_id, None, None)))
    waves: list[tuple[str, list[list[float]]]] = []
    for d in [*both[4:6], *plain[3:7]]:
        rows = np.asarray(read_segment_waveform(d), dtype=np.float32)
        if rows.shape[0] >= 100:
            waves.append((d.segment_id, rows[:100].astype(np.float64).tolist()))
    for k, (_, wave) in enumerate(waves):
        out.append((f"wave-text{k}", _text("force spike then slip", waveform=wave, top_k=30)))
        out.append((f"wave-only{k}", _text_less_waveform(wave)))
    for k, d in enumerate([*both[2:4], plain[0]]):
        out.append((f"textex{k}", _text("red cylinder", example_segment_id=d.segment_id, top_k=30)))
    for k, d in enumerate([plain[1], plain[2]]):
        tokens = " ".join(d.sax_tokens_force.split()[:4])
        for profile in (RankingProfile.sensor_anomaly_debug, RankingProfile.scene_discovery):
            out.append(
                (f"sax{k}-{profile.value}", _sax(tokens, ParsedSearchPlan(ranking_profile=profile)))
            )
    out.append(
        (
            "plan-event",
            _plan(
                ParsedSearchPlan(
                    event_query=EventQuery(
                        tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP),
                        max_gap=2,
                        ordered=False,
                    ),
                    ranking_profile=RankingProfile.sensor_anomaly_debug,
                )
            ),
        )
    )
    out.append(
        (
            "plan-params",
            _plan(
                ParsedSearchPlan(
                    hard_filters=(
                        _band("params.object_mass_kg", 0.5, 4.0),
                        _eq("params.robot_model", str(both[0].params.robot_model)),
                        _eq("params.ctrl_mode", both[0].params.ctrl_mode.value),
                    ),
                    ranking_profile=RankingProfile.sim_config_match,
                )
            ),
        )
    )
    return out


@pytest.fixture(scope="module")
def real_world() -> Iterator[RealWorld]:
    if os.environ.get("OMP_NUM_THREADS") != "1":
        pytest.fail(
            "torch (the real embedders) and LightGBM (the rankers) each load their own libomp in "
            "this venv and the process segfaults ('OMP: Error #179') unless OMP_NUM_THREADS=1 is "
            "set in the ENVIRONMENT before Python starts; rerun with `env OMP_NUM_THREADS=1 ...`",
            pytrace=False,
        )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ROBOSEARCH_DEVICE", "cpu")
        mp.setenv("HF_HUB_OFFLINE", "1")
        rw = RealWorld()
        try:
            yield rw
        finally:
            rw.close()


def serve_real(
    rw: RealWorld,
    root: Path,
    *,
    log_only: bool,
    models: dict[RankingProfile, TrainedModel] | None,
    queries: Sequence[Query],
    prefix: str,
) -> SkewData:
    recording, logger = new_reranker(root, models, log_only=log_only)
    try:
        with SearchOrchestrator(
            rw.backend,
            text_embedder=rw.text,
            image_embedder=rw.image,
            ts_embedder=rw.ts,
            reranker=recording,
            dtw=rw.dtw,
        ) as orch:
            for label, run in queries:
                run(orch, f"{prefix}:{label}")
        return collect(recording, logger, root, rw.fetch, None if log_only else models)
    finally:
        recording.inner.close()
        logger.close()


@pytest.mark.models
@pytest.mark.timeout(3000)
@pytest.mark.skipif(
    not (INDEX / "index_manifest.json").is_file(), reason="data/index/bench-medium is absent"
)
@pytest.mark.parametrize("mode", ["rrf", "model"])
def test_bench_medium_has_no_training_serving_skew(
    real_world: RealWorld,
    models: dict[RankingProfile, TrainedModel],
    tmp_path: Path,
    mode: str,
) -> None:
    queries_ = real_queries(real_world)
    assert len(queries_) >= MIN_REAL_QUERIES
    data = serve_real(
        real_world,
        tmp_path / "logs",
        log_only=mode == "rrf",
        models=None if mode == "rrf" else models,
        queries=queries_,
        prefix=mode,
    )
    report = check_skew(data)
    print(f"\n== bench-medium, {mode} mode ==\n{report.table()}")
    assert report.n_queries >= MIN_REAL_QUERIES
    assert {r.ranking_profile for r in data.logs} == set(ALL_PROFILES)
    assert any(r.features["has_dtw"] == 1.0 for r in data.logs)
    assert any(r.features["has_video_emb"] == 1.0 for r in data.logs)
    assert any(r.features["cos_text_video_wrist"] != 0.0 for r in data.logs)
    assert any(r.features["cos_video_video_wrist"] != 0.0 for r in data.logs)
    assert any(r.features["event_order_match"] == 1.0 for r in data.logs)
    assert any(r.features["delta_mass_abs"] != 0.0 for r in data.logs)
    for name in (
        "bm25_caption",
        "bm25_sax_force",
        "cos_text_caption",
        "cos_text_video_third",
        "cos_motion_canonical",
        "duration_ratio",
        "xcorr_peak_force",
        "cross_modal_gap_text_video_vs_motion",
        "task_type_exact",
        "torque_sat_ratio",
    ):
        assert len({float(r.features[name]) for r in data.logs}) > 1, f"{name} is constant"
    if mode == "model":
        assert report.max_score_gap is not None and report.max_score_gap <= sk.SCORE_TOL
