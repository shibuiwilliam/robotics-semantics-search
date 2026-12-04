"""``retrain``: the incumbent's Tier 1 frames, feedback logs, candidate export and lineage, the
negative control, and the chain demotion -> retrain -> gate on synthetic data (ADR-0008,
ADR-0013 D-6, D-10)."""

from __future__ import annotations

import importlib
import json
import shutil
from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import robosearch.ltr.feature_logger as search_log
import robosearch.ltr.simulation as simulation
from robosearch.ltr._collect.frames import BuiltFrames, write_frames
from robosearch.ltr._export.lineage import read_lineage
from robosearch.ltr._labels.queries import LabeledQuery, QueryIntent
from robosearch.ltr._labels.tier1_splits import Split
from robosearch.ltr._nulls import DEFAULT_SPEC, NullSpec
from robosearch.ltr._promotion.errors import (
    LedgerUnreadableError,
    PromotionRefusedError,
    PromotionUsageError,
)
from robosearch.ltr._promotion.pointer import (
    Evidence,
    ModelBlock,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.resolve import resolve_serving
from robosearch.ltr.exporter import export_model_dir, load_manifest
from robosearch.ltr.feedback_log import FeedbackLogSink
from robosearch.ltr.labeler import (
    Qrels,
    Tier3Config,
    Tier3Inputs,
    load_tier3_config,
    write_tier1_qrels,
)
from robosearch.ltr.retrain import (
    GAIN_NOTE,
    RetrainRequest,
    retrain,
    shuffle_labels_within_query,
    tier1_source,
)
from robosearch.ltr.trainer import TrainingSet, find_runs, train_profile
from robosearch.schemas import FeedbackAction, FeedbackEvent
from robosearch.schemas.ltr import feature_names

from .test_promotion_support import ANOMALY, GateWorld, trainer_config
from .test_tier3_support import CORPUS as FEEDBACK_CORPUS
from .test_tier3_support import CUTOFF, click_world, episode_in, event

pytestmark = pytest.mark.unit

pq: Any = importlib.import_module("pyarrow.parquet")  # pyarrow ships no type info
NAMES = feature_names()
PLANTED = NAMES.index("cos_text_caption")
FRAMES = "frames-v1"
QUERIES: tuple[tuple[Split, int], ...] = (("train", 30), ("val", 12), ("test", 6))


def _tier3(min_queries: int = 50) -> Tier3Config:
    raw = load_tier3_config().model_dump(mode="json")
    raw["min_queries"] = min_queries
    return Tier3Config.model_validate(raw)


@dataclass
class Corpus:
    """Tier 1 frames + qrels + evidence report on disk and a feedback log with its search log."""

    world: GateWorld
    frames: TrainingSet
    queries: tuple[LabeledQuery, ...]
    inputs: Tier3Inputs


def _tier1(world: GateWorld) -> tuple[TrainingSet, tuple[LabeledQuery, ...]]:
    rng = np.random.default_rng(11)
    cols: dict[str, list[Any]] = {k: [] for k in ("x", "y", "q", "e", "s", "seed", "pre")}
    queries: list[LabeledQuery] = []
    used = {"train": 100, "val": 0, "test": 0}
    for split, count in QUERIES:
        for i in range(count):
            seed_episode = episode_in(split, used[split])
            query = LabeledQuery.build(
                profile=ANOMALY,
                kind="text",
                intent=QueryIntent(failure_mode="drop"),
                seed_episode_id=seed_episode,
                seed_segment_id=f"{seed_episode}:sliding_2s:0000",
                split=split,
                fold={"train": 0, "val": 3, "test": 4}[split],
                ordinal=i,
                lang="en",
                text=f"{split} tier one query {i}",
            )
            queries.append(query)
            grades = rng.choice(5, size=10, p=(0.4, 0.2, 0.15, 0.15, 0.1))
            x = rng.normal(size=(10, len(NAMES)))
            x[:, PLANTED] = grades / 4 + 0.1 * rng.normal(size=10)
            cols["x"].append(x)
            for c in range(10):
                cols["y"].append(int(grades[c]))
                cols["q"].append(query.query_id)
                cols["e"].append(episode_in(split, used[split] + 1 + c))
                cols["s"].append(split)
                cols["seed"].append(seed_episode)
                cols["pre"].append(c + 1)
            used[split] += 11
    ts = TrainingSet(
        X=np.vstack(cols["x"]),
        y=np.asarray(cols["y"], np.int64),
        query_ids=np.asarray(cols["q"], np.str_),
        episode_ids=np.asarray(cols["e"], np.str_),
        splits=np.asarray(cols["s"], np.str_),
        seed_episode_ids=np.asarray(cols["seed"], np.str_),
        rank_pre=np.asarray(cols["pre"], np.int64),
    )
    return ts, tuple(sorted(queries, key=lambda q: q.query_id))


def _write_tier1(world: GateWorld, ts: TrainingSet, queries: tuple[LabeledQuery, ...]) -> None:
    empty = np.asarray([], dtype="<U64")
    qrels = Qrels(
        corpus="bench-medium",
        fingerprint="f" * 64,
        seed=42,
        config_sha256="c" * 64,
        n_folds=5,
        fold_seed=0,
        pool_scope="split",
        exclude_seed_episode=True,
        n_episodes=1,
        n_segments=1,
        episodes_per_split={},
        queries=queries,
        query_ids=empty,
        segment_ids=empty,
        episode_ids=empty,
        grades=np.asarray([], dtype=np.int8),
        stats={},
    )
    labels = world.settings.labels_dir
    location = Path(write_tier1_qrels(qrels, str(labels / "tier1"), version="qrels-v1"))
    import hashlib

    manifest_sha = hashlib.sha256((location / "manifest.json").read_bytes()).hexdigest()
    write_frames(
        labels / "frames",
        "bench-medium",
        FRAMES,
        BuiltFrames(sets={ANOMALY: ts}, stats={}, joined={}),
        {"qrels": {"version": "qrels-v1", "manifest_sha256": manifest_sha}},
    )


def _write_evidence(world: GateWorld, ts: TrainingSet) -> None:
    path = world.data / "reports" / "p3-eval" / world.ship.evidence_run / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {"dataset_fingerprint": ts.fingerprint(), "leak_check": {"frames": FRAMES}}
    path.write_text(json.dumps({"inputs": {"models": {ANOMALY.value: info}}}))


def _write_feedback(world: GateWorld, inputs: Tier3Inputs) -> None:
    sink = FeedbackLogSink(world.settings.feedback_logs_dir)
    try:
        for impression in inputs.impressions:
            assert sink.record_impression(impression)
        events = list(inputs.events)
        for lo in range(0, len(events), 100):
            sink.record_events(events[lo : lo + 100])
    finally:
        sink.close()


def _fake_search_log(monkeypatch: pytest.MonkeyPatch, inputs: Tier3Inputs) -> None:
    def records(root: object, *, query_ids: Collection[str], **kw: object) -> list[Any]:
        return [r for r in inputs.queries if r.query_id in query_ids]

    def frames(root: object, *, query_ids: Collection[str], **kw: object) -> Any:
        return iter([f for f in inputs.frames if f.query_id in query_ids])

    monkeypatch.setattr(search_log, "read_query_log", records)
    monkeypatch.setattr(search_log, "iter_training_frames", frames)


def make_corpus(world: GateWorld, monkeypatch: pytest.MonkeyPatch, n: int = 120) -> Corpus:
    ts, queries = _tier1(world)
    _write_tier1(world, ts, queries)
    _write_evidence(world, ts)
    inputs, _ = click_world(n, seed=3)
    _write_feedback(world, inputs)
    _fake_search_log(monkeypatch, inputs)
    # the catalog knows every training episode (the gate checks the lineage against it)
    base = [f"01JDK3M9Q2R7T5V8X1ZB4C{i:04d}" for i in range(500)]
    assert ts.seed_episode_ids is not None
    seen = {*ts.episode_ids.tolist(), *ts.seed_episode_ids.tolist()}
    seen |= {i.episode_id for r in inputs.impressions for i in r.items}
    world.sources.corpora["bench-medium"] = sorted({*base, *seen})
    world.sources.corpora[FEEDBACK_CORPUS] = []
    return Corpus(world, ts, queries, inputs)


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _request(**over: Any) -> RetrainRequest:
    fields: dict[str, Any] = {
        "profile": ANOMALY,
        "cutoff": CUTOFF,
        "training_corpus": FEEDBACK_CORPUS,
        "real_traffic": True,
    }
    fields.update(over)
    return RetrainRequest(**fields)


def _fake_sessions(monkeypatch: pytest.MonkeyPatch, seeds: dict[str, str]) -> None:
    """Session run directories whose seeds are ``seeds`` (read at call time) and whose manifest
    sha256 is ``"a" * 64``."""

    class _Manifest:
        sha256 = "a" * 64

    def load(dirs: list[Path]) -> dict[str, str]:
        return dict(seeds)

    def manifest(directory: Path) -> _Manifest:
        return _Manifest()

    monkeypatch.setattr(simulation, "load_seed_episode_ids", load)
    monkeypatch.setattr(simulation, "load_session_manifest", manifest)


def _record_events(world: GateWorld, events: list[FeedbackEvent]) -> None:
    sink = FeedbackLogSink(world.settings.feedback_logs_dir)
    try:
        outcomes = sink.record_events(events)
    finally:
        sink.close()
    assert [o.status.value for o in outcomes] == ["accepted"] * len(events)


def _retrain(world: GateWorld, request: RetrainRequest, **kw: Any) -> Any:
    kw.setdefault("tier3_config", _tier3())
    kw.setdefault("log_mlflow", False)
    kw.setdefault("no_null_ensemble", True)  # the ensemble has its own tests (test_retrain_options)
    return retrain(
        world.settings,
        request,
        trainer_config=trainer_config(),
        ship=world.ship,
        promotion_config=world.config,
        **kw,
    )


# ------------------------------------------------------------------------------- candidate
def test_a_candidate_is_written_to_the_candidate_roots_only_with_its_lineage(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = make_corpus(world, monkeypatch)
    result = _retrain(world, _request(), log_mlflow=True)
    assert result.status == "ok" and result.candidate is not None
    assert result.negative_control is None
    ref = result.candidate
    directory = world.paths.candidates / ANOMALY.value / ref.version
    assert directory.is_dir() and not any(world.paths.models.rglob("manifest.json"))
    assert not any(world.paths.masked.rglob("manifest.json"))
    manifest = load_manifest(directory)
    twin = world.paths.candidates_masked / ANOMALY.value / str(ref.masked_version)
    assert load_manifest(twin).mask and not manifest.mask
    assert load_manifest(twin).dataset_fingerprint == manifest.dataset_fingerprint
    lineage = read_lineage(directory)
    assert lineage is not None
    assert (lineage.variant, lineage.model_sha256, lineage.masked_model_sha256) == (
        "full",
        manifest.model_sha256,
        ref.masked_model_sha256,
    )
    assert lineage.dataset_fingerprint == manifest.dataset_fingerprint
    assert lineage.training_corpora == ("bench-medium", FEEDBACK_CORPUS)
    keep = corpus.frames.splits != "test"
    assert corpus.frames.seed_episode_ids is not None
    wanted = set(corpus.frames.episode_ids[keep].tolist())
    wanted |= set(corpus.frames.seed_episode_ids[keep].tolist())
    assert wanted <= set(lineage.episode_ids)
    test_only = set(corpus.frames.episode_ids[~keep].tolist())
    assert not test_only & set(lineage.episode_ids)  # no test row is trained on
    expected = {q.query_hash for q in corpus.queries if q.split != "test"}
    assert expected <= set(lineage.query_hashes)
    assert not {q.query_hash for q in corpus.queries if q.split == "test"} & set(
        lineage.query_hashes
    )
    assert len(lineage.query_hashes) > len(expected)  # the feedback queries too
    assert (lineage.tier1.frames_version, lineage.tier1.n_train_queries) == (FRAMES, 30)
    t3 = lineage.tier3
    assert (t3.scheme, t3.eta, t3.eta_source, t3.floor) == ("S2", 1.0, "assumed", 0.1)
    assert t3.alpha in (0.1, 0.3, 1.0) and set(t3.val_scores) == {"0.1", "0.3", "1.0"}
    assert t3.n_queries >= 50 and t3.cutoff.startswith("2026-12-01")
    assert t3.exclusions["queries_without_pair"] >= 0 and t3.eta_report_sha256 is None
    assert {"ltr/trainer.yaml", "ltr/tier3.yaml", "search/dtw.yaml"} <= set(lineage.config_sha256s)
    named = t3.training_rows  # the rows of the D-10 item 1 parity check
    assert named is not None and len(named.segment_ids) == t3.n_queries
    assert sum(len(s) for s in named.segment_ids.values()) == t3.n_rows
    shown = {(r.query_id, i.segment_id) for r in corpus.inputs.impressions for i in r.items}
    assert {(q, s) for q, segments in named.segment_ids.items() for s in segments} <= shown
    text = (directory / "lineage.json").read_text()
    assert str(world.data) not in text and "file:" not in text
    masked_lineage = read_lineage(twin)
    assert masked_lineage is not None and masked_lineage.variant == "masked"
    # MLflow: candidate stage and the model hash
    runs = find_runs(trainer_config(), ANOMALY, tracking_uri=world.settings.mlflow_dir.as_uri())
    tags = {r.tags["robosearch.model_sha256"]: r.tags for r in runs}
    assert tags[manifest.model_sha256]["robosearch.stage"] == "candidate"
    assert len(runs) == 2 and len(ref.mlflow) == 2
    report = json.loads(result.report_path.read_text())
    assert report["label_gain_note"] == GAIN_NOTE and GAIN_NOTE in result.lines()
    assert report["tier1"]["incumbent"] == "rrf"
    assert str(world.data) not in result.report_path.read_text()


def test_the_mlflow_run_of_a_candidate_can_be_found_and_tagged(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.ltr._training.tracking import tag_run_of_model

    make_corpus(world, monkeypatch)
    result = _retrain(world, _request(), log_mlflow=True)
    ref = result.candidate
    uri = world.settings.mlflow_dir.as_uri()
    cfg = trainer_config()
    tags = {"robosearch.stage": "demoted"}
    status = tag_run_of_model(
        cfg, ANOMALY, model_sha256=ref.model_sha256, dataset_fingerprint=None, tags=tags,
        tracking_uri=uri,
    )  # fmt: skip
    assert status.startswith("tagged:")
    tagged = {r.run_id: r.tags for r in find_runs(cfg, ANOMALY, tracking_uri=uri)}
    assert tagged[status.split(":", 1)[1]]["robosearch.stage"] == "demoted"
    missing = tag_run_of_model(
        cfg, ANOMALY, model_sha256="0" * 64, dataset_fingerprint="abc", tags=tags,
        tracking_uri=uri,
    )  # fmt: skip
    assert missing == "not_found"
    # by dataset fingerprint and an empty mask: exactly the full run
    fallback = tag_run_of_model(
        cfg, ANOMALY, model_sha256="0" * 64, dataset_fingerprint=ref.dataset_fingerprint,
        tags=tags, tracking_uri=uri,
    )  # fmt: skip
    assert fallback == status
    _retrain(world, _request(), log_mlflow=True)  # the same model again: two runs
    again = tag_run_of_model(
        cfg, ANOMALY, model_sha256=ref.model_sha256, dataset_fingerprint=None, tags=tags,
        tracking_uri=uri,
    )  # fmt: skip
    assert again == "ambiguous"


def test_too_little_feedback_gives_no_candidate(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_corpus(world, monkeypatch, n=20)
    result = _retrain(world, _request(), tier3_config=_tier3(200))
    assert (result.status, result.candidate) == ("insufficient_feedback", None)
    assert not world.paths.candidates.exists() or not any(world.paths.candidates.rglob("*.json"))
    assert json.loads(result.report_path.read_text())["tier3"]["min_queries"] == 200


def test_events_after_the_cutoff_are_ignored(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = make_corpus(world, monkeypatch)
    early = min(e.received_at for e in corpus.inputs.events)
    result = _retrain(world, _request(cutoff=early), tier3_config=_tier3(200))
    assert result.status == "insufficient_feedback"
    assert result.report["log_stats"]["events_after_cutoff"] > 0


# -------------------------------------------------------------------- gate sets, sessions
def test_nothing_of_a_registered_gate_set_is_trained_on(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = make_corpus(world, monkeypatch)
    first = _retrain(world, _request())
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / first.candidate.version)
    assert lineage is not None
    feedback_episode = corpus.inputs.impressions[0].items[0].episode_id
    assert feedback_episode in lineage.episode_ids
    # a gate set that holds that feedback episode (but no Tier 1 episode)
    world.sources.corpora["bench-medium"] = [
        e for e in world.sources.corpora["bench-medium"] if e != feedback_episode
    ]
    world.sources.corpora["gate-1"] = [
        feedback_episode,
        *[f"01JDK3M9Q2R7T5V8X1ZB4C{i:04d}" for i in range(1000, 1399)],
    ]
    world.register(1)
    second = _retrain(world, _request())
    after = read_lineage(world.paths.candidates / ANOMALY.value / second.candidate.version)
    assert after is not None and feedback_episode not in after.episode_ids
    exclusions = after.tier3.exclusions
    assert exclusions["items_gate_episode"] > 0
    assert second.report["gate_sets_excluded"] == {"corpora": ["gate-1"], "n_episodes": 400}
    with pytest.raises(PromotionRefusedError, match="gate corpus"):
        _retrain(world, _request(training_corpus="gate-1"))
    world.paths.ledger.write_bytes(b"junk\n")
    with pytest.raises(LedgerUnreadableError):
        _retrain(world, _request())


def test_simulated_queries_need_their_session_runs(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    corpus = make_corpus(world, monkeypatch)
    with pytest.raises(PromotionUsageError, match="session"):
        _retrain(world, _request(real_traffic=False))
    ids = [r.query_id for r in corpus.inputs.impressions]
    held_out = episode_in("test", 150)  # in no Tier 1 row
    seeds = {q: episode_in("train", 40) for q in ids}
    seeds[ids[0]] = held_out
    _fake_sessions(monkeypatch, seeds)
    request = _request(real_traffic=False, session_dirs=(tmp_path / "run-1",))
    result = _retrain(world, request)
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / result.candidate.version)
    assert lineage is not None
    assert lineage.tier3.session_manifest_sha256s == ("a" * 64,)
    assert held_out not in lineage.episode_ids  # the query of a held-out seed is left out
    assert lineage.tier3.exclusions["queries_heldout_seed"] == 1
    assert lineage.tier3.exclusions["impressions_unknown_session"] == 0
    assert episode_in("train", 40) in lineage.episode_ids
    # an unlisted query WITHOUT any event (every item grade 0) is left out and counted
    answered = {e.query_id for e in corpus.inputs.events}
    silent = [q for q in ids[1:] if q not in answered]
    for query_id in silent[:2]:
        seeds.pop(query_id)
    result = _retrain(world, request)
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / result.candidate.version)
    assert lineage is not None and len(silent) >= 2
    assert lineage.tier3.exclusions["impressions_unknown_session"] == 2
    assert result.report["tier3"]["exclusions"] == lineage.tier3.exclusions
    assert lineage.tier3.training_rows is not None
    assert not set(silent[:2]) & set(lineage.tier3.training_rows.segment_ids)
    # one WITH an event would be trained on with an unknown seed episode: refused
    seeds.pop(next(q for q in ids[1:] if q in answered))
    with pytest.raises(PromotionRefusedError, match=r"1 impression.*none of the given session"):
        _retrain(world, request)


def test_an_event_after_the_cutoff_does_not_make_an_unknown_query_a_refusal(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    corpus = make_corpus(world, monkeypatch)
    ids = [r.query_id for r in corpus.inputs.impressions]
    answered = {e.query_id for e in corpus.inputs.events}
    unknown = next(r for r in corpus.inputs.impressions if r.query_id not in answered)
    seeds = {q: episode_in("train", 40) for q in ids if q != unknown.query_id}
    _fake_sessions(monkeypatch, seeds)
    _record_events(
        world,
        [event(unknown.query_id, unknown.items[0].segment_id, FeedbackAction.bookmark,
               at=CUTOFF + timedelta(hours=1))],
    )  # fmt: skip
    request = _request(real_traffic=False, session_dirs=(tmp_path / "run-1",))
    result = _retrain(world, request)
    exclusions = result.report["tier3"]["exclusions"]
    assert (exclusions["impressions_unknown_session"], exclusions["events_after_cutoff"]) == (1, 1)
    # inside the cutoff the same event refuses the build
    with pytest.raises(PromotionRefusedError, match="none of the given session runs"):
        _retrain(world, _request(**{**asdict(request), "cutoff": CUTOFF + timedelta(hours=2)}))


def test_the_lineage_counts_what_the_log_readers_removed(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = make_corpus(world, monkeypatch)
    clean = _retrain(world, _request()).report["tier3"]["exclusions"]
    removed = (
        "impressions_after_cutoff",
        "impressions_duplicate",
        "events_after_cutoff",
        "events_duplicate",
    )
    assert [clean[name] for name in removed] == [0, 0, 0, 0]
    late = CUTOFF + timedelta(hours=1)
    first = corpus.inputs.impressions[0]
    root = world.settings.feedback_logs_dir
    originals = sorted(root.glob("events/*/*.parquet"))
    copied = originals[0]  # the same rows once more: duplicates
    shutil.copy(copied, copied.with_name(f"part-999999-{'f' * 32}.parquet"))
    sink = FeedbackLogSink(root)
    try:
        # a second row of a recorded query, and a query that only exists after the cutoff
        again = first.model_copy(update={"timestamp": first.timestamp + timedelta(seconds=1)})
        assert sink.record_impression(again)
        assert sink.record_impression(
            first.model_copy(update={"query_id": "late-query", "timestamp": late})
        )
    finally:
        sink.close()
    _record_events(
        world,
        [event(first.query_id, first.items[0].segment_id, FeedbackAction.export, at=late)],
    )
    result = _retrain(world, _request())
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / result.candidate.version)
    assert lineage is not None
    n_copied = pq.read_table(copied).num_rows
    got = {name: lineage.tier3.exclusions[name] for name in removed}
    assert got == {
        "impressions_after_cutoff": 1,
        "impressions_duplicate": 1,
        "events_after_cutoff": 1,
        "events_duplicate": n_copied,
    }
    assert result.report["tier3"]["exclusions"] == lineage.tier3.exclusions
    assert result.report["log_stats"]["event_duplicates"] == n_copied


def test_a_fitted_eta_report_is_used_and_recorded(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from robosearch.ltr.labeler import Propensity

    corpus = make_corpus(world, monkeypatch)
    _fake_sessions(
        monkeypatch, {r.query_id: episode_in("train", 40) for r in corpus.inputs.impressions}
    )

    class _Report:
        corpus = FEEDBACK_CORPUS
        sha256 = "e" * 64
        manifest_sha256 = "a" * 64  # the manifest of the faked session run

    def read(path: Path) -> _Report:
        return _Report()

    def fitted(path: Path) -> Propensity:
        return Propensity(0.8, "fitted")

    monkeypatch.setattr(simulation, "read_eta_report", read)
    monkeypatch.setattr(simulation, "propensity_from_eta_report", fitted)
    request = _request(session_dirs=(tmp_path / "run-1",), eta_report=tmp_path / "eta.json")
    result = _retrain(world, request)
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / result.candidate.version)
    assert lineage is not None
    assert (lineage.tier3.eta, lineage.tier3.eta_source, lineage.tier3.eta_report_sha256) == (
        0.8,
        "fitted",
        "e" * 64,
    )
    # without a session run no report belongs to one, also for real traffic
    with pytest.raises(PromotionRefusedError, match="eta report belongs to none"):
        _retrain(world, _request(eta_report=tmp_path / "eta.json"))
    _Report.manifest_sha256 = "b" * 64  # fitted on another run (or before its last session)
    with pytest.raises(PromotionRefusedError, match="eta report belongs to none"):
        _retrain(world, request)
    _Report.corpus = "another"
    with pytest.raises(PromotionRefusedError, match="fitted on corpus"):
        _retrain(world, request)


def test_the_negative_control_shuffles_labels_inside_each_query_only() -> None:
    from .test_trainer_support import make_training_set

    ts = make_training_set(queries={"train": 20, "val": 5})
    shuffled = shuffle_labels_within_query(ts, 7)
    again = shuffle_labels_within_query(ts, 7)
    np.testing.assert_array_equal(shuffled.y, again.y)
    assert not np.array_equal(shuffled.y, ts.y)
    assert not np.array_equal(shuffle_labels_within_query(ts, 8).y, shuffled.y)
    np.testing.assert_array_equal(shuffled.X, ts.X)
    for query, labels in ts.by_query(ts.y).items():
        assert sorted(labels) == sorted(shuffled.by_query(shuffled.y)[query])


# ------------------------------------------------------------------------------ incumbent
def test_the_tier1_frames_follow_the_incumbent(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = make_corpus(world, monkeypatch)
    source = tier1_source(world.settings, ANOMALY, world.ship)
    assert (source.version, source.incumbent) == (FRAMES, "rrf")
    # a bootstrap incumbent: the frames with its dataset fingerprint
    model = train_profile(corpus.frames, ANOMALY, trainer_config())
    manifest = export_model_dir(model, root=world.paths.models)
    block = ModelBlock(
        manifest.version,
        manifest.model_sha256,
        manifest.manifest_sha256,
        None,
        Evidence(
            kind="adr-0012-evidence",
            run_id=world.ship.evidence_run,
            report_sha256="b" * 64,
            eval_set_id=None,
            look_no=None,
            fresh=False,
            rrf_verdict="PASS",
        ),
    )
    with promotion_lock(world.paths, timeout_sec=1) as lock:
        write_pointer(lock, build_pointer(ANOMALY, "bootstrap", served=block), expected_digest=None)
    source = tier1_source(world.settings, ANOMALY, world.ship)
    assert (source.version, source.incumbent) == (FRAMES, f"model {manifest.version}")
    world.paths.pointer(ANOMALY).write_bytes(b"junk")
    with pytest.raises(PromotionRefusedError, match="invalid"):
        tier1_source(world.settings, ANOMALY, world.ship)
    assert read_pointer(world.paths.models, ANOMALY).status == "invalid"


# ------------------------------------------------------------------------------ the chain
def test_demotion_then_retrain_then_promotion_and_a_refused_negative_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ADR-0019 D-3: the gate rejects a candidate without a verified null ensemble, so this chain
    # retrains WITH a real label-shuffled ensemble (built and published by ``retrain`` itself) and
    # the gate verifies it. ``retrain`` builds the sizes of the promotion config it is given, here
    # the world's (3 per family, like every other planted candidate). Not the committed 99: on the
    # planted gate pools the near-noiseless ``cos_text_caption`` column saturates MRR at 1.0 for
    # any model with one positive split on it, so 4 of 99 real label-shuffled members tie the
    # candidate's MRR of 1.0 and the strict rank test cannot pass (a property of the planted
    # evaluator, not of retrain). The negative control needs none.
    world = GateWorld(tmp_path)
    spec = NullSpec(n_shuffled=world.n_null, n_random=world.n_null)
    assert spec.shuffled_seeds[0] == DEFAULT_SPEC.shuffled_seed_base  # only the count differs
    world.bootstrap("bad")
    corpus = make_corpus(world, monkeypatch)
    assert world.promote(world.candidate("noise"), world.register(1)).exit_code == 3
    result = _retrain(world, _request(negative_control=True), no_null_ensemble=False)
    assert result.status == "ok", result.report
    assert result.report["null_ensemble"]["n_shuffled"] == spec.n_shuffled
    candidate, control = result.candidate, result.negative_control
    assert candidate is not None and control is not None
    assert result.report["tier1"]["incumbent"] == "rrf"  # a demoted profile
    assert control.model_sha256 != candidate.model_sha256
    marked = read_lineage(world.paths.candidates / ANOMALY.value / control.version)
    plain = read_lineage(world.paths.candidates / ANOMALY.value / candidate.version)
    assert marked is not None and plain is not None
    assert marked.negative_control is not None and plain.negative_control is None
    assert marked.negative_control.shuffle_seed == world.config.negative_control.shuffle_seed
    assert marked.episode_ids == plain.episode_ids  # the same data
    assert corpus.inputs.impressions
    assert plain.null_ensemble_sha256 is not None and candidate.null_ensemble_sha256 is not None
    assert marked.null_ensemble_sha256 is None  # the negative control has no ensemble

    fresh = world.register(2)
    out = world.promote(candidate.version, fresh)
    assert (out.candidate_decision, out.action, out.exit_code) == ("promote", "promotion", 0), (
        out.reasons
    )
    z_names = {"Z.shuffled.ndcg@10", "Z.shuffled.mrr", "Z.random.ndcg@10", "Z.random.mrr"}
    assert z_names <= {cid for cid, ok, _ in out.conditions if ok}  # Z ran on the real ensemble
    served = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY].served
    assert served.version == candidate.version and served.model is not None
    before = world.pointer_bytes()
    refused = world.promote(control.version, fresh, negative=True)
    assert (refused.kind, refused.satisfies_promote_rule) == ("negative_control", False), (
        refused.reasons
    )
    assert not {cid for cid, _, _ in refused.conditions} & z_names  # judged without Z
    assert world.pointer_bytes() == before
    # the next retrain mixes the frames recorded in the promoted model's lineage
    source = tier1_source(world.settings, ANOMALY, world.ship)
    assert source.incumbent == f"model {candidate.version}" and "lineage" in source.reason
    assert source.manifest_sha256 == plain.tier1.frames_manifest_sha256
    manifest = world.settings.labels_dir / "frames" / "bench-medium" / FRAMES / "manifest.json"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(PromotionRefusedError, match="differs from the one"):
        _retrain(world, _request())
