"""``retrain`` options of ADR-0019 D-2, D-3, D-7, D-8: scope refusal, the null ensemble, a scratch
trainer config with a training exclusion, an explicit Tier 1 frames version, the ``description``
leave-out and the ``only_sessions`` mode (synthetic data only)."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robosearch.ltr._export.lineage import read_lineage
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._nulls import (
    NULL_CANDIDATES_DIR,
    NULLS_FILE,
    NullSpec,
    verify_null_ensemble,
)
from robosearch.ltr._promotion.errors import PromotionRefusedError, PromotionUsageError
from robosearch.ltr._promotion.nullz import null_spec_of
from robosearch.ltr.exporter import load_manifest
from robosearch.ltr.retrain import RetrainRequest, retrain
from robosearch.ltr.trainer import TrainingSet
from robosearch.schemas import RRF_ONLY_PROFILES

from .test_promotion_support import ANOMALY, MINING, GateWorld, trainer_config
from .test_retrain import (
    FEEDBACK_CORPUS,
    FRAMES,
    Corpus,
    _fake_search_log,  # pyright: ignore[reportPrivateUsage]
    _fake_sessions,  # pyright: ignore[reportPrivateUsage]
    _request,  # pyright: ignore[reportPrivateUsage]
    _tier1,  # pyright: ignore[reportPrivateUsage]
    _tier3,  # pyright: ignore[reportPrivateUsage]
    _write_evidence,  # pyright: ignore[reportPrivateUsage]
    _write_feedback,  # pyright: ignore[reportPrivateUsage]
    _write_tier1,  # pyright: ignore[reportPrivateUsage]
    make_corpus,
)
from .test_tier3_support import click_world, episode_in

pytestmark = pytest.mark.unit

R1 = ("has_robot_emb", "has_video_emb")


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _run(world: GateWorld, request: RetrainRequest, **kw: Any) -> Any:
    kw.setdefault("tier3_config", _tier3())
    kw.setdefault("log_mlflow", False)
    kw.setdefault("no_null_ensemble", True)
    if "trainer_config_path" not in kw:
        kw.setdefault("trainer_config", trainer_config())
    return retrain(world.settings, request, ship=world.ship, promotion_config=world.config, **kw)


def _tree(world: GateWorld) -> list[str]:
    return sorted(str(p.relative_to(world.data)) for p in world.data.rglob("*"))


def _null_root(world: GateWorld) -> Path:
    return world.data / NULL_CANDIDATES_DIR


# ------------------------------------------------------------------------------- scope (D-2)
def test_an_rrf_only_profile_is_refused_and_nothing_is_written(world: GateWorld) -> None:
    assert MINING in RRF_ONLY_PROFILES
    before = _tree(world)
    with pytest.raises(PromotionUsageError, match="RRF"):
        _run(world, RetrainRequest(profile=MINING, real_traffic=True))
    with pytest.raises(PromotionUsageError, match="RRF"):
        _run(world, _request(profile=MINING), no_null_ensemble=False, log_mlflow=True)
    assert _tree(world) == before
    assert not world.paths.ledger.exists() and not _null_root(world).exists()
    assert not (world.data / "reports" / "p4-retrain").exists()


def test_the_scope_is_a_parameter_that_defaults_to_the_constant(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert inspect.signature(retrain).parameters["rrf_only_profiles"].default is RRF_ONLY_PROFILES
    before = _tree(world)
    only_anomaly = frozenset({ANOMALY})
    with pytest.raises(PromotionUsageError, match="RRF"):
        _run(world, _request(), rrf_only_profiles=only_anomaly)
    assert _tree(world) == before
    # with an empty set the scope check passes (the run then stops on the missing inputs)
    with pytest.raises(PromotionRefusedError):
        _run(
            world, RetrainRequest(profile=MINING, real_traffic=True), rrf_only_profiles=frozenset()
        )


# ------------------------------------------------------------------------ null ensemble (D-3)
def test_a_candidate_gets_a_verified_null_ensemble_before_it_is_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = GateWorld(tmp_path, n_null=99)  # the committed sizes: 99 per family
    assert null_spec_of(world.config.null_models) == NullSpec()
    make_corpus(world, monkeypatch)
    result = _run(world, _request(negative_control=True), no_null_ensemble=False)
    assert result.status == "ok", result.report
    ref, control = result.candidate, result.negative_control
    assert ref is not None and control is not None
    directory = world.paths.candidates / ANOMALY.value / ref.version
    lineage = read_lineage(directory)
    assert lineage is not None and lineage.null_ensemble_sha256 is not None
    nulls_dir = _null_root(world) / ANOMALY.value / ref.version
    raw = (nulls_dir / NULLS_FILE).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest() == lineage.null_ensemble_sha256 == ref.null_ensemble_sha256
    )
    manifest = load_manifest(directory)
    ok = verify_null_ensemble(
        nulls_dir,
        profile=ANOMALY,
        candidate_model_sha256=manifest.model_sha256,
        candidate_dataset_fingerprint=manifest.dataset_fingerprint,
        trainer_config_sha256=manifest.trainer_config_sha256,
        feature_mask=manifest.mask,
        null_ensemble_sha256=lineage.null_ensemble_sha256,
        candidate_version=ref.version,
    )
    assert len(ok.shuffled_dirs) == 99 and ok.spec == NullSpec()
    assert TrainingSet.load(nulls_dir / "training_set.parquet").fingerprint() == (
        manifest.dataset_fingerprint
    )
    # the twin and the negative control carry no ensemble of their own
    twin = world.paths.candidates_masked / ANOMALY.value / str(ref.masked_version)
    twin_lineage = read_lineage(twin)
    assert twin_lineage is not None and twin_lineage.null_ensemble_sha256 is None
    control_lineage = read_lineage(world.paths.candidates / ANOMALY.value / control.version)
    assert control_lineage is not None and control_lineage.null_ensemble_sha256 is None
    assert not (_null_root(world) / ANOMALY.value / control.version).exists()
    assert result.report["candidate"]["null_ensemble_sha256"] == lineage.null_ensemble_sha256
    assert result.report["null_ensemble"]["n_shuffled"] == 99


def test_the_null_ensemble_is_built_with_the_sizes_of_the_promotion_config(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``retrain`` builds ``null_spec_of(<promotion config>.null_models)``, not a constant: a
    stricter ``promotion.yaml`` (more members) gets the ensemble the gate will verify against."""
    spec = null_spec_of(world.config.null_models)
    assert (spec.n_shuffled, spec.n_random) == (3, 3) and spec != NullSpec()
    make_corpus(world, monkeypatch)
    result = _run(world, _request(), no_null_ensemble=False)
    assert result.status == "ok", result.report
    ref = result.candidate
    assert ref is not None
    section = result.report["null_ensemble"]
    assert (section["n_shuffled"], section["n_random"]) == (3, 3)
    directory = world.paths.candidates / ANOMALY.value / ref.version
    manifest = load_manifest(directory)
    lineage = read_lineage(directory)
    assert lineage is not None and lineage.null_ensemble_sha256 is not None
    ok = verify_null_ensemble(
        _null_root(world) / ANOMALY.value / ref.version,
        profile=ANOMALY,
        candidate_model_sha256=manifest.model_sha256,
        candidate_dataset_fingerprint=manifest.dataset_fingerprint,
        trainer_config_sha256=manifest.trainer_config_sha256,
        feature_mask=manifest.mask,
        null_ensemble_sha256=lineage.null_ensemble_sha256,
        candidate_version=ref.version,
        spec=spec,
    )
    assert len(ok.shuffled_dirs) == 3


def test_the_scope_reaches_the_tier1_source_of_the_incumbent(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller's ``rrf_only_profiles`` is the scope ``tier1_source`` resolves the incumbent
    with (not the library default)."""
    from robosearch.ltr import retrain as module

    seen: list[object] = []

    class Stop(Exception):
        pass

    def spy(*args: object, **kwargs: object) -> Any:
        seen.append(kwargs.get("rrf_only"))
        raise Stop

    monkeypatch.setattr(module, "tier1_source", spy)
    only: frozenset[Any] = frozenset()
    with pytest.raises(Stop):
        _run(world, RetrainRequest(profile=MINING, real_traffic=True), rrf_only_profiles=only)
    assert seen == [only]
    anomaly_only = frozenset({MINING})
    with pytest.raises(Stop):
        _run(world, _request(), rrf_only_profiles=anomaly_only)
    assert seen[-1] == anomaly_only


def test_no_null_ensemble_skips_it_and_leaves_old_lineage_bytes(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_corpus(world, monkeypatch)
    result = _run(world, _request())  # the helper sets no_null_ensemble=True
    directory = world.paths.candidates / ANOMALY.value / result.candidate.version
    lineage = read_lineage(directory)
    assert lineage is not None and lineage.null_ensemble_sha256 is None
    assert not _null_root(world).exists()
    body = json.loads((directory / "lineage.json").read_text())
    assert "null_ensemble_sha256" not in body and "training_exclusion" not in body
    assert result.report["null_ensemble"] is None
    assert result.candidate.null_ensemble_sha256 is None


def test_a_failing_ensemble_build_leaves_no_candidate_at_all(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import robosearch.ltr.retrain as module

    make_corpus(world, monkeypatch)

    def boom(*a: object, **k: object) -> object:
        raise RuntimeError("training failed")

    monkeypatch.setattr(module, "build_null_ensemble", boom)
    with pytest.raises(RuntimeError, match="training failed"):
        _run(world, _request(), no_null_ensemble=False)
    assert not any(world.paths.candidates.rglob("manifest.json"))
    assert not any(world.paths.candidates_masked.rglob("manifest.json"))
    assert not _null_root(world).exists()


def test_a_failing_publication_removes_the_ensemble_and_hides_the_candidate(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import robosearch.ltr.retrain as module

    make_corpus(world, monkeypatch)
    real = module.publish_null_ensemble

    def publish_then_fail(*a: object, **k: object) -> str:
        real(*a, **k)  # type: ignore[arg-type]
        raise OSError("disk full")

    monkeypatch.setattr(module, "publish_null_ensemble", publish_then_fail)
    with pytest.raises(OSError):
        _run(world, _request(), no_null_ensemble=False)
    assert not any(world.paths.candidates.rglob("manifest.json"))
    assert not list(_null_root(world).rglob("nulls.json"))


# ------------------------------------------------------- scratch config and exclusion (D-7)
def _scratch(tmp_path: Path, exclusion: tuple[str, ...]) -> Path:
    raw = trainer_config().model_dump(mode="json", exclude={"mlflow"})
    raw["feature_exclusions"] = {ANOMALY.value: list(exclusion)}
    path = tmp_path / "scratch-trainer.yaml"
    path.write_text(yaml.safe_dump(raw))  # pyright: ignore[reportUnknownMemberType]
    return path


def test_a_scratch_trainer_config_with_an_exclusion_reaches_every_model_and_the_lineage(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    make_corpus(world, monkeypatch)
    scratch = _scratch(tmp_path, R1)
    result = _run(
        world, _request(negative_control=True), trainer_config_path=scratch, no_null_ensemble=False
    )
    ref, control = result.candidate, result.negative_control
    assert ref is not None and control is not None
    full_dir = world.paths.candidates / ANOMALY.value / ref.version
    manifest = load_manifest(full_dir)
    assert manifest.mask == R1
    ablation = sorted(ablation_feature_mask(ANOMALY))
    twin_dir = world.paths.candidates_masked / ANOMALY.value / str(ref.masked_version)
    assert load_manifest(twin_dir).mask == tuple(sorted(set(R1) | set(ablation)))
    for directory in (full_dir, twin_dir, world.paths.candidates / ANOMALY.value / control.version):
        lineage = read_lineage(directory)
        assert lineage is not None and lineage.training_exclusion == R1
    control_manifest = load_manifest(world.paths.candidates / ANOMALY.value / control.version)
    assert control_manifest.mask == R1
    nulls = _null_root(world) / ANOMALY.value / ref.version
    assert json.loads((nulls / NULLS_FILE).read_text())["mask"] == list(R1)
    for member in sorted(nulls.glob("s-*"))[:3]:
        assert load_manifest(member).mask == R1
    section = result.report["trainer_config"]
    assert section["scratch"] is True and section["matches_committed"] is False
    assert result.report["training_exclusion"] == list(R1)


def test_a_scratch_path_and_a_config_object_together_are_a_usage_error(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    make_corpus(world, monkeypatch)
    with pytest.raises(PromotionUsageError, match="trainer"):
        _run(world, _request(), trainer_config=trainer_config(), trainer_config_path=tmp_path / "x")
    with pytest.raises(PromotionUsageError, match="trainer"):
        _run(world, _request(), trainer_config_path=tmp_path / "missing.yaml")
    bad = _scratch(tmp_path, ("not_a_feature",))
    with pytest.raises(PromotionUsageError, match="trainer"):
        _run(world, _request(), trainer_config_path=bad)
    assert not any(world.paths.candidates.rglob("manifest.json"))


# ------------------------------------------------------------------ Tier 1 frames (D-8)
def test_an_explicit_frames_version_is_used_instead_of_the_incumbents(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_corpus(world, monkeypatch)
    frames_root = world.settings.labels_dir / "frames" / "bench-medium"
    shutil.copytree(frames_root / FRAMES, frames_root / "frames-v2")
    result = _run(world, _request(frames_version="frames-v2"))
    assert result.report["tier1"]["frames_version"] == "frames-v2"
    assert result.report["tier1"]["incumbent"] == "explicit"
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / result.candidate.version)
    assert lineage is not None and lineage.tier1.frames_version == "frames-v2"
    plain = _run(world, _request())  # without it: the incumbent's (the evidence report's) version
    assert plain.report["tier1"]["frames_version"] == FRAMES


def test_a_missing_or_ambiguous_frames_version_is_refused_and_nothing_is_written(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_corpus(world, monkeypatch)
    before = _tree(world)
    with pytest.raises(PromotionRefusedError, match="frames version"):
        _run(world, _request(frames_version="frames-v9"))
    with pytest.raises(PromotionRefusedError, match="frames version"):
        _run(world, _request(frames_version=FRAMES, frames_corpus="no-such-corpus"))
    assert _tree(world) == before
    # two corpora holding the version: the corpus must be named
    other = world.settings.labels_dir / "frames" / "bench-other"
    shutil.copytree(world.settings.labels_dir / "frames" / "bench-medium", other)
    with pytest.raises(PromotionRefusedError, match="corpus"):
        _run(world, _request(frames_version=FRAMES))


# ------------------------------------------------------------- description leave-out (D-8)
def _corpus_with_descriptions(world: GateWorld, monkeypatch: pytest.MonkeyPatch) -> Corpus:
    ts, base = _tier1(world)
    mapping: dict[str, str] = {}
    queries: list[LabeledQuery] = []
    for q in base:
        new = LabeledQuery.build(
            profile=q.profile,
            kind="description" if q.ordinal % 3 == 0 else "text",
            intent=q.intent,
            seed_episode_id=q.seed_episode_id,
            seed_segment_id=q.seed_segment_id,
            split=q.split,
            fold=q.fold,
            ordinal=q.ordinal,
            lang=q.lang,
            text=q.text,
        )
        mapping[q.query_id] = new.query_id
        queries.append(new)
    assert ts.seed_episode_ids is not None
    ts = TrainingSet(
        X=ts.X,
        y=ts.y,
        query_ids=np.asarray([mapping[q] for q in ts.query_ids.tolist()], np.str_),
        episode_ids=ts.episode_ids,
        splits=ts.splits,
        seed_episode_ids=ts.seed_episode_ids,
        rank_pre=ts.rank_pre,
    )
    queries.sort(key=lambda q: q.query_id)
    _write_tier1(world, ts, tuple(queries))
    _write_evidence(world, ts)
    inputs, _ = click_world(120, seed=3)
    _write_feedback(world, inputs)
    _fake_search_log(monkeypatch, inputs)
    base_ids = [f"01JDK3M9Q2R7T5V8X1ZB4C{i:04d}" for i in range(500)]
    assert ts.seed_episode_ids is not None
    seen = {*ts.episode_ids.tolist(), *ts.seed_episode_ids.tolist()}
    seen |= {i.episode_id for r in inputs.impressions for i in r.items}
    world.sources.corpora["bench-medium"] = sorted({*base_ids, *seen})
    world.sources.corpora[FEEDBACK_CORPUS] = []
    return Corpus(world, ts, tuple(queries), inputs)


def test_the_description_leave_out_drops_those_tier1_queries_only_on_request(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _corpus_with_descriptions(world, monkeypatch)
    descriptions = {q.query_hash for q in corpus.queries if q.kind == "description"}
    assert descriptions
    kept = _run(world, _request())
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / kept.candidate.version)
    assert lineage is not None and descriptions & set(lineage.query_hashes)
    assert (lineage.tier1.n_train_queries, lineage.tier1.n_val_queries) == (30, 12)
    assert kept.report["tier1"]["description_queries_left_out"] is None

    left = _run(world, _request(exclude_description_queries=True))
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / left.candidate.version)
    assert lineage is not None
    assert not descriptions & set(lineage.query_hashes)
    assert (lineage.tier1.n_train_queries, lineage.tier1.n_val_queries) == (20, 8)
    assert left.report["tier1"]["description_queries_left_out"] == {
        "train": 10,
        "val": 4,
        "test": 2,
    }
    assert left.candidate.model_sha256 != kept.candidate.model_sha256


# ----------------------------------------------------------------- only-sessions (D-8)
def _session_world(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, n_unlisted: int = 12
) -> tuple[Corpus, list[str], RetrainRequest]:
    corpus = make_corpus(world, monkeypatch)
    ids = [r.query_id for r in corpus.inputs.impressions]
    unlisted = ids[:n_unlisted]
    seeds = {q: episode_in("train", 40) for q in ids if q not in unlisted}
    _fake_sessions(monkeypatch, seeds)
    request = _request(real_traffic=False, session_dirs=(tmp_path / "run-1",))
    return corpus, unlisted, request


def test_without_only_sessions_an_unlisted_impression_with_feedback_refuses(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    corpus, unlisted, request = _session_world(world, monkeypatch, tmp_path)
    answered = {e.query_id for e in corpus.inputs.events}
    assert set(unlisted) & answered  # the premise: some of them have events
    with pytest.raises(PromotionRefusedError, match="none of the given session"):
        _run(world, request)


def test_only_sessions_keeps_the_listed_runs_and_counts_every_other_impression(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    corpus, unlisted, request = _session_world(world, monkeypatch, tmp_path)
    answered = {e.query_id for e in corpus.inputs.events}
    with_events = [q for q in unlisted if q in answered]
    without = [q for q in unlisted if q not in answered]
    assert with_events and without  # both kinds are present among the unlisted
    only = replace(request, only_sessions=True)
    result = _run(world, only)
    lineage = read_lineage(world.paths.candidates / ANOMALY.value / result.candidate.version)
    assert lineage is not None and lineage.tier3.training_rows is not None
    exclusions = lineage.tier3.exclusions
    assert exclusions["impressions_unknown_session"] == len(unlisted)
    assert exclusions["events_without_impression"] > 0  # the events of the dropped impressions
    assert not set(unlisted) & set(lineage.tier3.training_rows.segment_ids)
    assert result.report["tier3"]["exclusions"] == exclusions
    assert lineage.tier3.session_manifest_sha256s == ("a" * 64,)


def test_only_sessions_needs_session_runs_and_excludes_real_traffic(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    make_corpus(world, monkeypatch)
    with pytest.raises(PromotionUsageError, match="only_sessions"):
        _run(world, _request(only_sessions=True))  # real traffic, no session run
    _fake_sessions(monkeypatch, {})
    with pytest.raises(PromotionUsageError, match="only_sessions"):
        _run(world, _request(only_sessions=True, session_dirs=(tmp_path / "run-1",)))
