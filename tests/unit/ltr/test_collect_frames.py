"""Join / dedupe / drop logic, training-set build, atomic output and manifest (P3-16)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._collect import frames as frames_mod
from robosearch.ltr._collect.frames import (
    BuiltFrames,
    FramesError,
    ProfileMismatchError,
    UnknownQueryError,
    build_training_sets,
    frames_version,
    join_frame,
    load_frames,
    write_frames,
)
from robosearch.ltr._collect.tier1 import Tier1Dir
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels, episode_of_segment_id
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.ltr._training.dataset import TrainingSet, assert_no_episode_leak
from robosearch.ltr.feature_logger import TrainingFrame
from robosearch.schemas import RankingProfile, feature_names, feature_spec_hash

from .test_collect_support import make_tier1

World = tuple[Tier1Dir, SegmentTable]

P = RankingProfile
N = len(feature_names())


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    root = tmp_path_factory.mktemp("frames-world")
    tier1, table = make_tier1(root, per_profile=8)
    return tier1, table


def _frame(qrels: Qrels, q: LabeledQuery, ids: list[str], seed: int = 0) -> TrainingFrame:
    rng = np.random.default_rng(seed)
    n = len(ids)
    features = rng.normal(size=(n, N))
    # log-only mode: rank_pre is the RRF position, so rrf_rank_score is strictly decreasing
    features[:, feature_names().index("rrf_rank_score")] = 1.0 / (60.0 + np.arange(1, n + 1))
    return TrainingFrame(
        query_id=q.query_id,
        ranking_profile=q.profile.value,
        model_version=None,
        candidate_ids=tuple(ids),
        feature_names=feature_names(),
        features=features,
        rank_pre_postprocess=np.arange(1, n + 1, dtype=np.int64),
        rank_displayed=np.zeros(n, dtype=np.int64),
        weights=np.ones(n),
    )


def _pick_query(qrels: Qrels, profile: RankingProfile = P.scene_discovery) -> LabeledQuery:
    return next(q for q in qrels.queries if q.profile is profile)


def _ids_by_role(
    table: SegmentTable, qrels: Qrels, q: LabeledQuery
) -> tuple[list[str], list[str], list[str]]:
    ids = [str(s) for s in table.segment_ids]
    seed = [s for s in ids if episode_of_segment_id(s) == q.seed_episode_id]
    same = [
        s
        for s in ids
        if episode_of_segment_id(s) != q.seed_episode_id
        and qrels.split_of_episode(episode_of_segment_id(s)) == q.split
    ]
    foreign = [s for s in ids if qrels.split_of_episode(episode_of_segment_id(s)) != q.split]
    return seed, same, foreign


def test_join_drops_seed_and_foreign_candidates_and_counts_them(world: World) -> None:
    tier1, table = world
    q = _pick_query(tier1.qrels)
    seed, same, foreign = _ids_by_role(table, tier1.qrels, q)
    ids = [*seed[:3], *same[:10], *foreign[:7]]
    jq = join_frame(tier1.qrels, _frame(tier1.qrels, q, ids))
    assert jq.n_logged == 20
    assert jq.n_dropped_seed == 3 and jq.n_dropped_foreign == 7
    assert len(jq.kept) == 10 and jq.kept == tuple(range(3, 13))
    for i, ep in zip(jq.kept, jq.episodes, strict=True):
        assert ep == episode_of_segment_id(ids[i])
        assert ep != q.seed_episode_id and tier1.qrels.split_of_episode(ep) == q.split


def test_join_labels_are_the_qrels_grade_and_zero_when_absent(world: World) -> None:
    tier1, table = world
    q = next(
        q
        for q in tier1.qrels.queries
        if len(tier1.qrels.positives_of(q.query_id)) >= 2 and q.profile is P.sim_config_match
    )
    positives = tier1.qrels.positives_of(q.query_id)
    _, same, _ = _ids_by_role(table, tier1.qrels, q)
    negatives = [s for s in same if s not in positives][:5]
    pos = list(positives)[:4]
    ids = [*pos, *negatives]
    jq = join_frame(tier1.qrels, _frame(tier1.qrels, q, ids))
    assert list(jq.labels) == [positives[s] for s in pos] + [0] * len(negatives)
    assert all(g >= 1 for g in jq.labels[: len(pos)])


def test_join_dedupes_a_repeated_candidate(world: World) -> None:
    tier1, table = world
    q = _pick_query(tier1.qrels)
    _, same, _ = _ids_by_role(table, tier1.qrels, q)
    ids = [same[0], same[1], same[0]]
    jq = join_frame(tier1.qrels, _frame(tier1.qrels, q, ids))
    assert jq.kept == (0, 1) and jq.n_logged == 3


def test_join_rejects_unknown_query_and_wrong_profile(world: World) -> None:
    tier1, table = world
    q = _pick_query(tier1.qrels)
    _, same, _ = _ids_by_role(table, tier1.qrels, q)
    good = _frame(tier1.qrels, q, same[:3])
    with pytest.raises(UnknownQueryError):
        join_frame(tier1.qrels, _renamed(good, "t1-sd-nope"))
    wrong = _renamed(good, good.query_id, profile=P.sensor_anomaly_debug.value)
    with pytest.raises(ProfileMismatchError):
        join_frame(tier1.qrels, wrong)


def _renamed(f: TrainingFrame, qid: str, profile: str | None = None) -> TrainingFrame:
    return TrainingFrame(
        query_id=qid,
        ranking_profile=profile or f.ranking_profile,
        model_version=f.model_version,
        candidate_ids=f.candidate_ids,
        feature_names=f.feature_names,
        features=f.features,
        rank_pre_postprocess=f.rank_pre_postprocess,
        rank_displayed=f.rank_displayed,
        weights=f.weights,
    )


def _all_frames(tier1: Tier1Dir, table: SegmentTable, per_query: int = 25) -> list[TrainingFrame]:
    out: list[TrainingFrame] = []
    for k, q in enumerate(tier1.qrels.queries):
        seed, same, foreign = _ids_by_role(table, tier1.qrels, q)
        pos = list(tier1.qrels.positives_of(q.query_id))
        ids = list(dict.fromkeys([*seed[:2], *pos[:5], *same[:per_query], *foreign[:4]]))
        out.append(_frame(tier1.qrels, q, ids, seed=k))
    return out


def test_build_sets_per_profile_semantics(world: World) -> None:
    tier1, table = world
    built = build_training_sets(_all_frames(tier1, table), tier1.qrels)
    assert set(built.sets) == set(P)
    for profile, ts in built.sets.items():
        assert_no_episode_leak(ts)
        assert ts.weights is not None and bool(np.all(ts.weights == 1.0))
        assert ts.seed_episode_ids is not None and ts.rank_pre is not None
        for q in ts.query_order().tolist():
            lq = tier1.qrels.query(q)
            rows = ts.query_ids == q
            assert lq.profile is profile
            assert set(ts.splits[rows].tolist()) == {lq.split}
            assert set(ts.seed_episode_ids[rows].tolist()) == {lq.seed_episode_id}
            assert lq.seed_episode_id not in set(ts.episode_ids[rows].tolist())
        st = built.stats[profile]
        assert st.rows == ts.n_rows and sum(st.grade_counts.values()) == ts.n_rows
        assert st.positives == int((ts.y >= 1).sum())
        assert st.dropped_seed > 0 and st.dropped_foreign > 0
        assert st.logged_rows == st.rows + st.dropped_seed + st.dropped_foreign
        assert st.queries == ts.n_queries()
        assert set(ts.splits.tolist()) <= {"train", "val", "test"}


def test_build_is_independent_of_the_frame_order(world: World) -> None:
    tier1, table = world
    frames = _all_frames(tier1, table)
    a = build_training_sets(frames, tier1.qrels)
    b = build_training_sets(list(reversed(frames)), tier1.qrels)
    assert {p.value: ts.fingerprint() for p, ts in a.sets.items()} == {
        p.value: ts.fingerprint() for p, ts in b.sets.items()
    }


def test_build_rejects_a_query_logged_twice(world: World) -> None:
    tier1, table = world
    frames = _all_frames(tier1, table)
    with pytest.raises(FramesError):
        build_training_sets([*frames, frames[0]], tier1.qrels)


def test_build_keeps_logged_rank_pre_with_gaps(world: World) -> None:
    tier1, table = world
    q = _pick_query(tier1.qrels)
    seed, same, _ = _ids_by_role(table, tier1.qrels, q)
    ids = [seed[0], same[0], seed[1], same[1], same[2]]
    built = build_training_sets([_frame(tier1.qrels, q, ids)], tier1.qrels)
    ts = built.sets[q.profile]
    assert ts.rank_pre is not None and ts.rank_pre.tolist() == [2, 4, 5]


def test_selection_filters_queries(world: World) -> None:
    tier1, table = world
    frames = _all_frames(tier1, table)
    keep = {frames[0].query_id}
    built = build_training_sets(frames, tier1.qrels, selection=keep)
    assert set(built.joined) == keep


# -------------------------------------------------------------------------------- files
def _write(
    tmp_path: Path, world: World, name: str = "v1", extra: dict[str, Any] | None = None
) -> tuple[Path, BuiltFrames]:
    tier1, table = world
    built = build_training_sets(_all_frames(tier1, table), tier1.qrels)
    target = write_frames(tmp_path, "synthetic", name, built, extra or {"run_id": "r1"})
    return target, built


def test_manifest_content_counts_hashes_and_fingerprints(tmp_path: Path, world: World) -> None:
    target, built = _write(
        tmp_path, world, extra={"run_id": "r1", "timings_sec": {"total_sec": 1.5}}
    )
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["schema"] == frames_mod.FRAMES_SCHEMA
    assert manifest["feature_spec_hash"] == feature_spec_hash()
    assert manifest["feature_names"] == list(feature_names())
    assert manifest["run_id"] == "r1" and manifest["timings_sec"] == {"total_sec": 1.5}
    for profile in P:
        entry = manifest["profiles"][profile.value]
        ts = built.sets[profile]
        st = built.stats[profile]
        assert entry["dataset_fingerprint"] == ts.fingerprint()
        assert entry["rows"] == ts.n_rows and entry["queries"] == st.queries
        assert entry["positives"] == st.positives
        assert entry["dropped_seed"] == st.dropped_seed
        assert entry["dropped_foreign"] == st.dropped_foreign
        assert entry["grade_counts"] == st.grade_counts
        assert set(entry["per_split"]) == {"train", "val", "test"}
        blob = (target / entry["file"]["name"]).read_bytes()
        assert entry["file"]["sha256"] == hashlib.sha256(blob).hexdigest()
        assert entry["file"]["bytes"] == len(blob)
        assert entry["n_features"] == N


def test_load_roundtrip_and_tamper_detection(tmp_path: Path, world: World) -> None:
    target, built = _write(tmp_path, world)
    sets, manifest = load_frames(target)
    assert {p: ts.fingerprint() for p, ts in sets.items()} == {
        p: ts.fingerprint() for p, ts in built.sets.items()
    }
    assert manifest["version"] == "v1"
    victim = target / f"{P.scene_discovery.value}.parquet"
    victim.write_bytes(victim.read_bytes() + b"x")
    with pytest.raises(FramesError):
        load_frames(target)


def test_version_is_immutable_and_idempotent(tmp_path: Path, world: World) -> None:
    tier1, table = world
    target, built = _write(tmp_path, world)
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    again = write_frames(tmp_path, "synthetic", "v1", built, {"run_id": "r1"})
    assert again == target
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before
    other = build_training_sets(_all_frames(tier1, table, per_query=12), tier1.qrels)
    with pytest.raises(FileExistsError):
        write_frames(tmp_path, "synthetic", "v1", other, {})


def test_a_crash_while_writing_never_leaves_a_committed_or_half_written_file(
    tmp_path: Path,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tier1, table = world
    built = build_training_sets(_all_frames(tier1, table), tier1.qrels)
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src: str | Path, dst: str | Path) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk died")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError):
        write_frames(tmp_path, "synthetic", "v1", built, {})
    target = tmp_path / "synthetic" / "v1"
    assert not (target / "manifest.json").exists()  # never committed
    # every final-named parquet that exists is complete and loadable
    for f in target.glob("*.parquet"):
        TrainingSet.load(f)
    with pytest.raises(Exception):  # noqa: B017 - no manifest -> not a frames dir
        load_frames(target)
    monkeypatch.setattr(os, "replace", real_replace)
    write_frames(tmp_path, "synthetic", "v1", built, {})  # the retry completes the version
    sets, _ = load_frames(target)
    assert set(sets) == set(P)


def test_frames_version_is_a_pure_function_of_its_inputs() -> None:
    a = frames_version("g1-s1", ["b", "a"], "cfg")
    assert a == frames_version("g1-s1", ["a", "b"], "cfg")
    assert a != frames_version("g1-s1", ["a"], "cfg")
    assert a != frames_version("g1-s1", ["a", "b"], "cfg2")
    assert a.startswith("g1-s1-k")


def test_a_crash_inside_the_parquet_write_leaves_no_final_named_file(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    tier1, table = world
    built = build_training_sets(_all_frames(tier1, table), tier1.qrels)

    def torn_save(self: TrainingSet, path: Path | str) -> None:
        Path(path).write_bytes(b"PAR1 half a file")
        raise OSError("power loss")

    monkeypatch.setattr(TrainingSet, "save", torn_save)
    with pytest.raises(OSError):
        write_frames(tmp_path, "synthetic", "v1", built, {})
    target = tmp_path / "synthetic" / "v1"
    assert list(target.glob("*.parquet")) == []  # only hidden temp names may exist
    assert not (target / "manifest.json").exists()


def test_a_frame_whose_rank_pre_is_not_the_rrf_position_is_refused(world: World) -> None:
    """B-32: model-mode logs carry the serving model's rank in rank_pre_postprocess."""
    tier1, table = world
    q = _pick_query(tier1.qrels)
    _, same, _ = _ids_by_role(table, tier1.qrels, q)
    frame = _frame(tier1.qrels, q, same[:4])
    assert np.array_equal(frame.rrf_position, frame.rank_pre_postprocess)
    model_ranked = TrainingFrame(
        query_id=frame.query_id,
        ranking_profile=frame.ranking_profile,
        model_version="v1",
        candidate_ids=frame.candidate_ids,
        feature_names=frame.feature_names,
        features=frame.features,
        rank_pre_postprocess=np.array([2, 1, 4, 3], dtype=np.int64),  # a model reordered them
        rank_displayed=frame.rank_displayed,
        weights=frame.weights,
    )
    # the RRF position is still recoverable from the logged rrf_rank_score feature
    assert model_ranked.rrf_position.tolist() == [1, 2, 3, 4]
    with pytest.raises(FramesError, match="not the RRF position"):
        build_training_sets([model_ranked], tier1.qrels)
