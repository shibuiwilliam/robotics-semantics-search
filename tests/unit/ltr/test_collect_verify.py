"""``verify_frames`` and the ``collect_frames`` facade end to end on the synthetic corpus
(P3-16)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._collect.config import load_collect_config
from robosearch.ltr._collect.frames import build_training_sets, load_frames
from robosearch.ltr._collect.run import collect
from robosearch.ltr._collect.tier1 import Tier1Dir
from robosearch.ltr._collect.verify import VerificationError, VerifyReport, verify_frames
from robosearch.ltr._training.dataset import TrainingSet
from robosearch.ltr.collect import CollectError, collect_frames, select_queries
from robosearch.ltr.feature_logger import iter_training_frames
from robosearch.schemas import ParsedSearchPlan, RankingProfile, SegmentDocument
from robosearch.settings import Settings

from .test_collect_support import (
    Collected,
    FakeStack,
    descriptor,
    make_stack,
    make_tier1,
    planner,
)

P = RankingProfile


@pytest.fixture(scope="module")
def collected(tmp_path_factory: pytest.TempPathFactory) -> Collected:
    """A finished synthetic collection: (tier1, stack, built, queries)."""
    root = tmp_path_factory.mktemp("verify-world")
    tier1, table = make_tier1(root / "labels", per_profile=8)
    stack = make_stack(tier1, table, root / "logs", n_candidates=40)
    queries = list(tier1.qrels.queries)
    collect(
        queries,
        orchestrator=stack.orchestrator,
        reranker=stack.reranker,
        logger=stack.logger,
        plan_of=planner(stack),
        root=stack.log_root,
        descriptor=descriptor(tier1),
    )
    stack.close_logging()
    frames = list(iter_training_frames(stack.log_root))
    built = build_training_sets(frames, tier1.qrels)
    return Collected(tier1, stack, built, queries)


def _verify(
    c: Collected,
    *,
    sets: Mapping[RankingProfile, TrainingSet] | None = None,
    fetch: Callable[[Sequence[str]], Sequence[SegmentDocument]] | None = None,
    sample_queries: int = 20,
    strict: bool = True,
) -> VerifyReport:
    return verify_frames(
        c.built.sets if sets is None else sets,
        c.tier1.qrels,
        log_root=c.stack.log_root,
        fetch=fetch or c.stack.fetch,
        selection=[q.query_id for q in c.queries],
        sample_rows=600,
        sample_queries=sample_queries,
        seed=0,
        tolerance=1e-6,
        strict=strict,
    )


def _tweak(ts: TrainingSet, **arrays: object) -> TrainingSet:
    data: dict[str, object] = {
        "X": ts.X, "y": ts.y, "query_ids": ts.query_ids, "episode_ids": ts.episode_ids,
        "splits": ts.splits, "weights": ts.weights, "seed_episode_ids": ts.seed_episode_ids,
        "rank_pre": ts.rank_pre,
    }  # fmt: skip
    data.update(arrays)
    return TrainingSet(**data)  # type: ignore[arg-type]


def test_verify_passes_on_correct_frames_and_reports_coverage(collected: Collected) -> None:
    report = _verify(collected)
    assert report.ok and report.problems == ()
    assert report.replay_rows >= 500
    assert report.max_deviation <= 1e-6
    assert set(report.coverage) == {p.value for p in P}
    for cov in report.coverage.values():
        assert 0.0 <= cov["share_with_positive"] <= 1.0 and cov["queries"] > 0
    assert report.checked_rows == sum(ts.n_rows for ts in collected.built.sets.values())


def test_verify_replays_features_through_compute_features(collected: Collected) -> None:
    def other_docs(ids: Sequence[str]) -> list[SegmentDocument]:
        out: list[SegmentDocument] = []
        for d in collected.stack.fetch(ids):
            vec = d.vectors.model_copy(update={"text_emb": [9.0, 9.0, 9.0, 9.0]})
            out.append(d.model_copy(update={"vectors": vec}))
        return out

    with pytest.raises(VerificationError, match="replay deviation"):
        _verify(collected, fetch=other_docs)


def test_verify_counts_orphan_feature_rows_and_does_not_replay_them(
    collected: Collected, tmp_path: Path
) -> None:
    import shutil

    shutil.copytree(collected.stack.log_root, tmp_path / "logs")
    shutil.rmtree(tmp_path / "logs" / "queries")  # every feature row is now an orphan
    report = verify_frames(
        collected.built.sets,
        collected.tier1.qrels,
        log_root=tmp_path / "logs",
        fetch=collected.stack.fetch,
        selection=[q.query_id for q in collected.queries],
        sample_rows=600,
        sample_queries=20,
        seed=0,
        tolerance=1e-6,
        strict=False,
    )
    assert not report.ok and report.log_orphans > 0
    assert report.to_json()["log_orphans"] == report.log_orphans
    assert any("orphan feature row" in p for p in report.problems), report.problems
    clean = _verify(collected)
    assert clean.log_orphans == 0


def test_verify_detects_a_seed_episode_row(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.scene_discovery]
    assert ts.seed_episode_ids is not None
    eps = ts.episode_ids.copy()
    eps[0] = ts.seed_episode_ids[0]
    bad = {**built.sets, P.scene_discovery: _tweak(ts, episode_ids=eps)}
    with pytest.raises(VerificationError, match="seed episode"):
        _verify(collected, sets=bad)


def test_verify_detects_a_foreign_split_row(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.sim_config_match]
    splits = ts.splits.copy()
    splits[0] = "val" if splits[0] != "val" else "test"
    bad = {**built.sets, P.sim_config_match: _tweak(ts, splits=splits)}
    with pytest.raises(VerificationError):
        _verify(collected, sets=bad)


def test_verify_names_a_candidate_episode_of_another_split(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.sim_config_match]
    q = str(ts.query_order()[0])
    split = collected.tier1.qrels.query(q).split
    foreign = next(
        e
        for e in dict.fromkeys(built.sets[P.scene_discovery].episode_ids.tolist())
        if collected.tier1.qrels.split_of_episode(e) != split
    )
    eps = ts.episode_ids.copy()
    eps[0] = foreign  # the row keeps the query's own split label, only its candidate moved
    bad = {**built.sets, P.sim_config_match: _tweak(ts, episode_ids=eps)}
    report = _verify(collected, sets=bad, strict=False)
    assert any("candidates of another split" in p for p in report.problems)


def test_verify_detects_a_missing_query(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.training_data_mining]
    first = str(ts.query_order()[0])
    keep = ts.query_ids != first
    bad = {**built.sets, P.training_data_mining: ts.select(keep)}
    with pytest.raises(VerificationError, match="no candidate row"):
        _verify(collected, sets=bad)


def test_verify_detects_label_join_errors(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.sim_config_match]
    flat = {**built.sets, P.sim_config_match: _tweak(ts, y=np.zeros_like(ts.y))}
    with pytest.raises(VerificationError):  # a label join that returns 0 everywhere
        _verify(collected, sets=flat, sample_queries=400)


def test_verify_detects_feature_tampering(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.scene_discovery]
    x = ts.X.copy()
    x[:, 3] += 1e-3
    bad = {**built.sets, P.scene_discovery: _tweak(ts, X=x)}
    with pytest.raises(VerificationError, match="differ from the log"):
        _verify(collected, sets=bad, sample_queries=400)


def test_verify_non_strict_returns_the_report(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.scene_discovery]
    eps = ts.episode_ids.copy()
    assert ts.seed_episode_ids is not None
    eps[0] = ts.seed_episode_ids[0]
    bad = {**built.sets, P.scene_discovery: _tweak(ts, episode_ids=eps)}
    report = _verify(collected, sets=bad, strict=False)
    assert not report.ok and any("seed episode" in p for p in report.problems)


def test_profile_without_any_positive_fails(collected: Collected) -> None:
    built = collected.built
    ts = built.sets[P.training_data_mining]
    zeros = {**built.sets, P.training_data_mining: _tweak(ts, y=np.zeros_like(ts.y))}
    with pytest.raises(VerificationError, match="no query has a positive"):
        _verify(collected, sets=zeros)


# ------------------------------------------------------------------------ the facade
def _facade(tmp_path: Path, **fake: Any) -> tuple[Tier1Dir, FakeStack]:
    tier1, table = make_tier1(tmp_path / "labels", per_profile=8)
    stack = make_stack(tier1, table, tmp_path / "logs", n_candidates=40, **fake)
    return tier1, stack


def test_collect_frames_end_to_end_writes_verified_frames_and_manifest(tmp_path: Path) -> None:
    tier1, stack = _facade(tmp_path)
    cfg = load_collect_config()
    result = collect_frames(
        cfg=cfg, settings=Settings(), run_id="e2e", tier1=tier1, stack=stack,
        frames_root=tmp_path / "frames",
    )  # fmt: skip
    assert result.verify.ok and result.verify.replay_rows >= 500
    sets, manifest = load_frames(result.frames_dir)
    assert set(sets) == set(P)
    assert manifest["run_id"] == "e2e" and manifest["queries"]["selected"] == len(
        tier1.qrels.queries
    )
    assert manifest["qrels"]["version"] == tier1.version
    assert manifest["qrels"]["manifest_sha256"] == tier1.manifest_sha256
    assert manifest["collection_log_root"].endswith("/e2e")
    assert manifest["verify"]["ok"] is True and manifest["verify"]["max_deviation"] <= 1e-6
    assert manifest["recall_settings"]["scene_discovery"] == {
        "recall_k": 200, "fuse_top_n": 300, "dtw_top_n": 300,
    }  # fmt: skip
    assert manifest["logger_stats"]["dropped"] == 0 and manifest["logger_stats"]["errors"] == 0
    assert manifest["reranker_stats"]["finalized"] == len(tier1.qrels.queries)
    assert set(manifest["timings_sec"]) >= {"collect_sec", "build_sec", "verify_sec", "total_sec"}
    for profile in P:
        entry = manifest["profiles"][profile.value]
        assert entry["rows"] == sets[profile].n_rows
        assert entry["dropped_seed"] > 0 and entry["dropped_foreign"] > 0
    assert (result.frames_dir / "manifest.json").is_file()


def test_collect_frames_pilot_selects_the_first_queries_per_profile(tmp_path: Path) -> None:
    tier1, stack = _facade(tmp_path)
    result = collect_frames(
        cfg=load_collect_config(), settings=Settings(), limit_per_profile=2, tier1=tier1,
        stack=stack, frames_root=tmp_path / "frames",
    )  # fmt: skip
    chosen = select_queries(tier1.qrels, 2)
    assert len(chosen) == 8
    assert result.manifest["queries"]["selected"] == 8
    assert result.manifest["pilot_limit_per_profile"] == 2
    assert result.run_id.endswith("-pilot2")
    assert {c["query_id"] for c in stack.orchestrator.calls} == {q.query_id for q in chosen}


def test_collect_frames_resumes_a_finished_run_without_searching(tmp_path: Path) -> None:
    tier1, stack = _facade(tmp_path)
    cfg = load_collect_config()
    first = collect_frames(
        cfg=cfg, settings=Settings(), run_id="r", tier1=tier1, stack=stack,
        frames_root=tmp_path / "frames",
    )  # fmt: skip
    again_stack = make_stack(tier1, stack.orchestrator.table, tmp_path / "logs", n_candidates=40)
    second = collect_frames(
        cfg=cfg, settings=Settings(), run_id="r", tier1=tier1, stack=again_stack,
        frames_root=tmp_path / "frames",
    )  # fmt: skip
    assert again_stack.orchestrator.calls == []
    assert second.frames_dir == first.frames_dir
    a, _ = load_frames(first.frames_dir)
    b, _ = load_frames(second.frames_dir)
    assert {p: t.fingerprint() for p, t in a.items()} == {p: t.fingerprint() for p, t in b.items()}


def test_collect_frames_lists_excluded_queries_and_enforces_the_share_limit(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels", per_profile=8)
    first_sd = next(q for q in tier1.qrels.queries if q.profile is P.scene_discovery)
    stack = make_stack(
        tier1, table, tmp_path / "logs", n_candidates=40, empty_ids={first_sd.query_id}
    )
    result = collect_frames(
        cfg=load_collect_config(), settings=Settings(), run_id="x", tier1=tier1, stack=stack,
        frames_root=tmp_path / "frames",
    )  # fmt: skip
    excluded = result.manifest["queries"]["excluded"]
    assert excluded == {"no_candidates": [first_sd.query_id]}
    assert result.manifest["queries"]["used"] == len(tier1.qrels.queries) - 1

    strict_cfg = load_collect_config().model_copy(update={"max_excluded_share": 0.0})
    stack2 = make_stack(
        tier1, table, tmp_path / "logs2", n_candidates=40, empty_ids={first_sd.query_id}
    )
    with pytest.raises(CollectError, match="no usable candidate list"):
        collect_frames(
            cfg=strict_cfg, settings=Settings(), run_id="y", tier1=tier1, stack=stack2,
            frames_root=tmp_path / "frames2",
        )  # fmt: skip
    assert not (tmp_path / "frames2").exists()  # nothing was written


def test_collect_frames_does_not_write_when_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tier1, stack = _facade(tmp_path)
    orig = FakeStack.fetch

    def corrupt(self: FakeStack, ids: Sequence[str]) -> list[SegmentDocument]:
        out: list[SegmentDocument] = []
        for d in orig(self, ids):
            vec = d.vectors.model_copy(update={"text_emb": [5.0, 5.0, 5.0, 5.0]})
            out.append(d.model_copy(update={"vectors": vec}))
        return out

    monkeypatch.setattr(FakeStack, "fetch", corrupt)
    from robosearch.ltr._collect.verify import VerificationError as VE

    with pytest.raises(VE):
        collect_frames(
            cfg=load_collect_config(), settings=Settings(), run_id="z", tier1=tier1, stack=stack,
            frames_root=tmp_path / "frames",
        )  # fmt: skip
    assert not (tmp_path / "frames").exists()
    assert json.loads(json.dumps({"ok": True}))["ok"]


def test_the_exclusion_guard_is_not_applied_to_pilots(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels", per_profile=8)
    first_sd = next(q for q in select_queries(tier1.qrels, 2) if q.profile is P.scene_discovery)
    stack = make_stack(
        tier1, table, tmp_path / "logs", n_candidates=40, empty_ids={first_sd.query_id}
    )
    strict = load_collect_config().model_copy(update={"max_excluded_share": 0.0})
    result = collect_frames(
        cfg=strict,
        settings=Settings(),
        run_id="pilot",
        limit_per_profile=2,
        tier1=tier1,
        stack=stack,
        frames_root=tmp_path / "frames",
    )
    assert result.manifest["queries"]["excluded"] == {"no_candidates": [first_sd.query_id]}


# ------------------------------------------------------------------ video legs (B-30)
def _video_keys(call: Mapping[str, object]) -> set[str]:
    plan = call["plan"]
    if plan is None:
        return set()
    assert isinstance(plan, ParsedSearchPlan)
    return {v.key.value for v in plan.vector_queries if v.key.value.startswith("text_to_video")}


def test_collect_frames_runs_the_video_legs_and_records_them(tmp_path: Path) -> None:
    from robosearch.ltr._collect.video_legs import default_video_legs, video_legs_sha256

    tier1, stack = _facade(tmp_path)
    result = collect_frames(
        cfg=load_collect_config(), settings=Settings(), limit_per_profile=2, tier1=tier1,
        stack=stack, frames_root=tmp_path / "frames",
    )  # fmt: skip
    sha = video_legs_sha256(default_video_legs())
    assert result.run_id == f"{tier1.version}-vl{sha[:8]}-pilot2"
    legs = result.manifest["video_legs"]
    assert legs["active"] is True and legs["sha256"] == sha
    assert legs["profiles"] == ["scene_discovery"]
    assert set(legs["keys"]) == {"text_to_video_wrist", "text_to_video_third"}
    scene = [c for c in stack.orchestrator.calls if c["profile"] is P.scene_discovery]
    assert scene
    for call in scene:  # scene text queries carry the plan with both video vectors
        assert _video_keys(call) == {"text_to_video_wrist", "text_to_video_third"}
    others = [c for c in stack.orchestrator.calls if c["profile"] is not P.scene_discovery]
    assert others and all(not _video_keys(c) for c in others)


def test_collect_frames_without_video_legs_keeps_the_old_identity(tmp_path: Path) -> None:
    from robosearch.ltr._collect.video_legs import default_video_legs

    tier1, stack = _facade(tmp_path)
    off = default_video_legs().model_copy(update={"enabled": False})
    result = collect_frames(
        cfg=load_collect_config(), settings=Settings(), limit_per_profile=2, tier1=tier1,
        stack=stack, frames_root=tmp_path / "frames", video_legs=off,
    )  # fmt: skip
    assert result.run_id == f"{tier1.version}-pilot2"
    assert result.manifest["video_legs"] == {
        "active": False, "sha256": None, "profiles": [], "keys": [],
    }  # fmt: skip
    assert all(not _video_keys(c) for c in stack.orchestrator.calls)
