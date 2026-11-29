"""Serving-log behaviour of ``LTRReranker``: what is written, when, and with which ranks."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from robosearch.ltr.feature_logger import (
    FeatureLogger,
    iter_training_frames,
    load_query_vectors,
    read_feature_logs,
    read_query_log,
)
from robosearch.ltr.ranker import LTRReranker, model_version_of
from robosearch.schemas import QueryVectorKey, feature_spec_hash, query_hash_of
from robosearch.search.ranker import QueryContext

from .test_ranker_support import (
    PROFILE,
    ManualClock,
    logger_for,
    make_query,
    trained_model,
)


def _make(
    tmp_path: Path,
    *,
    clock: ManualClock | None = None,
    models: bool = True,
    **config: object,
) -> tuple[LTRReranker, FeatureLogger]:
    clock = clock or ManualClock()
    logger = logger_for(tmp_path)
    cfg: dict[str, object] = {"reaper_interval_sec": 0.0}
    cfg.update(config)
    reranker = LTRReranker(
        {PROFILE: trained_model()} if models else None,
        logger,
        cfg,
        clock=clock.monotonic,
        now=clock.now,
    )
    return reranker, logger


def test_every_impression_is_logged_with_pre_and_displayed_ranks(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path)
    ctx, payloads, _ = make_query(14, query_id="Q-A")
    ranked = reranker.rerank(ctx, payloads)
    order = [r.candidate_id for r in ranked]
    displayed = [order[3], order[0], order[7]]  # NMS/MMR reordered and cut the list
    assert reranker.pending_count == 1
    assert read_feature_logs(tmp_path) == []  # rows are written at finalize, not at rerank
    reranker.finalize(ctx, displayed)
    reranker.close()
    logger.close()

    logs = read_feature_logs(tmp_path, dedupe=False)
    assert len(logs) == len(payloads)
    by_id = {log.candidate_id: log for log in logs}
    assert set(by_id) == set(order)
    for position, cid in enumerate(order, start=1):
        assert by_id[cid].rank_pre_postprocess == position
    assert [by_id[c].rank_displayed for c in displayed] == [1, 2, 3]
    assert all(by_id[c].rank_displayed is None for c in order if c not in displayed)
    by_payload = {p.segment_id: p for p in payloads}
    for r in ranked:
        log = by_id[r.candidate_id]
        assert r.features is not None
        assert dict(log.features) == r.features
        assert log.candidate == by_payload[r.candidate_id].inputs()
        assert log.model_version == r.model_version == model_version_of(trained_model())
        assert log.ranking_profile is PROFILE
        assert log.query_id == "Q-A"


def test_query_record_vectors_and_replay_context(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock)
    ctx, payloads, world = make_query(6, query_id="Q-B")
    ctx = QueryContext(
        query_id=ctx.query_id,
        plan=ctx.plan,
        query_vectors=dict(ctx.query_vectors),
        param_targets=dict(ctx.param_targets),
        query_text="a heavy box slips after a force spike",
    )
    reranker.rerank(ctx, payloads)
    reranker.close()
    logger.close()
    (record,) = read_query_log(tmp_path)
    assert record.query_id == "Q-B"
    assert record.ranking_profile is PROFILE
    assert record.model_version == model_version_of(trained_model())
    assert record.manifest_feature_spec_hash == feature_spec_hash()
    assert record.query_vectors_ref == FeatureLogger.ref_for("Q-B")
    assert record.timestamp == clock.wall
    assert record.query_text == "a heavy box slips after a force spike"
    assert record.query_hash == query_hash_of("a heavy box slips after a force spike")
    assert set(record.vector_keys) == set(ctx.query_vectors)
    assert record.query_vectors_ref is not None
    stored = load_query_vectors(str(record.query_vectors_ref), tmp_path)
    for key, vec in world.vectors.items():
        assert np.array_equal(stored[key], vec.astype(np.float32))
    assert dict(record.param_targets) == dict(ctx.param_targets)


def test_query_without_vectors_has_no_vector_ref(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path)
    ctx, payloads, _ = make_query(5, query_id="Q-NV", with_vectors=False)
    reranker.rerank(ctx, payloads)
    reranker.finalize(ctx, [payloads[0].segment_id])
    reranker.close()
    logger.close()
    (record,) = read_query_log(tmp_path)
    assert record.vector_keys == () and record.query_vectors_ref is None
    assert len(read_feature_logs(tmp_path)) == 5


def test_rrf_mode_logs_with_model_version_none(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path, models=False)
    ctx, payloads, _ = make_query(7, query_id="Q-R")
    ranked = reranker.rerank(ctx, payloads)
    reranker.finalize(ctx, [r.candidate_id for r in ranked])
    reranker.close()
    logger.close()
    assert {log.model_version for log in read_feature_logs(tmp_path)} == {None}
    assert read_query_log(tmp_path)[0].model_version is None
    frames = list(iter_training_frames(tmp_path))
    assert [f.candidate_ids for f in frames] == [tuple(r.candidate_id for r in ranked)]


def test_finalize_twice_is_idempotent(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path)
    ctx, payloads, _ = make_query(6, query_id="Q-F")
    order = [r.candidate_id for r in reranker.rerank(ctx, payloads)]
    reranker.finalize(ctx, order[:2])
    reranker.finalize(ctx, order[2:4])  # a second call must change nothing
    reranker.close()
    logger.close()
    logs = read_feature_logs(tmp_path, dedupe=False)
    assert len(logs) == 6
    shown = {log.candidate_id: log.rank_displayed for log in logs}
    assert shown[order[0]] == 1 and shown[order[1]] == 2
    assert shown[order[2]] is None and shown[order[3]] is None
    assert reranker.stats.finalized == 1 and reranker.stats.finalize_unknown == 1


def test_finalize_of_an_unknown_query_is_a_counted_no_op(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path)
    ctx, _, _ = make_query(3, query_id="Q-never")
    reranker.finalize(ctx, ["x"])
    reranker.close()
    logger.close()
    assert reranker.stats.finalize_unknown == 1
    assert read_feature_logs(tmp_path) == []


def test_displayed_ids_outside_the_candidates_are_ignored_and_first_position_wins(
    tmp_path: Path,
) -> None:
    reranker, logger = _make(tmp_path)
    ctx, payloads, _ = make_query(5, query_id="Q-D")
    order = [r.candidate_id for r in reranker.rerank(ctx, payloads)]
    reranker.finalize(ctx, [order[1], "ghost", order[1], order[0]])
    reranker.close()
    logger.close()
    shown = {log.candidate_id: log.rank_displayed for log in read_feature_logs(tmp_path)}
    assert shown[order[1]] == 1 and shown[order[0]] == 4
    assert all(shown[c] is None for c in order[2:])


def test_ttl_expiry_flushes_with_rank_displayed_none(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock, pending_ttl_sec=10.0)
    for i in range(3):
        ctx, payloads, _ = make_query(4, query_id=f"Q-{i}", seed=i)
        reranker.rerank(ctx, payloads)
        clock.advance(4.0)  # Q-0 is 12 s old, Q-1 8 s, Q-2 4 s after the loop
    assert reranker.pending_count == 3
    assert reranker.sweep() == 1
    assert reranker.pending_count == 2  # Q-0 (age 12 s > ttl) expired, Q-1 (8 s) did not
    assert reranker.stats.flushed_on_expiry == 1
    clock.advance(10.0)
    assert reranker.sweep() == 2
    assert reranker.pending_count == 0
    assert reranker.stats.flushed_on_expiry == 3
    logger.close()
    logs = read_feature_logs(tmp_path, dedupe=False)
    assert len(logs) == 12 and all(log.rank_displayed is None for log in logs)
    assert len(read_query_log(tmp_path)) == 3


def test_expired_entries_are_also_swept_lazily_on_the_next_call(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock, pending_ttl_sec=5.0)
    ctx, payloads, _ = make_query(4, query_id="Q-old")
    reranker.rerank(ctx, payloads)
    clock.advance(6.0)
    ctx2, payloads2, _ = make_query(4, query_id="Q-new", seed=1)
    reranker.rerank(ctx2, payloads2)
    assert reranker.pending_count == 1 and reranker.stats.flushed_on_expiry == 1
    reranker.close()
    logger.close()
    assert {log.query_id for log in read_feature_logs(tmp_path)} == {"Q-old", "Q-new"}


def test_late_finalize_after_expiry_does_not_rewrite_rows(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock, pending_ttl_sec=5.0)
    ctx, payloads, _ = make_query(4, query_id="Q-late")
    order = [r.candidate_id for r in reranker.rerank(ctx, payloads)]
    clock.advance(6.0)
    reranker.sweep()
    reranker.finalize(ctx, order)
    reranker.close()
    logger.close()
    assert reranker.stats.finalize_unknown == 1
    assert all(log.rank_displayed is None for log in read_feature_logs(tmp_path, dedupe=False))


def test_size_cap_evicts_the_oldest_and_flushes_it(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock, pending_max_queries=3)
    contexts: list[QueryContext] = []
    for i in range(5):
        ctx, payloads, _ = make_query(3, query_id=f"Q-{i}", seed=i)
        contexts.append(ctx)
        reranker.rerank(ctx, payloads)
        clock.advance(0.5)
        assert reranker.pending_count == min(i + 1, 3)
    assert reranker.stats.flushed_on_cap == 2
    logger.flush()
    evicted = {log.query_id for log in read_feature_logs(tmp_path)}
    assert evicted == {"Q-0", "Q-1"}  # the OLDEST two, flushed with rank_displayed None
    reranker.finalize(contexts[0], ["whatever"])  # Q-0 was evicted: a counted no-op
    assert reranker.stats.finalize_unknown == 1
    reranker.close()
    logger.close()
    assert reranker.stats.flushed_on_close == 3  # Q-2, Q-3, Q-4 never got a finalize
    assert {log.query_id for log in read_feature_logs(tmp_path)} == {f"Q-{i}" for i in range(5)}


def test_close_flushes_pending_queries_that_were_never_finalized(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path)
    for i in range(4):
        ctx, payloads, _ = make_query(5, query_id=f"Q-{i}", seed=i)
        reranker.rerank(ctx, payloads)  # finalize never comes (cancelled requests)
    assert read_feature_logs(tmp_path) == []
    reranker.close()
    reranker.close()  # idempotent
    logger.close()
    logs = read_feature_logs(tmp_path, dedupe=False)
    assert len(logs) == 20 and all(log.rank_displayed is None for log in logs)
    assert reranker.stats.flushed_on_close == 4 and reranker.pending_count == 0


def test_rerank_still_works_after_close_but_logs_nothing(tmp_path: Path) -> None:
    reranker, logger = _make(tmp_path)
    reranker.close()
    ctx, payloads, _ = make_query(4, query_id="Q-post")
    assert len(reranker.rerank(ctx, payloads)) == 4
    reranker.finalize(ctx, [payloads[0].segment_id])
    logger.close()
    assert reranker.pending_count == 0 and read_query_log(tmp_path) == []


def test_same_query_id_reranked_twice_keeps_the_last(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock)
    ctx, payloads, _ = make_query(5, query_id="Q-dup")
    reranker.rerank(ctx, payloads)
    clock.advance(1.0)
    order = [r.candidate_id for r in reranker.rerank(ctx, payloads)]
    assert reranker.pending_count == 1 and reranker.stats.superseded == 1
    reranker.finalize(ctx, order)
    reranker.close()
    logger.close()
    shown = {log.candidate_id: log.rank_displayed for log in read_feature_logs(tmp_path)}
    assert shown == {cid: pos for pos, cid in enumerate(order, start=1)}
    raw = read_feature_logs(tmp_path, dedupe=False)
    assert len(raw) == 10  # the superseded rows are kept (older timestamp), the reader dedupes


def test_feature_rows_are_not_older_than_their_query_record(tmp_path: Path) -> None:
    clock = ManualClock()
    reranker, logger = _make(tmp_path, clock=clock)
    ctx, payloads, _ = make_query(4, query_id="Q-T")
    ranked = reranker.rerank(ctx, payloads)
    clock.advance(2.0)
    reranker.finalize(ctx, [r.candidate_id for r in ranked])
    reranker.close()
    logger.close()
    (record,) = read_query_log(tmp_path)
    assert all(log.timestamp >= record.timestamp for log in read_feature_logs(tmp_path))


def test_reaper_thread_flushes_expired_entries_without_traffic(tmp_path: Path) -> None:
    logger = logger_for(tmp_path)
    reranker = LTRReranker(
        {PROFILE: trained_model()},
        logger,
        {"pending_ttl_sec": 0.05, "reaper_interval_sec": 0.02},
    )
    ctx, payloads, _ = make_query(4, query_id="Q-reap")
    reranker.rerank(ctx, payloads)
    deadline = time.monotonic() + 10.0
    while reranker.pending_count and time.monotonic() < deadline:
        time.sleep(0.02)
    assert reranker.pending_count == 0
    assert reranker.stats.flushed_on_expiry == 1
    reranker.close()
    logger.close()
    assert len(read_feature_logs(tmp_path, dedupe=False)) == 4


def test_no_pending_state_without_a_logger() -> None:
    reranker = LTRReranker({PROFILE: trained_model()}, config={"reaper_interval_sec": 0.0})
    ctx, payloads, _ = make_query(4)
    reranker.rerank(ctx, payloads)
    assert reranker.pending_count == 0
    assert QueryVectorKey.text_to_text_emb in ctx.query_vectors


def test_model_mode_log_keeps_the_rrf_baseline_position_recoverable(tmp_path: Path) -> None:
    """B-32: in model mode ``rank_pre_postprocess`` is the model's rank; the RRF baseline rank is
    derived from the logged ``rrf_rank_score`` (``TrainingFrame.rrf_position``)."""
    from robosearch.search.ranker import IdentityReranker

    reranker, logger = _make(tmp_path)
    ctx, payloads, _ = make_query(16, query_id="Q-RRF")
    ranked = reranker.rerank(ctx, payloads)
    reranker.finalize(ctx, [r.candidate_id for r in ranked][:5])
    reranker.close()
    logger.close()

    rrf_order = [r.candidate_id for r in IdentityReranker().rerank(ctx, payloads)]
    model_order = [r.candidate_id for r in ranked]
    assert model_order != rrf_order  # the model really reordered (else the test says nothing)
    (frame,) = list(iter_training_frames(tmp_path))
    by_id = dict(zip(frame.candidate_ids, frame.rrf_position.tolist(), strict=True))
    assert [c for c, _ in sorted(by_id.items(), key=lambda kv: kv[1])] == rrf_order
    pre = dict(zip(frame.candidate_ids, frame.rank_pre_postprocess.tolist(), strict=True))
    assert [c for c, _ in sorted(pre.items(), key=lambda kv: kv[1])] == model_order
