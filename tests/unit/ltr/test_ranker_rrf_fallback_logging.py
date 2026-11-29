"""ADR-0012 D-8.3: a profile whose model is skipped (``rrf_fallback``) still logs its features.

Serving builds the ``LTRReranker`` without the models of the fallback profiles. Such a query must
be served in the ``IdentityReranker`` order and must log, exactly like any RRF-mode query, the
features, the query record (``model_version`` None) and ``rank_pre_postprocess`` = the 1-based RRF
position, because the Phase 4 promotion gate trains and evaluates on these logs. The shipped
profile served by the same reranker keeps logging the model's rank.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr.feature_logger import iter_training_frames, read_feature_logs, read_query_log
from robosearch.ltr.features import compute_features
from robosearch.ltr.ranker import LTRReranker, model_version_of
from robosearch.schemas import CandidatePayload, RankingProfile
from robosearch.search.ranker import IdentityReranker

from .test_ranker_support import PROFILE, logger_for, make_query, trained_model

pytestmark = pytest.mark.unit

FALLBACK = (RankingProfile.scene_discovery, RankingProfile.sim_config_match)


@pytest.mark.parametrize("profile", FALLBACK)
def test_a_skipped_model_serves_rrf_and_logs_the_rrf_position(
    tmp_path: Path, profile: RankingProfile
) -> None:
    logger = logger_for(tmp_path)
    # only the shipped profile has a model: the fallback profiles are not passed in (D-8.1)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, {"reaper_interval_sec": 0.0})
    ctx, payloads, _ = make_query(18, query_id=f"Q-{profile.value}", profile=profile)
    rng = np.random.default_rng(5)
    shuffled: list[CandidatePayload] = [payloads[int(i)] for i in rng.permutation(len(payloads))]
    ranked = reranker.rerank(ctx, shuffled)
    reranker.finalize(ctx, [r.candidate_id for r in ranked][:7])
    reranker.close()
    logger.close()

    rrf_order = [r.candidate_id for r in IdentityReranker().rerank(ctx, shuffled)]
    assert [p.segment_id for p in shuffled] != rrf_order  # the input order says nothing
    # served: exactly the IdentityReranker order, no model version, RRF scores
    assert [r.candidate_id for r in ranked] == rrf_order
    assert {r.model_version for r in ranked} == {None}
    by_id = {p.segment_id: p for p in shuffled}
    assert [r.score for r in ranked] == [by_id[c].rrf_score for c in rrf_order]
    assert reranker.model_version(profile) is None
    assert reranker.stats.rrf_queries == 1 and reranker.stats.model_queries == 0

    # logged: one row per candidate, features present, rank_pre = the RRF position
    logs = read_feature_logs(tmp_path, dedupe=False)
    assert len(logs) == len(shuffled)
    rows = {log.candidate_id: log for log in logs}
    assert set(rows) == set(rrf_order)
    for position, cid in enumerate(rrf_order, start=1):
        assert rows[cid].rank_pre_postprocess == position
        assert rows[cid].model_version is None
        assert rows[cid].ranking_profile is profile
        assert dict(rows[cid].features) == compute_features(ctx, by_id[cid])
    displayed = rrf_order[:7]
    assert [rows[c].rank_displayed for c in displayed] == list(range(1, 8))
    assert all(rows[c].rank_displayed is None for c in rrf_order[7:])
    (record,) = read_query_log(tmp_path)
    assert record.model_version is None and record.ranking_profile is profile
    assert record.query_vectors_ref is not None  # replayable like any other query

    # the training view (Phase 4): rank_pre equals the RRF position, as the frame builder demands
    (frame,) = list(iter_training_frames(tmp_path))
    assert list(frame.candidate_ids) == rrf_order
    assert frame.rank_pre_postprocess.tolist() == list(range(1, len(rrf_order) + 1))
    assert frame.rrf_position.tolist() == frame.rank_pre_postprocess.tolist()


def test_the_shipped_profile_of_the_same_reranker_still_serves_its_model(tmp_path: Path) -> None:
    logger = logger_for(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, {"reaper_interval_sec": 0.0})
    scene_ctx, scene_payloads, _ = make_query(
        10, query_id="Q-scene", profile=RankingProfile.scene_discovery
    )
    ctx, payloads, _ = make_query(10, query_id="Q-anomaly", profile=PROFILE)
    scene = reranker.rerank(scene_ctx, scene_payloads)
    shipped = reranker.rerank(ctx, payloads)
    reranker.finalize(scene_ctx, [r.candidate_id for r in scene])
    reranker.finalize(ctx, [r.candidate_id for r in shipped])
    reranker.close()
    logger.close()
    assert {r.model_version for r in shipped} == {model_version_of(trained_model())}
    assert {r.model_version for r in scene} == {None}
    versions = {rec.query_id: rec.model_version for rec in read_query_log(tmp_path)}
    assert versions == {"Q-scene": None, "Q-anomaly": model_version_of(trained_model())}
    logged = {(log.query_id, log.model_version) for log in read_feature_logs(tmp_path)}
    assert logged == {("Q-scene", None), ("Q-anomaly", model_version_of(trained_model()))}
