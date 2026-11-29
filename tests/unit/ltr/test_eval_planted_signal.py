"""Planted-signal end-to-end check: can the harness tell a good reranker from a bad one?

Synthetic queries with planted grades go through ``build_profile_quality`` (metrics, cluster
bootstrap, targets, verdict) and ``build_report`` (schema, digest). A deliberately good reranker
must PASS, a deliberately bad one and a no-op one must FAIL, an unjudged Tier 2 must be
not_evaluable, and a model that is only good where the label rule is exposed (masked model bad)
must be CONDITIONAL.
"""

from __future__ import annotations

from typing import Any

import pytest

from robosearch.ltr._eval.quality import ProfileQuality, build_profile_quality
from robosearch.ltr._eval.report import build_report, validate_report
from robosearch.ltr._eval.scoring import QueryRecord

from .test_eval_planted import bad, good, planted_records, same, shuffled
from .test_eval_support import cfg, spans

pytestmark = pytest.mark.unit

CFG = cfg()
SPANS = spans()


def quality(
    profile: str, records: list[QueryRecord], gt: Any, *, mask_empty: bool = False
) -> ProfileQuality:
    return build_profile_quality(
        profile=profile,
        records=records,
        dropped=[],
        cfg=CFG,
        spans=SPANS,
        gt=gt,
        tier2=None,
        mask_empty=mask_empty,
        div_random=0.5,
    )


def verdict(pq: ProfileQuality) -> str:
    return str(pq.block["_decision"].verdict)


def test_a_good_reranker_passes() -> None:
    recs, gt = planted_records("scene_discovery", model=good, masked=good)
    pq = quality("scene_discovery", recs, gt)
    d = pq.block["_decision"]
    assert d.verdict == "PASS", d.reasons
    t1 = pq.block["tier1"]["delta"]
    assert t1["ndcg@10"]["ci95"][0] > 0.0 and t1["mrr"]["ci95"][0] > 0.0
    assert pq.block["tier1"]["model"]["ndcg@10"] > pq.block["tier1"]["rrf"]["ndcg@10"]
    assert pq.block["tier2"]["coverage"]["rrf"]["top10_coverage"] == 1.0


def test_a_bad_reranker_fails() -> None:
    recs, gt = planted_records("scene_discovery", model=bad, masked=bad)
    pq = quality("scene_discovery", recs, gt)
    assert verdict(pq) == "FAIL"
    assert pq.block["tier1"]["delta"]["ndcg@10"]["mean"] < 0.0


def test_a_no_op_reranker_fails_because_its_delta_is_not_positive() -> None:
    recs, gt = planted_records("scene_discovery", model=same, masked=same)
    pq = quality("scene_discovery", recs, gt)
    assert verdict(pq) == "FAIL"
    assert pq.block["tier1"]["delta"]["ndcg@10"]["mean"] == 0.0


def test_a_random_reranker_is_not_a_pass() -> None:
    recs, gt = planted_records("scene_discovery", model=shuffled, masked=shuffled, seed=5)
    assert verdict(quality("scene_discovery", recs, gt)) != "PASS"


def test_good_model_with_a_bad_masked_model_is_conditional() -> None:
    recs, gt = planted_records("scene_discovery", model=good, masked=bad)
    pq = quality("scene_discovery", recs, gt)
    d = pq.block["_decision"]
    assert d.verdict == "CONDITIONAL" and d.rule_relearning is True


def test_an_unjudged_tier2_is_not_evaluable_even_for_a_perfect_model() -> None:
    recs, gt = planted_records("scene_discovery", model=good, masked=good, judged_share=0.5)
    pq = quality("scene_discovery", recs, gt)
    assert verdict(pq) == "not_evaluable"
    assert pq.block["tier2"]["coverage"]["rrf"]["top10_coverage"] < 0.95
    assert pq.block["_decision"].t1_strict is True  # the Tier 1 evidence is still reported


def test_baseline_only_run_has_no_model_rows_and_is_not_evaluable() -> None:
    recs, gt = planted_records("scene_discovery", model=None)
    pq = quality("scene_discovery", recs, gt)
    assert pq.block["tier1"]["model"] is None and pq.block["tier1"]["masked"] is None
    assert pq.block["tier1"]["delta"] == {}
    assert verdict(pq) == "not_evaluable"
    assert pq.block["tier1"]["rrf"]["ndcg@10"] is not None
    assert pq.block["n"]["tier1_test"] == 80 and pq.block["n"]["tier1_defined_ndcg"] > 0


def test_too_few_queries_is_underpowered() -> None:
    recs, gt = planted_records("scene_discovery", n1=30, model=good, masked=good)
    pq = quality("scene_discovery", recs, gt)
    assert verdict(pq) == "not_evaluable"
    assert any("underpowered" in r for r in pq.block["_decision"].reasons)


def test_empty_pools_are_counted_dropped_and_block_the_verdict_when_too_many() -> None:
    recs, gt = planted_records("scene_discovery", n1=80, model=good, masked=good)
    emptied: list[QueryRecord] = []
    n = 0
    for r in recs:
        if r.tier == 1 and n < 14:
            n += 1
            emptied.append(
                QueryRecord(
                    tier=1,
                    query_id=r.query_id,
                    profile=r.profile,
                    cluster=r.cluster,
                    pool_ids=(),
                    n_before_filter=0,
                    lists={},
                    display=r.display,
                )
            )
        else:
            emptied.append(r)
    pq = quality("scene_discovery", emptied, gt)
    assert pq.block["n"]["empty_pool_tier1"] == 14 and pq.block["n"]["tier1_test"] == 80
    assert verdict(pq) == "not_evaluable"  # 14 / 80 = 17.5% > 15% (ADR-0009 addendum A1)
    reasons = [d["reason"] for d in pq.block["dropped_queries"]]
    assert reasons.count("empty_pool") == 14


def test_same_inputs_give_the_same_numbers_bit_for_bit() -> None:
    recs, gt = planted_records("scene_discovery", model=good, masked=good)
    a = quality("scene_discovery", recs, gt)
    b = quality("scene_discovery", recs, gt)
    assert a.block["tier1"] == b.block["tier1"]
    assert a.block["tier2"] == b.block["tier2"]
    assert a.per_query == b.per_query


def test_the_report_validates_and_its_digest_ignores_latency_and_host() -> None:
    recs, gt = planted_records("scene_discovery", model=good, masked=good)
    pq = quality("scene_discovery", recs, gt)
    kwargs: dict[str, Any] = dict(
        run_id="p3-eval-test",
        inputs={
            "tier1": {
                "version": "v",
                "manifest_sha256": "x",
                "config_sha256": "y",
                "n_test_queries_by_profile": {},
            },
            "tier2": {"queries_sha256": "q", "qrels_files": {}, "judge_partition_id": "p"},
            "index": {"name": "i", "manifest_sha256": "m", "corpus_fingerprint": "c"},
            "configs": {},
            "models": {},
            "query_vectors_sha256": "v",
        },
        settings=CFG.settings_block(0.8),
        profiles={"scene_discovery": pq},
        lists_digests={"scene_discovery": "abc"},
    )
    r1 = build_report(
        generated_at="2026-01-01T00:00:00+00:00",
        host={"chip": "a", "os": "b", "load_avg_start": 0.1, "load_avg_end": 0.2},
        latency={"scene_discovery": {"p95": 1.0}},
        **kwargs,
    )
    r2 = build_report(
        generated_at="2027-02-02T00:00:00+00:00",
        host={"chip": "z", "os": "y", "load_avg_start": 9.0, "load_avg_end": 8.0},
        latency={"scene_discovery": {"p95": 999.0}},
        **kwargs,
    )
    assert r1["quality_digest"] == r2["quality_digest"]
    kwargs["lists_digests"] = {"scene_discovery": "different lists"}
    r3 = build_report(
        generated_at="2026-01-01T00:00:00+00:00",
        host={"chip": "a", "os": "b", "load_avg_start": 0.1, "load_avg_end": 0.2},
        **kwargs,
    )
    assert r3["quality_digest"] != r1["quality_digest"]  # the displayed lists are covered
    validate_report(r1)


def test_mining_and_sim_blocks_carry_their_ground_truth_metrics() -> None:
    recs, gt = planted_records("training_data_mining", model=good, masked=good)
    pq = quality("training_data_mining", recs, gt)
    div = pq.block["diversity"]
    assert div["div_random"] == 0.5 and div["gain_vs_unranked"] is not None
    assert pq.block["corrupted"]["tier1"]["count"] == 0  # every planted rollout is clean
    assert pq.block["corrupted"]["tier1"]["rate"] == 0.0
    assert pq.block["targets"]["corrupted_rate"]["status"] == "met"
    recs, gt = planted_records("sim_config_match", model=good, masked=good)
    pq = quality("sim_config_match", recs, gt)
    pe = pq.block["param_error"]
    assert pe["pe_oracle"] is not None and pe["pe"] is not None
    assert pe["pe_oracle"] <= pe["pe_rrf"] + 1e-12  # the oracle is the best possible list


def test_recall_target_is_unattainable_when_even_the_oracle_cannot_reach_it() -> None:
    from dataclasses import replace

    recs, gt = planted_records("sensor_anomaly_debug", model=good, masked=good)
    # attainable: every relevant episode is in the pool, the oracle shows them all
    ok = quality("sensor_anomaly_debug", recs, gt)
    assert ok.block["tier1"]["oracle"]["recall_episode@50"] == 1.0
    assert ok.block["targets"]["recall_episode@50"]["status"] in ("met", "not_met")
    # unattainable: half of the relevant episodes were never retrieved into any pool
    ghosts = [
        replace(
            r,
            relevant_episodes=r.relevant_episodes
            | frozenset(
                f"01JDK3M9Q2R7T5V8X1ZB4D{j:04d}" for j in range(len(r.relevant_episodes) + 1)
            ),
        )
        if r.tier == 1
        else r
        for r in recs
    ]
    pq = quality("sensor_anomaly_debug", ghosts, gt)
    target = pq.block["targets"]["recall_episode@50"]
    assert pq.block["tier1"]["oracle"]["recall_episode@50"] < 0.9
    assert target["status"] == "unattainable_on_corpus"
    assert target["oracle_value"] == pq.block["tier1"]["oracle"]["recall_episode@50"]
    # the model's own value is still reported next to it
    assert target["value"] is not None and target["value"] <= target["oracle_value"] + 1e-12


def test_pool_size_statistics_are_reported() -> None:
    recs, gt = planted_records("scene_discovery", model=good)
    n = quality("scene_discovery", recs, gt).block["n"]
    assert n["pool_size_tier1"]["median"] == 12.0 and n["pool_size_tier2"]["max"] == 12
    assert n["pool_size_tier1"]["fused_before_filter_median"] == 17.0


def test_bootstrap_clusters_are_seed_episodes_on_tier1_and_twin_pairs_on_tier2() -> None:
    recs, gt = planted_records("scene_discovery", n1=80, n2=40, model=good, masked=good)
    pq = quality("scene_discovery", recs, gt)
    for metric in ("ndcg@10", "mrr"):
        t1 = pq.block["tier1"]["delta"][metric]
        t2 = pq.block["tier2"]["delta"][metric]
        assert t1["n_clusters"] == 40 and t1["n_queries"] <= 80  # two queries per seed episode
        assert t2["n_clusters"] == 20 and t2["n_queries"] <= 40  # EN / JA twin pairs
    assert pq.block["tier1"]["masked_delta"]["ndcg@10"]["n_clusters"] == 40


def test_a_ranker_that_misses_every_relevant_item_scores_zero_it_is_never_skipped() -> None:
    """The skip rule reads the pool, not the list: a cut list without a relevant item has RR 0."""
    from dataclasses import replace

    from robosearch.ltr._eval.scoring import RankedList

    recs, gt = planted_records("scene_discovery", n1=80, model=good, masked=good)
    cut: list[QueryRecord] = []
    for r in recs:
        if r.tier == 1:
            rrf_ids = tuple(sorted(r.pool_ids, key=lambda s: (r.grade_of.get(s, 0) >= 3, s)))[
                :4
            ]  # the baseline's top 4 contain no relevant segment (where avoidable)
            model_ids = tuple(sorted(r.pool_ids, key=lambda s: -r.grade_of.get(s, 0)))[:4]
            lists = {
                "rrf": RankedList(rrf_ids, (1.0,) * len(rrf_ids)),
                "rrf_nms_only": RankedList(rrf_ids, (1.0,) * len(rrf_ids)),
                "model": RankedList(model_ids, (1.0,) * len(model_ids)),
                "masked": RankedList(model_ids, (1.0,) * len(model_ids)),
            }
            r = replace(r, lists=lists)
        cut.append(r)
    pq = quality("scene_discovery", cut, gt)
    t1 = pq.block["tier1"]
    # the same queries are defined for every ranker, and the baseline's misses count as 0
    assert t1["rrf"]["n_mrr"] == t1["model"]["n_mrr"] == t1["masked"]["n_mrr"] > 0
    assert t1["rrf"]["n_ndcg"] == t1["model"]["n_ndcg"]
    assert t1["rrf"]["mrr"] < t1["model"]["mrr"]
    per = pq.per_query["tier1"]
    assert any(v["mrr"]["rrf"] == 0.0 and v["mrr"]["model"] == 1.0 for v in per.values())
