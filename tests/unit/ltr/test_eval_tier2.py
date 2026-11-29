"""Tier 2 under partial judgments (ADR-0009 D3, D5): condensed lists, coverage, stage B."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._eval.config import Tier2Inputs
from robosearch.ltr._eval.tier2 import (
    Tier2Data,
    Tier2DataError,
    Tier2Query,
    judge_precheck,
    load_tier2,
    score_tier2_query,
    stage_b_pairs,
)
from robosearch.ltr._labels.judge_cache import JudgeIdentity, Tier2Qrels
from robosearch.schemas import query_hash_of

from .test_eval_support import cfg, plain_display, sid

pytestmark = pytest.mark.unit

CFG = cfg()


def score(pool: list[str], shown: list[str], judged: dict[str, int]):
    return score_tier2_query(pool, shown, judged, plain_display, CFG)


def test_condensed_list_drops_unjudged_items_and_keeps_the_order() -> None:
    pool = [sid(i) for i in range(1, 7)]
    judged = {sid(1): 0, sid(3): 4, sid(5): 3}  # 2, 4, 6 are unjudged
    shown = [sid(2), sid(1), sid(4), sid(3), sid(6), sid(5)]
    s = score(pool, shown, judged)
    # condensed list: grades [0, 4, 3]; the oracle over the JUDGED pool items is [4, 3, 0]
    from robosearch.ltr._eval.metrics import dcg

    assert s.ndcg == pytest.approx(dcg([0, 4, 3], 10) / dcg([4, 3, 0], 10))
    assert s.mrr == pytest.approx(1 / 2)  # first grade >= 3 is at condensed rank 2
    # the pessimistic variant keeps the unjudged items as grade 0 in place
    assert s.ndcg_pessimistic == pytest.approx(dcg([0, 0, 0, 4, 0, 3], 10) / dcg([4, 3, 0], 10))
    assert s.mrr_pessimistic == pytest.approx(1 / 4)
    assert s.top10_coverage == pytest.approx(3 / 6)


def test_condensed_scores_are_never_below_the_pessimistic_ones() -> None:
    pool = [sid(i) for i in range(1, 9)]
    judged = {sid(2): 4, sid(5): 3, sid(8): 1}
    shown = [sid(1), sid(2), sid(3), sid(5), sid(8)]
    s = score(pool, shown, judged)
    assert s.ndcg is not None and s.ndcg_pessimistic is not None
    assert s.ndcg >= s.ndcg_pessimistic and (s.mrr or 0) >= (s.mrr_pessimistic or 0)


def test_full_coverage_makes_the_variants_agree() -> None:
    pool = [sid(i) for i in range(1, 5)]
    judged = {sid(1): 1, sid(2): 4, sid(3): 3, sid(4): 0}
    s = score(pool, list(reversed(pool)), judged)
    assert s.top10_coverage == 1.0
    assert s.ndcg == pytest.approx(s.ndcg_pessimistic)
    assert s.mrr == pytest.approx(s.mrr_pessimistic)


def test_undefined_for_the_pool_means_undefined_for_every_ranker() -> None:
    pool = [sid(1), sid(2)]
    judged = {sid(1): 2, sid(2): 1}  # no grade >= 3 in the pool
    a = score(pool, [sid(1), sid(2)], judged)
    b = score(pool, [sid(2), sid(1)], judged)
    assert a.mrr is None and b.mrr is None
    assert a.ndcg is not None and b.ndcg is not None
    zeros = score(pool, [sid(1), sid(2)], {sid(1): 0, sid(2): 0})
    assert zeros.ndcg is None and zeros.mrr is None
    nothing = score(pool, [sid(1)], {})
    assert nothing.ndcg is None and nothing.top10_coverage == 0.0


def test_mrr_ge4_is_a_diagnostic_with_its_own_skip_rule() -> None:
    pool = [sid(1), sid(2)]
    s = score(pool, [sid(1), sid(2)], {sid(1): 3, sid(2): 3})
    assert s.mrr == 1.0 and s.mrr_ge4 is None  # no grade-4 item in the pool
    s = score(pool, [sid(1), sid(2)], {sid(1): 3, sid(2): 4})
    assert s.mrr_ge4 == pytest.approx(1 / 2)


def test_coverage_is_the_judged_share_of_the_first_ten() -> None:
    pool = [sid(i) for i in range(1, 16)]
    judged = {sid(i): 2 for i in range(1, 6)}
    shown = [sid(i) for i in range(1, 16)]  # 15 displayed, only the first 10 count
    assert score(pool, shown, judged).top10_coverage == pytest.approx(5 / 10)
    assert score(pool, shown[:4], judged).top10_coverage == 1.0  # min(10, |L|) = 4


def test_stage_b_pairs_are_the_union_of_the_top10_without_a_judgment() -> None:
    q = Tier2Query("sd-en-01", "en", "scene_discovery", "text", "h1", {})
    judged = {"h1": {sid(1): 3}}
    lists = {
        ("scene_discovery", "sd-en-01"): {
            "rrf": [sid(1), sid(2), sid(3)],
            "model": [sid(3), sid(4), sid(1)],
            "masked": [sid(5)],
        }
    }
    got = stage_b_pairs(lists, {"sd-en-01": q}, judged, 2)
    # top-2 of each ranker: rrf {1, 2}, model {3, 4}, masked {5}; 1 is judged already
    assert [g["segment_id"] for g in got] == [sid(2), sid(3), sid(4), sid(5)]
    assert got[1]["rankers"] == ["model"] and got[0]["rankers"] == ["rrf"]
    assert all(g["query_hash"] == "h1" for g in got)


# ----------------------------------------------------------------------------- files / precheck
def _write_tier2(tmp: Path, *, tamper: str | None = None) -> tuple[Tier2Inputs, Tier2Qrels]:
    queries = [
        {"id": "sd-en-01", "lang": "en", "profile": "scene_discovery", "text": "alpha one"},
        {"id": "sd-ja-01", "lang": "ja", "profile": "scene_discovery", "text": "ベータ one"},
        {"id": "sd-en-02", "lang": "en", "profile": "scene_discovery", "text": "alpha two"},
        {"id": "sd-ja-02", "lang": "ja", "profile": "scene_discovery", "text": "ベータ two"},
    ]
    qdir, rdir = tmp / "queries", tmp / "qrels"
    qdir.mkdir()
    rdir.mkdir()
    qtext = yaml.safe_dump(  # pyright: ignore[reportUnknownMemberType]
        {"version": 1, "queries": queries}, allow_unicode=True
    )
    (qdir / "queries.yaml").write_text(qtext, encoding="utf-8")
    qsha = hashlib.sha256(qtext.encode()).hexdigest()
    qmap = {q["id"]: query_hash_of(q["text"]) for q in queries}
    if tamper == "hash":
        qmap["sd-en-01"] = "0" * 64
    grades: dict[tuple[str, str], int] = {}
    strata: dict[tuple[str, str], str | None] = {}
    for q in queries:
        h = qmap[q["id"]]
        for i, (g, st) in enumerate([(4, "top"), (3, "top"), (1, "hard_negative"), (2, "mid")]):
            grades[(h, sid(i + 1))] = g
            strata[(h, sid(i + 1))] = st
    identity = JudgeIdentity(
        provider="mlx_local", model="m", revision="r", prompt_version="p", options_hash="o"
    )
    qrels = Tier2Qrels(identity=identity, grades=grades, strata=strata, failed=frozenset())
    qrels.write(rdir / "qrels.jsonl")
    (rdir / "query_map.json").write_text(json.dumps(qmap), encoding="utf-8")
    files = {
        n: hashlib.sha256((rdir / n).read_bytes()).hexdigest()
        for n in ("qrels.jsonl", "query_map.json")
    }
    manifest: dict[str, Any] = {
        "version": "v1",
        "files": files,
        "partition_id": identity.partition_name(),
        "queries_sha256": qsha,
    }
    (rdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if tamper == "qrels":
        (rdir / "qrels.jsonl").write_text("{}", encoding="utf-8")
    return Tier2Inputs(queries_dir="queries", qrels_dir="qrels", queries_sha256=qsha), qrels


def test_load_tier2_verifies_hashes_and_the_query_map(tmp_path: Path) -> None:
    inputs, _ = _write_tier2(tmp_path)
    data = load_tier2(tmp_path, inputs)
    assert [q.query_id for q in data.queries] == ["sd-en-01", "sd-en-02", "sd-ja-01", "sd-ja-02"]
    assert data.queries[0].cluster == "sd-01" == data.queries[2].cluster  # EN / JA twin pair
    assert data.queries[0].query_hash == query_hash_of("alpha one")
    assert data.partition_id.startswith("m__r__p__o__")
    assert set(data.qrels_files) == {"qrels.jsonl", "query_map.json"}


def test_load_tier2_refuses_a_changed_queries_file(tmp_path: Path) -> None:
    inputs, _ = _write_tier2(tmp_path)
    bad = Tier2Inputs(queries_dir="queries", qrels_dir="qrels", queries_sha256="0" * 64)
    with pytest.raises(Tier2DataError, match=r"queries\.yaml"):
        load_tier2(tmp_path, bad)
    assert inputs.queries_sha256 != bad.queries_sha256


def test_load_tier2_refuses_a_modified_qrels_file(tmp_path: Path) -> None:
    inputs, _ = _write_tier2(tmp_path, tamper="qrels")
    with pytest.raises(Tier2DataError, match="sha256"):
        load_tier2(tmp_path, inputs)


def test_load_tier2_refuses_a_wrong_query_hash(tmp_path: Path) -> None:
    inputs, _ = _write_tier2(tmp_path, tamper="hash")
    with pytest.raises(Tier2DataError, match=r"query_hash"):
        load_tier2(tmp_path, inputs)


def test_judge_precheck_is_top_minus_hard_negative_with_a_cluster_ci(tmp_path: Path) -> None:
    inputs, _ = _write_tier2(tmp_path)
    data: Tier2Data = load_tier2(tmp_path, inputs)
    got = judge_precheck("scene_discovery", data, CFG)
    assert got is not None
    assert got["diff"] == pytest.approx((4 + 3) / 2 - 1)  # every query: top 3.5, hard negative 1
    assert got["n_queries"] == 4 and got["n_clusters"] == 2
    lo, hi = got["ci95"]
    assert lo <= got["diff"] <= hi
    assert got["annotation"] is None  # a constant positive difference: CI excludes 0
    assert judge_precheck("sim_config_match", data, CFG) is None


def test_judge_precheck_annotates_a_profile_whose_ci_includes_zero(tmp_path: Path) -> None:
    inputs, qrels = _write_tier2(tmp_path)
    data = load_tier2(tmp_path, inputs)
    flipped: dict[tuple[str, str], int] = {}
    for i, q in enumerate(data.queries):
        h = q.query_hash
        sign = i % 2  # alternate: some queries rank the hard negative above the top
        flipped[(h, sid(1))] = 4 if sign else 0
        flipped[(h, sid(3))] = 0 if sign else 4
    grades = dict(qrels.grades) | flipped
    data2 = Tier2Data(
        data.queries,
        Tier2Qrels(qrels.identity, grades, qrels.strata, frozenset()),
        data.queries_sha256,
        data.qrels_files,
        data.partition_id,
    )
    got = judge_precheck("scene_discovery", data2, CFG)
    assert got is not None and got["annotation"] == "judge_non_discriminative"
