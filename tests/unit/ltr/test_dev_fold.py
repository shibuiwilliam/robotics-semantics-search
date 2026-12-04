"""The train / val fold loop over the real orchestrator (scripted backend)."""

from __future__ import annotations

import pytest

from robosearch.ltr._dev.fold import ranker_values, run_fold
from robosearch.ltr._dev.guards import DevInputError
from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.metrics import episode_of
from robosearch.schemas import RankingProfile
from tests.integration.contract_support import episode_id_of
from tests.unit.ltr.test_dev_support import (
    JA_TEXTS,
    TEST_EPS,
    TRAIN_EPS,
    VAL_EPS,
    GradeScorer,
    docs_for,
    fake_stack,
    grades_for,
    make_fold,
    make_qrels,
    make_query,
    ranking,
    split_of,
)

pytestmark = pytest.mark.unit
CFG = load_eval_config()
SD, SA = RankingProfile.scene_discovery, RankingProfile.sensor_anomaly_debug


def _world():
    train, val = make_fold("train", TRAIN_EPS), make_fold("val", VAL_EPS)
    docs = docs_for(train.all_eps + val.all_eps + TEST_EPS)
    # a ranking over every fold: the scene block LAST in the train fold (a planted bad baseline)
    order = [p for p in RankingProfile if p is not SD] + [SD]
    ids = (
        ranking(train, order)
        + ranking(val, order)
        + [
            s
            for e in TEST_EPS
            for s in (f"{episode_id_of(e)}:sliding_2s:{e * 10 + k:04d}" for k in (0, 1))
        ]
    )
    stack, backend = fake_stack(docs, {"bm25f": ids})
    seed = train.fillers[0]
    q = make_query(SD, seed, 0, "train", text=JA_TEXTS[0])
    qrels = make_qrels([q], {q.query_id: grades_for(train, SD)})
    return stack, backend, qrels, q, train


def test_the_pool_is_the_train_fold_minus_the_seed_episode() -> None:
    stack, _, qrels, q, _ = _world()
    run = run_fold(stack, qrels=qrels, queries=[q], fold="train", cfg=CFG)
    (rec,) = run.records
    assert not rec.empty_pool
    eps = {episode_of(s) for s in rec.pool_ids}
    assert q.seed_episode_id not in eps
    assert all(split_of(int(e[-4:])) == "train" for e in eps)  # train-fold episodes only
    assert rec.n_before_filter > len(rec.pool_ids)  # val and test candidates were filtered out
    assert set(rec.lists) == {"rrf", "rrf_nms_only"}


def test_a_query_of_another_split_is_refused() -> None:
    stack, _, qrels, q, _ = _world()
    val_q = make_query(SD, VAL_EPS[-1], 1, "val", text=JA_TEXTS[1])
    with pytest.raises(DevInputError, match="split"):
        run_fold(stack, qrels=qrels, queries=[q, val_q], fold="train", cfg=CFG)
    with pytest.raises(DevInputError, match="split"):
        run_fold(stack, qrels=qrels, queries=[q], fold="val", cfg=CFG)


def test_the_test_fold_is_refused_before_any_search() -> None:
    stack, backend, qrels, _, _ = _world()
    test_q = make_query(SD, TEST_EPS[0], 2, "test", text=JA_TEXTS[2])
    with pytest.raises(DevInputError, match="test"):
        run_fold(stack, qrels=qrels, queries=[test_q], fold="test", cfg=CFG)
    assert backend.requests == []


def test_a_val_fold_pool_holds_val_episodes_only() -> None:
    stack, _, _, _, _ = _world()
    q = make_query(SD, VAL_EPS[5], 3, "val", text=JA_TEXTS[3])
    train, val = make_fold("train", TRAIN_EPS), make_fold("val", VAL_EPS)
    qrels = make_qrels([q], {q.query_id: grades_for(val, SD)})
    run = run_fold(stack, qrels=qrels, queries=[q], fold="val", cfg=CFG)
    (rec,) = run.records
    assert all(split_of(int(episode_of(s)[-4:])) == "val" for s in rec.pool_ids)
    assert train.all_eps  # (the train fold exists in the backend but is never a candidate here)


def test_scorers_add_lists_for_their_profile_only_and_beat_the_planted_baseline() -> None:
    stack, _, _, _, train = _world()
    qs = [make_query(SD, e, i, "train", text=JA_TEXTS[i]) for i, e in enumerate(train.fillers[:3])]
    qa = make_query(SA, train.fillers[3], 9, "train", text=JA_TEXTS[4])
    grades = {q.query_id: grades_for(train, q.profile) for q in [*qs, qa]}
    qrels = make_qrels([*qs, qa], grades)
    scorer = GradeScorer(grades, lambda qid: qid)
    scorer.profile = SD
    run = run_fold(
        stack,
        qrels=qrels,
        queries=[*qs, qa],
        fold="train",
        cfg=CFG,
        scorers={"model": scorer},
        scorer_profile=SD,
    )
    by_q = {r.query_id: r for r in run.records}
    assert all("model" in by_q[q.query_id].lists for q in qs)
    assert "model" not in by_q[qa.query_id].lists  # another profile: no model list
    vals = ranker_values(run, CFG)
    scene_ids = [q.query_id for q in qs]
    model = [vals.mrr["model"][i] for i in scene_ids]
    rrf = [vals.mrr["rrf"][i] for i in scene_ids]
    assert all(m == 1.0 for m in model) and all(r is not None and r < 1.0 for r in rrf)
    assert all(vals.ndcg["model"][i] > vals.ndcg["rrf"][i] for i in scene_ids)  # type: ignore[operator]
    assert vals.meta[scene_ids[0]].profile == "scene_discovery"
    assert vals.meta[scene_ids[0]].lang == "ja" and vals.meta[scene_ids[0]].kind == "text"
    assert vals.meta[scene_ids[0]].cluster == qs[0].seed_episode_id


def test_a_query_without_a_candidate_is_an_empty_pool_with_no_value() -> None:
    stack, backend, qrels, q, _ = _world()
    backend.script = {"bm25f": []}
    run = run_fold(stack, qrels=qrels, queries=[q], fold="train", cfg=CFG)
    (rec,) = run.records
    assert rec.empty_pool
    vals = ranker_values(run, CFG)
    assert q.query_id not in vals.ndcg.get("rrf", {})  # undefined, not zero
