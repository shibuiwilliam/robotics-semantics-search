"""LambdaMART training: planted signal, leakage ablation, determinism, split safety, artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr.trainer import (
    LGBMParams,
    ModelArtifactError,
    SearchConfig,
    SplitLeakError,
    TrainedModel,
    TrainingSet,
    TrainingSetError,
    config_sha256,
    evaluate,
    resolve_num_threads,
    train_profile,
    train_with_ablation,
)
from robosearch.schemas.ltr import RankingProfile, feature_names
from robosearch.settings import clear_settings_cache
from tests.unit.ltr.test_trainer_support import PLANTED, make_config, make_training_set

PROFILE = RankingProfile.sensor_anomaly_debug
NDCG = "ndcg@10"


def _kw(ts: TrainingSet, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "X": ts.X,
        "y": ts.y,
        "query_ids": ts.query_ids,
        "episode_ids": ts.episode_ids,
        "splits": ts.splits,
        "weights": ts.weights,
        "seed_episode_ids": ts.seed_episode_ids,
        "rank_pre": ts.rank_pre,
    }
    base.update(over)
    return base


@pytest.fixture(scope="module")
def ts() -> TrainingSet:
    return make_training_set(seed=0)


@pytest.fixture(scope="module")
def full(ts: TrainingSet) -> TrainedModel:
    return train_profile(ts, PROFILE, make_config())


# ------------------------------------------------------------------------ planted signal
def test_model_beats_the_random_rrf_baseline_on_heldout_test(full: TrainedModel) -> None:
    model, rrf = full.metrics["test"], full.baseline_metrics["test"]
    assert model[NDCG] >= rrf[NDCG] + 0.15, (model, rrf)
    assert model["mrr"] >= rrf["mrr"] + 0.10
    assert model["recall@10"] >= rrf["recall@10"] + 0.10
    assert model["n_queries"] == 60.0
    # the planted feature carries the gain
    imp = full.feature_importance()
    assert max(imp, key=lambda k: imp[k]) == PLANTED


def test_masking_the_planted_feature_removes_the_gain(ts: TrainingSet, full: TrainedModel) -> None:
    masked = train_profile(ts, PROFILE, make_config(), feature_mask=[PLANTED])
    rrf = masked.baseline_metrics["test"][NDCG]
    assert masked.mask == (PLANTED,) and PLANTED not in masked.used_features
    assert masked.metrics["test"][NDCG] <= rrf + 0.05, "masked model must not beat the baseline"
    assert full.metrics["test"][NDCG] >= masked.metrics["test"][NDCG] + 0.15


def test_mask_is_honoured_by_predict(ts: TrainingSet) -> None:
    masked = train_profile(ts, PROFILE, make_config(), feature_mask=[PLANTED])
    x2 = ts.X.copy()
    x2[:, ts.feature_index(PLANTED)] = np.random.default_rng(0).normal(size=ts.n_rows)
    assert np.array_equal(masked.predict(ts.X), masked.predict(x2))


def test_ablation_pair_uses_the_leakage_report_mask_by_default(ts: TrainingSet) -> None:
    res = train_with_ablation(ts, PROFILE, make_config(num_boost_round=5))
    assert res.mask == tuple(sorted(ablation_feature_mask(PROFILE)))
    assert res.masked.mask == res.mask and res.full.mask == ()
    explicit = train_with_ablation(ts, PROFILE, make_config(num_boost_round=5), mask=[PLANTED])
    assert explicit.mask == (PLANTED,)
    assert isinstance(explicit.test_ndcg_drop(), float)
    same = train_with_ablation(ts, PROFILE, make_config(num_boost_round=5), mask=[])
    assert same.masked is same.full  # empty mask: nothing to ablate


def test_mask_validation(ts: TrainingSet) -> None:
    with pytest.raises(ValueError, match="unknown features"):
        train_profile(ts, PROFILE, make_config(), feature_mask=["nope"])
    with pytest.raises(ValueError, match="every feature"):
        train_profile(ts, PROFILE, make_config(), feature_mask=list(feature_names()))


# ------------------------------------------------------------------------- determinism
def test_same_seed_same_model_single_thread(ts: TrainingSet, full: TrainedModel) -> None:
    again = train_profile(ts, PROFILE, make_config())
    assert again.model_text() == full.model_text()
    assert again.metrics == full.metrics
    assert again.best_iteration == full.best_iteration
    assert np.array_equal(again.predict(ts.X), full.predict(ts.X))


def test_different_seed_changes_the_model(ts: TrainingSet, full: TrainedModel) -> None:
    other = train_profile(ts, PROFILE, make_config(seed=4))
    assert other.model_text() != full.model_text()  # sub-sampling is seeded, not constant


def test_multi_thread_runs_are_reproducible_with_a_fixed_thread_count(ts: TrainingSet) -> None:
    a = train_profile(ts, PROFILE, make_config(num_threads=2))
    b = train_profile(ts, PROFILE, make_config(num_threads=2))
    assert a.num_threads == 2
    assert a.model_text() == b.model_text()
    assert a.metrics == b.metrics
    # observed finding (deterministic=True): the trees do not even depend on the thread count
    one = train_profile(ts, PROFILE, make_config(num_threads=1))
    assert a.model_text().split("end of trees")[0] == one.model_text().split("end of trees")[0]


def test_threads_resolve_from_config_then_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_num_threads(make_config(num_threads=3)) == 3
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "2")
    clear_settings_cache()
    assert resolve_num_threads(make_config(num_threads=None)) == 2


# ----------------------------------------------------------------------------- split safety
def test_train_refuses_a_leaky_split(ts: TrainingSet) -> None:
    eids = ts.episode_ids.copy()
    eids[int(np.flatnonzero(ts.splits == "test")[0])] = eids[
        int(np.flatnonzero(ts.splits == "train")[0])
    ]
    with pytest.raises(SplitLeakError):
        train_profile(TrainingSet(**_kw(ts, episode_ids=eids)), PROFILE, make_config())


def test_test_rows_never_reach_the_booster(ts: TrainingSet, full: TrainedModel) -> None:
    rng = np.random.default_rng(5)
    test_rows = ts.splits == "test"
    x2, y2 = ts.X.copy(), ts.y.copy()
    x2[test_rows] = rng.normal(size=x2[test_rows].shape)
    y2[test_rows] = rng.integers(0, 5, size=int(test_rows.sum()))
    changed = train_profile(TrainingSet(**_kw(ts, X=x2, y=y2)), PROFILE, make_config())
    assert changed.model_text() == full.model_text()
    assert changed.metrics["test"] != full.metrics["test"]  # only the REPORT sees the test split


def test_val_split_drives_early_stopping(ts: TrainingSet) -> None:
    cfg = make_config(num_boost_round=300, early_stopping_rounds=5)
    m = train_profile(ts, PROFILE, cfg)
    assert m.best_iteration < 300 and m.booster.num_trees() == m.best_iteration
    assert m.search_results[0][f"val_{NDCG}"] > 0.0
    # shuffle val labels: a different val split gives a different stopping point / model
    y2 = ts.y.copy()
    val = ts.splits == "val"
    y2[val] = np.random.default_rng(1).permutation(y2[val])
    other = train_profile(TrainingSet(**_kw(ts, y=y2)), PROFILE, cfg)
    assert other.model_text() != m.model_text()


def test_empty_train_or_val_is_an_error(ts: TrainingSet) -> None:
    no_val = ts.select(ts.splits != "val")
    with pytest.raises(TrainingSetError, match="val split is empty"):
        train_profile(no_val, PROFILE, make_config())
    no_train = ts.select(ts.splits != "train")
    with pytest.raises(TrainingSetError, match="train split is empty"):
        train_profile(no_train, PROFILE, make_config())


# -------------------------------------------------------------------------- knobs
def test_sample_weights_are_used(ts: TrainingSet, full: TrainedModel) -> None:
    w = np.ones(ts.n_rows)
    w[ts.splits == "train"] = np.random.default_rng(2).uniform(
        0.2, 5.0, size=int((ts.splits == "train").sum())
    )
    weighted = train_profile(TrainingSet(**_kw(ts, weights=w)), PROFILE, make_config())
    assert weighted.model_text() != full.model_text()


def test_rank_xendcg_objective_trains(ts: TrainingSet) -> None:
    m = train_profile(ts, PROFILE, make_config(objective="rank_xendcg"))
    assert m.metrics["test"][NDCG] >= m.baseline_metrics["test"][NDCG] + 0.10
    assert "rank_xendcg" in m.model_text()


def test_monotone_constraint_is_enforced(ts: TrainingSet) -> None:
    cfg = make_config(monotone_constraints={PROFILE.value: {PLANTED: 1}})
    m = train_profile(ts, PROFILE, cfg)
    grid = np.tile(ts.X[:50], (1, 1))
    j = ts.feature_index(PLANTED)
    prev = None
    for v in np.linspace(-2.0, 3.0, 25):
        g = grid.copy()
        g[:, j] = v
        s = m.predict(g)
        if prev is not None:
            assert np.all(s >= prev - 1e-12)
        prev = s
    free = train_profile(ts, PROFILE, make_config())
    assert free.model_text() != m.model_text()
    # a constraint on a masked feature is dropped, not an error
    train_profile(ts, PROFILE, cfg, feature_mask=[PLANTED])


def test_config_search_is_seeded_bounded_and_picks_the_best_val(ts: TrainingSet) -> None:
    cfg = make_config(
        num_boost_round=20,
        search=SearchConfig(
            max_configs=4, seed=1, space={"num_leaves": [3, 7, 15], "learning_rate": [0.05, 0.2]}
        ),
    )
    a = train_profile(ts, PROFILE, cfg)
    b = train_profile(ts, PROFILE, cfg)
    assert len(a.search_results) == 4
    assert [r["params"] for r in a.search_results] == [r["params"] for r in b.search_results]
    assert a.search_results[0]["params"] == cfg.params.model_dump()  # base config first
    assert len({json.dumps(r["params"], sort_keys=True) for r in a.search_results}) == 4
    vals = [r[f"val_{NDCG}"] for r in a.search_results]
    assert a.chosen_params == a.search_results[int(np.argmax(vals))]["params"]  # ties: lower index
    assert a.model_text() == b.model_text()
    one = train_profile(ts, PROFILE, make_config(num_boost_round=20))
    assert len(one.search_results) == 1


def test_time_budget_stops_training_and_is_reported(ts: TrainingSet) -> None:
    cfg = make_config(
        time_budget_sec=1e-9,
        search=SearchConfig(max_configs=3, space={"num_leaves": [3, 15, 31]}),
    )
    m = train_profile(ts, PROFILE, cfg)
    assert m.stopped_by_budget and m.best_iteration >= 1
    assert len(m.search_results) == 1  # the search stopped after the first config
    assert not make_config().time_budget_sec


# -------------------------------------------------------------------------- artifact
def test_artifact_round_trip_and_sidecar(
    tmp_path: Path, ts: TrainingSet, full: TrainedModel
) -> None:
    out = full.save(tmp_path / "art")
    assert sorted(p.name for p in out.iterdir()) == ["model.json", "model.txt"]
    back = TrainedModel.load(out)
    assert np.allclose(back.predict(ts.X), full.predict(ts.X), atol=1e-12, rtol=0)
    side = json.loads((out / "model.json").read_text())
    for key in (
        "profile", "feature_names", "feature_spec_hash", "objective", "trainer_config",
        "trainer_config_sha256", "dataset_fingerprint", "seed", "metrics", "mask", "num_threads",
    ):  # fmt: skip
        assert key in side
    assert side["profile"] == PROFILE.value and side["feature_names"] == list(feature_names())
    assert side["dataset_fingerprint"] == ts.fingerprint()
    assert side["trainer_config_sha256"] == config_sha256(full.config)
    assert str(tmp_path) not in json.dumps(side), "no absolute path in the sidecar"
    assert evaluate(back, ts, "test") == full.metrics["test"]


def test_load_refuses_a_stale_or_tampered_artifact(tmp_path: Path, full: TrainedModel) -> None:
    out = full.save(tmp_path / "art")
    side = json.loads((out / "model.json").read_text())

    def write(**over: object) -> Path:
        d = tmp_path / f"v{len(over)}{''.join(over)}"
        d.mkdir()
        (d / "model.txt").write_text((out / "model.txt").read_text())
        (d / "model.json").write_text(json.dumps({**side, **over}))
        return d

    with pytest.raises(ModelArtifactError, match="another FEATURE_SPEC"):
        TrainedModel.load(write(feature_spec_hash="0" * 64))
    with pytest.raises(ModelArtifactError, match="config hash"):
        TrainedModel.load(write(trainer_config_sha256="0" * 64))
    with pytest.raises(ModelArtifactError, match="schema"):
        TrainedModel.load(write(schema="x"))
    with pytest.raises(ModelArtifactError, match="cannot read"):
        TrainedModel.load(tmp_path / "missing")


def test_predict_validates_its_input(full: TrainedModel, ts: TrainingSet) -> None:
    with pytest.raises(ValueError, match="shape"):
        full.predict(ts.X[:, :3])
    bad = ts.X[:2].copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        full.predict(bad)


def test_evaluate_rejects_a_foreign_feature_spec(full: TrainedModel, ts: TrainingSet) -> None:
    object.__setattr__(ts, "spec_hash", "0" * 64)
    try:
        with pytest.raises(ValueError, match="FEATURE_SPEC"):
            evaluate(full, ts, "test")
    finally:
        object.__setattr__(ts, "spec_hash", full.spec_hash)


def test_lgbm_params_defaults_are_valid() -> None:
    assert LGBMParams().num_leaves >= 2
