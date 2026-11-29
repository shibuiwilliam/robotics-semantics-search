"""Local MLflow store round-trip (offline, tmp_path only, environment untouched)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr._training.tracking import _check_no_paths  # pyright: ignore[reportPrivateUsage]
from robosearch.ltr.trainer import (
    TrainedModel,
    TrainingSet,
    experiment_name,
    find_runs,
    load_model,
    log_run,
    model_name,
    train_profile,
)
from robosearch.schemas.ltr import RankingProfile, feature_spec_hash
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

PROFILE = RankingProfile.scene_discovery
ENV = "MLFLOW_ALLOW_FILE_STORE"


@pytest.fixture(scope="module")
def ts() -> TrainingSet:
    return make_training_set(seed=1, queries={"train": 30, "val": 10, "test": 20})


@pytest.fixture(scope="module")
def model(ts: TrainingSet) -> TrainedModel:
    return train_profile(
        ts, PROFILE, make_config(num_boost_round=15), feature_mask=["bm25_entities"]
    )


def test_file_store_round_trip(tmp_path: Path, ts: TrainingSet, model: TrainedModel) -> None:
    env_before = dict(os.environ)
    uri = (tmp_path / "mlruns").as_uri()
    run_id = log_run(model, ts, tracking_uri=uri, run_name="smoke", extra_tags={"note": "unit"})
    assert dict(os.environ) == env_before and ENV not in os.environ  # opt-in restored

    runs = find_runs(model.config, PROFILE, tracking_uri=uri)
    assert [r.run_id for r in runs] == [run_id]
    run = runs[0]
    assert run.params["feature_spec_hash"] == feature_spec_hash()
    assert run.params["dataset_fingerprint"] == ts.fingerprint()
    assert run.params["leakage_mask"] == "bm25_entities"
    assert run.params["profile"] == PROFILE.value and run.params["seed"] == "3"
    assert run.params["trainer_config_sha256"] == model.config_sha256
    assert run.tags["robosearch.model_name"] == "robosearch-ltr-scene_discovery"
    assert run.tags["robosearch.stage"] == "candidate" and run.tags["note"] == "unit"
    assert run.metrics["test_ndcg_at_10"] == pytest.approx(model.metrics["test"]["ndcg@10"])
    assert run.metrics["rrf_test_ndcg_at_10"] == pytest.approx(
        model.baseline_metrics["test"]["ndcg@10"]
    )
    assert "val_mrr" in run.metrics and "train_ndcg_at_5" in run.metrics
    assert "search_val_ndcg_at_10" in run.metrics
    assert not any(v.startswith(("/", "file:", "~")) for v in {**run.params, **run.tags}.values())
    assert not any(str(tmp_path) in v for v in run.params.values())

    back = load_model(run_id, model.config, tracking_uri=uri)
    assert np.allclose(back.predict(ts.X), model.predict(ts.X), atol=1e-9, rtol=0)
    assert back.dataset_fingerprint == ts.fingerprint() and back.mask == ("bm25_entities",)
    assert dict(os.environ) == env_before


def test_two_runs_are_listed_newest_first_and_per_profile(
    tmp_path: Path, ts: TrainingSet, model: TrainedModel
) -> None:
    uri = (tmp_path / "mlruns").as_uri()
    first = log_run(model, ts, tracking_uri=uri)
    second = log_run(model, ts, tracking_uri=uri)
    assert [r.run_id for r in find_runs(model.config, PROFILE, tracking_uri=uri)] == [second, first]
    assert find_runs(model.config, RankingProfile.sim_config_match, tracking_uri=uri) == []
    assert experiment_name(model.config, PROFILE) == "robosearch-ltr-scene_discovery"
    assert model_name("sim_config_match") == "robosearch-ltr-sim_config_match"


def test_default_store_is_data_dir_mlruns(ts: TrainingSet, model: TrainedModel) -> None:
    from robosearch.settings import get_settings

    run_id = log_run(model, ts)  # tracking_uri None -> Settings.mlflow_dir (tmp data dir)
    assert (get_settings().mlflow_dir).is_dir()
    assert str(get_settings().data_dir) in str(get_settings().mlflow_dir)
    assert load_model(run_id, model.config).best_iteration == model.best_iteration


def test_sqlite_store_works_too(tmp_path: Path, ts: TrainingSet, model: TrainedModel) -> None:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_run(model, ts, tracking_uri=uri)
    assert (tmp_path / "artifacts").is_dir()  # explicit artifact root, not ./mlartifacts
    back = load_model(run_id, model.config, tracking_uri=uri)
    assert np.allclose(back.predict(ts.X), model.predict(ts.X), atol=1e-9, rtol=0)


def test_log_run_refuses_a_foreign_training_set_and_servers(
    tmp_path: Path, ts: TrainingSet, model: TrainedModel
) -> None:
    other = make_training_set(seed=9, queries={"train": 5, "val": 3, "test": 3})
    with pytest.raises(ValueError, match="fingerprint"):
        log_run(model, other, tracking_uri=(tmp_path / "m").as_uri())
    with pytest.raises(ValueError, match="no server"):
        log_run(model, ts, tracking_uri="http://localhost:5000")


def test_path_like_values_are_refused() -> None:
    _check_no_paths({"ok": "robosearch-ltr", "hash": "ab12"})
    for bad in ("/abs/path", "~/x", "file:///x", "sqlite:///x.db", "C:\\x"):
        with pytest.raises(ValueError, match="path-like"):
            _check_no_paths({"k": bad})
