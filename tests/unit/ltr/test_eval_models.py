"""``resolve_models``: the full model and its masked twin must come from the same training run."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from robosearch.ltr._eval.data import resolve_models
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr.exporter import export_model_dir
from robosearch.ltr.trainer import TrainedModel, TrainingSet, train_profile
from robosearch.schemas.ltr import RankingProfile
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

PROFILE = RankingProfile.sim_config_match
T0 = datetime(2026, 11, 28, 12, 0, 0, 123456, tzinfo=UTC)
MASK = sorted(ablation_feature_mask(PROFILE))


@pytest.fixture(scope="module")
def ts() -> TrainingSet:
    return make_training_set(seed=0)


@pytest.fixture(scope="module")
def full(ts: TrainingSet) -> TrainedModel:
    return train_profile(ts, PROFILE, make_config(num_boost_round=8))


@pytest.fixture(scope="module")
def twin(ts: TrainingSet) -> TrainedModel:
    return train_profile(ts, PROFILE, make_config(num_boost_round=8), feature_mask=MASK)


def _export(root: Path, model: TrainedModel, seconds: int) -> None:
    export_model_dir(model, root=root, created_at=T0 + timedelta(seconds=seconds))


def test_a_twin_of_the_same_data_and_config_is_accepted(
    tmp_path: Path, full: TrainedModel, twin: TrainedModel
) -> None:
    _export(tmp_path, full, 0)
    _export(tmp_path, twin, 1)
    got = resolve_models([PROFILE], tmp_path, None)[PROFILE]
    assert got.model is not None and got.masked is not None
    assert got.info["sha256"] and got.info["masked_sha256"]
    assert got.info["dataset_fingerprint"] == full.dataset_fingerprint


def test_a_missing_twin_stays_not_run(tmp_path: Path, full: TrainedModel) -> None:
    _export(tmp_path, full, 0)
    got = resolve_models([PROFILE], tmp_path, None)[PROFILE]
    assert got.model is not None and got.masked is None and got.info["masked_sha256"] is None


def test_a_twin_trained_on_other_data_is_refused(tmp_path: Path, full: TrainedModel) -> None:
    other = train_profile(
        make_training_set(seed=1), PROFILE, make_config(num_boost_round=8), feature_mask=MASK
    )
    assert other.dataset_fingerprint != full.dataset_fingerprint
    _export(tmp_path, full, 0)
    _export(tmp_path, other, 1)
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        resolve_models([PROFILE], tmp_path, None)


def test_a_twin_trained_with_another_config_is_refused(
    tmp_path: Path, ts: TrainingSet, full: TrainedModel
) -> None:
    other = train_profile(ts, PROFILE, make_config(num_boost_round=9), feature_mask=MASK)
    _export(tmp_path, full, 0)
    _export(tmp_path, other, 1)
    with pytest.raises(ValueError, match="trainer_config_sha256"):
        resolve_models([PROFILE], tmp_path, None)


def test_the_check_applies_across_separate_roots(
    tmp_path: Path, full: TrainedModel, twin: TrainedModel
) -> None:
    other = train_profile(
        make_training_set(seed=1), PROFILE, make_config(num_boost_round=8), feature_mask=MASK
    )
    _export(tmp_path / "full", full, 0)
    _export(tmp_path / "ok", twin, 1)
    _export(tmp_path / "bad", other, 1)
    assert resolve_models([PROFILE], tmp_path / "full", tmp_path / "ok")[PROFILE].masked
    with pytest.raises(ValueError, match="same data"):
        resolve_models([PROFILE], tmp_path / "full", tmp_path / "bad")
