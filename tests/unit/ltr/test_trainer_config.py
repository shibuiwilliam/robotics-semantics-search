"""``configs/ltr/trainer.yaml`` loader and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.ltr.trainer import (
    TrainerConfig,
    TrainerConfigError,
    config_sha256,
    default_trainer_config_path,
    load_trainer_config,
)
from robosearch.schemas.ltr import feature_names


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "trainer.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_repository_config_loads_and_matches_the_documented_budget() -> None:
    cfg = load_trainer_config()
    assert default_trainer_config_path().name == "trainer.yaml"
    assert cfg.objective == "lambdarank" and cfg.eval_at == (5, 10)
    assert cfg.num_threads is None  # -> ROBOSEARCH_WORKERS
    assert 1 <= cfg.search.max_configs <= 32
    assert cfg.mlflow.tracking_uri is None  # -> <data_dir>/mlruns
    assert cfg.label_gain == (0, 1, 3, 15, 63)  # P3-19 round 1: steeper gain on grades 3-4
    assert cfg.relevance_threshold == 3  # ADR-0009 relevant grade


def test_empty_file_is_the_defaults(tmp_path: Path) -> None:
    assert load_trainer_config(_write(tmp_path, "version: 1\n")) == TrainerConfig()


@pytest.mark.parametrize(
    "text",
    [
        "bogus: 1\n",
        "eval_at: [5, 10]\nearly_stopping_at: 3\n",
        "label_gain: [0, 1, 2]\n",
        "eval_at: [5, 5]\n",
        "objective: regression\n",
        "relevance_threshold: 0\n",
        "num_threads: 0\n",
        "time_budget_sec: -1\n",
        "params: {learning_rate: 0}\n",
        "params: {not_a_param: 1}\n",
        "search: {max_configs: 99, space: {num_leaves: [3]}}\n",
        "search: {max_configs: 3}\n",
        "search: {max_configs: 3, space: {nope: [1]}}\n",
        "search: {max_configs: 3, space: {num_leaves: []}}\n",
        "monotone_constraints: {not_a_profile: {bm25_caption: 1}}\n",
        "monotone_constraints: {scene_discovery: {not_a_feature: 1}}\n",
        "monotone_constraints: {scene_discovery: {bm25_caption: 2}}\n",
        "mlflow: {tracking_uri: 'http://localhost:5000'}\n",
        "seed: -1\n",
        "- not a mapping\n",
        "version: [\n",
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(TrainerConfigError):
        load_trainer_config(_write(tmp_path, text))


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(TrainerConfigError, match="cannot read"):
        load_trainer_config(tmp_path / "nope.yaml")


def test_config_hash_tracks_training_knobs_but_not_the_tracking_location() -> None:
    base = TrainerConfig()
    assert config_sha256(base) == config_sha256(TrainerConfig())
    assert config_sha256(base) != config_sha256(TrainerConfig(seed=1))
    assert config_sha256(base) != config_sha256(TrainerConfig(objective="rank_xendcg"))
    moved = TrainerConfig.model_validate({"mlflow": {"tracking_uri": "sqlite:///x.db"}})
    assert config_sha256(base) == config_sha256(moved)
    ok = TrainerConfig.model_validate(
        {"monotone_constraints": {"scene_discovery": {feature_names()[0]: -1}}}
    )
    assert config_sha256(ok) != config_sha256(base)
