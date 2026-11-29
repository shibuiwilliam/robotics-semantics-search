"""``configs/ltr/tier3.yaml`` is pinned to ADR-0008."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr._labels.tier3_config import (
    SCHEMES,
    Tier3Config,
    Tier3ConfigError,
    config_sha256,
    default_tier3_config_path,
    load_tier3_config,
)
from robosearch.ltr.trainer import load_trainer_config
from robosearch.schemas.feedback import FeedbackAction


def _raw() -> Any:
    text = default_tier3_config_path().read_text(encoding="utf-8")
    return yaml.safe_load(text)  # pyright: ignore[reportUnknownMemberType]


def test_pinned_values() -> None:
    assert _raw() == {
        "version": 1,
        "adr": "0008",
        "grades": {"no_action": 0, "play": 1, "bookmark": 2, "export": 4},
        "min_play_sec": 2.0,
        "propensity": {"floor": 0.1, "eta_default": 1.0, "eta_min": 0.0, "eta_max": 3.0},
        # chosen by experiment E-B26 under the ADR-0008 D-7 criterion (data/reports/p4-eb26/)
        "weighting": {"scheme": "S2"},
        "mixing": {"alphas": [0.1, 0.3, 1.0]},
        "min_queries": 200,
        "splits": {"n_folds": 5, "seed": 0},
    }


def test_every_action_has_a_grade_and_grade_three_is_never_produced() -> None:
    grades = load_tier3_config().grades
    produced = {grades.no_action, grades.play, grades.bookmark, grades.export}
    assert produced == {0, 1, 2, 4}
    assert {a.value for a in FeedbackAction} == {"play", "bookmark", "export"}


def test_split_is_the_tier1_split() -> None:
    tier1 = load_tier1_config().splits
    tier3 = load_tier3_config().splits
    assert (tier3.n_folds, tier3.seed) == (tier1.n_folds, tier1.seed)


def test_every_positive_grade_has_a_trainer_gain() -> None:
    gains = load_trainer_config().label_gain
    grades = load_tier3_config().grades
    assert [gains[g] for g in (grades.play, grades.bookmark, grades.export)] == [1, 3, 63]


def test_scheme_is_known_and_hash_follows_the_content() -> None:
    cfg = load_tier3_config()
    assert cfg.weighting.scheme in SCHEMES
    assert config_sha256(cfg) == config_sha256(load_tier3_config())
    raw = cfg.model_dump(mode="json")
    raw["min_queries"] = 201
    assert config_sha256(Tier3Config.model_validate(raw)) != config_sha256(cfg)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("grades", "play", 2),  # not below bookmark
        ("grades", "no_action", 1),
        ("grades", "export", 5),
        ("propensity", "floor", 0.0),
        ("propensity", "floor", 1.5),
        ("propensity", "eta_default", 3.5),
        ("weighting", "scheme", "S4"),
        ("mixing", "alphas", [0.3, 0.1]),
        ("mixing", "alphas", []),
        ("splits", "n_folds", 2),
        ("grades", "unknown", 1),
    ],
)
def test_invalid_values_are_rejected(tmp_path: Path, section: str, key: str, value: object) -> None:
    raw = load_tier3_config().model_dump(mode="json")
    raw[section][key] = value
    path = tmp_path / "tier3.yaml"
    path.write_text(json.dumps(raw), encoding="utf-8")  # JSON is valid YAML
    with pytest.raises(Tier3ConfigError):
        load_tier3_config(path)


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(Tier3ConfigError):
        load_tier3_config(tmp_path / "absent.yaml")
