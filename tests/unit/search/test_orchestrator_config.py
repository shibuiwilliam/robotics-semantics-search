"""``configs/search/profiles.yaml`` loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from robosearch.schemas import RankingProfile, RecallChannel
from robosearch.search._orchestrator.config import (
    ProfilesConfigError,
    default_profiles_path,
    load_profiles_config,
    parse_profiles_config,
)


def _raw() -> dict[str, object]:
    return yaml.safe_load(default_profiles_path().read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_repository_profiles_load_and_cover_every_profile() -> None:
    cfg = load_profiles_config()
    assert set(cfg.profiles) == set(RankingProfile)
    for p in RankingProfile:
        s = cfg.get(p)
        assert s.recall_k == 200 and s.fuse_top_n == 300 and s.rrf_constant == 60
        assert s.nms_iou_threshold == 0.3  # CLAUDE.md 4.6
    assert cfg.get("training_data_mining").mmr_lambda == 0.2  # P3-20 val sweep (D-031)
    assert cfg.get("scene_discovery").mmr_lambda == 1.0
    assert cfg.get(RankingProfile.sensor_anomaly_debug).nms_interval == "matched"
    assert RecallChannel.param_only in cfg.get("sim_config_match").channels
    assert RecallChannel.ann_video_wrist not in cfg.get("sim_config_match").channels
    assert cfg.executor.max_workers >= 1
    # the gate is opt-in per profile: only sensor_anomaly_debug (exact event matches) enables it
    assert {p for p in RankingProfile if cfg.get(p).event_gate} == {
        RankingProfile.sensor_anomaly_debug
    }


def test_profile_overrides_merge_over_defaults() -> None:
    raw = _raw()
    raw["profiles"] = {  # type: ignore[assignment]
        "scene_discovery": {"top_k": 5, "rrf_weights": {"bm25f": 2.0}},
        "sensor_anomaly_debug": {},
        "training_data_mining": {},
        "sim_config_match": {},
    }
    cfg = parse_profiles_config(raw)
    assert cfg.get("scene_discovery").top_k == 5
    assert cfg.get("scene_discovery").weight_of(RecallChannel.bm25f) == 2.0
    assert cfg.get("scene_discovery").weight_of(RecallChannel.ann_text) == 1.0
    assert cfg.get("sensor_anomaly_debug").top_k == 20


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"recall_k": 0}, "recall_k"),
        ({"nms_iou_threshold": 1.5}, "nms_iou_threshold"),
        ({"nms_iou_threshold": 1.0}, "nms_iou_threshold"),  # IoU <= 1 would never suppress
        ({"nms_iou_threshold": -0.01}, "nms_iou_threshold"),
        ({"mmr_lambda": -0.1}, "mmr_lambda"),
        ({"channels": []}, "channels"),
        ({"channels": ["bm25f", "bm25f"]}, "unique"),
        ({"channels": ["nope"]}, "channels"),
        ({"rrf_constant": 0}, "rrf_constant"),
        ({"rrf_weights": {"bm25f": -1}}, "rrf_weights"),
        ({"nms_interval": "other"}, "nms_interval"),
        ({"top_k": 5000}, "top_k"),
        ({"unknown_key": 1}, "unknown_key"),
    ],
)
def test_invalid_settings_are_rejected(patch: dict[str, object], needle: str) -> None:
    raw = _raw()
    raw["profiles"] = {  # type: ignore[assignment]
        "scene_discovery": patch,
        "sensor_anomaly_debug": {},
        "training_data_mining": {},
        "sim_config_match": {},
    }
    with pytest.raises(ProfilesConfigError, match=needle):
        parse_profiles_config(raw)


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.999999])
def test_nms_threshold_below_one_is_accepted(threshold: float) -> None:
    raw = _raw()
    raw["profiles"] = {  # type: ignore[assignment]
        "scene_discovery": {"nms_iou_threshold": threshold},
        "sensor_anomaly_debug": {},
        "training_data_mining": {},
        "sim_config_match": {},
    }
    assert parse_profiles_config(raw).get("scene_discovery").nms_iou_threshold == threshold


def test_missing_profile_unknown_profile_and_missing_section_are_rejected() -> None:
    raw = _raw()
    raw["profiles"] = {"scene_discovery": {}}  # type: ignore[assignment]
    with pytest.raises(ProfilesConfigError, match="profiles lacks"):
        parse_profiles_config(raw)
    raw["profiles"] = {"nonsense": {}}  # type: ignore[assignment]
    with pytest.raises(ProfilesConfigError):
        parse_profiles_config(raw)
    raw = _raw()
    del raw["similar_to_segment"]
    with pytest.raises(ProfilesConfigError, match="similar_to_segment"):
        parse_profiles_config(raw)
    with pytest.raises(ProfilesConfigError, match="mapping"):
        parse_profiles_config([1, 2])


def test_unreadable_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ProfilesConfigError, match="cannot read"):
        load_profiles_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ProfilesConfigError, match="cannot read"):
        load_profiles_config(bad)


def test_default_filters_are_empty_except_for_training_data_mining() -> None:
    """D-030: only the mining profile guarantees clean successful rollouts (hard filters)."""
    cfg = load_profiles_config()
    mining = cfg.get("training_data_mining").default_filters
    assert [(f.field, f.eq, f.gte) for f in mining] == [
        ("params.task_success", True, None),
        ("params.physics_stability_score", None, 0.8),
    ]
    assert all(
        cfg.get(p).default_filters == ()
        for p in RankingProfile
        if p.value != "training_data_mining"
    )
    raw = _raw()
    raw["profiles"] = {  # type: ignore[assignment]
        "scene_discovery": {"default_filters": [{"field": "params.nope", "eq": 1}]},
        "sensor_anomaly_debug": {},
        "training_data_mining": {},
        "sim_config_match": {},
    }
    with pytest.raises(ProfilesConfigError, match="unknown filter field"):
        parse_profiles_config(raw)
