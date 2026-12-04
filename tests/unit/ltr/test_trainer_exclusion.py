"""Training exclusion (ADR-0019 D-7): ``feature_exclusions`` of ``trainer.yaml`` removes features
from the full model, the masked twin and the null models, and is NOT the leakage ablation mask."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._training.config import (
    TrainerConfigError,
    config_sha256,
    load_trainer_config,
)
from robosearch.ltr._training.tracking import log_run, tag_run_of_model
from robosearch.ltr.trainer import (
    TrainedModel,
    TrainerConfig,
    train_profile,
    train_with_ablation,
)
from robosearch.schemas.ltr import RankingProfile, feature_names

from .test_trainer_support import make_config, make_training_set

pytestmark = pytest.mark.unit

ANOMALY = RankingProfile.sensor_anomaly_debug
R1 = ("has_robot_emb", "has_video_emb")
NAMES = feature_names()


def _cfg(exclusions: dict[str, list[str]] | None = None, **over: Any) -> TrainerConfig:
    cfg = make_config(num_boost_round=12, early_stopping_rounds=6, **over)
    if exclusions is None:
        return cfg
    return TrainerConfig.model_validate(
        {**cfg.model_dump(mode="json"), "feature_exclusions": exclusions}
    )


def _legacy_hash(cfg: TrainerConfig) -> str:
    """The hash of the payload as it was before the field existed."""
    import hashlib

    blob = json.dumps(
        cfg.model_dump(mode="json", exclude={"mlflow", "feature_exclusions"}),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------- the config
R2 = (
    "has_robot_emb",
    "has_video_emb",
    "physics_stability_score",
    "segment_entropy",
    "sensor_snr_db",
    "task_success_flag",
)  # ADR-0019 D-7 variant R2, selected for sensor_anomaly_debug (P4-15, D-057)


def test_the_committed_config_excludes_r2_for_the_anomaly_profile_only() -> None:
    """Pins the COMMITTED decision (D-057): R2 for ``sensor_anomaly_debug``, nothing elsewhere.
    Changing ``trainer.yaml`` changes this test on purpose."""
    cfg = load_trainer_config()
    assert cfg.exclusion_for(ANOMALY) == R2
    assert cfg.feature_exclusions == {ANOMALY.value: R2}  # empty lists are normalised away
    for profile in RankingProfile:
        if profile is not ANOMALY:
            assert cfg.exclusion_for(profile) == ()
    # a non-empty exclusion is part of the hash (only future models change)
    assert config_sha256(cfg) != _legacy_hash(cfg)


def test_an_exclusion_is_validated_against_feature_spec_and_profiles() -> None:
    cfg = _cfg({ANOMALY.value: ["has_video_emb", "has_robot_emb"], "scene_discovery": []})
    assert cfg.exclusion_for(ANOMALY) == R1  # sorted
    assert cfg.exclusion_for(RankingProfile.scene_discovery) == ()
    with pytest.raises(ValidationError, match="unknown features"):
        _cfg({ANOMALY.value: ["has_video_emb", "not_a_feature"]})
    with pytest.raises(ValidationError, match="unknown profile"):
        _cfg({"not_a_profile": ["has_video_emb"]})
    with pytest.raises(ValidationError, match="duplicate"):
        _cfg({ANOMALY.value: ["has_video_emb", "has_video_emb"]})
    with pytest.raises(ValidationError, match="every feature"):
        _cfg({ANOMALY.value: list(NAMES)})


def test_the_loader_refuses_an_unknown_feature_name_in_a_scratch_file(tmp_path: Path) -> None:
    path = tmp_path / "scratch.yaml"
    raw = _cfg().model_dump(mode="json", exclude={"mlflow"})
    bad = {**raw, "feature_exclusions": {ANOMALY.value: ["nope"]}}
    path.write_text(yaml.safe_dump(bad))  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(TrainerConfigError, match="unknown features"):
        load_trainer_config(path)
    good = {**raw, "feature_exclusions": {ANOMALY.value: list(R1)}}
    path.write_text(yaml.safe_dump(good))  # pyright: ignore[reportUnknownMemberType]
    assert load_trainer_config(path).exclusion_for(ANOMALY) == R1


def test_an_empty_exclusion_leaves_the_hash_and_the_sidecar_bytes_unchanged() -> None:
    plain = _cfg()
    explicit = _cfg({p.value: [] for p in RankingProfile})
    assert config_sha256(plain) == config_sha256(explicit) == _legacy_hash(plain)
    ts = make_training_set(seed=1, queries={"train": 14, "val": 6}, candidates=8)
    side = train_profile(ts, ANOMALY, plain).sidecar()
    assert "feature_exclusions" not in side["trainer_config"]
    assert side["trainer_config_sha256"] == _legacy_hash(plain)


def test_a_scratch_copy_of_the_committed_file_without_exclusions_hashes_as_before(
    tmp_path: Path,
) -> None:
    """Byte invariance of an empty exclusion on a real file: the committed ``trainer.yaml`` with
    every exclusion list emptied (and with the field removed) hashes like the payload without it."""
    from robosearch.ltr._training.config import default_trainer_config_path

    raw: dict[str, Any] = yaml.safe_load(default_trainer_config_path().read_text("utf-8"))  # pyright: ignore[reportUnknownMemberType]
    no_lists: dict[str, list[str]] = {p.value: [] for p in RankingProfile}
    emptied: dict[str, Any] = {**raw, "feature_exclusions": no_lists}
    absent: dict[str, Any] = {k: v for k, v in raw.items() if k != "feature_exclusions"}
    hashes: list[str] = []
    for name, body in (("emptied.yaml", emptied), ("absent.yaml", absent)):
        path = tmp_path / name
        path.write_text(yaml.safe_dump(body), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
        cfg = load_trainer_config(path)
        assert cfg.feature_exclusions == {}
        assert config_sha256(cfg) == _legacy_hash(cfg)
        hashes.append(config_sha256(cfg))
    assert hashes[0] == hashes[1]
    # the committed file differs from its emptied copy ONLY by the exclusion
    committed = load_trainer_config()
    assert _legacy_hash(committed) == hashes[0] != config_sha256(committed)


def test_a_non_empty_exclusion_changes_the_hash_and_round_trips(tmp_path: Path) -> None:
    ts = make_training_set(seed=1, queries={"train": 14, "val": 6}, candidates=8)
    cfg = _cfg({ANOMALY.value: list(R1)})
    assert config_sha256(cfg) != config_sha256(_cfg())
    model = train_profile(ts, ANOMALY, cfg)
    assert model.sidecar()["trainer_config"]["feature_exclusions"] == {ANOMALY.value: list(R1)}
    loaded = TrainedModel.load(model.save(tmp_path / "m"))
    assert loaded.config.exclusion_for(ANOMALY) == R1 and loaded.mask == R1
    assert loaded.model_text() == model.model_text()


def test_an_old_model_without_the_field_still_loads(tmp_path: Path) -> None:
    ts = make_training_set(seed=1, queries={"train": 14, "val": 6}, candidates=8)
    model = train_profile(ts, ANOMALY, _cfg())
    directory = model.save(tmp_path / "old")
    side = json.loads((directory / "model.json").read_text())
    assert "feature_exclusions" not in side["trainer_config"]  # exactly the pre-change layout
    loaded = TrainedModel.load(directory)
    assert loaded.config.feature_exclusions == {} and loaded.mask == ()


# ---------------------------------------------------------------------------------- training
def test_the_exclusion_removes_the_features_from_the_full_model() -> None:
    ts = make_training_set(seed=2, queries={"train": 16, "val": 6}, candidates=8)
    model = train_profile(ts, ANOMALY, _cfg({ANOMALY.value: list(R1)}))
    assert model.mask == R1
    assert not set(R1) & set(model.used_features)
    assert len(model.used_features) == len(NAMES) - 2
    assert model.booster.num_feature() == len(NAMES) - 2
    # the scoring input is still the full FEATURE_SPEC matrix, and an excluded column is inert
    x = np.array(ts.X[:40], copy=True)
    base = model.predict(x)
    for name in R1:
        x[:, NAMES.index(name)] += 7.0
    np.testing.assert_array_equal(model.predict(x), base)
    # another profile of the same config is unaffected
    other = train_profile(ts, RankingProfile.scene_discovery, _cfg({ANOMALY.value: list(R1)}))
    assert other.mask == ()


def test_the_twin_mask_is_the_union_of_exclusion_and_ablation_and_the_ablation_is_unchanged() -> (
    None
):
    ts = make_training_set(seed=3, queries={"train": 16, "val": 6}, candidates=8)
    ablation = tuple(sorted(ablation_feature_mask(ANOMALY)))
    assert ablation  # the anomaly profile has a leakage mask
    result = train_with_ablation(ts, ANOMALY, _cfg({ANOMALY.value: list(R1)}))
    assert result.mask == ablation  # the ablation mask itself is NOT changed by the exclusion
    assert result.full.mask == R1
    assert result.masked.mask == tuple(sorted(set(R1) | set(ablation)))
    assert not set(R1) & set(result.masked.used_features)
    assert not set(ablation) & set(result.masked.used_features)
    # without an exclusion the old behaviour: full has no mask, the twin the ablation mask
    plain = train_with_ablation(ts, ANOMALY, _cfg())
    assert plain.full.mask == () and plain.masked.mask == ablation and plain.mask == ablation


def test_an_exclusion_overlapping_the_ablation_mask_does_not_duplicate_names() -> None:
    ts = make_training_set(seed=3, queries={"train": 16, "val": 6}, candidates=8)
    ablation = sorted(ablation_feature_mask(ANOMALY))
    overlap = [ablation[0], "has_video_emb"]
    result = train_with_ablation(ts, ANOMALY, _cfg({ANOMALY.value: overlap}))
    assert result.masked.mask == tuple(sorted(set(ablation) | set(overlap)))
    assert len(set(result.masked.mask)) == len(result.masked.mask)


def test_a_monotone_constraint_on_an_excluded_feature_is_dropped() -> None:
    ts = make_training_set(seed=4, queries={"train": 16, "val": 6}, candidates=8)
    cfg = _cfg(
        {"sim_config_match": ["delta_mass_abs"]},
        monotone_constraints={"sim_config_match": {"delta_mass_abs": -1, "delta_friction_abs": -1}},
    )
    model = train_profile(ts, RankingProfile.sim_config_match, cfg)
    assert "delta_mass_abs" not in model.used_features
    assert "delta_friction_abs" in model.used_features


# ------------------------------------------------------------------------------------ MLflow
def test_the_mlflow_run_records_the_exclusion_and_is_found_by_it(tmp_path: Path) -> None:
    ts = make_training_set(seed=5, queries={"train": 16, "val": 6}, candidates=8)
    cfg = _cfg({ANOMALY.value: list(R1)})
    model = train_profile(ts, ANOMALY, cfg)
    uri = (tmp_path / "mlruns").as_uri()
    log_run(model, ts, tracking_uri=uri)
    from robosearch.ltr.trainer import find_runs

    run = find_runs(cfg, ANOMALY, tracking_uri=uri)[0]
    assert run.params["training_exclusion"] == ",".join(R1)
    assert run.params["leakage_mask"] == ",".join(R1)  # the whole mask of the model
    # lookup by dataset fingerprint: the full model of an exclusion has that exclusion as its mask
    tags = {"robosearch.stage": "demoted"}
    miss = tag_run_of_model(
        cfg, ANOMALY, model_sha256="0" * 64, dataset_fingerprint=model.dataset_fingerprint,
        tags=tags, tracking_uri=uri,
    )  # fmt: skip
    assert miss == "not_found"  # the default (no exclusion) looks for an empty mask
    hit = tag_run_of_model(
        cfg, ANOMALY, model_sha256="0" * 64, dataset_fingerprint=model.dataset_fingerprint,
        tags=tags, tracking_uri=uri, training_exclusion=R1,
    )  # fmt: skip
    assert hit.startswith("tagged:")
