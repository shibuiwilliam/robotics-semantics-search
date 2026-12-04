"""Loading a candidate and its verified null ensemble for ``criteria`` (tiny trained models)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from robosearch.ltr._dev.candidates import load_candidate, load_null_scorers
from robosearch.ltr._dev.guards import DevInputError
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._nulls import NULLS_FILE
from robosearch.ltr.exporter import export_model_dir
from robosearch.ltr.trainer import train_profile
from robosearch.schemas import RankingProfile

from .test_nulls_support import ANOMALY, WHEN, Published, published_copy, small_config

pytestmark = pytest.mark.unit


@pytest.fixture
def pub(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Published:
    return published_copy(tmp_path, tmp_path_factory.getbasetemp() / "nulls-template")


def _candidate_dir(tmp_path_factory: pytest.TempPathFactory, pub: Published) -> Path:
    base = tmp_path_factory.getbasetemp() / "nulls-template" / "models-candidates"
    found = base / ANOMALY.value / pub.version
    assert found.is_dir()
    return found


def test_a_verified_ensemble_gives_99_member_scorers(pub: Published) -> None:
    scorers = load_null_scorers(pub.directory, pub.manifest, pub.nulls_sha256, ANOMALY)
    assert len(scorers) == 99
    for s in scorers:
        s.close()


def test_an_altered_ensemble_is_refused_as_an_input_error(pub: Published) -> None:
    path = pub.directory / NULLS_FILE
    path.write_bytes(path.read_bytes().replace(b"20098", b"20099"))  # a seed off the spec
    with pytest.raises(DevInputError, match="null ensemble"):
        load_null_scorers(pub.directory, pub.manifest, pub.nulls_sha256, ANOMALY)


def test_a_wrong_lineage_hash_is_refused(pub: Published) -> None:
    with pytest.raises(DevInputError, match="null ensemble"):
        load_null_scorers(pub.directory, pub.manifest, "0" * 64, ANOMALY)


def test_a_candidate_loads_without_nulls_and_records_its_identity(
    pub: Published, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    cand_dir = _candidate_dir(tmp_path_factory, pub)
    cand, closers = load_candidate(cand_dir, None, None, tmp_path, ANOMALY, with_nulls=False)
    assert cand.identity["model_sha256"] == pub.manifest.model_sha256
    assert cand.identity["version"] == pub.version
    assert cand.masked is None and list(cand.shuffled) == []
    for c in closers:
        c.close()


def test_a_candidate_without_a_lineage_null_hash_is_refused_for_criteria(
    pub: Published, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    cand_dir = _candidate_dir(tmp_path_factory, pub)
    with pytest.raises(DevInputError, match="lineage"):
        load_candidate(cand_dir, None, pub.directory, tmp_path, ANOMALY, with_nulls=True)


def test_a_candidate_of_another_profile_or_a_broken_directory_is_refused(
    pub: Published, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    cand_dir = _candidate_dir(tmp_path_factory, pub)
    with pytest.raises(DevInputError, match="not scene_discovery"):
        load_candidate(
            cand_dir, None, None, tmp_path, RankingProfile.scene_discovery, with_nulls=False
        )
    broken = tmp_path / "broken"
    shutil.copytree(cand_dir, broken)
    (broken / "manifest.json").write_text("{}")
    with pytest.raises(DevInputError, match="cannot be loaded"):
        load_candidate(broken, None, None, tmp_path, ANOMALY, with_nulls=False)


# ------------------------------------------------------ RV-5 F2 finding 3: the masked twin
def _twin(
    pub: Published, root: Path, *, mask: tuple[str, ...] | None = None, **cfg: object
) -> Path:
    """Export a twin of the fixture candidate (same training set) under ``root``."""
    chosen = tuple(sorted(ablation_feature_mask(ANOMALY))) if mask is None else mask
    config = small_config(**cfg) if cfg else pub.config
    model = train_profile(pub.training_set, ANOMALY, config, feature_mask=chosen)
    manifest = export_model_dir(model, root=root, created_at=WHEN)
    return root / ANOMALY.value / manifest.version


def test_a_proper_masked_twin_is_accepted(
    pub: Published, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    cand_dir = _candidate_dir(tmp_path_factory, pub)
    twin = _twin(pub, tmp_path / "masked")
    cand, closers = load_candidate(cand_dir, twin, None, tmp_path, ANOMALY, with_nulls=False)
    assert cand.masked is not None and len(cand.identity["masked_sha256"]) == 64
    for c in closers:
        c.close()


def test_a_twin_trained_with_another_trainer_config_is_refused(
    pub: Published, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    cand_dir = _candidate_dir(tmp_path_factory, pub)
    twin = _twin(pub, tmp_path / "masked", num_boost_round=6)  # same data, other config
    with pytest.raises(DevInputError, match="trainer config"):
        load_candidate(cand_dir, twin, None, tmp_path, ANOMALY, with_nulls=False)


@pytest.mark.parametrize("which", ["empty", "partial", "extra"])
def test_a_twin_whose_mask_is_not_exclusion_union_ablation_is_refused(
    pub: Published, tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, which: str
) -> None:
    cand_dir = _candidate_dir(tmp_path_factory, pub)
    ablation = sorted(ablation_feature_mask(ANOMALY))
    mask = {
        "empty": (),  # the full model itself passed as its own twin
        "partial": tuple(ablation[:-1]),
        "extra": tuple(sorted({*ablation, "has_video_emb"})),
    }[which]
    twin = _twin(pub, tmp_path / "masked", mask=mask)
    with pytest.raises(DevInputError, match="mask"):
        load_candidate(cand_dir, twin, None, tmp_path, ANOMALY, with_nulls=False)
