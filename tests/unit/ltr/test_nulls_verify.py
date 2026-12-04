"""``verify_null_ensemble`` cannot pass vacuously (ADR-0019 D-3): exactly 99 members per family with
the configured seeds, each shuffled training set re-derived from the persisted training set, and
every recorded hash and setting checked."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._nulls import (
    NULLS_FILE,
    TRAINING_SET_FILE,
    NullEnsembleError,
    NullSpec,
    load_shuffled_models,
    member_dir_name,
)
from robosearch.ltr.exporter import load_manifest
from robosearch.ltr.trainer import TrainingSet

from .test_nulls_support import ANOMALY, Published, published_copy, tiny_set, verify

pytestmark = pytest.mark.unit


@pytest.fixture
def pub(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Published:
    return published_copy(tmp_path, tmp_path_factory.getbasetemp() / "nulls-template")


def _edit(pub: Published, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Rewrite nulls.json with ``change`` applied and return verify kwargs that carry its new
    hash (so the test exercises the specific check, not the lineage-hash check)."""
    path = pub.directory / NULLS_FILE
    nulls = json.loads(path.read_text())
    change(nulls)
    data = (json.dumps(nulls, sort_keys=True, indent=2) + "\n").encode()
    path.write_bytes(data)
    return {**pub.verify_kwargs(), "null_ensemble_sha256": hashlib.sha256(data).hexdigest()}


def test_a_good_ensemble_verifies_and_exposes_its_member_models(pub: Published) -> None:
    ok = verify(pub)
    assert ok.nulls_sha256 == pub.nulls_sha256
    assert ok.dataset_fingerprint == pub.manifest.dataset_fingerprint
    assert len(ok.shuffled_dirs) == 99 and ok.spec == NullSpec()
    assert list(ok.random_seeds) == list(range(30000, 30099))
    models = load_shuffled_models(ok)
    assert len(models) == 99
    assert [m.model_text() for m in models[:3]] == [
        m.model.model_text() for m in pub.ensemble.members[:3]
    ]


def test_98_members_are_rejected(pub: Published) -> None:
    def drop(n: dict[str, Any]) -> None:
        n["shuffled"]["members"].pop()
        n["shuffled"]["n"] = 98

    kwargs = _edit(pub, drop)
    shutil.rmtree(pub.directory / member_dir_name(98))
    with pytest.raises(NullEnsembleError, match=r"98 .*99|99 .*98"):
        verify(pub, **kwargs)


def test_100_members_are_rejected(pub: Published) -> None:
    def add(n: dict[str, Any]) -> None:
        extra = dict(n["shuffled"]["members"][-1])
        extra.update(k=99, seed=20099, directory=member_dir_name(99))
        n["shuffled"]["members"].append(extra)
        n["shuffled"]["n"] = 100

    kwargs = _edit(pub, add)
    shutil.copytree(pub.directory / member_dir_name(98), pub.directory / member_dir_name(99))
    with pytest.raises(NullEnsembleError, match=r"100 .*99|99 .*100"):
        verify(pub, **kwargs)


def test_a_member_directory_without_a_manifest_entry_or_the_reverse_is_rejected(
    pub: Published,
) -> None:
    shutil.copytree(pub.directory / member_dir_name(3), pub.directory / "s-extra")
    with pytest.raises(NullEnsembleError, match="unexpected"):
        verify(pub)
    shutil.rmtree(pub.directory / "s-extra")
    shutil.rmtree(pub.directory / member_dir_name(7))
    with pytest.raises(NullEnsembleError, match="missing"):
        verify(pub)


def test_a_duplicated_seed_is_rejected(pub: Published) -> None:
    def dup(n: dict[str, Any]) -> None:
        n["shuffled"]["members"][5]["seed"] = n["shuffled"]["members"][4]["seed"]

    with pytest.raises(NullEnsembleError, match="seed"):
        verify(pub, **_edit(pub, dup))


def test_a_seed_other_than_the_configured_one_is_rejected(pub: Published) -> None:
    with pytest.raises(NullEnsembleError, match="seed"):
        verify(pub, spec=NullSpec(shuffled_seed_base=20001))
    with pytest.raises(NullEnsembleError, match="random"):
        verify(pub, spec=NullSpec(random_seed_base=30001))

    def shift(n: dict[str, Any]) -> None:
        n["shuffled"]["members"][9]["seed"] = 55555

    with pytest.raises(NullEnsembleError, match="seed"):
        verify(pub, **_edit(pub, shift))


def test_a_different_member_count_in_the_configuration_is_rejected(pub: Published) -> None:
    with pytest.raises(NullEnsembleError, match="members"):
        verify(pub, spec=NullSpec(n_shuffled=100))
    with pytest.raises(NullEnsembleError, match="random"):
        verify(pub, spec=NullSpec(n_random=100))


def test_a_duplicated_member_entry_is_rejected(pub: Published) -> None:
    def dup(n: dict[str, Any]) -> None:
        n["shuffled"]["members"][6] = dict(n["shuffled"]["members"][5])

    with pytest.raises(NullEnsembleError):
        verify(pub, **_edit(pub, dup))


def test_an_altered_member_file_is_rejected(pub: Published) -> None:
    path = pub.directory / member_dir_name(11) / "model.txt"
    path.write_text(path.read_text() + "\n# tampered\n")
    with pytest.raises(NullEnsembleError, match="member 11"):
        verify(pub)


def test_a_member_replaced_by_another_valid_model_is_rejected(pub: Published) -> None:
    src, dst = pub.directory / member_dir_name(2), pub.directory / member_dir_name(12)
    shutil.rmtree(dst)
    shutil.copytree(src, dst)  # an intact model, but not the one the manifest names
    with pytest.raises(NullEnsembleError, match="member 12"):
        verify(pub)


def test_a_wrong_member_fingerprint_is_rejected(pub: Published) -> None:
    def wrong(n: dict[str, Any]) -> None:
        n["shuffled"]["members"][20]["dataset_fingerprint"] = "0" * 64

    with pytest.raises(NullEnsembleError, match="fingerprint"):
        verify(pub, **_edit(pub, wrong))


def test_a_member_trained_on_the_unshuffled_labels_is_rejected(pub: Published) -> None:
    def plain(n: dict[str, Any]) -> None:
        n["shuffled"]["members"][21]["dataset_fingerprint"] = n["dataset_fingerprint"]

    with pytest.raises(NullEnsembleError, match="fingerprint"):
        verify(pub, **_edit(pub, plain))


def test_a_different_mask_or_trainer_config_or_spec_is_rejected(pub: Published) -> None:
    with pytest.raises(NullEnsembleError, match="mask"):
        verify(pub, feature_mask=("has_video_emb",))
    with pytest.raises(NullEnsembleError, match="trainer config"):
        verify(pub, trainer_config_sha256="1" * 64)
    # the recorded values, changed and re-hashed, disagree with the candidate's
    edited = _edit(pub, lambda n: n.update(mask=["has_video_emb"]))
    with pytest.raises(NullEnsembleError, match="mask"):
        verify(pub, **edited)
    edited = _edit(pub, lambda n: n.update(mask=[], trainer_config_sha256="2" * 64))
    with pytest.raises(NullEnsembleError, match="trainer config"):
        verify(pub, **edited)
    edited = _edit(
        pub,
        lambda n: n.update(
            trainer_config_sha256=pub.manifest.trainer_config_sha256, feature_spec_hash="3" * 64
        ),
    )
    with pytest.raises(NullEnsembleError, match="FEATURE_SPEC"):
        verify(pub, **edited)


def test_a_member_with_another_mask_or_config_in_its_own_manifest_is_rejected(
    pub: Published,
) -> None:
    # the member manifests record the settings; a member trained with another config is refused
    from robosearch.ltr._nulls import build_null_ensemble
    from robosearch.ltr.exporter import export_model_dir

    from .test_nulls_support import small_config

    other = build_null_ensemble(
        tiny_set(), ANOMALY, small_config(num_boost_round=4),
        alpha=0.3, spec=NullSpec(n_shuffled=1, n_random=1),
    )  # fmt: skip
    target = pub.directory / member_dir_name(0)
    shutil.rmtree(target)
    manifest = export_model_dir(other.members[0].model, out_dir=target, created_at=None)
    assert load_manifest(target).model_sha256 == manifest.model_sha256

    def point(n: dict[str, Any]) -> None:
        n["shuffled"]["members"][0]["model_sha256"] = manifest.model_sha256

    with pytest.raises(NullEnsembleError, match="member 0"):
        verify(pub, **_edit(pub, point))


def test_wrong_candidate_profile_hash_and_version_are_rejected(pub: Published) -> None:
    from robosearch.schemas import RankingProfile

    with pytest.raises(NullEnsembleError, match="profile"):
        verify(pub, profile=RankingProfile.scene_discovery)
    with pytest.raises(NullEnsembleError, match="candidate model"):
        verify(pub, candidate_model_sha256="4" * 64)
    with pytest.raises(NullEnsembleError, match="dataset fingerprint"):
        verify(pub, candidate_dataset_fingerprint="5" * 64)
    with pytest.raises(NullEnsembleError, match="version"):
        verify(pub, candidate_version="other")


def test_nulls_json_must_match_the_hash_in_the_lineage(pub: Published) -> None:
    path = pub.directory / NULLS_FILE
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(NullEnsembleError, match="altered"):
        verify(pub)
    path.unlink()
    with pytest.raises(NullEnsembleError, match=r"nulls\.json"):
        verify(pub)


def test_the_persisted_training_set_is_checked(pub: Published) -> None:
    path = pub.directory / TRAINING_SET_FILE
    other = tiny_set(seed=99)
    other.save(path)  # a valid file, but not the candidate's set
    with pytest.raises(NullEnsembleError, match="training set"):
        verify(pub)
    path.write_bytes(b"not parquet")
    with pytest.raises(NullEnsembleError, match="training set"):
        verify(pub)
    path.unlink()
    with pytest.raises(NullEnsembleError, match="training set"):
        verify(pub)
    assert isinstance(pub.training_set, TrainingSet)


def test_a_missing_directory_and_a_stray_file_are_rejected(pub: Published, tmp_path: Path) -> None:
    with pytest.raises(NullEnsembleError, match="missing"):
        verify(pub, directory=tmp_path / "nowhere")
    (pub.directory / "notes.txt").write_text("x")
    with pytest.raises(NullEnsembleError, match="unexpected"):
        verify(pub)
    (pub.directory / "notes.txt").unlink()
    (pub.directory / member_dir_name(0) / "extra.json").write_text("{}")
    with pytest.raises(NullEnsembleError, match="member 0"):
        verify(pub)


def test_a_member_swapped_after_verification_is_not_loaded(pub: Published) -> None:
    """``load_shuffled_models`` checks the sha256 of every loaded model text against the VERIFIED
    entry: a member replaced by another valid model between verification and loading fails."""
    ok = verify(pub)
    first, second = pub.directory / member_dir_name(0), pub.directory / member_dir_name(1)
    shutil.rmtree(first)
    shutil.copytree(second, first)  # a self-consistent, valid model directory: not member 0's
    with pytest.raises(NullEnsembleError, match="member 0"):
        load_shuffled_models(ok)
