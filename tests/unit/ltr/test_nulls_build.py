"""Label-shuffled null models and their artifact layout (ADR-0019 D-3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._nulls import (
    NULLS_FILE,
    TRAINING_SET_FILE,
    NullEnsembleError,
    NullSpec,
    build_null_ensemble,
    member_dir_name,
    publish_null_ensemble,
    shuffle_labels_within_query,
)
from robosearch.ltr.exporter import load_manifest
from robosearch.ltr.trainer import TrainerConfig, TrainingSet, train_profile
from robosearch.schemas.ltr import feature_spec_hash

from .test_nulls_support import (
    ANOMALY,
    WHEN,
    Published,
    published_copy,
    small_config,
    tiny_set,
)

pytestmark = pytest.mark.unit

R1 = ("has_robot_emb", "has_video_emb")


@pytest.fixture
def pub(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Published:
    return published_copy(tmp_path, tmp_path_factory.getbasetemp() / "nulls-template")


def _exclusion_config(names: tuple[str, ...]) -> TrainerConfig:
    base = small_config()
    return TrainerConfig.model_validate(
        {**base.model_dump(mode="json"), "feature_exclusions": {ANOMALY.value: list(names)}}
    )


def test_the_default_spec_is_99_members_with_the_adr_seeds() -> None:
    spec = NullSpec()
    assert (spec.n_shuffled, spec.shuffled_seed_base) == (99, 20000)
    assert (spec.n_random, spec.random_seed_base) == (99, 30000)
    assert spec.shuffled_seeds[0] == 20000 and spec.shuffled_seeds[-1] == 20098
    assert spec.random_seeds[0] == 30000 and spec.random_seeds[-1] == 30098
    with pytest.raises(ValueError):
        NullSpec(n_shuffled=0)


def test_the_members_train_on_the_candidates_set_with_shuffled_labels_only() -> None:
    ts = tiny_set()
    cfg = small_config()
    ens = build_null_ensemble(ts, ANOMALY, cfg, alpha=0.3, spec=NullSpec(n_shuffled=3, n_random=3))
    assert [m.seed for m in ens.members] == [20000, 20001, 20002]
    assert [m.k for m in ens.members] == [0, 1, 2]
    assert ens.dataset_fingerprint == ts.fingerprint() and ens.alpha == 0.3
    for m in ens.members:
        shuffled = shuffle_labels_within_query(ts, m.seed)
        assert m.dataset_fingerprint == shuffled.fingerprint() != ts.fingerprint()
        np.testing.assert_array_equal(shuffled.X, ts.X)
        np.testing.assert_array_equal(shuffled.weights, ts.weights)  # same weights (alpha kept)
        assert m.model.dataset_fingerprint == m.dataset_fingerprint
        assert m.model.config_sha256 == ens.trainer_config_sha256
        assert m.model.mask == () == ens.mask  # no masked twin, no ablation
        assert m.model_sha256 == hashlib.sha256(m.model.model_text().encode()).hexdigest()
    # identical procedure: a member equals a direct training run on the same shuffled set
    direct = train_profile(shuffle_labels_within_query(ts, 20001), ANOMALY, cfg)
    assert direct.model_text() == ens.members[1].model.model_text()
    assert len({m.model_sha256 for m in ens.members}) == 3


def test_the_same_seeds_give_byte_identical_models_and_fingerprints() -> None:
    ts = tiny_set()
    spec = NullSpec(n_shuffled=4, n_random=4)
    a = build_null_ensemble(ts, ANOMALY, small_config(), alpha=1.0, spec=spec)
    b = build_null_ensemble(ts, ANOMALY, small_config(), alpha=1.0, spec=spec)
    assert [m.model.model_text() for m in a.members] == [m.model.model_text() for m in b.members]
    assert [m.dataset_fingerprint for m in a.members] == [m.dataset_fingerprint for m in b.members]
    assert [m.model_sha256 for m in a.members] == [m.model_sha256 for m in b.members]


def test_the_training_exclusion_applies_to_every_null_model_and_never_adds_a_twin() -> None:
    ts = tiny_set()
    cfg = _exclusion_config(R1)
    ens = build_null_ensemble(ts, ANOMALY, cfg, alpha=0.1, spec=NullSpec(n_shuffled=3, n_random=3))
    assert ens.mask == R1
    for m in ens.members:
        assert m.model.mask == R1
        assert not set(R1) & set(m.model.used_features)
        assert m.model.booster.num_feature() == len(m.model.feature_names) - 2


def test_the_published_layout_is_complete_and_the_training_set_is_the_candidates(
    pub: Published,
) -> None:
    d = pub.directory
    assert d == pub.root / ANOMALY.value / pub.manifest.version
    names = sorted(p.name for p in d.iterdir())
    members = [member_dir_name(k) for k in range(99)]
    assert names == sorted([NULLS_FILE, TRAINING_SET_FILE, *members])
    assert not [p for p in pub.root.rglob("*") if p.name.startswith(".")]  # no temp directory left
    assert TrainingSet.load(d / TRAINING_SET_FILE).fingerprint() == pub.manifest.dataset_fingerprint
    raw = (d / NULLS_FILE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pub.nulls_sha256
    nulls = json.loads(raw)
    assert nulls["profile"] == ANOMALY.value and nulls["alpha"] == 0.3
    assert nulls["candidate_model_sha256"] == pub.manifest.model_sha256
    assert nulls["dataset_fingerprint"] == pub.manifest.dataset_fingerprint
    assert nulls["trainer_config_sha256"] == pub.manifest.trainer_config_sha256
    assert nulls["feature_spec_hash"] == feature_spec_hash() and nulls["mask"] == []
    assert [m["seed"] for m in nulls["shuffled"]["members"]] == list(range(20000, 20099))
    assert nulls["random"]["seeds"] == list(range(30000, 30099))
    assert "/" not in raw.decode().replace("//", "")  # no absolute path
    for entry in nulls["shuffled"]["members"]:
        manifest = load_manifest(d / entry["directory"])
        assert manifest.model_sha256 == entry["model_sha256"]
        assert manifest.dataset_fingerprint == entry["dataset_fingerprint"]
        assert not (d / entry["directory"] / "lineage.json").exists()


def test_publication_is_atomic_and_never_replaces(
    pub: Published, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs: dict[str, Any] = {
        "candidate_version": pub.version,
        "candidate_model_sha256": pub.manifest.model_sha256,
        "candidate_dataset_fingerprint": pub.manifest.dataset_fingerprint,
        "created_at": WHEN,
    }
    with pytest.raises(FileExistsError):
        publish_null_ensemble(pub.ensemble, root=pub.root, **kwargs)
    # a failure half way leaves no visible directory and no temp directory
    root = tmp_path / "other-root"
    import robosearch.ltr._nulls.ensemble as module

    calls = {"n": 0}
    real = module.export_model_dir

    def flaky(*a: object, **k: object) -> object:
        calls["n"] += 1
        if calls["n"] == 5:
            raise OSError("disk full")
        return real(*a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "export_model_dir", flaky)
    with pytest.raises(OSError):
        publish_null_ensemble(pub.ensemble, root=root, **kwargs)
    assert not any(root.rglob("*")) or not [p for p in root.rglob("nulls.json")]
    assert not [p for p in root.rglob("*") if p.is_dir() and p.name == pub.version]
    assert not [p for p in root.rglob("*") if p.name.startswith(".")]


def test_a_candidate_with_another_dataset_fingerprint_is_refused(
    pub: Published, tmp_path: Path
) -> None:
    with pytest.raises(NullEnsembleError, match="dataset fingerprint"):
        publish_null_ensemble(
            pub.ensemble,
            root=tmp_path / "x",
            candidate_version=pub.version,
            candidate_model_sha256=pub.manifest.model_sha256,
            candidate_dataset_fingerprint="0" * 64,
            created_at=WHEN,
        )
    assert not (tmp_path / "x").exists() or not any((tmp_path / "x").rglob("*"))
