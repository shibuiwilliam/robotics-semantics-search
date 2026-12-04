"""Shared helpers of the ``test_nulls_*`` modules (no tests live here).

A tiny planted training set and a fast trainer config; ``published()`` builds the full 99-member
ensemble once per session and publishes it next to an exported candidate, so the verification
tests can copy the directory and break one thing at a time.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robosearch.ltr._nulls import (
    NullEnsemble,
    NullSpec,
    VerifiedNullEnsemble,
    build_null_ensemble,
    publish_null_ensemble,
    verify_null_ensemble,
)
from robosearch.ltr.exporter import ModelManifest, export_model_dir
from robosearch.ltr.trainer import TrainerConfig, TrainingSet, train_profile
from robosearch.schemas.ltr import RankingProfile

from .test_trainer_support import make_config, make_training_set

__all__ = [
    "ANOMALY",
    "WHEN",
    "Published",
    "published_copy",
    "small_config",
    "tiny_set",
    "verify",
]

ANOMALY = RankingProfile.sensor_anomaly_debug
WHEN = datetime(2026, 12, 2, 8, 0, 0, tzinfo=UTC)
_CACHE: dict[str, Any] = {}


def small_config(**over: Any) -> TrainerConfig:
    return make_config(**{"num_boost_round": 5, "early_stopping_rounds": 3, **over})


def tiny_set(seed: int = 4) -> TrainingSet:
    return make_training_set(seed=seed, queries={"train": 12, "val": 5}, candidates=8)


@dataclass(frozen=True)
class Published:
    """A published ensemble and everything ``verify_null_ensemble`` is told about the candidate."""

    root: Path  # models-candidates-null root
    directory: Path  # <root>/<profile>/<version>
    version: str
    manifest: ModelManifest
    ensemble: NullEnsemble
    nulls_sha256: str
    training_set: TrainingSet
    config: TrainerConfig

    def verify_kwargs(self) -> dict[str, Any]:
        return {
            "profile": ANOMALY,
            "candidate_model_sha256": self.manifest.model_sha256,
            "candidate_dataset_fingerprint": self.manifest.dataset_fingerprint,
            "trainer_config_sha256": self.manifest.trainer_config_sha256,
            "feature_mask": self.manifest.mask,
            "null_ensemble_sha256": self.nulls_sha256,
            "candidate_version": self.version,
        }


def _build(base: Path) -> Published:
    cfg = small_config()
    ts = tiny_set()
    candidate = train_profile(ts, ANOMALY, cfg)
    manifest = export_model_dir(candidate, root=base / "models-candidates", created_at=WHEN)
    ensemble = build_null_ensemble(ts, ANOMALY, cfg, alpha=0.3, spec=NullSpec())
    root = base / "models-candidates-null"
    sha = publish_null_ensemble(
        ensemble,
        root=root,
        candidate_version=manifest.version,
        candidate_model_sha256=manifest.model_sha256,
        candidate_dataset_fingerprint=manifest.dataset_fingerprint,
        created_at=WHEN,
    )
    return Published(
        root, root / ANOMALY.value / manifest.version, manifest.version, manifest, ensemble, sha,
        ts, cfg,
    )  # fmt: skip


def published_copy(tmp_path: Path, template_dir: Path) -> Published:
    """A fresh copy of the (session-built) ensemble under ``tmp_path`` to break."""
    if "published" not in _CACHE:
        _CACHE["published"] = _build(template_dir)
    template: Published = _CACHE["published"]
    root = tmp_path / "models-candidates-null"
    directory = root / ANOMALY.value / template.version
    shutil.copytree(template.directory, directory)
    return Published(
        root, directory, template.version, template.manifest, template.ensemble,
        template.nulls_sha256, template.training_set, template.config,
    )  # fmt: skip


def verify(pub: Published, *, directory: Path | None = None, **over: Any) -> VerifiedNullEnsemble:
    """``verify_null_ensemble`` with the candidate's own values, ``over`` replacing any of them."""
    kwargs: dict[str, Any] = {**pub.verify_kwargs(), **over}
    return verify_null_ensemble(directory or pub.directory, **kwargs)
