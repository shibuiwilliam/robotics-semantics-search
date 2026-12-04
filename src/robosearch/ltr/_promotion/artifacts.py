"""Loading and verifying the models a gate run evaluates (ADR-0013 D-6, D-8 "checks", D-13.3).

A CANDIDATE must verify completely (integrity, running ``FEATURE_SPEC``, lineage, DTW settings and,
where the ablation mask is non-empty, its masked twin); anything else rejects the run. A SERVED
model was already verified by the resolver; its masked twin is only loaded here, and one that is
missing or unverifiable is ``None`` (the served verdict is then ``not_evaluable``).

Masks (ADR-0019 D-7). A full model's manifest mask is its TRAINING EXCLUSION
(``lineage.training_exclusion``, empty when the field is absent: every older model); its masked
twin's mask is that exclusion UNION ``ablation_feature_mask(profile)`` and the twin's lineage names
the same exclusion. A counted look additionally requires the exclusion to equal the one of the
COMMITTED ``trainer.yaml`` (:func:`check_committed_exclusion`) and, for a candidate that is not a
negative control, a verified null ensemble (:func:`verify_candidate_nulls`); both are checked by
the gate BEFORE ``look_start`` so a rejection uses no look.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from robosearch.ltr._export.lineage import Lineage, LineageError, read_lineage
from robosearch.ltr._export.publish import find_versions_by_sha
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._nulls import (
    NullEnsembleError,
    NullSpec,
    VerifiedNullEnsemble,
    verify_null_ensemble,
)
from robosearch.ltr._promotion.errors import CandidateError
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr.exporter import ModelManifest, load_manifest, load_model_dir
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile

__all__ = [
    "TRAINER_KEY",
    "VERSION_PATTERN",
    "Candidate",
    "LoadedModel",
    "check_committed_exclusion",
    "dtw_config_sha256",
    "exclusion_of_lineage",
    "expected_twin_mask",
    "load_candidate",
    "load_masked_twin",
    "load_model_version",
    "training_exclusion_of_dir",
    "verify_candidate_nulls",
]

VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\d{8}T\d{12}Z-[0-9a-f]{12}$")
DTW_KEY: Final[str] = "search/dtw.yaml"
TRAINER_KEY: Final[str] = "ltr/trainer.yaml"


@dataclass(frozen=True, slots=True, eq=False)
class LoadedModel:
    directory: Path
    manifest: ModelManifest
    model: TrainedModel

    @property
    def version(self) -> str:
        return self.manifest.version


@dataclass(frozen=True, slots=True, eq=False)
class Candidate:
    full: LoadedModel
    masked: LoadedModel | None
    lineage: Lineage


def dtw_config_sha256() -> str:
    """sha256 of the committed ``configs/search/dtw.yaml`` (the DTW features' settings, B-35)."""
    from robosearch.ltr._eval.config import repo_root

    return hashlib.sha256((repo_root() / "configs" / DTW_KEY).read_bytes()).hexdigest()


def load_model_version(directory: Path) -> LoadedModel:
    """A verified model directory (integrity and running ``FEATURE_SPEC``); raises."""
    manifest = load_manifest(directory)
    if manifest.version != directory.name or manifest.profile.value != directory.parent.name:
        raise ValueError("the manifest does not match the directory it is in")
    return LoadedModel(directory, manifest, load_model_dir(directory))


def exclusion_of_lineage(lineage: Lineage | None) -> frozenset[str]:
    """The training exclusion a lineage records (empty when absent: older models, bootstrap)."""
    return frozenset() if lineage is None else frozenset(lineage.training_exclusion)


def expected_twin_mask(profile: RankingProfile, exclusion: Iterable[str]) -> frozenset[str]:
    """The mask of a masked twin: training exclusion UNION leakage ablation mask (D-7)."""
    return frozenset(exclusion) | ablation_feature_mask(profile)


def _read_lineage_of(directory: Path) -> Lineage | None:
    try:
        return read_lineage(directory)
    except (LineageError, OSError, ValueError):
        return None


def training_exclusion_of_dir(directory: Path) -> tuple[str, ...]:
    """The sorted training exclusion recorded by the lineage in ``directory`` (empty when the
    lineage is absent or unreadable)."""
    return tuple(sorted(exclusion_of_lineage(_read_lineage_of(directory))))


def load_masked_twin(
    masked_root: Path,
    profile: RankingProfile,
    masked_sha256: str | None,
    full: LoadedModel,
) -> LoadedModel | None:
    """The verified masked twin of ``full`` under ``masked_root``, else ``None``.

    Verified: the recorded hash, the mask (the full model's training exclusion from ITS lineage
    union the profile's ablation mask) and the same dataset fingerprint and trainer config as the
    full model (otherwise it is not an ablation of it); a twin that has a lineage must record the
    same training exclusion as the full model.
    """
    if not ablation_feature_mask(profile) or masked_sha256 is None:
        return None
    exclusion = exclusion_of_lineage(_read_lineage_of(full.directory))
    expected = expected_twin_mask(profile, exclusion)
    manifest = full.manifest
    for ref in reversed(find_versions_by_sha(masked_root, profile, masked_sha256)):
        try:
            twin = load_model_version(ref.path)
        except (OSError, ValueError):
            continue
        twin_lineage = _read_lineage_of(ref.path)
        if twin_lineage is not None and exclusion_of_lineage(twin_lineage) != exclusion:
            continue
        if (
            frozenset(twin.manifest.mask) == expected
            and twin.manifest.dataset_fingerprint == manifest.dataset_fingerprint
            and twin.manifest.trainer_config_sha256 == manifest.trainer_config_sha256
        ):
            return twin
    return None


def _lineage_of(loaded: LoadedModel, variant: str) -> Lineage:
    try:
        lineage = read_lineage(loaded.directory)
    except LineageError as exc:
        raise CandidateError(str(exc)) from None
    if lineage is None:
        raise CandidateError(f"the {variant} candidate has no lineage.json")
    manifest = loaded.manifest
    if (
        lineage.profile is not manifest.profile
        or lineage.variant != variant
        or lineage.model_sha256 != manifest.model_sha256
        or lineage.dataset_fingerprint != manifest.dataset_fingerprint
    ):
        raise CandidateError(f"the lineage of the {variant} candidate does not match its model")
    return lineage


def load_candidate(paths: PromotionPaths, profile: RankingProfile, version: str) -> Candidate:
    """The candidate ``<candidates>/<profile>/<version>`` with its twin; :class:`CandidateError`.

    The full model's mask must be exactly its lineage's training exclusion (D-7); the twin's mask
    exclusion union ablation. The null ensemble and the committed exclusion are separate checks
    (:func:`verify_candidate_nulls`, :func:`check_committed_exclusion`).
    """
    if not VERSION_PATTERN.match(version):
        raise CandidateError("not a model version name")
    directory = paths.candidates / profile.value / version
    if not directory.is_dir():
        raise CandidateError(f"no candidate {profile.value}/{version}")
    try:
        full = load_model_version(directory)
    except (OSError, ValueError) as exc:
        raise CandidateError(f"the candidate does not verify: {type(exc).__name__}") from None
    if full.manifest.profile is not profile:
        raise CandidateError("the candidate is not a full model of this profile")
    lineage = _lineage_of(full, "full")
    exclusion = exclusion_of_lineage(lineage)
    if frozenset(full.manifest.mask) != exclusion:
        raise CandidateError(
            "the candidate is not a full model of this profile "
            "(its mask is not the training exclusion of its lineage)"
        )
    recorded_dtw = lineage.config_sha256s.get(DTW_KEY)
    if recorded_dtw != dtw_config_sha256():
        raise CandidateError(
            "the candidate was trained with other DTW settings than the running dtw.yaml"
        )
    masked: LoadedModel | None = None
    if ablation_feature_mask(profile):
        masked = load_masked_twin(
            paths.candidates_masked, profile, lineage.masked_model_sha256, full
        )
        if masked is None:
            raise CandidateError("the masked twin of the candidate is missing or unverifiable")
        twin = _lineage_of(masked, "masked")
        if exclusion_of_lineage(twin) != exclusion:
            raise CandidateError("the masked twin of the candidate has another training exclusion")
        if (twin.negative_control is None) != (lineage.negative_control is None):
            raise CandidateError("the candidate and its masked twin disagree on negative_control")
    return Candidate(full, masked, lineage)


def check_committed_exclusion(candidate: Candidate, committed: Iterable[str]) -> None:
    """ADR-0019 D-7: a look rejects a candidate whose training exclusion differs from the one of
    the COMMITTED ``trainer.yaml`` (``committed``); :class:`CandidateError`."""
    if exclusion_of_lineage(candidate.lineage) != frozenset(committed):
        raise CandidateError(
            "the training exclusion of the candidate differs from the committed trainer.yaml"
        )


def verify_candidate_nulls(
    paths: PromotionPaths, candidate: Candidate, spec: NullSpec
) -> VerifiedNullEnsemble:
    """The verified null ensemble of ``candidate`` (ADR-0019 D-3); :class:`CandidateError` when it
    is missing, incomplete, altered or not the candidate's. The trainer config hash is the one the
    lineage records (``config_sha256s["ltr/trainer.yaml"]``) and must equal the manifest's."""
    manifest = candidate.full.manifest
    lineage = candidate.lineage
    if lineage.null_ensemble_sha256 is None:
        raise CandidateError("the candidate has no null ensemble (condition Z needs one)")
    trainer_sha = lineage.config_sha256s.get(TRAINER_KEY)
    if trainer_sha is None or trainer_sha != manifest.trainer_config_sha256:
        raise CandidateError(
            "the trainer config hash of the lineage is missing or not the one of the model"
        )
    try:
        return verify_null_ensemble(
            paths.candidates_null / manifest.profile.value / manifest.version,
            profile=manifest.profile,
            candidate_model_sha256=manifest.model_sha256,
            candidate_dataset_fingerprint=manifest.dataset_fingerprint,
            trainer_config_sha256=trainer_sha,
            feature_mask=manifest.mask,
            null_ensemble_sha256=lineage.null_ensemble_sha256,
            candidate_version=manifest.version,
            spec=spec,
        )
    except NullEnsembleError as exc:
        raise CandidateError(f"the null ensemble does not verify: {exc}") from None
