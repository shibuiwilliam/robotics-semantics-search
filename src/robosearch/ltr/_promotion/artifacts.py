"""Loading and verifying the models a gate run evaluates (ADR-0013 D-6, D-8 "checks", D-13.3).

A CANDIDATE must verify completely (integrity, running ``FEATURE_SPEC``, lineage, DTW settings and,
where the ablation mask is non-empty, its masked twin); anything else rejects the run. A SERVED
model was already verified by the resolver; its masked twin is only loaded here, and one that is
missing or unverifiable is ``None`` (the served verdict is then ``not_evaluable``).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from robosearch.ltr._export.lineage import Lineage, LineageError, read_lineage
from robosearch.ltr._export.publish import find_versions_by_sha
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._promotion.errors import CandidateError
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr.exporter import ModelManifest, load_manifest, load_model_dir
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile

__all__ = [
    "VERSION_PATTERN",
    "Candidate",
    "LoadedModel",
    "dtw_config_sha256",
    "load_candidate",
    "load_masked_twin",
    "load_model_version",
]

VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\d{8}T\d{12}Z-[0-9a-f]{12}$")
DTW_KEY: Final[str] = "search/dtw.yaml"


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


def load_masked_twin(
    masked_root: Path, profile: RankingProfile, masked_sha256: str | None, full: ModelManifest
) -> LoadedModel | None:
    """The verified masked twin of ``full`` under ``masked_root``, else ``None``.

    Verified: the recorded hash, the profile's ablation mask and the same dataset fingerprint and
    trainer config as the full model (otherwise it is not an ablation of it).
    """
    expected = ablation_feature_mask(profile)
    if not expected or masked_sha256 is None:
        return None
    for ref in reversed(find_versions_by_sha(masked_root, profile, masked_sha256)):
        try:
            twin = load_model_version(ref.path)
        except (OSError, ValueError):
            continue
        if (
            frozenset(twin.manifest.mask) == expected
            and twin.manifest.dataset_fingerprint == full.dataset_fingerprint
            and twin.manifest.trainer_config_sha256 == full.trainer_config_sha256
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
    """The candidate ``<candidates>/<profile>/<version>`` with its twin; :class:`CandidateError`."""
    if not VERSION_PATTERN.match(version):
        raise CandidateError("not a model version name")
    directory = paths.candidates / profile.value / version
    if not directory.is_dir():
        raise CandidateError(f"no candidate {profile.value}/{version}")
    try:
        full = load_model_version(directory)
    except (OSError, ValueError) as exc:
        raise CandidateError(f"the candidate does not verify: {type(exc).__name__}") from None
    if full.manifest.profile is not profile or full.manifest.mask:
        raise CandidateError("the candidate is not a full model of this profile")
    lineage = _lineage_of(full, "full")
    recorded_dtw = lineage.config_sha256s.get(DTW_KEY)
    if recorded_dtw != dtw_config_sha256():
        raise CandidateError(
            "the candidate was trained with other DTW settings than the running dtw.yaml"
        )
    masked: LoadedModel | None = None
    if ablation_feature_mask(profile):
        masked = load_masked_twin(
            paths.candidates_masked, profile, lineage.masked_model_sha256, full.manifest
        )
        if masked is None:
            raise CandidateError("the masked twin of the candidate is missing or unverifiable")
        twin = _lineage_of(masked, "masked")
        if (twin.negative_control is None) != (lineage.negative_control is None):
            raise CandidateError("the candidate and its masked twin disagree on negative_control")
    return Candidate(full, masked, lineage)
