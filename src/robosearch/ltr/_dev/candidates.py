"""Loading a model candidate, its masked twin and its VERIFIED shuffled null ensemble.

The null ensemble is accepted only through ``_nulls.verify_null_ensemble`` against the candidate's
manifest and the ``null_ensemble_sha256`` of its lineage (D-3: anything missing, extra or altered
is rejected). The masked twin is accepted only as an ablation of THIS candidate (ADR-0019 D-7, as
the gate's loaders): same profile, same ``dataset_fingerprint``, same ``trainer_config_sha256``,
its mask equal to the candidate's training exclusion (its lineage's ``training_exclusion``, empty
when absent) UNION ``ablation_feature_mask(profile)``, and a twin lineage, if present, recording
the same exclusion. Every load error becomes a :class:`DevInputError` (exit code 2 of the CLI),
so a broken artifact never reaches the scoring of a val evaluation (and never takes a ledger
entry).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from robosearch.ltr._dev.guards import DevInputError, check_no_protected_path
from robosearch.ltr._dev.models import CandidateScorers
from robosearch.ltr._eval.runner import ModelScorer
from robosearch.ltr._export.lineage import Lineage, LineageError, read_lineage
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._nulls import (
    NullEnsembleError,
    load_shuffled_models,
    null_root_of,
    verify_null_ensemble,
)
from robosearch.ltr.exporter import ModelManifest, load_manifest, load_model_dir
from robosearch.schemas import RankingProfile

__all__ = ["check_twin", "load_candidate", "load_null_scorers"]


def _exclusion(lineage: Lineage | None) -> frozenset[str]:
    return frozenset() if lineage is None else frozenset(lineage.training_exclusion)


def check_twin(
    profile: RankingProfile,
    manifest: ModelManifest,
    exclusion: frozenset[str],
    twin_manifest: ModelManifest,
    twin_lineage: Lineage | None,
) -> None:
    """Refuse a masked twin that is not an ablation of the candidate (module docstring)."""
    if twin_manifest.profile is not profile:
        raise DevInputError(
            f"the masked twin is a {twin_manifest.profile.value} model, not {profile.value}"
        )
    if twin_manifest.dataset_fingerprint != manifest.dataset_fingerprint:
        raise DevInputError("the masked twin was trained on other data than the candidate")
    if twin_manifest.trainer_config_sha256 != manifest.trainer_config_sha256:
        raise DevInputError(
            "the masked twin was trained with another trainer config than the candidate "
            f"({twin_manifest.trainer_config_sha256[:12]} vs {manifest.trainer_config_sha256[:12]})"
        )
    expected = exclusion | ablation_feature_mask(profile)
    if frozenset(twin_manifest.mask) != expected:
        raise DevInputError(
            f"the masked twin's mask {sorted(twin_manifest.mask)} is not the candidate's training "
            f"exclusion union the ablation mask {sorted(expected)} (ADR-0019 D-7)"
        )
    if twin_lineage is not None and _exclusion(twin_lineage) != exclusion:
        raise DevInputError(
            "the masked twin's lineage records another training exclusion than the candidate's"
        )


def load_null_scorers(
    directory: Path,
    manifest: ModelManifest,
    null_ensemble_sha256: str,
    profile: RankingProfile,
    *,
    data_dir: Path | None = None,
) -> list[ModelScorer]:
    """The 99 shuffled members of a verified ensemble, as scorers (member order)."""
    check_no_protected_path(directory, data_dir=data_dir)
    try:
        verified = verify_null_ensemble(
            directory,
            profile=profile,
            candidate_model_sha256=manifest.model_sha256,
            candidate_dataset_fingerprint=manifest.dataset_fingerprint,
            trainer_config_sha256=manifest.trainer_config_sha256,
            feature_mask=manifest.mask,
            null_ensemble_sha256=null_ensemble_sha256,
            candidate_version=manifest.version,
        )
        return [ModelScorer(m) for m in load_shuffled_models(verified)]
    except NullEnsembleError as exc:
        raise DevInputError(f"the null ensemble does not verify: {exc}") from None


def load_candidate(
    directory: Path,
    masked: Path | None,
    null_dir: Path | None,
    data_dir: Path,
    profile: RankingProfile,
    *,
    with_nulls: bool,
) -> tuple[CandidateScorers, list[Any]]:
    """The candidate's scorers and identity, plus everything that must be closed afterwards."""
    check_no_protected_path(directory, data_dir=data_dir)
    if masked is not None:
        check_no_protected_path(masked, data_dir=data_dir)
    if null_dir is not None:
        check_no_protected_path(null_dir, data_dir=data_dir)
    try:
        manifest = load_manifest(directory)
        if manifest.profile is not profile:
            raise DevInputError(
                f"the candidate is a {manifest.profile.value} model, not {profile.value}"
            )
        lineage = read_lineage(directory)
        exclusion = _exclusion(lineage)
        if frozenset(manifest.mask) != exclusion:
            raise DevInputError(
                f"the candidate's mask {sorted(manifest.mask)} is not the training exclusion of "
                f"its lineage {sorted(exclusion)} (ADR-0019 D-7)"
            )
        closers: list[Any] = []
        model = ModelScorer(load_model_dir(directory))
        closers.append(model)
        identity: dict[str, Any] = {
            "model_sha256": manifest.model_sha256,
            "version": manifest.version,
            "dataset_fingerprint": manifest.dataset_fingerprint,
            "trainer_config_sha256": manifest.trainer_config_sha256,
            "mask": list(manifest.mask),
        }
        twin: ModelScorer | None = None
        if masked is not None:
            twin_manifest = load_manifest(masked)
            check_twin(profile, manifest, exclusion, twin_manifest, read_lineage(masked))
            twin = ModelScorer(load_model_dir(masked))
            closers.append(twin)
            identity["masked_sha256"] = twin_manifest.model_sha256
        shuffled: list[ModelScorer] = []
        if with_nulls:
            sha = None if lineage is None else lineage.null_ensemble_sha256
            if sha is None:
                raise DevInputError("the candidate has no null ensemble in its lineage (retrain)")
            root = null_dir or null_root_of(data_dir) / profile.value / manifest.version
            shuffled = load_null_scorers(root, manifest, sha, profile, data_dir=data_dir)
            closers.extend(shuffled)
            identity["null_ensemble_sha256"] = sha
    except (LineageError, OSError, ValueError) as exc:
        if isinstance(exc, DevInputError):
            raise
        raise DevInputError(
            f"the candidate cannot be loaded ({type(exc).__name__}: {exc})"
        ) from None
    return CandidateScorers(model, twin, shuffled, identity), closers
