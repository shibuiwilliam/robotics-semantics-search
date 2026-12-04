"""The label-shuffled null ensemble: training, publication and verification (ADR-0019 D-3).

**Training.** :func:`build_null_ensemble` trains ``spec.n_shuffled`` (99) models on the CANDIDATE's
mixed training set with the labels permuted inside every query (train and val rows alike, seed
``20000 + k``, ``shuffle_labels_within_query``). Everything else is the candidate's: the same
trainer config (config search and early stopping run on the shuffled val rows), the same row
weights (``alpha`` is not re-selected: the weights already carry it), the same training exclusion
(the config applies it), and no masked twin. The random family R needs no training: its score is
a formula (``random_family``).

**Layout** (:func:`publish_null_ensemble`)::

    <root>/<profile>/<candidate version>/
        training_set.parquet      the candidate's mixed set (fingerprint = its dataset_fingerprint)
        nulls.json                the manifest (schema, profile, candidate model hash, dataset
                                  fingerprint, trainer config hash, FEATURE_SPEC hash, mask,
                                  alpha, seeds, per member: directory, model hash, fingerprint)
        s-000 ... s-098           one exported model directory per shuffled member

Everything is written into a hidden sibling directory and renamed once (never replaced), so the
directory either exists complete or not at all. ``retrain`` publishes it from inside the
candidate's own atomic export, so the candidate is never visible without it. The lineage field
``null_ensemble_sha256`` is the sha256 of the exact bytes of ``nulls.json``.

**Verification** (:func:`verify_null_ensemble`) cannot pass vacuously: exactly ``n_shuffled``
members with exactly the configured seeds, each shuffled training set re-derived from the
persisted training set and compared with the recorded and the model's own fingerprint, and the
recorded profile, candidate model hash, dataset fingerprint, trainer config hash, FEATURE_SPEC
hash, mask and every model file hash compared with what the caller knows about the candidate.
Anything missing, extra, duplicated or different raises :class:`NullEnsembleError` (no path in the
message). The residual trust is stated in the ADR: that a member file was fitted on the set its
manifest names (the same trust the candidate's manifest gets).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, cast

from robosearch.ltr._export.fsio import fsync_dir, write_durable
from robosearch.ltr._nulls.shuffle import shuffle_labels_within_query
from robosearch.ltr._nulls.spec import DEFAULT_SPEC, NullSpec
from robosearch.ltr._training.config import TrainerConfig, config_sha256
from robosearch.ltr._training.dataset import TrainingSet
from robosearch.ltr._training.model import (
    MODEL_FILE,
    SIDECAR_FILE,
    TrainedModel,
    train_profile,
)
from robosearch.ltr.exporter import MANIFEST_FILE, export_model_dir, load_manifest, load_model_dir
from robosearch.schemas.ltr import RankingProfile, feature_spec_hash

__all__ = [
    "NULLS_FILE",
    "NULLS_SCHEMA",
    "NULL_CANDIDATES_DIR",
    "TRAINING_SET_FILE",
    "NullEnsemble",
    "NullEnsembleError",
    "NullMember",
    "VerifiedNullEnsemble",
    "build_null_ensemble",
    "load_shuffled_models",
    "member_dir_name",
    "null_root_of",
    "publish_null_ensemble",
    "verify_null_ensemble",
]

NULLS_FILE: Final[str] = "nulls.json"
TRAINING_SET_FILE: Final[str] = "training_set.parquet"
NULLS_SCHEMA: Final[str] = "robosearch-ltr-null-ensemble-v1"
NULL_CANDIDATES_DIR: Final[str] = "models-candidates-null"
_MEMBER_FILES: Final[frozenset[str]] = frozenset({MODEL_FILE, SIDECAR_FILE, MANIFEST_FILE})
_SHA: Final[str] = "0123456789abcdef"


class NullEnsembleError(ValueError):
    """A null ensemble cannot be built, published or verified. No message carries a path."""


def member_dir_name(k: int) -> str:
    """Directory of shuffled member ``k``: ``s-000`` ... ``s-098``."""
    return f"s-{k:03d}"


def null_root_of(data_dir: Path | str) -> Path:
    """``<data_dir>/models-candidates-null`` (next to ``models-candidates``)."""
    return Path(data_dir) / NULL_CANDIDATES_DIR


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------- training
@dataclass(frozen=True, eq=False)
class NullMember:
    """One label-shuffled model: its index, the shuffle seed, the fitted model and the
    fingerprint of the shuffled training set it was fitted on."""

    k: int
    seed: int
    model: TrainedModel
    model_sha256: str
    dataset_fingerprint: str


@dataclass(frozen=True, eq=False)
class NullEnsemble:
    """The trained shuffled members and what they were trained against (all in memory)."""

    profile: RankingProfile
    training_set: TrainingSet
    dataset_fingerprint: str
    trainer_config_sha256: str
    feature_spec_hash: str
    mask: tuple[str, ...]
    alpha: float
    spec: NullSpec
    members: tuple[NullMember, ...]


def build_null_ensemble(
    training_set: TrainingSet,
    profile: RankingProfile,
    cfg: TrainerConfig,
    *,
    alpha: float,
    spec: NullSpec = DEFAULT_SPEC,
    progress: Callable[[int, int], None] | None = None,
) -> NullEnsemble:
    """Train the label-shuffled members of ``spec`` on ``training_set`` (module docstring).

    ``training_set`` is the candidate's mixed set (the row weights carry its ``alpha``, recorded
    here for the manifest); ``cfg`` is the candidate's trainer config, whose training exclusion
    for ``profile`` applies to every member. ``progress(done, total)`` is called after each fit.
    Deterministic for a fixed thread count: the same seeds give byte-identical models.
    """
    members: list[NullMember] = []
    for k, seed in enumerate(spec.shuffled_seeds):
        shuffled = shuffle_labels_within_query(training_set, seed)
        model = train_profile(shuffled, profile, cfg)
        members.append(
            NullMember(
                k=k,
                seed=seed,
                model=model,
                model_sha256=_sha(model.model_text().encode("utf-8")),
                dataset_fingerprint=shuffled.fingerprint(),
            )
        )
        if progress is not None:
            progress(k + 1, spec.n_shuffled)
    masks = {m.model.mask for m in members}
    if len(masks) != 1:  # unreachable: one config and one profile
        raise NullEnsembleError("the members disagree on their feature mask")
    return NullEnsemble(
        profile=profile,
        training_set=training_set,
        dataset_fingerprint=training_set.fingerprint(),
        trainer_config_sha256=config_sha256(cfg),
        feature_spec_hash=feature_spec_hash(),
        mask=next(iter(masks)),
        alpha=float(alpha),
        spec=spec,
        members=tuple(members),
    )


# ---------------------------------------------------------------------------- publication
def _nulls_body(
    ensemble: NullEnsemble, candidate_version: str, candidate_model_sha256: str
) -> dict[str, Any]:
    spec = ensemble.spec
    return {
        "schema": NULLS_SCHEMA,
        "profile": ensemble.profile.value,
        "candidate_version": candidate_version,
        "candidate_model_sha256": candidate_model_sha256,
        "dataset_fingerprint": ensemble.dataset_fingerprint,
        "trainer_config_sha256": ensemble.trainer_config_sha256,
        "feature_spec_hash": ensemble.feature_spec_hash,
        "mask": list(ensemble.mask),
        "alpha": ensemble.alpha,
        "shuffled": {
            "seed_base": spec.shuffled_seed_base,
            "n": spec.n_shuffled,
            "members": [
                {
                    "k": m.k,
                    "seed": m.seed,
                    "directory": member_dir_name(m.k),
                    "model_sha256": m.model_sha256,
                    "dataset_fingerprint": m.dataset_fingerprint,
                }
                for m in ensemble.members
            ],
        },
        "random": {
            "seed_base": spec.random_seed_base,
            "n": spec.n_random,
            "seeds": list(spec.random_seeds),
        },
    }


def publish_null_ensemble(
    ensemble: NullEnsemble,
    *,
    root: Path | str,
    candidate_version: str,
    candidate_model_sha256: str,
    candidate_dataset_fingerprint: str,
    created_at: datetime,
) -> str:
    """Write ``<root>/<profile>/<candidate_version>/`` atomically and return the sha256 of
    ``nulls.json`` (the lineage's ``null_ensemble_sha256``).

    Refuses (:class:`NullEnsembleError`, nothing written) an ensemble whose training set is not the
    one the candidate has (``candidate_dataset_fingerprint``); an existing target raises
    :class:`FileExistsError`. On any failure the hidden temp directory is removed.
    """
    if candidate_dataset_fingerprint != ensemble.dataset_fingerprint:
        raise NullEnsembleError(
            "the ensemble's training set is not the candidate's (dataset fingerprint differs)"
        )
    if created_at.tzinfo is None:
        raise ValueError("created_at must be timezone-aware (UTC)")
    when = created_at.astimezone(UTC)
    final = Path(root) / ensemble.profile.value / candidate_version
    if os.path.lexists(final):
        raise FileExistsError(f"null ensemble already exists: {final.name}")
    parent = final.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{final.name}.tmp-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()
    try:
        ensemble.training_set.save(tmp / TRAINING_SET_FILE)
        for member in ensemble.members:
            manifest = export_model_dir(
                member.model, out_dir=tmp / member_dir_name(member.k), created_at=when
            )
            if manifest.model_sha256 != member.model_sha256:  # pragma: no cover - defensive
                raise NullEnsembleError(f"member {member.k}: the exported model differs")
        data = (
            json.dumps(
                _nulls_body(ensemble, candidate_version, candidate_model_sha256),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        write_durable(tmp / NULLS_FILE, data)
        fsync_dir(tmp)
        try:
            os.rename(tmp, final)
        except OSError as exc:
            if final.exists():
                raise FileExistsError(f"null ensemble already exists: {final.name}") from exc
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    with contextlib.suppress(OSError):
        fsync_dir(parent)
    return _sha(data)


# ---------------------------------------------------------------------------- verification
@dataclass(frozen=True, eq=False)
class VerifiedNullEnsemble:
    """What a successful :func:`verify_null_ensemble` established (the gate scores from this)."""

    directory: Path
    profile: RankingProfile
    nulls_sha256: str
    dataset_fingerprint: str
    trainer_config_sha256: str
    mask: tuple[str, ...]
    alpha: float
    spec: NullSpec
    shuffled_seeds: tuple[int, ...]
    shuffled_dirs: tuple[Path, ...]  # in member order k = 0 .. n - 1
    random_seeds: tuple[int, ...]
    shuffled_model_sha256s: tuple[str, ...]  # the verified entries' model hashes, member order


def _fail(message: str) -> NullEnsembleError:
    return NullEnsembleError(message)


def _as_dict(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(f"{what} is malformed")
    return cast("dict[str, Any]", value)


def _as_list(value: object, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(f"{what} is malformed")
    return cast("list[Any]", value)


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= set(_SHA)


def _check_header(
    nulls: dict[str, Any],
    directory_name: str,
    profile: RankingProfile,
    candidate_model_sha256: str,
    candidate_dataset_fingerprint: str,
    trainer_config_sha256: str,
    feature_mask: tuple[str, ...],
    candidate_version: str | None,
) -> None:
    if nulls.get("schema") != NULLS_SCHEMA:
        raise _fail("nulls.json has an unknown schema")
    if nulls.get("profile") != profile.value:
        raise _fail("the ensemble was built for another profile")
    if candidate_version is not None and nulls.get("candidate_version") != candidate_version:
        raise _fail("the ensemble names another candidate version")
    if nulls.get("candidate_version") != directory_name:
        raise _fail("the ensemble's version differs from its directory")
    if nulls.get("candidate_model_sha256") != candidate_model_sha256:
        raise _fail("the ensemble was built for another candidate model")
    if nulls.get("dataset_fingerprint") != candidate_dataset_fingerprint:
        raise _fail("the ensemble's dataset fingerprint is not the candidate's")
    if nulls.get("trainer_config_sha256") != trainer_config_sha256:
        raise _fail("the ensemble was trained with another trainer config")
    if nulls.get("feature_spec_hash") != feature_spec_hash():
        raise _fail("the ensemble was built against another FEATURE_SPEC")
    if nulls.get("mask") != sorted(set(feature_mask)):
        raise _fail("the ensemble's feature mask is not the candidate's")


def _check_structure(nulls: dict[str, Any], spec: NullSpec) -> list[dict[str, Any]]:
    shuffled = _as_dict(nulls.get("shuffled"), "the shuffled family")
    members = [_as_dict(m, "a member entry") for m in _as_list(shuffled.get("members"), "members")]
    if len(members) != spec.n_shuffled or shuffled.get("n") != len(members):
        raise _fail(
            f"the manifest lists {len(members)} shuffled members, expected {spec.n_shuffled}"
        )
    if shuffled.get("seed_base") != spec.shuffled_seed_base:
        raise _fail(
            f"the shuffled seed base is {shuffled.get('seed_base')}, "
            f"expected {spec.shuffled_seed_base}"
        )
    for k, entry in enumerate(members):
        if entry.get("k") != k or entry.get("seed") != spec.shuffled_seed_base + k:
            raise _fail(f"member {k}: the seed or index is not the configured one")
        if entry.get("directory") != member_dir_name(k):
            raise _fail(f"member {k}: unexpected directory name")
        if not _is_sha(entry.get("model_sha256")) or not _is_sha(entry.get("dataset_fingerprint")):
            raise _fail(f"member {k}: malformed hash")
    fingerprints = [str(e["dataset_fingerprint"]) for e in members]
    if len(set(fingerprints)) != len(fingerprints):
        raise _fail("two members were trained on the same shuffled set (duplicated fingerprint)")
    rnd = _as_dict(nulls.get("random"), "the random family")
    seeds = _as_list(rnd.get("seeds"), "random seeds")
    if len(seeds) != spec.n_random or rnd.get("n") != len(seeds):
        raise _fail(f"the manifest lists {len(seeds)} random members, expected {spec.n_random}")
    if rnd.get("seed_base") != spec.random_seed_base or seeds != list(spec.random_seeds):
        raise _fail("the random family does not use the configured seeds")
    return members


def verify_null_ensemble(
    directory: Path | str,
    *,
    profile: RankingProfile,
    candidate_model_sha256: str,
    candidate_dataset_fingerprint: str,
    trainer_config_sha256: str,
    feature_mask: Sequence[str],
    null_ensemble_sha256: str,
    candidate_version: str | None = None,
    spec: NullSpec = DEFAULT_SPEC,
) -> VerifiedNullEnsemble:
    """Verify the ensemble directory against the candidate (module docstring); raises
    :class:`NullEnsembleError`.

    ``candidate_*``, ``trainer_config_sha256`` and ``feature_mask`` are the candidate's manifest
    values (``feature_mask`` is the full model's manifest mask = the training exclusion);
    ``null_ensemble_sha256`` is the one in the candidate's lineage; ``spec`` the configured sizes
    and seeds.
    """
    src = Path(directory)
    if not src.is_dir():
        raise _fail("the null ensemble directory is missing")
    try:
        raw = (src / NULLS_FILE).read_bytes()
    except OSError:
        raise _fail("nulls.json is missing or unreadable") from None
    if _sha(raw) != null_ensemble_sha256:
        raise _fail("nulls.json was altered (its sha256 is not the one in the lineage)")
    try:
        nulls = _as_dict(json.loads(raw), "nulls.json")
    except ValueError:
        raise _fail("nulls.json is not valid JSON") from None
    mask = tuple(sorted(set(feature_mask)))
    _check_header(
        nulls,
        src.name,
        profile,
        candidate_model_sha256,
        candidate_dataset_fingerprint,
        trainer_config_sha256,
        mask,
        candidate_version,
    )
    members = _check_structure(nulls, spec)

    expected = {NULLS_FILE, TRAINING_SET_FILE, *(str(m["directory"]) for m in members)}
    present = {p.name for p in src.iterdir()}
    if present - expected:
        raise _fail("unexpected entries in the null ensemble directory")
    if TRAINING_SET_FILE not in present:
        raise _fail("the training set (training_set.parquet) is missing")
    if expected - present:
        raise _fail("member directories are missing")

    try:
        training_set = TrainingSet.load(src / TRAINING_SET_FILE)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        raise _fail("cannot read the persisted training set (altered or malformed)") from None
    if training_set.fingerprint() != candidate_dataset_fingerprint:
        raise _fail("the persisted training set is not the candidate's (fingerprint differs)")

    for k, entry in enumerate(members):
        recomputed = shuffle_labels_within_query(training_set, int(entry["seed"])).fingerprint()
        if recomputed == candidate_dataset_fingerprint:
            raise _fail(f"member {k}: the labels were not shuffled (fingerprint of the candidate)")
        if recomputed != entry["dataset_fingerprint"]:
            raise _fail(f"member {k}: the recorded fingerprint is not that of its shuffled set")
        _check_member(src / str(entry["directory"]), k, entry, recomputed, profile, mask,
                      trainer_config_sha256)  # fmt: skip

    return VerifiedNullEnsemble(
        directory=src,
        profile=profile,
        nulls_sha256=null_ensemble_sha256,
        dataset_fingerprint=candidate_dataset_fingerprint,
        trainer_config_sha256=trainer_config_sha256,
        mask=mask,
        alpha=float(nulls.get("alpha", 0.0)),
        spec=spec,
        shuffled_seeds=spec.shuffled_seeds,
        shuffled_dirs=tuple(src / str(m["directory"]) for m in members),
        random_seeds=spec.random_seeds,
        shuffled_model_sha256s=tuple(str(m["model_sha256"]) for m in members),
    )


def _check_member(
    path: Path,
    k: int,
    entry: dict[str, Any],
    fingerprint: str,
    profile: RankingProfile,
    mask: tuple[str, ...],
    trainer_config_sha256: str,
) -> None:
    if frozenset(p.name for p in path.iterdir()) != _MEMBER_FILES:
        raise _fail(f"member {k}: unexpected or missing files")
    try:
        manifest = load_manifest(path)
    except (OSError, ValueError) as exc:
        raise _fail(f"member {k}: integrity check failed ({type(exc).__name__})") from None
    if manifest.model_sha256 != entry["model_sha256"]:
        raise _fail(f"member {k}: the model file is not the one the manifest names")
    if manifest.profile is not profile:
        raise _fail(f"member {k}: trained for another profile")
    if manifest.dataset_fingerprint != fingerprint:
        raise _fail(f"member {k}: trained on another dataset (fingerprint)")
    if manifest.trainer_config_sha256 != trainer_config_sha256:
        raise _fail(f"member {k}: trained with another trainer config")
    if manifest.feature_spec_hash != feature_spec_hash():
        raise _fail(f"member {k}: built against another FEATURE_SPEC")
    if manifest.mask != mask:
        raise _fail(f"member {k}: trained with another feature mask")


def load_shuffled_models(verified: VerifiedNullEnsemble) -> list[TrainedModel]:
    """The shuffled member models of a VERIFIED ensemble in member order (``k = 0 .. n - 1``).

    The sha256 of every loaded model text must be the model hash of its verified entry (a member
    replaced after :func:`verify_null_ensemble` by another self-consistent model is refused)."""
    if len(verified.shuffled_model_sha256s) != len(verified.shuffled_dirs):
        raise _fail("the verified ensemble lists no model hash for every member")
    models: list[TrainedModel] = []
    for k, (directory, expected) in enumerate(
        zip(verified.shuffled_dirs, verified.shuffled_model_sha256s, strict=True)
    ):
        try:
            model = load_model_dir(directory)
        except (OSError, ValueError) as exc:
            raise _fail(f"member {k} cannot be loaded ({type(exc).__name__})") from None
        if _sha(model.model_text().encode("utf-8")) != expected:
            raise _fail(f"member {k}: the loaded model is not the verified one (sha256 differs)")
        models.append(model)
    return models
