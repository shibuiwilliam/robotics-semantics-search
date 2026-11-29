"""Model artifact packaging: self-describing, hash-verified, atomically published (task P3-08).

Layout (default root ``Settings.models_dir`` = ``<data_dir>/models``)::

    <root>/<profile>/<version>/
        model.txt       LightGBM text model (``TrainedModel.model_text()``)
        model.json      sidecar (``TrainedModel.sidecar()``; same bytes as ``TrainedModel.save``)
        manifest.json   :class:`ModelManifest` (hashes, feature order, provenance)

``version`` = ``<UTC timestamp, microseconds>-<first 12 hex of the model.txt sha256>``, e.g.
``20261128T120000123456Z-0a1b2c3d4e5f``; names sort chronologically, so "latest" is the highest
name (two exports in the same microsecond tie-break on the model hash). A directory whose name is
chosen by the caller (``out_dir``) is not discoverable through :func:`list_models`.

Publication is atomic: everything is written into a hidden sibling directory
(``.<version>.tmp-<id>``), every file and then the directory are fsynced, the directory is renamed
to its final name (``os.rename``: a non-empty or existing target is refused, never replaced) and
the parent directory is fsynced last. A failure at any point removes the temp directory; a crash
can leave only a hidden temp directory, which listing and loading ignore. Known gap: an EMPTY
directory created by someone else at the target name between the existence check and the rename
would be replaced on POSIX (no exporter ever creates such a directory).

Integrity (:func:`load_model_dir`), in this order, each failure is a
:class:`ModelIntegrityError`: manifest parses and its own ``manifest_sha256`` matches; ``model.txt``
and ``model.json`` exist and match their recorded sha256; the sidecar parses and agrees with the
duplicated manifest fields. Only then staleness is judged against the RUNNING code
(:class:`StaleModelError`: ``feature_spec_hash`` and feature order), and the artifact is rebuilt
with ``TrainedModel.load``. The hashes detect accidental corruption and casual edits; they are not
a signature (whoever can rewrite all three files can reseal them).

Manifests and sidecars never contain absolute paths (the export is refused if the sidecar does,
e.g. an absolute ``mlflow.tracking_uri`` in the trainer config). JSON is written with sorted keys.
``extra_files`` (retrained candidates: ``lineage.json``, ADR-0013 D-6) are written into the same
temp directory, so they appear atomically with the model; they are not part of the manifest.

The optional Vespa export lives in ``robosearch.ltr._export.vespa`` and is re-exported here.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from robosearch import __version__ as robosearch_version
from robosearch.ltr._export.fsio import fsync_dir, write_durable
from robosearch.ltr._export.vespa import VespaExportError, export_vespa_json, vespa_feature_name
from robosearch.ltr._training.model import (
    MODEL_FILE,
    SIDECAR_FILE,
    SIDECAR_SCHEMA,
    ModelArtifactError,
    TrainedModel,
)
from robosearch.schemas.ltr import RankingProfile, feature_names, feature_spec_hash

__all__ = [
    "MANIFEST_FILE",
    "ModelExistsError",
    "ModelExportError",
    "ModelIntegrityError",
    "ModelManifest",
    "ModelRef",
    "StaleModelError",
    "VespaExportError",
    "export_model_dir",
    "export_vespa_json",
    "latest_model_dir",
    "list_models",
    "load_manifest",
    "load_model_dir",
    "models_root",
    "vespa_feature_name",
]

MANIFEST_FILE: Final[str] = "manifest.json"
MANIFEST_SCHEMA: Final[str] = "robosearch-ltr-manifest-v1"
_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"^\d{8}T\d{12}Z-[0-9a-f]{12}$")
_SHA: Final[str] = r"^[0-9a-f]{64}$"
_DRIVE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")
# manifest field -> must equal the same-named sidecar entry
_SIDECAR_FIELDS: Final[tuple[str, ...]] = (
    "profile",
    "feature_names",
    "used_features",
    "mask",
    "feature_spec_hash",
    "objective",
    "trainer_config_sha256",
    "dataset_fingerprint",
    "seed",
    "best_iteration",
    "metrics",
    "lightgbm_version",
)


class ModelExportError(ValueError):
    """The model cannot be exported (e.g. its sidecar would carry an absolute path)."""


class ModelExistsError(FileExistsError):
    """The target version directory already exists; exports never overwrite."""


class ModelIntegrityError(ModelArtifactError):
    """A file of the model directory is missing, malformed, altered or inconsistent."""


class StaleModelError(ModelArtifactError):
    """The artifact is intact but built against another FEATURE_SPEC / feature order."""


class ModelManifest(BaseModel):
    """``manifest.json``: provenance and hashes of one exported model version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["robosearch-ltr-manifest-v1"] = MANIFEST_SCHEMA
    profile: RankingProfile
    version: str = Field(pattern=_VERSION_RE.pattern)
    created_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
    robosearch_version: str = Field(min_length=1)
    lightgbm_version: str = Field(min_length=1)
    feature_names: tuple[str, ...]
    used_features: tuple[str, ...]
    mask: tuple[str, ...]
    feature_spec_hash: str = Field(pattern=_SHA)
    objective: str = Field(min_length=1)
    best_iteration: int = Field(ge=0)
    model_sha256: str = Field(pattern=_SHA)
    sidecar_sha256: str = Field(pattern=_SHA)
    trainer_config_sha256: str = Field(pattern=_SHA)
    dataset_fingerprint: str = Field(min_length=1)
    seed: int
    metrics: dict[str, dict[str, float]]
    manifest_sha256: str = Field(pattern=_SHA)

    def _body(self) -> dict[str, Any]:
        body = self.model_dump(mode="json")
        body.pop("manifest_sha256")
        return body

    def compute_sha256(self) -> str:
        """sha256 over the canonical JSON of every field except ``manifest_sha256``."""
        text = json.dumps(self._body(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def sealed(cls, **fields: Any) -> ModelManifest:
        """Validate ``fields`` (without ``manifest_sha256``) and attach the self hash."""
        draft = cls.model_validate({**fields, "manifest_sha256": "0" * 64})
        return draft.model_copy(update={"manifest_sha256": draft.compute_sha256()})

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=2) + "\n"


@dataclass(frozen=True)
class ModelRef:
    """One complete exported version found under a root."""

    profile: str
    version: str
    path: Path


# ------------------------------------------------------------------------------------ helpers
def models_root() -> Path:
    """Default root of exported models: ``Settings.models_dir`` (``<data_dir>/models``)."""
    from robosearch.settings import get_settings

    return get_settings().models_dir


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC)
    if dt.tzinfo is None:
        raise ValueError("created_at must be timezone-aware (UTC)")
    return dt.astimezone(UTC)


def _path_like(value: str) -> bool:
    return value.startswith(("/", "~", "file:", "sqlite:")) or bool(_DRIVE.match(value))


def _find_path_like(obj: object, where: str = "$") -> str | None:
    if isinstance(obj, str):
        return where if _path_like(obj) else None
    if isinstance(obj, dict):
        for key, val in cast(dict[str, object], obj).items():
            hit = _find_path_like(val, f"{where}.{key}")
            if hit:
                return hit
    elif isinstance(obj, list):
        for i, val in enumerate(cast(list[object], obj)):
            hit = _find_path_like(val, f"{where}[{i}]")
            if hit:
                return hit
    return None


def _profile_name(profile: RankingProfile | str) -> str:
    return RankingProfile(profile).value


def _build_manifest(
    model: TrainedModel,
    sidecar: dict[str, Any],
    model_bytes: bytes,
    sidecar_bytes: bytes,
    when: datetime,
) -> ModelManifest:
    model_sha = _sha(model_bytes)
    return ModelManifest.sealed(
        profile=model.profile,
        version=f"{when.strftime('%Y%m%dT%H%M%S%f')}Z-{model_sha[:12]}",
        created_at=when.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        robosearch_version=robosearch_version,
        lightgbm_version=sidecar["lightgbm_version"],
        feature_names=model.feature_names,
        used_features=model.used_features,
        mask=model.mask,
        feature_spec_hash=model.spec_hash,
        objective=model.config.objective,
        best_iteration=model.best_iteration,
        model_sha256=model_sha,
        sidecar_sha256=_sha(sidecar_bytes),
        trainer_config_sha256=model.config_sha256,
        dataset_fingerprint=model.dataset_fingerprint,
        seed=model.seed,
        metrics=model.metrics,
    )


# ------------------------------------------------------------------------------------- export
def _extra_payload(
    manifest: ModelManifest, extra_files: Callable[[ModelManifest], Mapping[str, bytes]] | None
) -> dict[str, bytes]:
    if extra_files is None:
        return {}
    files = dict(extra_files(manifest))
    reserved = {MODEL_FILE, SIDECAR_FILE, MANIFEST_FILE}
    for name in files:
        if name in reserved or name.startswith(".") or Path(name).name != name:
            raise ModelExportError(f"invalid extra file name {name!r}")
    return files


def export_model_dir(
    model: TrainedModel,
    out_dir: Path | str | None = None,
    *,
    root: Path | str | None = None,
    created_at: datetime | None = None,
    extra_files: Callable[[ModelManifest], Mapping[str, bytes]] | None = None,
) -> ModelManifest:
    """Publish ``model`` as a new, verified version directory and return its manifest.

    ``out_dir`` is the final version directory (tests; must not exist). Without it the directory
    is ``<root or models_root()>/<profile>/<version>``. ``created_at`` (UTC-aware; default now)
    fixes the timestamp part of the version, making exports reproducible byte for byte.
    ``extra_files(manifest)`` returns further files published atomically with the model.
    Raises :class:`ModelExistsError` if the target exists (it is never overwritten) and
    :class:`ModelExportError` if the sidecar would carry an absolute path.
    """
    when = _utc(created_at)
    sidecar = model.sidecar()
    hit = _find_path_like(sidecar)
    if hit:
        raise ModelExportError(f"refusing to export a path-like value at sidecar {hit}")
    model_bytes = model.model_text().encode("utf-8")
    sidecar_bytes = (json.dumps(sidecar, sort_keys=True, indent=2) + "\n").encode("utf-8")
    manifest = _build_manifest(model, sidecar, model_bytes, sidecar_bytes, when)
    extra = _extra_payload(manifest, extra_files)

    if out_dir is None:
        base = Path(root) if root is not None else models_root()
        final = base / manifest.profile.value / manifest.version
    else:
        final = Path(out_dir)
    if os.path.lexists(final):
        raise ModelExistsError(f"model version already exists: {final.name}")
    parent = final.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{final.name}.tmp-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()
    try:
        write_durable(tmp / MODEL_FILE, model_bytes)
        write_durable(tmp / SIDECAR_FILE, sidecar_bytes)
        write_durable(tmp / MANIFEST_FILE, manifest.to_json().encode("utf-8"))
        for name, data in extra.items():
            write_durable(tmp / name, data)
        fsync_dir(tmp)
        try:
            os.rename(tmp, final)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise ModelExistsError(f"model version already exists: {final.name}") from exc
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    with contextlib.suppress(OSError):
        fsync_dir(parent)
    return manifest


# -------------------------------------------------------------------------------------- load
def _read_bytes(path: Path, what: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ModelIntegrityError(f"cannot read {what}: {exc.strerror or 'io error'}") from exc


def _read_verified(directory: Path | str) -> tuple[ModelManifest, dict[str, Any]]:
    src = Path(directory)
    raw = _read_bytes(src / MANIFEST_FILE, MANIFEST_FILE)
    try:
        manifest = ModelManifest.model_validate_json(raw)
    except ValueError as exc:
        raise ModelIntegrityError(f"{MANIFEST_FILE} is malformed: {exc}") from exc
    if manifest.compute_sha256() != manifest.manifest_sha256:
        raise ModelIntegrityError(f"{MANIFEST_FILE} was altered (manifest_sha256 mismatch)")
    model_bytes = _read_bytes(src / MODEL_FILE, MODEL_FILE)
    if _sha(model_bytes) != manifest.model_sha256:
        raise ModelIntegrityError(f"{MODEL_FILE} does not match its recorded sha256")
    sidecar_bytes = _read_bytes(src / SIDECAR_FILE, SIDECAR_FILE)
    if _sha(sidecar_bytes) != manifest.sidecar_sha256:
        raise ModelIntegrityError(f"{SIDECAR_FILE} does not match its recorded sha256")
    try:
        sidecar = json.loads(sidecar_bytes)
    except ValueError as exc:
        raise ModelIntegrityError(f"{SIDECAR_FILE} is not valid JSON") from exc
    if not isinstance(sidecar, dict) or sidecar.get("schema") != SIDECAR_SCHEMA:  # pyright: ignore[reportUnknownMemberType]
        raise ModelIntegrityError(f"{SIDECAR_FILE} has an unknown schema")
    body = manifest.model_dump(mode="json")
    for field in _SIDECAR_FIELDS:
        if body[field] != sidecar.get(field):  # pyright: ignore[reportUnknownMemberType]
            raise ModelIntegrityError(f"{MANIFEST_FILE} disagrees with {SIDECAR_FILE} on {field!r}")
    return manifest, sidecar  # pyright: ignore[reportUnknownVariableType]


def load_manifest(directory: Path | str) -> ModelManifest:
    """The manifest of ``directory`` after the full integrity check (no staleness check)."""
    return _read_verified(directory)[0]


def load_model_dir(directory: Path | str) -> TrainedModel:
    """Verify and reload an exported model; see the module docstring for the check order."""
    manifest, _ = _read_verified(directory)
    if manifest.feature_spec_hash != feature_spec_hash():
        raise StaleModelError("model was trained against another FEATURE_SPEC; retrain it")
    if manifest.feature_names != feature_names():
        raise StaleModelError("model feature names/order differ from the running FEATURE_SPEC")
    return TrainedModel.load(directory)


# ------------------------------------------------------------------------------------ listing
def list_models(root: Path | str | None = None) -> list[ModelRef]:
    """Complete exported versions under ``root`` (``<profile>/<version>`` with a manifest).

    Sorted by ``(profile, version)``; hidden temp directories, directories without a
    ``manifest.json``, unknown profiles and non-version names are ignored. The manifest is not
    verified here (that is :func:`load_model_dir`'s job).
    """
    base = Path(root) if root is not None else models_root()
    if not base.is_dir():
        return []
    valid = {p.value for p in RankingProfile}
    found: list[ModelRef] = []
    for pdir in sorted(base.iterdir()):
        if pdir.name not in valid or not pdir.is_dir():
            continue
        for vdir in sorted(pdir.iterdir()):
            if _VERSION_RE.match(vdir.name) and (vdir / MANIFEST_FILE).is_file():
                found.append(ModelRef(profile=pdir.name, version=vdir.name, path=vdir))
    return found


def latest_model_dir(profile: RankingProfile | str, root: Path | str | None = None) -> Path | None:
    """The complete version directory of ``profile`` with the highest version name, else None."""
    name = _profile_name(profile)
    versions = [r for r in list_models(root) if r.profile == name]
    return max(versions, key=lambda r: r.version).path if versions else None
