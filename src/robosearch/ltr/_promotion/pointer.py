"""The promoted pointer ``<models>/<profile>/PROMOTED.json`` (ADR-0013 D-7).

Format ``robosearch-promoted-v1`` (an L5 format; the details D-7 leaves open are fixed in the
docstring of ``schemas/feedback.py``): every key is present (``null`` where not applicable) and
there is no other key; ``pointer_sha256`` is the sha256 of the canonical JSON of the object without
that key. Writing is atomic (hidden temp file in the same directory, fsync, ``os.replace``,
directory fsync), happens only under the inter-process :func:`promotion_lock`, and is refused if the
file on disk differs from the one the command read. Reading never raises: it returns ``ok``,
``absent`` or ``invalid`` with a path-free reason.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import uuid
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from robosearch.ltr._export.fsio import fsync_dir, write_durable
from robosearch.ltr._promotion.errors import (
    PointerConflictError,
    PointerError,
    PromotionBusyError,
)
from robosearch.ltr._promotion.paths import POINTER_FILE, PromotionPaths
from robosearch.schemas import RankingProfile, experiment_id_of

__all__ = [
    "POINTER_SCHEMA",
    "Demotion",
    "Evidence",
    "Experiment",
    "ModelBlock",
    "Override",
    "Pointer",
    "PointerRead",
    "Previous",
    "PromotionLock",
    "RestoredModel",
    "build_pointer",
    "pointer_sha256_of",
    "promotion_lock",
    "read_pointer",
    "write_pointer",
]

POINTER_SCHEMA: Final[str] = "robosearch-promoted-v1"
_MAX_POINTER_BYTES: Final[int] = 1_000_000
_Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Version = Annotated[str, Field(pattern=r"^\d{8}T\d{12}Z-[0-9a-f]{12}$")]
_SetId = Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]
_RunId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
_Written = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")]
Action = Literal["bootstrap", "promotion", "demotion", "rollback", "share"]
DemotionRole = Literal["served", "control", "replaced"]
FailVerdict = Literal["FAIL", "CONDITIONAL"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Evidence(_Frozen):
    """Why a model may be served."""

    kind: Literal["adr-0012-evidence", "promotion-gate"]
    run_id: _RunId
    report_sha256: _Sha
    eval_set_id: _SetId | None
    look_no: Annotated[int, Field(ge=1)] | None
    fresh: bool
    rrf_verdict: Literal["PASS"]

    @model_validator(mode="after")
    def _kind_rules(self) -> Evidence:
        if self.kind == "adr-0012-evidence":
            if self.fresh or self.eval_set_id is not None or self.look_no is not None:
                raise ValueError("adr-0012-evidence is never fresh and has no set or look")
        elif self.eval_set_id is None or self.look_no is None:
            raise ValueError("promotion-gate evidence needs eval_set_id and look_no")
        return self


def _check_block(
    label: str,
    version: str | None,
    hashes: tuple[str | None, str | None, str | None],
    evidence: Evidence | None,
) -> None:
    model_sha, manifest_sha, masked_sha = hashes
    if version is None:
        if (
            any(v is not None for v in (model_sha, manifest_sha, masked_sha))
            or evidence is not None
        ):
            raise ValueError(f"{label}: no version, so hashes and evidence must be null")
    elif model_sha is None or manifest_sha is None or evidence is None:
        raise ValueError(f"{label}: a version needs model_sha256, manifest_sha256 and evidence")


class Experiment(_Frozen):
    experiment_id: Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]
    control_version: _Version | None
    control_model_sha256: _Sha | None
    control_manifest_sha256: _Sha | None
    control_masked_model_sha256: _Sha | None
    control_evidence: Evidence | None
    treatment_share_bp: Annotated[int, Field(ge=1, le=9999)]

    @model_validator(mode="after")
    def _control(self) -> Experiment:
        _check_block(
            "experiment control",
            self.control_version,
            (
                self.control_model_sha256,
                self.control_manifest_sha256,
                self.control_masked_model_sha256,
            ),
            self.control_evidence,
        )
        return self


class Demotion(_Frozen):
    role: DemotionRole
    version: _Version
    model_sha256: _Sha
    rrf_verdict: FailVerdict
    reasons: tuple[str, ...]
    eval_set_id: _SetId
    run_id: _RunId
    report_sha256: _Sha
    look_no: Annotated[int, Field(ge=1)]


class RestoredModel(_Frozen):
    model_sha256: _Sha
    rrf_verdict: FailVerdict
    eval_set_id: _SetId
    run_id: _RunId


class Override(_Frozen):
    kind: Literal["restored_failed_model"]
    restored: Annotated[tuple[RestoredModel, ...], Field(min_length=1)]


class Previous(_Frozen):
    version: _Version | None
    model_sha256: _Sha | None
    manifest_sha256: _Sha | None
    masked_model_sha256: _Sha | None
    evidence: Evidence | None
    experiment: Experiment | None

    @model_validator(mode="after")
    def _block(self) -> Previous:
        _check_block(
            "previous",
            self.version,
            (self.model_sha256, self.manifest_sha256, self.masked_model_sha256),
            self.evidence,
        )
        return self


class Pointer(_Frozen):
    """A validated ``PROMOTED.json``."""

    schema_id: Literal["robosearch-promoted-v1"] = Field(alias="schema")
    profile: RankingProfile
    action: Action
    version: _Version | None
    model_sha256: _Sha | None
    manifest_sha256: _Sha | None
    masked_model_sha256: _Sha | None
    evidence: Evidence | None
    experiment: Experiment | None
    demotions: tuple[Demotion, ...]
    override: Override | None
    previous: Previous | None
    written_at: _Written
    pointer_sha256: _Sha

    @model_validator(mode="after")
    def _consistent(self) -> Pointer:
        _check_block(
            "pointer",
            self.version,
            (self.model_sha256, self.manifest_sha256, self.masked_model_sha256),
            self.evidence,
        )
        for name, version, experiment in (
            ("experiment", self.version, self.experiment),
            (
                "previous.experiment",
                None if self.previous is None else self.previous.version,
                None if self.previous is None else self.previous.experiment,
            ),
        ):
            if experiment is None:
                continue
            expected = experiment_id_of(
                self.profile, experiment.control_version, version, experiment.treatment_share_bp
            )
            if experiment.experiment_id != expected:
                raise ValueError(f"{name}.experiment_id does not match the versions and share")
        return self

    def block(self) -> ModelBlock | None:
        """The served model of the pointer (``None``: RRF)."""
        if self.version is None:
            return None
        assert self.model_sha256 is not None and self.manifest_sha256 is not None
        assert self.evidence is not None
        return ModelBlock(
            self.version,
            self.model_sha256,
            self.manifest_sha256,
            self.masked_model_sha256,
            self.evidence,
        )

    def names_gate_run(self) -> bool:
        """Whether anything in the pointer refers to a run of the gate: promotion-gate evidence
        (also in ``previous``), a demotion or a restore override. Such a pointer cannot exist
        without a ledger."""
        experiments = [self.experiment]
        evidence = [self.evidence]
        if self.previous is not None:
            experiments.append(self.previous.experiment)
            evidence.append(self.previous.evidence)
        evidence += [e.control_evidence for e in experiments if e is not None]
        return (
            bool(self.demotions)
            or self.override is not None
            or any(e is not None and e.kind == "promotion-gate" for e in evidence)
        )

    def control_block(self) -> ModelBlock | None:
        """The control model of the experiment (``None``: no experiment or an RRF control)."""
        e = self.experiment
        if e is None or e.control_version is None:
            return None
        assert e.control_model_sha256 is not None and e.control_manifest_sha256 is not None
        assert e.control_evidence is not None
        return ModelBlock(
            e.control_version,
            e.control_model_sha256,
            e.control_manifest_sha256,
            e.control_masked_model_sha256,
            e.control_evidence,
        )


@dataclass(frozen=True, slots=True)
class ModelBlock:
    """One model a pointer names, with its evidence."""

    version: str
    model_sha256: str
    manifest_sha256: str
    masked_model_sha256: str | None
    evidence: Evidence


def pointer_sha256_of(body: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of ``body`` without ``pointer_sha256`` (D-7)."""
    clean = {k: v for k, v in body.items() if k != "pointer_sha256"}
    text = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _written_at(when: datetime | None) -> str:
    moment = datetime.now(UTC) if when is None else when
    if moment.tzinfo is None:
        raise PointerError("written_at must be timezone-aware")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _dump(model: BaseModel | None) -> Any:
    return None if model is None else model.model_dump(mode="json", by_alias=True)


def build_pointer(
    profile: RankingProfile,
    action: Action,
    *,
    served: ModelBlock | None,
    experiment: Experiment | None = None,
    demotions: tuple[Demotion, ...] = (),
    override: Override | None = None,
    previous: Previous | None = None,
    written_at: datetime | None = None,
) -> Pointer:
    """A sealed, validated pointer."""
    body: dict[str, Any] = {
        "schema": POINTER_SCHEMA,
        "profile": profile.value,
        "action": action,
        "version": None if served is None else served.version,
        "model_sha256": None if served is None else served.model_sha256,
        "manifest_sha256": None if served is None else served.manifest_sha256,
        "masked_model_sha256": None if served is None else served.masked_model_sha256,
        "evidence": None if served is None else _dump(served.evidence),
        "experiment": _dump(experiment),
        "demotions": [_dump(d) for d in demotions],
        "override": _dump(override),
        "previous": _dump(previous),
        "written_at": _written_at(written_at),
    }
    body["pointer_sha256"] = pointer_sha256_of(body)
    try:
        return Pointer.model_validate(body)
    except ValidationError as exc:
        raise PointerError(f"invalid pointer: {_errors(exc)}") from None


def _errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'pointer'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_input=False, include_context=False)
    )


# ------------------------------------------------------------------------------------- read
@dataclass(frozen=True, slots=True)
class PointerRead:
    """What is on disk: ``digest`` is the sha256 of the file bytes (``None`` when absent or
    unreadable) and is what a writer compares against."""

    status: Literal["ok", "absent", "invalid"]
    pointer: Pointer | None = None
    digest: str | None = None
    reason: str | None = None


def _pointer_path(models_root: Path, profile: RankingProfile) -> Path:
    return Path(models_root) / profile.value / POINTER_FILE


def read_pointer(models_root: Path, profile: RankingProfile) -> PointerRead:
    """Read and verify the pointer of ``profile``; never raises."""
    path = _pointer_path(models_root, profile)
    try:
        with path.open("rb") as handle:
            raw = handle.read(_MAX_POINTER_BYTES + 1)
    except FileNotFoundError:
        if os.path.lexists(path):  # a dangling link is present, not absent
            return PointerRead("invalid", reason="the pointer cannot be read")
        return PointerRead("absent")
    except OSError as exc:
        return PointerRead("invalid", reason=f"the pointer cannot be read ({exc.strerror})")
    digest = hashlib.sha256(raw).hexdigest()

    def invalid(reason: str) -> PointerRead:
        return PointerRead("invalid", digest=digest, reason=reason)

    if len(raw) > _MAX_POINTER_BYTES:
        return invalid("the pointer is too large")
    try:
        loaded: object = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return invalid("the pointer is not valid JSON")
    if not isinstance(loaded, dict):
        return invalid("the pointer is not a JSON object")
    body = cast("dict[str, Any]", loaded)
    if body.get("schema") != POINTER_SCHEMA:
        return invalid("the pointer has an unknown schema")
    try:
        computed = pointer_sha256_of(body)
    except ValueError:
        return invalid("the pointer holds a non-finite number")
    if body.get("pointer_sha256") != computed:
        return invalid("pointer_sha256 does not match the pointer content")
    try:
        pointer = Pointer.model_validate(body)
    except ValidationError as exc:
        return invalid(f"the pointer is invalid: {_errors(exc)}")
    if pointer.profile is not profile:
        return invalid(f"the pointer is of profile {pointer.profile.value}")
    return PointerRead("ok", pointer=pointer, digest=digest)


# ------------------------------------------------------------------------------------ write
@dataclass(frozen=True, slots=True, eq=False)
class PromotionLock:
    """Proof that the caller holds the promotion lock of ``models`` (see :func:`promotion_lock`)."""

    models: Path


@contextlib.contextmanager
def promotion_lock(paths: PromotionPaths, *, timeout_sec: float) -> Generator[PromotionLock]:
    """Hold ``<models>/.promotion.lock`` (inter-process; released when the process dies)."""
    paths.models.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(paths.lock))
    try:
        lock.acquire(timeout=timeout_sec)
    except Timeout:
        raise PromotionBusyError(
            f"another promotion command holds the promotion lock (waited {timeout_sec:g} s)"
        ) from None
    try:
        yield PromotionLock(paths.models)
    finally:
        lock.release()


def write_pointer(
    lock: PromotionLock,
    pointer: Pointer,
    *,
    expected_digest: str | None,
    before_replace: Callable[[], None] | None = None,
    replace_unreadable: bool = False,
) -> str:
    """Atomically publish ``pointer``; returns the digest of the new file bytes.

    ``expected_digest`` is the ``PointerRead.digest`` of what the command read (``None``: the
    pointer was absent). :class:`PointerConflictError` if the file changed since. ``before_replace``
    is a crash-injection point for tests.

    ``replace_unreadable`` (``rollback --to-rrf`` only) also replaces a pointer whose bytes cannot
    be read at all, so there is no digest to compare; it is accepted only for a pointer that serves
    no model. A directory in the pointer's place is renamed aside, never removed.
    """
    if replace_unreadable and (pointer.version is not None or pointer.experiment is not None):
        raise PointerError("only a pointer that serves no model may replace an unreadable one")
    target = _pointer_path(lock.models, pointer.profile)
    current = read_pointer(lock.models, pointer.profile)
    unreadable = current.status == "invalid" and current.digest is None
    if current.digest != expected_digest or (
        expected_digest is None
        and current.status != "absent"
        and not (replace_unreadable and unreadable)
    ):
        raise PointerConflictError(
            f"the pointer of {pointer.profile.value} changed since the command read it; "
            "nothing was written"
        )
    body = pointer.model_dump(mode="json", by_alias=True)
    if pointer_sha256_of(body) != pointer.pointer_sha256:
        raise PointerError("refusing to write a pointer whose seal does not match")
    data = (json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex[:12]}")
    try:
        write_durable(tmp, data)
        if before_replace is not None:
            before_replace()
        if replace_unreadable and unreadable and target.is_dir() and not target.is_symlink():
            os.rename(
                target, target.with_name(f".{target.name}.unreadable-{uuid.uuid4().hex[:12]}")
            )
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    with contextlib.suppress(OSError):
        fsync_dir(target.parent)
    return hashlib.sha256(data).hexdigest()
