"""What serving loads (ADR-0013 D-7) and what health and the startup log report (D-14).

:func:`resolve_serving` is THE resolver: serving, the evaluation harness and the latency harness
use it, so "the served model" means one thing. It is applied to each arm (the pointed version and
an experiment's control), first matching row:

0. the profile is in ``rrf_only`` (ADR-0019 D-2, default
   ``schemas.RRF_ONLY_PROFILES``): whatever the ship config,
   the pointer or an unreadable ship config say                -> RRF, ``rrf_only``
   (no model is loaded, no experiment is formed, ``fresh_status`` is null; the pointer is still
   read so that health shows a recorded demotion)
1. no usable ship config                                     -> RRF, ``ship_config``
2. pointer unreadable / wrong schema or profile / bad seal,
   or ANY named version missing, altered or stale, or its
   mask not the training exclusion of its lineage (D-7)      -> RRF (both arms), ``pointer_invalid``
3. the arm names no version and a ``served`` / ``control``
   demotion is recorded                                      -> RRF, ``demoted``
4. fallback profile and no qualifying evidence (or no
   pointer)                                                  -> RRF, ``rrf_fallback``
5. no pointer, or the arm names no version                   -> RRF, ``not_promoted``
6. otherwise                                                 -> the arm's model

There is never a fallback to "latest" or to ``previous``, candidate roots are never listed and the
ledger is never an input of what is served. :func:`read_serving_status` re-reads the pointers and
the ledger at request time for reporting only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

from robosearch.ltr._export.lineage import LineageError, read_lineage
from robosearch.ltr._promotion.artifacts import exclusion_of_lineage
from robosearch.ltr._promotion.errors import LedgerUnreadableError
from robosearch.ltr._promotion.ledger import (
    Ledger,
    LedgerHistory,
    LedgerView,
    LookEndBody,
    RunRejectedBody,
)
from robosearch.ltr._promotion.pointer import (
    Evidence,
    ModelBlock,
    Pointer,
    PointerRead,
    RestoredModel,
    read_pointer,
)
from robosearch.ltr.exporter import ModelIntegrityError, load_manifest, load_model_dir
from robosearch.ltr.ranker import model_version_of
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RRF_ONLY_PROFILES, RankingProfile

__all__ = [
    "RRF_ONLY_REASON",
    "ArmResolution",
    "ArmRole",
    "ArmStatus",
    "DemotionStatus",
    "ExperimentResolution",
    "ExperimentStatus",
    "FreshStatus",
    "LastGate",
    "ProfileResolution",
    "ProfileStatus",
    "ServingResolution",
    "ShipView",
    "SkipCode",
    "UnverifiedReason",
    "evidence_qualifies",
    "read_serving_status",
    "resolve_profile",
    "resolve_serving",
]

SkipCode = Literal[
    "ship_config", "pointer_invalid", "demoted", "rrf_fallback", "not_promoted", "rrf_only"
]
"""Why an arm serves the RRF order (the ``/v1/health`` skip codes of D-7; ``rrf_only``: ADR-0019
D-2, a profile that leaves the model line)."""
RRF_ONLY_REASON: Final[str] = "ADR-0019: default quality filter plus RRF"
ArmRole = Literal["served", "control"]
PointerStatus = Literal["ok", "absent", "invalid"]
FreshStatus = Literal["pass", "restored_failed", "unverified"]
UnverifiedReason = Literal["never_evaluated", "not_evaluable", "incomplete", "ledger_unreadable"]
GateState = Literal["complete", "incomplete", "rejected"]
_MAX_REASON: Final[int] = 300


class ShipView(Protocol):
    """What the resolver reads of the ship config (``ltr.ship.ShipConfig`` satisfies it)."""

    @property
    def shipped(self) -> frozenset[str]: ...

    def fallback_reason(self, profile: str) -> str | None: ...


@dataclass(frozen=True, slots=True, eq=False)
class ArmResolution:
    """One traffic arm of a profile.

    ``model`` is ``None`` iff the arm serves RRF, and then ``skip_code`` and ``reason`` say why.
    ``version`` / ``model_sha256`` echo what the pointer names (also when it is not served).
    ``model_version`` is the string responses and assignment records carry
    (``robosearch-ltr-<profile>:<12 hex>``), ``None`` for RRF.
    """

    role: ArmRole
    version: str | None = None
    model_sha256: str | None = None
    masked_model_sha256: str | None = None
    model: TrainedModel | None = None
    model_version: str | None = None
    skip_code: SkipCode | None = None
    reason: str | None = None
    evidence: Evidence | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ExperimentResolution:
    experiment_id: str
    treatment_share_bp: int
    control: ArmResolution


@dataclass(frozen=True, slots=True, eq=False)
class ProfileResolution:
    """What one profile serves. ``served`` is the treatment arm while an experiment is active."""

    profile: RankingProfile
    served: ArmResolution
    experiment: ExperimentResolution | None
    pointer_status: PointerStatus
    pointer_digest: str | None
    pointer: Pointer | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ServingResolution:
    """The resolution of every profile, taken once at startup."""

    profiles: Mapping[RankingProfile, ProfileResolution]
    models_root: Path
    ship_error: str | None = None

    def served_models(self) -> dict[RankingProfile, TrainedModel]:
        """The models of the base (treatment) reranker."""
        return {p: r.served.model for p, r in self.profiles.items() if r.served.model is not None}

    def control_models(self) -> dict[RankingProfile, TrainedModel]:
        """The control-arm models of the profiles WITH an experiment (an RRF control has none)."""
        return {
            p: r.experiment.control.model
            for p, r in self.profiles.items()
            if r.experiment is not None and r.experiment.control.model is not None
        }

    def experiments(self) -> dict[RankingProfile, ExperimentResolution]:
        return {p: r.experiment for p, r in self.profiles.items() if r.experiment is not None}


def evidence_qualifies(evidence: Evidence | None) -> bool:
    """Whether evidence lets a FALLBACK profile serve a model (D-7): a fresh promotion-gate PASS
    against RRF on a registered set. ``bootstrap`` (``adr-0012-evidence``) never qualifies."""
    return (
        evidence is not None
        and evidence.kind == "promotion-gate"
        and evidence.fresh
        and evidence.eval_set_id is not None
        and evidence.rrf_verdict == "PASS"
    )


class _Unloadable(Exception):
    pass


def _load_block(models_root: Path, profile: RankingProfile, block: ModelBlock) -> TrainedModel:
    """The verified model a pointer block names; :class:`_Unloadable` with a path-free reason.

    ADR-0019 D-7: the model's mask must be the training exclusion its lineage records (no lineage:
    empty, so an older or bootstrap model without a mask still loads); a lineage that cannot be
    verified or belongs to another model makes the block unloadable."""
    directory = Path(models_root) / profile.value / block.version
    if not directory.is_dir():
        raise _Unloadable(f"version {block.version} is missing")
    try:
        manifest = load_manifest(directory)
        if manifest.model_sha256 != block.model_sha256:
            raise _Unloadable(f"version {block.version}: model hash differs from the pointer")
        if (
            manifest.manifest_sha256 != block.manifest_sha256
            or manifest.profile is not profile
            or manifest.version != block.version
        ):
            raise _Unloadable(f"version {block.version}: manifest differs from the pointer")
        try:
            lineage = read_lineage(directory)
        except LineageError:
            raise _Unloadable(f"version {block.version}: the lineage cannot be verified") from None
        if lineage is not None and lineage.model_sha256 != manifest.model_sha256:
            raise _Unloadable(f"version {block.version}: the lineage belongs to another model")
        if exclusion_of_lineage(lineage) != frozenset(manifest.mask):
            raise _Unloadable(
                f"version {block.version}: the feature mask is not the training exclusion its "
                "lineage records"
            )
        return load_model_dir(directory)
    except _Unloadable:
        raise
    except ModelIntegrityError:
        raise _Unloadable(f"version {block.version} fails the integrity check") from None
    except Exception as exc:  # stale FEATURE_SPEC, unreadable booster, ... : never raise
        raise _Unloadable(
            f"version {block.version} cannot be loaded ({type(exc).__name__})"
        ) from None


def _rrf(role: ArmRole, code: SkipCode, reason: str, block: ModelBlock | None) -> ArmResolution:
    return ArmResolution(
        role=role,
        version=None if block is None else block.version,
        model_sha256=None if block is None else block.model_sha256,
        masked_model_sha256=None if block is None else block.masked_model_sha256,
        skip_code=code,
        reason=reason[:_MAX_REASON],
        evidence=None if block is None else block.evidence,
    )


def _arm(
    role: ArmRole,
    profile: RankingProfile,
    read: PointerRead,
    block: ModelBlock | None,
    model: TrainedModel | None,
    ship: ShipView,
) -> ArmResolution:
    """Rows 3 to 6."""
    pointer = read.pointer
    if block is None and pointer is not None:
        demoted = [d for d in pointer.demotions if d.role in ("served", "control")]
        if demoted:
            first = demoted[0]
            return _rrf(
                role,
                "demoted",
                f"demoted to RRF: verdict {first.rrf_verdict} on eval set {first.eval_set_id}",
                None,
            )
    if profile.value not in ship.shipped and (
        block is None or not evidence_qualifies(block.evidence)
    ):
        reason = ship.fallback_reason(profile.value) or "not listed in shipped_model_profiles"
        return _rrf(role, "rrf_fallback", reason, block)
    if block is None:
        why = "no promoted pointer" if pointer is None else "the pointer names no version"
        return _rrf(role, "not_promoted", why, None)
    assert model is not None
    return ArmResolution(
        role=role,
        version=block.version,
        model_sha256=block.model_sha256,
        masked_model_sha256=block.masked_model_sha256,
        model=model,
        model_version=model_version_of(model),
        evidence=block.evidence,
    )


def resolve_profile(
    models_root: Path,
    profile: RankingProfile,
    *,
    ship: ShipView | None,
    ship_error: str | None = None,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> ProfileResolution:
    """Resolve one profile (never raises for a bad pointer or model; see the module docstring).

    ``rrf_only`` is the set of profiles that serve RRF whatever else says (default: the ADR-0019
    constant; tests of the old rules pass an empty set; the CLI never overrides it)."""
    root = Path(models_root)
    read = read_pointer(root, profile)
    pointer = read.pointer
    if profile in rrf_only:
        return ProfileResolution(
            profile,
            _rrf("served", "rrf_only", RRF_ONLY_REASON, None),
            None,
            read.status,
            read.digest,
            pointer,
        )
    served = None if pointer is None else pointer.block()
    control = None if pointer is None else pointer.control_block()
    experiment = None if pointer is None else pointer.experiment

    def all_rrf(code: SkipCode, reason: str, status: PointerStatus) -> ProfileResolution:
        exp = (
            None
            if experiment is None or code == "pointer_invalid"
            else ExperimentResolution(
                experiment.experiment_id,
                experiment.treatment_share_bp,
                _rrf("control", code, reason, control),
            )
        )
        return ProfileResolution(
            profile, _rrf("served", code, reason, served), exp, status, read.digest, pointer
        )

    if ship is None:
        why = f"ship config unavailable: {ship_error or 'unknown error'}"
        return all_rrf("ship_config", why, read.status)
    if read.status == "invalid":
        return all_rrf("pointer_invalid", read.reason or "invalid pointer", "invalid")
    models: dict[ArmRole, TrainedModel] = {}
    arms: tuple[tuple[ArmRole, ModelBlock | None], ...] = (
        ("served", served),
        ("control", control),
    )
    for role, block in arms:
        if block is None:
            continue
        try:
            models[role] = _load_block(root, profile, block)
        except _Unloadable as exc:
            return all_rrf("pointer_invalid", f"{role} arm: {exc}", "invalid")
    served_arm = _arm("served", profile, read, served, models.get("served"), ship)
    exp = None
    if experiment is not None:
        exp = ExperimentResolution(
            experiment.experiment_id,
            experiment.treatment_share_bp,
            _arm("control", profile, read, control, models.get("control"), ship),
        )
    return ProfileResolution(profile, served_arm, exp, read.status, read.digest, pointer)


def resolve_serving(
    models_root: Path,
    *,
    ship: ShipView | None,
    ship_error: str | None = None,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> ServingResolution:
    """Resolve every profile under ``models_root``. ``ship=None`` means "no usable ship config"
    (everything serves RRF); the caller loads it (``ltr.ship.load_ship_config``)."""
    return ServingResolution(
        profiles={
            p: resolve_profile(models_root, p, ship=ship, ship_error=ship_error, rrf_only=rrf_only)
            for p in RankingProfile
        },
        models_root=Path(models_root),
        ship_error=None if ship is not None else (ship_error or "unknown error"),
    )


# ----------------------------------------------------------------------------------- status
@dataclass(frozen=True, slots=True)
class ArmStatus:
    """One LOADED arm plus its standing on fresh data (``fresh_status`` is ``None`` for RRF)."""

    role: ArmRole
    version: str | None
    model_version: str | None
    skip_code: SkipCode | None
    reason: str | None
    fresh_status: FreshStatus | None = None
    unverified_reason: UnverifiedReason | None = None


@dataclass(frozen=True, slots=True)
class DemotionStatus:
    role: Literal["served", "control", "replaced"]
    version: str
    verdict: str
    eval_set_id: str
    run_id: str


@dataclass(frozen=True, slots=True)
class ExperimentStatus:
    experiment_id: str
    treatment_share_bp: int
    control_version: str | None
    treatment_version: str | None


@dataclass(frozen=True, slots=True)
class LastGate:
    """The newest counted look or rejected run of the profile."""

    run_id: str
    eval_set_id: str
    state: GateState
    served_verdicts: tuple[tuple[str, str, str], ...]  # (role, version, effective verdict)
    candidate_decision: str | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProfileStatus:
    """The D-14 report of one profile. ``served`` / ``control`` describe what is LOADED; the other
    fields are read from disk at call time."""

    profile: RankingProfile
    served: ArmStatus
    control: ArmStatus | None
    experiment: ExperimentStatus | None
    pointer: PointerStatus
    restart_required: bool
    demotion: DemotionStatus | None  # the first served / control demotion on disk
    demotions: tuple[DemotionStatus, ...]  # every entry, "replaced" included
    override: tuple[RestoredModel, ...]
    ledger: Literal["ok", "unreadable"]
    last_gate: LastGate | None

    @property
    def demoted(self) -> bool:
        return self.demotion is not None

    def warnings(self) -> tuple[str, ...]:
        """Startup-log lines: demoted profile, restored failed model, unverified loaded model,
        invalid pointer and pending restart."""
        name = self.profile.value
        out: list[str] = []
        if self.demotion is not None:
            d = self.demotion
            out.append(
                f"{name}: demoted to RRF ({d.role} model {d.version}, verdict {d.verdict} on eval "
                f"set {d.eval_set_id}, run {d.run_id})"
            )
        for restored in self.override:
            out.append(
                f"{name}: a model that FAILED on fresh data was restored "
                f"({restored.model_sha256[:12]}, verdict {restored.rrf_verdict} on eval set "
                f"{restored.eval_set_id})"
            )
        for arm in (self.served, self.control):
            if arm is None or arm.fresh_status is None:
                continue
            if arm.fresh_status == "restored_failed":
                out.append(f"{name}: the {arm.role} model {arm.version} failed on fresh data")
            elif arm.fresh_status == "unverified":
                out.append(
                    f"{name}: the {arm.role} model {arm.version} is unverified "
                    f"({arm.unverified_reason})"
                )
        if self.pointer == "invalid":
            out.append(f"{name}: the promoted pointer is invalid")
        if self.restart_required:
            out.append(f"{name}: the pointer on disk differs from what is loaded: restart")
        return tuple(out)


def _fresh(
    profile: RankingProfile,
    model_sha: str,
    view: LedgerView | None,
    restored: frozenset[str],
) -> tuple[FreshStatus, UnverifiedReason | None]:
    def undecided(why: UnverifiedReason) -> tuple[FreshStatus, UnverifiedReason | None]:
        return ("restored_failed", None) if model_sha in restored else ("unverified", why)

    if view is None:
        return undecided("ledger_unreadable")
    look = view.last_counted_look_including(profile, model_sha)
    if look is None:
        return undecided("never_evaluated")
    end = look.last_end
    if not look.complete or end is None:
        return undecided("incomplete")
    entry = next((v for v in end.verdicts if v.model_sha256 == model_sha), None)
    if entry is None or entry.effective == "not_evaluable":
        return undecided("not_evaluable")
    return ("pass", None) if entry.effective == "PASS" else ("restored_failed", None)


def _arm_status(
    profile: RankingProfile,
    arm: ArmResolution,
    view: LedgerView | None,
    restored: frozenset[str],
) -> ArmStatus:
    fresh: FreshStatus | None = None
    why: UnverifiedReason | None = None
    if arm.model is not None and arm.model_sha256 is not None:
        fresh, why = _fresh(profile, arm.model_sha256, view, restored)
    return ArmStatus(
        arm.role, arm.version, arm.model_version, arm.skip_code, arm.reason, fresh, why
    )


def _last_gate(view: LedgerView, profile: RankingProfile) -> LastGate | None:
    record = view.last_gate_record(profile)
    if record is None:
        return None
    body = record.body
    if isinstance(body, RunRejectedBody):
        return LastGate(body.run_id, body.eval_set_id, "rejected", (), None, body.reasons)
    look = next(
        x
        for x in view.looks(profile=profile)
        if any(r.seq == record.seq for r in (*x.starts, *x.ends))
    )
    end: LookEndBody | None = look.last_end
    if not look.complete or end is None:
        return LastGate(
            look.last_start.run_id,
            look.eval_set_id,
            "incomplete",
            (),
            None,
            ("the look is incomplete: run the same command again to resume it",),
        )
    served = tuple((v.role, v.version, v.effective) for v in end.verdicts if v.role != "candidate")
    return LastGate(
        end.run_id, end.eval_set_id, "complete", served, end.candidate_decision, end.reasons
    )


def read_serving_status(
    loaded: ServingResolution, *, ledger_path: Path
) -> dict[RankingProfile, ProfileStatus]:
    """The health report: ``loaded`` is the startup resolution, pointers and ledger are re-read.

    Never raises for a bad pointer or ledger; nothing read here changes what is served.
    """
    view: LedgerView | None
    history = LedgerHistory(loaded.models_root, Path(ledger_path).parent / "sets")
    try:
        view = Ledger(ledger_path, history=history).read()
    except LedgerUnreadableError:
        view = None
    out: dict[RankingProfile, ProfileStatus] = {}
    for profile, resolved in loaded.profiles.items():
        disk = read_pointer(loaded.models_root, profile)
        pointer = disk.pointer
        override = () if pointer is None or pointer.override is None else pointer.override.restored
        restored = frozenset(r.model_sha256 for r in override)
        demotions = (
            ()
            if pointer is None
            else tuple(
                DemotionStatus(d.role, d.version, d.rrf_verdict, d.eval_set_id, d.run_id)
                for d in pointer.demotions
            )
        )
        experiment = None
        control = None
        if resolved.experiment is not None:
            control = _arm_status(profile, resolved.experiment.control, view, restored)
            experiment = ExperimentStatus(
                resolved.experiment.experiment_id,
                resolved.experiment.treatment_share_bp,
                resolved.experiment.control.version,
                resolved.served.version,
            )
        last: LastGate | None = None
        if view is not None:
            try:
                last = _last_gate(view, profile)
            except LedgerUnreadableError:
                view = None
        out[profile] = ProfileStatus(
            profile=profile,
            served=_arm_status(profile, resolved.served, view, restored),
            control=control,
            experiment=experiment,
            pointer=disk.status,
            restart_required=disk.digest != resolved.pointer_digest
            or (disk.status == "absent") != (resolved.pointer_status == "absent"),
            demotion=next((d for d in demotions if d.role != "replaced"), None),
            demotions=demotions,
            override=override,
            ledger="ok" if view is not None else "unreadable",
            last_gate=last,
        )
    return out
