"""``promote init | rollback | share | status`` (ADR-0013 D-7, D-11, D-13.7, D-14).

None of these evaluates anything or demotes a model. Every pointer write happens under the
promotion lock, after the ledger was reconciled (D-13.6), and is recorded. Only
``rollback --to-rrf`` works with an unreadable or lost ledger or an invalid or unreadable pointer
(it removes traffic from models and never adds any); it then says that it could not be recorded.

Scope (ADR-0019 D-2). For a profile in ``rrf_only`` (default ``schemas.RRF_ONLY_PROFILES``,
``training_data_mining``) ``share`` and every ``rollback`` that is not ``--to-rrf`` (so every one
that could restore a model, with or without ``--restore-demoted``) raise
:class:`PromotionUsageError` BEFORE the lock is taken: nothing is written, no ledger entry.
``init`` skips such a profile with a notice; ``rollback --to-rrf`` and ``status`` stay allowed.
The functions take the set as a keyword that defaults to the constant; the CLI offers no override.

``rollback`` and ``share`` WARN while a look of the profile is incomplete: they can change what is
served, which changes the look key, and no other look starts on that set until the incomplete one
is resumed. ADR-0013 allows no refusal for this.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, cast

from robosearch.ltr._eval.rederive import rederive_decisions
from robosearch.ltr._eval.report import ReportSchemaError, validate_report
from robosearch.ltr._eval.verdict import RULE_REV1
from robosearch.ltr._export.publish import find_versions_by_sha
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._promotion.artifacts import (
    LoadedModel,
    load_masked_twin,
    load_model_version,
    training_exclusion_of_dir,
)
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.decision import FAILING, experiment_of
from robosearch.ltr._promotion.errors import (
    PromotionError,
    PromotionRefusedError,
    PromotionUsageError,
)
from robosearch.ltr._promotion.ledger import (
    BootstrapBody,
    Ledger,
    LedgerView,
    LookEndBody,
    LookResumeBody,
    LookStartBody,
    RollbackBody,
    ShareBody,
)
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.pointer import (
    Evidence,
    ModelBlock,
    Override,
    Pointer,
    RestoredModel,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.resolve import (
    ProfileStatus,
    ServingResolution,
    evidence_qualifies,
    read_serving_status,
    resolve_serving,
)
from robosearch.ltr._promotion.run import ModelTagger, default_tagger, reconcile_ledger
from robosearch.ltr.ship import ShipConfig, ShipConfigError, load_ship_config
from robosearch.schemas import RRF_ONLY_PROFILES, RankingProfile
from robosearch.settings import Settings

__all__ = [
    "CommandOutcome",
    "LookSummary",
    "init_pointers",
    "looks_summary",
    "promotion_status",
    "rollback",
    "set_share",
    "status_lines",
]

_FULL: Final[int] = 10_000
_log = logging.getLogger("robosearch.ltr.promotion")


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """What ``init`` / ``rollback`` / ``share`` did. A refusal raises instead."""

    command: str
    changed: tuple[RankingProfile, ...]  # profiles whose pointer was written
    notices: tuple[str, ...] = ()
    recorded: bool = True  # False: the ledger entry could not be written
    exit_code: int = 0

    @property
    def restart_required(self) -> bool:
        return bool(self.changed)

    def lines(self) -> tuple[str, ...]:
        names = ", ".join(p.value for p in self.changed) or "none"
        out = [f"promote {self.command}: pointers written: {names}", *self.notices]
        if self.changed:
            out.append("restart the server to apply the change")
        return tuple(out)


def _refuse_rrf_only(profile: RankingProfile, what: str) -> PromotionUsageError:
    return PromotionUsageError(
        f"{profile.value} is served by RRF only (ADR-0019 D-2: default quality filter plus RRF): "
        f"{what} is refused; `rollback --to-rrf` and `status` still work"
    )


def _ship_or_refuse(ship: ShipConfig | None) -> ShipConfig:
    if ship is not None:
        return ship
    try:
        return load_ship_config()
    except ShipConfigError as exc:
        raise PromotionRefusedError(f"the ship config is unavailable: {exc}") from None


def _reconciled(paths: PromotionPaths) -> tuple[Ledger, LedgerView, list[str]]:
    """The readable, reconciled ledger; refused otherwise."""
    ledger = Ledger.of(paths)
    try:
        ledger.read()
        notices = list(reconcile_ledger(paths, ledger))
        return ledger, ledger.read(), notices
    except PromotionError as exc:
        raise PromotionRefusedError(str(exc)) from None


def _ever_failed(view: LedgerView, profile: RankingProfile, sha: str) -> bool:
    return any(
        isinstance(r.body, LookEndBody)
        and r.body.profile is profile
        and any(v.model_sha256 == sha and v.verdict in FAILING for v in r.body.verdicts_of_record)
        for r in view.records
    )


def _incomplete_look_warnings(view: LedgerView, profile: RankingProfile) -> list[str]:
    """One loud warning per incomplete look of ``profile`` (also logged)."""
    out: list[str] = []
    for look in view.looks(profile=profile):
        if look.complete:
            continue
        message = (
            f"WARNING: {profile.value}: look {look.look_no} on eval set {look.eval_set_id} is "
            "INCOMPLETE. A change of the served or control model changes the look key: the look "
            "can then not be resumed and the set is STRANDED for this profile (no other look "
            "starts on it) until the models it started with are served again. Resume it with "
            f"`promote run --candidate {look.last_start.candidate.version} --eval-set "
            f"{look.eval_set_id}` before changing what is served"
        )
        _log.warning("%s", message)
        out.append(message)
    return out


def _load_block(paths: PromotionPaths, profile: RankingProfile, block: ModelBlock) -> LoadedModel:
    loaded = load_model_version(paths.models / profile.value / block.version)
    if (
        loaded.manifest.model_sha256 != block.model_sha256
        or loaded.manifest.manifest_sha256 != block.manifest_sha256
    ):
        raise ValueError("the model differs from the pointer")
    return loaded


# ------------------------------------------------------------------------------------- init
def _bootstrap_report(settings: Settings, ship: ShipConfig) -> tuple[dict[str, Any], str]:
    name = ship.evidence_run
    if Path(name).name != name:
        raise PromotionRefusedError("ship.evidence_run is not a run id")
    path = Path(settings.reports_dir) / "p3-eval" / name / "report.json"
    try:
        data = path.read_bytes()
        report = cast("dict[str, Any]", json.loads(data.decode("utf-8")))
        validate_report(report)
    except (OSError, UnicodeError, ValueError, ReportSchemaError) as exc:
        raise PromotionRefusedError(
            f"the report of the evidence run {name} is absent or invalid ({type(exc).__name__})"
        ) from None
    expected = ship.evidence_quality_digest
    if expected is not None and report.get("quality_digest") != expected:
        raise PromotionRefusedError(
            f"the report of {name} is not the evidence of ship.yaml (quality_digest differs)"
        )
    if report.get("run_id") != name:
        raise PromotionRefusedError(f"the report found under {name} belongs to another run")
    return report, hashlib.sha256(data).hexdigest()


def init_pointers(
    settings: Settings,
    *,
    ship: ShipConfig | None = None,
    config: PromotionConfig | None = None,
    now: datetime | None = None,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> CommandOutcome:
    """``promote init``: bootstrap pointers for the shipped profiles WITHOUT a pointer file.

    A profile in ``rrf_only`` is skipped with a notice (ADR-0019 D-2).

    The served models become those whose hashes are in the report of ``ship.evidence_run``
    (``adr-0012-evidence``, never fresh). All or nothing: any problem refuses the whole command.
    """
    cfg = config or load_promotion_config()
    ship_cfg = _ship_or_refuse(ship)
    paths = PromotionPaths.from_settings(settings)
    moment = now or datetime.now(UTC)
    with promotion_lock(paths, timeout_sec=cfg.lock_timeout_sec) as lock:
        ledger, view, notices = _reconciled(paths)
        targets: list[RankingProfile] = []
        for profile in RankingProfile:
            if profile.value not in ship_cfg.shipped:
                continue
            if profile in rrf_only:
                notices.append(
                    f"{profile.value}: skipped (served by RRF only, ADR-0019 D-2: default "
                    "quality filter plus RRF)"
                )
                continue
            status = read_pointer(paths.models, profile).status
            if status == "absent":
                targets.append(profile)
            else:
                notices.append(
                    f"{profile.value}: a pointer file exists ({status}); it is left as it is"
                )
        if not targets:
            return CommandOutcome("init", (), tuple(notices))
        report, report_sha = _bootstrap_report(settings, ship_cfg)
        decisions = rederive_decisions(report, RULE_REV1, ship=ship_cfg)
        models = cast("Mapping[str, Any]", report["inputs"]["models"])
        problems: list[str] = []
        planned: list[tuple[Pointer, str, str]] = []
        for profile in targets:
            name = profile.value
            verdict = cast("Mapping[str, Any]", decisions[name]).get("verdict")
            if verdict != "PASS":
                problems.append(f"{name}: the evidence verdict is {verdict}, not PASS")
                continue
            info = cast("Mapping[str, Any]", models.get(name) or {})
            sha = info.get("sha256")
            if not isinstance(sha, str):
                problems.append(f"{name}: the report records no model")
                continue
            if _ever_failed(view, profile, sha):
                problems.append(
                    f"{name}: the ledger holds a FAIL or CONDITIONAL verdict for the model"
                )
                continue
            loaded: LoadedModel | None = None
            for ref in reversed(find_versions_by_sha(paths.models, profile, sha)):
                try:
                    loaded = load_model_version(ref.path)
                    break
                except (OSError, ValueError):
                    continue
            if loaded is None:
                problems.append(f"{name}: no verified model {sha[:12]} under models/")
                continue
            masked_sha: str | None = None
            if ablation_feature_mask(profile):
                wanted = info.get("masked_sha256")
                twin = load_masked_twin(
                    paths.masked,
                    profile,
                    wanted if isinstance(wanted, str) else None,
                    loaded,
                )
                if twin is None:
                    problems.append(f"{name}: no verified masked twin under models-masked/")
                    continue
                masked_sha = twin.manifest.model_sha256
            block = ModelBlock(
                loaded.version,
                sha,
                loaded.manifest.manifest_sha256,
                masked_sha,
                Evidence(
                    kind="adr-0012-evidence",
                    run_id=ship_cfg.evidence_run,
                    report_sha256=report_sha,
                    eval_set_id=None,
                    look_no=None,
                    fresh=False,
                    rrf_verdict="PASS",
                ),
            )
            pointer = build_pointer(profile, "bootstrap", served=block, written_at=moment)
            planned.append((pointer, loaded.version, sha))
        if problems:
            raise PromotionRefusedError(problems)
        recorded = True
        for pointer, version, sha in planned:
            write_pointer(lock, pointer, expected_digest=None)
            notices.append(f"{pointer.profile.value}: bootstrap pointer -> {version}")
            try:
                ledger.append(
                    BootstrapBody(
                        profile=pointer.profile,
                        version=version,
                        model_sha256=sha,
                        evidence_run=ship_cfg.evidence_run,
                        pointer_sha256=pointer.pointer_sha256,
                    ),
                    now=moment,
                )
            except PromotionError as exc:
                recorded = False
                notices.append(f"{pointer.profile.value}: could not be recorded: {exc}")
    return CommandOutcome("init", tuple(p.profile for p, _, _ in planned), tuple(notices), recorded)


# --------------------------------------------------------------------------------- rollback
def _failure_of(
    view: LedgerView, current: Pointer, profile: RankingProfile, model_sha256: str
) -> RestoredModel | None:
    """Why restoring the model needs ``--restore-demoted``: its latest verdict of record, or else
    an entry of the pointer's own ``demotions`` (``None``: neither says it failed)."""
    latest = view.latest_verdict_of_record(profile, model_sha256)
    if latest is not None:
        verdict, set_id, run_id = latest
        if verdict != "PASS":
            return RestoredModel(
                model_sha256=model_sha256, rrf_verdict=verdict, eval_set_id=set_id, run_id=run_id
            )
    for entry in current.demotions:
        if entry.model_sha256 == model_sha256:
            return RestoredModel(
                model_sha256=model_sha256,
                rrf_verdict=entry.rrf_verdict,
                eval_set_id=entry.eval_set_id,
                run_id=entry.run_id,
            )
    return None


def rollback(
    settings: Settings,
    profile: RankingProfile,
    *,
    to_rrf: bool = False,
    restore_demoted: bool = False,
    tagger: ModelTagger | None = None,
    config: PromotionConfig | None = None,
    now: datetime | None = None,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> CommandOutcome:
    """``promote rollback``: restore ``previous``, or with ``to_rrf`` serve no model.

    For a profile in ``rrf_only`` only ``to_rrf`` is allowed (ADR-0019 D-2).

    No gate is needed, ``previous`` is cleared and nothing is deleted. Restoring a model whose
    latest verdict of record is FAIL or CONDITIONAL, or that the pointer's own ``demotions``
    list, needs ``restore_demoted`` (the user's decision); the pointer then carries ``override``.
    ``to_rrf`` also replaces a pointer that cannot be read.
    """
    if to_rrf and restore_demoted:
        raise PromotionUsageError("--to-rrf and --restore-demoted exclude each other")
    if profile in rrf_only and not to_rrf:
        raise _refuse_rrf_only(profile, "a rollback that could restore a model")
    cfg = config or load_promotion_config()
    paths = PromotionPaths.from_settings(settings)
    moment = now or datetime.now(UTC)
    with promotion_lock(paths, timeout_sec=cfg.lock_timeout_sec) as lock:
        ledger = Ledger.of(paths)
        view: LedgerView | None = None
        notices: list[str] = []
        try:
            ledger.read()
            notices += reconcile_ledger(paths, ledger)
            view = ledger.read()
        except PromotionError as exc:
            if not to_rrf:
                raise PromotionRefusedError(str(exc)) from None
            notices.append(f"the ledger cannot be used: {exc}")
        read = read_pointer(paths.models, profile)
        current = read.pointer
        override: Override | None = None
        restored_tags: list[tuple[str, str, tuple[str, ...]]] = []
        if to_rrf:
            if read.status == "absent" or (
                current is not None and current.version is None and current.control_block() is None
            ):
                raise PromotionRefusedError(f"{profile.value}: no model is served: nothing to do")
            new = build_pointer(profile, "rollback", served=None, written_at=moment)
        else:
            if current is None:
                raise PromotionRefusedError(
                    f"{profile.value}: no readable pointer ({read.status}): only --to-rrf works"
                )
            previous = current.previous
            if previous is None:
                raise PromotionRefusedError(
                    f"{profile.value}: there is no previous state to restore"
                )
            assert view is not None
            served: ModelBlock | None = None
            if previous.version is not None:
                assert previous.model_sha256 and previous.manifest_sha256 and previous.evidence
                served = ModelBlock(
                    previous.version,
                    previous.model_sha256,
                    previous.manifest_sha256,
                    previous.masked_model_sha256,
                    previous.evidence,
                )
            control: ModelBlock | None = None
            e = previous.experiment
            if e is not None and e.control_version is not None:
                assert e.control_model_sha256 and e.control_manifest_sha256 and e.control_evidence
                control = ModelBlock(
                    e.control_version,
                    e.control_model_sha256,
                    e.control_manifest_sha256,
                    e.control_masked_model_sha256,
                    e.control_evidence,
                )
            restored: list[RestoredModel] = []
            for block in (served, control):
                if block is None:
                    continue
                try:
                    loaded = _load_block(paths, profile, block)
                except (OSError, ValueError) as exc:
                    raise PromotionRefusedError(
                        f"{profile.value}: version {block.version} cannot be restored "
                        f"({type(exc).__name__})"
                    ) from None
                failed = _failure_of(view, current, profile, block.model_sha256)
                if failed is None:
                    continue
                restored.append(failed)
                restored_tags.append(
                    (
                        block.model_sha256,
                        loaded.manifest.dataset_fingerprint,
                        training_exclusion_of_dir(loaded.directory),
                    )
                )
            if restored and not restore_demoted:
                names = ", ".join(r.model_sha256[:12] for r in restored)
                raise PromotionRefusedError(
                    f"{profile.value}: restoring {names} puts a model that failed on fresh data "
                    "back into service; this needs --restore-demoted (the user's decision)"
                )
            if restored:
                override = Override(kind="restored_failed_model", restored=tuple(restored))
            new = build_pointer(
                profile,
                "rollback",
                served=served,
                experiment=previous.experiment,
                override=override,
                written_at=moment,
            )
        if view is not None:
            notices += _incomplete_look_warnings(view, profile)
        write_pointer(lock, new, expected_digest=read.digest, replace_unreadable=to_rrf)
        recorded = False
        if view is not None:
            try:
                ledger.append(
                    RollbackBody(
                        profile=profile,
                        to_rrf=to_rrf,
                        restore_demoted=restore_demoted,
                        restored=() if override is None else override.restored,
                        pointer_sha256_before=None if current is None else current.pointer_sha256,
                        pointer_sha256_after=new.pointer_sha256,
                    ),
                    now=moment,
                )
                recorded = True
            except PromotionError as exc:
                notices.append(str(exc))
        if not recorded:
            notices.append("the rollback could NOT be recorded in the ledger")
        notices.append(
            f"{profile.value}: now serves {new.version or 'RRF'}"
            + ("" if override is None else " (a model that FAILED on fresh data was restored)")
        )
        for sha, fingerprint, exclusion in restored_tags:
            try:
                tag = tagger or default_tagger(settings)
                status = tag(
                    profile,
                    sha,
                    fingerprint,
                    {"robosearch.stage": "restored"},
                    training_exclusion=exclusion,
                )
            except Exception as exc:
                status = f"failed ({type(exc).__name__})"
            notices.append(f"MLflow tag of the restored model: {status}")
    return CommandOutcome("rollback", (profile,), tuple(notices), recorded)


# ------------------------------------------------------------------------------------ share
def set_share(
    settings: Settings,
    profile: RankingProfile,
    share_bp: int,
    *,
    ship: ShipConfig | None = None,
    config: PromotionConfig | None = None,
    now: datetime | None = None,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> CommandOutcome:
    """``promote share --share-bp N``: start or change an A/B experiment; 10000 ends it.

    Refused for a profile in ``rrf_only`` (ADR-0019 D-2), before anything is read.

    The control is the experiment's control, else the previous served version, else RRF; only RRF
    or a bootstrapped / promoted model whose latest verdict of record is not FAIL or CONDITIONAL
    receives traffic. ``demotions``, ``override`` and ``previous`` are carried, so ``rollback``
    still returns to the state before the last gate change.
    """
    if not 1 <= share_bp <= _FULL:
        raise PromotionUsageError("--share-bp must be in 1..10000")
    if profile in rrf_only:
        raise _refuse_rrf_only(profile, "`promote share`")
    cfg = config or load_promotion_config()
    ship_cfg = _ship_or_refuse(ship)
    paths = PromotionPaths.from_settings(settings)
    moment = now or datetime.now(UTC)
    with promotion_lock(paths, timeout_sec=cfg.lock_timeout_sec) as lock:
        ledger, view, notices = _reconciled(paths)
        read = read_pointer(paths.models, profile)
        current = read.pointer
        if current is None:
            raise PromotionRefusedError(f"{profile.value}: no readable pointer ({read.status})")

        def ineligible(block: ModelBlock) -> str | None:
            latest = view.latest_verdict_of_record(profile, block.model_sha256)
            if latest is not None and latest[0] in FAILING:
                return f"its latest verdict of record is {latest[0]}"
            if profile.value not in ship_cfg.shipped and not evidence_qualifies(block.evidence):
                return "a fallback profile needs fresh promotion-gate evidence"
            try:
                _load_block(paths, profile, block)
            except (OSError, ValueError):
                return "it does not verify"
            return None

        treatment = current.block()
        control: ModelBlock | None = None
        if share_bp == _FULL:
            if current.experiment is None:
                raise PromotionRefusedError(f"{profile.value}: no experiment to end")
        else:
            if treatment is not None and (why := ineligible(treatment)) is not None:
                raise PromotionRefusedError(
                    f"{profile.value}: {treatment.version} cannot receive traffic: {why}"
                )
            if current.experiment is not None:
                control = current.control_block()
            elif current.previous is not None and current.previous.version is not None:
                p = current.previous
                assert p.version and p.model_sha256 and p.manifest_sha256 and p.evidence
                control = ModelBlock(
                    p.version,
                    p.model_sha256,
                    p.manifest_sha256,
                    p.masked_model_sha256,
                    p.evidence,
                )
            if (
                control is not None
                and treatment is not None
                and (control.model_sha256 == treatment.model_sha256)
            ):
                control = None
            if control is not None and (why := ineligible(control)) is not None:
                notices.append(
                    f"{profile.value}: {control.version} cannot be the control ({why}): "
                    "the control is RRF"
                )
                control = None
            if treatment is None and control is None:
                raise PromotionRefusedError(
                    f"{profile.value}: both arms would be RRF: nothing to split"
                )
        experiment = experiment_of(profile, treatment, control, share_bp)
        new = build_pointer(
            profile,
            "share",
            served=treatment,
            experiment=experiment,
            demotions=current.demotions,
            override=current.override,
            previous=current.previous,
            written_at=moment,
        )
        notices += _incomplete_look_warnings(view, profile)
        write_pointer(lock, new, expected_digest=read.digest)
        recorded = True
        try:
            ledger.append(
                ShareBody(
                    profile=profile,
                    share_bp=share_bp,
                    experiment_id=None if experiment is None else experiment.experiment_id,
                    pointer_sha256_before=current.pointer_sha256,
                    pointer_sha256_after=new.pointer_sha256,
                ),
                now=moment,
            )
        except PromotionError as exc:
            recorded = False
            notices.append(f"could not be recorded: {exc}")
        notices.append(
            f"{profile.value}: experiment ended"
            if experiment is None
            else f"{profile.value}: experiment {experiment.experiment_id}, treatment share "
            f"{share_bp} bp, control {experiment.control_version or 'RRF'}"
        )
    return CommandOutcome("share", (profile,), tuple(notices), recorded)


# ----------------------------------------------------------------------------------- status
def promotion_status(
    settings: Settings, *, ship: ShipConfig | None = None
) -> tuple[ServingResolution, dict[RankingProfile, ProfileStatus]]:
    """``promote status``: what a server started now would load, and its D-14 report."""
    error: str | None = None
    ship_cfg = ship
    if ship_cfg is None:
        try:
            ship_cfg = load_ship_config()
        except ShipConfigError as exc:
            error = str(exc)
    paths = PromotionPaths.from_settings(settings)
    loaded = resolve_serving(paths.models, ship=ship_cfg, ship_error=error)
    return loaded, read_serving_status(loaded, ledger_path=paths.ledger)


def status_lines(statuses: Mapping[RankingProfile, ProfileStatus]) -> tuple[str, ...]:
    """The per-profile lines ``promote status`` prints (no absolute path)."""
    out: list[str] = []
    for profile, s in statuses.items():
        served = s.served
        what = (
            served.model_version
            if served.model_version is not None
            else f"RRF ({served.skip_code}: {served.reason})"
        )
        line = f"{profile.value}: serves {what}; pointer {s.pointer}"
        if served.fresh_status is not None:
            line += f"; fresh {served.fresh_status}"
            if served.unverified_reason is not None:
                line += f" ({served.unverified_reason})"
        out.append(line)
        if s.experiment is not None:
            out.append(
                f"  experiment {s.experiment.experiment_id}: treatment "
                f"{s.experiment.treatment_version or 'RRF'} at "
                f"{s.experiment.treatment_share_bp} bp, control "
                f"{s.experiment.control_version or 'RRF'}"
            )
        if s.last_gate is not None:
            g = s.last_gate
            out.append(
                f"  last gate run {g.run_id} on {g.eval_set_id}: {g.state}"
                + ("" if g.candidate_decision is None else f", candidate {g.candidate_decision}")
            )
        if s.ledger == "unreadable":
            out.append("  the ledger is UNREADABLE")
        out.extend(f"  warning: {w}" for w in s.warnings())
    return tuple(out)


@dataclass(frozen=True, slots=True)
class LookSummary:
    """One counted look, for the G4 report (D-10.4: every look on every registered set; G4 item 4
    is unchanged by ADR-0019 D-2 and still lists every look of every profile, the mining history
    included)."""

    eval_set_id: str
    profile: RankingProfile
    look_no: int
    complete: bool
    run_ids: tuple[str, ...]
    candidate_version: str
    candidate_decision: str | None
    action: str | None
    verdicts: tuple[tuple[str, str, str], ...]  # (role, version, effective verdict)
    closes_set: bool


def looks_summary(
    settings: Settings, profile: RankingProfile | None = None
) -> tuple[LookSummary, ...]:
    """Every counted look in the ledger (raises ``LedgerUnreadableError``)."""
    view = Ledger.of(PromotionPaths.from_settings(settings)).read()
    out: list[LookSummary] = []
    for look in view.looks(profile=profile):
        end = look.last_end
        out.append(
            LookSummary(
                look.eval_set_id,
                look.profile,
                look.look_no,
                look.complete,
                tuple(cast("LookStartBody | LookResumeBody", r.body).run_id for r in look.starts),
                look.last_start.candidate.version,
                None if end is None else end.candidate_decision,
                None if end is None else end.action,
                ()
                if end is None
                else tuple((v.role, v.version, v.effective) for v in end.verdicts),
                view.is_closed(look.eval_set_id, look.profile),
            )
        )
    return tuple(out)
