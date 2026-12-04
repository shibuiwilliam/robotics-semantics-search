"""``robosearch promote run``: gate, then publish (ADR-0013 D-8, D-9, D-10.5, D-13).

Order of one counted look, one at a time (the promotion lock is held for the whole run):

1. reconcile the ledger with the pointers (a crash after a pointer write, D-13.6);
2. load the candidate, resolve what is served; replay / resume / new look; the checks before the
   look (a failure is recorded as ``run_rejected`` and nothing changes);
3. ``look_start`` / ``look_resume``; evaluate RRF, every served model with its twin and the
   candidate with its twin on identical pools; judge the new top-10 pairs;
4. decide (pure, ``decision.py``) and write the report;
5. publish (promotion), write the pointer (the COMMIT POINT), mirror to MLflow, ``look_end``.

Anything that fails after ``look_start`` leaves the look incomplete: no verdict, and a failure
before the pointer write leaves serving unchanged. A replay writes nothing. A negative control
uses no look, records no verdict and never touches a pointer.

Condition Z (ADR-0019 D-3). A counted look needs a candidate with a VERIFIED null ensemble (99
label-shuffled models, published by ``retrain``; checked before ``look_start`` so that a rejection
uses no look). The evaluator scores the 99 shuffled models and the 99 random orderings on the
candidate's own pools; their lists are removed before judging, coverage and ``lists.parquet`` and
read only for Tier 1 (:mod:`.nullz`). ``promote`` needs P, A, Z (all four), N5 and, with a model
incumbent, N1 to N4. Z is not part of the served verdict, the verdict of record or demotion. A
negative control needs no ensemble and is judged by the rule WITHOUT Z. A replay applies Z iff the
stored report's ``settings`` hold ``null_models`` (older reports replay with their stored digest).

G4 (ADR-0013 D-10; items 2, 3 and 5 AMENDED by ADR-0019 D-2, items 1, 4, 6, 7 unchanged with
item 1 read for ``schemas.G4_PROFILES``): item 2, a ``retrain`` candidate with lineage for each
profile of ``G4_PROFILES`` (today ``sensor_anomaly_debug`` only); item 3, that candidate passes
condition A AND condition Z on the fresh set in its single counted look; item 5, the negative
control is judged by the rule WITHOUT Z (P, A, N5, N1 to N4), and if it satisfies it G4 fails
(``PromoteOutcome.satisfies_promote_rule``). This module encodes items 3 and 5; item 4 is
``commands.looks_summary``. The G4 definition itself is documented by the orchestrator.

Scope (ADR-0019 D-2). A profile in ``rrf_only`` (default ``schemas.RRF_ONLY_PROFILES``) is refused
by :func:`run_promotion` with :class:`PromotionUsageError` before anything is read or written
(no ledger entry); ``replay_run`` is unaffected.

A negative control is refused before anything is computed unless (D-10.5) its label shuffle used
the seed of ``promotion.yaml``, it was trained on the data of the candidate of a complete counted
look on that set and profile (:func:`_training_identity`) and every model served now is in such a
look. It counts as ``refused`` only when the decision is ``refuse`` with every precondition passed;
otherwise it is ``not_evaluable`` (exit 4) unless it satisfies the promote rule.
"""

from __future__ import annotations

import hashlib
import logging
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast

from robosearch.ltr._eval.config import EvalConfig, eval_config_sha256, repo_root
from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.report import lists_digest, write_lists_parquet
from robosearch.ltr._export.lineage import Lineage, LineageError, read_lineage
from robosearch.ltr._export.publish import publish_model_dir
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._nulls import VerifiedNullEnsemble
from robosearch.ltr._promotion.artifacts import (
    TRAINER_KEY,
    VERSION_PATTERN,
    Candidate,
    LoadedModel,
    check_committed_exclusion,
    exclusion_of_lineage,
    load_candidate,
    load_masked_twin,
    load_model_version,
    training_exclusion_of_dir,
    verify_candidate_nulls,
)
from robosearch.ltr._promotion.config import (
    NullModelsConfig,
    PromotionConfig,
    promotion_config_sha256,
)
from robosearch.ltr._promotion.decision import (
    FAILING,
    Decision,
    IncumbentDeltas,
    ModelResult,
    NegativeControlResult,
    candidate_decision,
    demotion_pointer,
    negative_control_result,
    pointer_action,
    promotion_pointer,
    table_verdict,
)
from robosearch.ltr._promotion.diagnostics import safe_diagnostics
from robosearch.ltr._promotion.errors import (
    CandidateError,
    GateSetError,
    JudgingIncompleteError,
    LedgerUnreadableError,
    PromotionBusyError,
    PromotionError,
    PromotionUsageError,
)
from robosearch.ltr._promotion.evaluator import (
    EvaluationRequest,
    GateEvaluator,
    HarnessGateEvaluator,
)
from robosearch.ltr._promotion.gate_sets import (
    FreshnessModel,
    GateSetRecord,
    GateSources,
    LakeGateSources,
    freshness_problems,
    load_gate_set,
    verify_gate_set,
)
from robosearch.ltr._promotion.judging import (
    Grades,
    GradeStore,
    LocalStageBJudge,
    StageBJudge,
    grades_by_query,
    stage_b_pairs_of,
)
from robosearch.ltr._promotion.ledger import (
    Ledger,
    LedgerModel,
    LedgerView,
    Look,
    LookEndBody,
    LookResumeBody,
    LookStartBody,
    NegativeControlBody,
    PointerChange,
    RunRejectedBody,
    Verdict,
    VerdictEntry,
    VerdictOfRecord,
)
from robosearch.ltr._promotion.nullz import (
    ZOutcome,
    compute_z,
    null_request_parts,
    null_spec_of,
    strip_null_lists,
)
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    ModelBlock,
    Pointer,
    PromotionLock,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.report import (
    REPORT_SCHEMA,
    promotion_digest,
    read_report,
    write_report,
)
from robosearch.ltr._promotion.resolve import ArmResolution, ProfileResolution, resolve_profile
from robosearch.ltr._promotion.scoring import (
    MASKED_SUFFIX,
    attach_grades,
    gate_eval_config,
    incumbent_deltas,
    list_rows,
    measure_model,
)
from robosearch.ltr.ship import ShipConfig
from robosearch.ltr.trainer import TrainedModel, TrainerConfig
from robosearch.schemas import RRF_ONLY_PROFILES, RankingProfile
from robosearch.settings import Settings

__all__ = [
    "EXIT_DEMOTED",
    "EXIT_REJECTED",
    "GateDependencies",
    "ModelTagger",
    "PromoteOutcome",
    "PromoteRequest",
    "ServedOutcome",
    "default_dependencies",
    "default_tagger",
    "reconcile_ledger",
    "replay_run",
    "rule_config_hashes",
    "run_promotion",
]

_log = logging.getLogger("robosearch.ltr.promotion")
EXIT_DEMOTED: Final[int] = 3
"""A served model was demoted to RRF (D-14)."""
EXIT_REJECTED: Final[int] = 4
"""The run was rejected or incomplete, or a served model ended ``not_evaluable`` (D-14)."""
QRELS_SNAPSHOT: Final[str] = "tier2_qrels.json"
LISTS_FILE: Final[str] = "lists.parquet"
_SET_ID: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{16}$")
_PLACEHOLDER: Final[str] = "0" * 64
_RULE_FILES: Final[tuple[str, ...]] = (
    "search/profiles.yaml",
    "search/dtw.yaml",
    "search/router.yaml",
    "search/glossary_ja_en.yaml",
    "ltr/labels.yaml",
    "ltr/video_legs.yaml",
)
OutcomeKind = Literal["completed", "rejected", "incomplete", "replay", "negative_control"]
_Role = Literal["candidate", "served", "control"]
_ArmRole = Literal["served", "control"]


@dataclass(frozen=True, slots=True)
class PromoteRequest:
    profile: RankingProfile
    candidate_version: str
    eval_set_id: str
    ab_share_bp: int = 10_000
    negative_control: bool = False


class ModelTagger(Protocol):
    """Mirror a decision onto the MLflow run of a model; returns a short status string."""

    def __call__(
        self,
        profile: RankingProfile,
        model_sha256: str,
        dataset_fingerprint: str | None,
        tags: Mapping[str, str],
        training_exclusion: Sequence[str] = (),
    ) -> str: ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _no_checkpoint(name: str) -> None:
    return None


def _committed_trainer_config() -> TrainerConfig:
    """The COMMITTED ``configs/ltr/trainer.yaml`` (the default of
    ``GateDependencies.committed_trainer``); :class:`TrainerConfigError` when unreadable."""
    from robosearch.ltr._training.config import load_trainer_config

    return load_trainer_config()


@dataclass(frozen=True, slots=True, eq=False)
class GateDependencies:
    """Everything a gate run reads or calls. :func:`default_dependencies` builds the real ones;
    tests inject fakes. ``ship=None``: no usable ship config (every counted run is rejected).
    ``checkpoint`` is a crash-injection hook for tests. ``committed_trainer`` returns the
    COMMITTED trainer config a candidate is checked against before the look (ADR-0019 D-7; default
    the repository's ``configs/ltr/trainer.yaml``, which the CLI never overrides; tests inject the
    config their fixture models were trained with)."""

    sources: GateSources
    evaluator: GateEvaluator
    judge_factory: Callable[[GateSetRecord], StageBJudge]
    tagger: ModelTagger
    config: PromotionConfig
    eval_config: EvalConfig
    ship: ShipConfig | None
    ship_error: str | None = None
    clock: Callable[[], datetime] = _utc_now
    checkpoint: Callable[[str], None] = _no_checkpoint
    committed_trainer: Callable[[], TrainerConfig] = _committed_trainer_config


@dataclass(frozen=True, slots=True)
class ServedOutcome:
    role: str
    version: str
    model_sha256: str
    verdict: str  # effective (the verdict of record when one exists)
    computed: str
    from_record: bool


@dataclass(frozen=True, slots=True)
class PromoteOutcome:
    """What a ``promote run`` / ``promote replay`` did; ``exit_code`` follows D-14."""

    kind: OutcomeKind
    profile: RankingProfile | None
    eval_set_id: str | None
    exit_code: int
    run_id: str | None = None
    look_no: int | None = None
    candidate_decision: str | None = None
    served: tuple[ServedOutcome, ...] = ()
    action: str | None = None  # promotion | demotion | none (the intended pointer action)
    demoted: tuple[tuple[str, str], ...] = ()  # (role, version) demoted to RRF by this run
    pointer_written: bool = False
    reasons: tuple[str, ...] = ()
    notices: tuple[str, ...] = ()
    satisfies_promote_rule: bool | None = None  # negative control: True means G4 fails
    negative_control_result: NegativeControlResult | None = None  # not_evaluable: exit 4
    digest_match: bool | None = None  # replay
    conditions: tuple[tuple[str, bool, str], ...] = ()

    @property
    def restart_required(self) -> bool:
        return self.pointer_written

    def lines(self) -> tuple[str, ...]:
        """Human-readable summary (no absolute path)."""
        head = f"promote {self.kind}"
        if self.profile is not None:
            head += f" {self.profile.value}"
        if self.eval_set_id is not None:
            head += f" on eval set {self.eval_set_id}"
        if self.run_id is not None:
            head += f" (run {self.run_id}"
            head += ")" if self.look_no is None else f", look {self.look_no})"
        out = [head]
        if self.candidate_decision is not None:
            out.append(f"candidate decision: {self.candidate_decision}")
        for s in self.served:
            source = "verdict of record" if s.from_record else "this run"
            out.append(f"{s.role} model {s.version}: {s.verdict} ({source}; now {s.computed})")
            if s.verdict == "not_evaluable":
                out.append(f"{s.role} model {s.version} is UNVERIFIED: nothing changed for it")
        for role, version in self.demoted:
            out.append(f"DEMOTED to RRF: {role} model {version} (restart the server)")
        if self.pointer_written:
            out.append(f"pointer written ({self.action}); restart the server to apply it")
        if self.negative_control_result == "not_evaluable":
            out.append(
                "negative control: NOT EVALUABLE (a precondition of the gate did not pass): it "
                "shows nothing about a degraded model; pointer unchanged"
            )
        elif self.satisfies_promote_rule is not None:
            out.append(
                "negative control: SATISFIES the promote rule (G4 fails)"
                if self.satisfies_promote_rule
                else "negative control: refused, pointer unchanged"
            )
        if self.digest_match is not None:
            out.append(f"replay reproduces the recorded digest: {self.digest_match}")
        out.extend(f"  - {r}" for r in self.reasons)
        out.extend(self.notices)
        return tuple(out)


class _MlflowTagger:
    """Tags the run in the local MLflow store of ``settings`` (the trainer config's URI wins)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def __call__(
        self,
        profile: RankingProfile,
        model_sha256: str,
        dataset_fingerprint: str | None,
        tags: Mapping[str, str],
        training_exclusion: Sequence[str] = (),
    ) -> str:
        from robosearch.ltr._training.config import load_trainer_config
        from robosearch.ltr._training.tracking import tag_run_of_model

        cfg = load_trainer_config()
        uri = cfg.mlflow.tracking_uri or self._settings.mlflow_dir.as_uri()
        return tag_run_of_model(
            cfg,
            profile,
            model_sha256=model_sha256,
            dataset_fingerprint=dataset_fingerprint,
            tags=tags,
            tracking_uri=uri,
            training_exclusion=training_exclusion,
        )


def default_tagger(settings: Settings) -> ModelTagger:
    return _MlflowTagger(settings)


def default_dependencies(settings: Settings) -> GateDependencies:
    """The real sources, harness evaluator (heavy), local judge and MLflow tagger."""
    from robosearch.ltr._eval.config import load_eval_config
    from robosearch.ltr._promotion.config import load_promotion_config
    from robosearch.ltr.ship import ShipConfigError, load_ship_config

    ship: ShipConfig | None = None
    error: str | None = None
    try:
        ship = load_ship_config()
    except ShipConfigError as exc:
        error = str(exc)
    eval_config = load_eval_config()
    return GateDependencies(
        sources=LakeGateSources(settings),
        evaluator=HarnessGateEvaluator(
            settings, gate_eval_config(eval_config, load_promotion_config())
        ),
        judge_factory=lambda record: LocalStageBJudge(settings, record),
        tagger=default_tagger(settings),
        config=load_promotion_config(),
        eval_config=eval_config,
        ship=ship,
        ship_error=error,
    )


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rule_config_hashes(config: PromotionConfig, eval_config: EvalConfig) -> dict[str, str]:
    """The rule configuration of a look: its combined hash is part of the look key (D-9)."""
    root = repo_root() / "configs"
    out = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _RULE_FILES}
    out["ltr/eval.yaml"] = eval_config_sha256(eval_config)
    out["ltr/promotion.yaml"] = promotion_config_sha256(config)
    return out


# ----------------------------------------------------------------------------- reconcile
def _references(pointer: Pointer) -> dict[str, str]:
    """``{run_id: report sha256}`` of every gate run the pointer names."""
    out: dict[str, str] = {d.run_id: d.report_sha256 for d in pointer.demotions}
    evidence = [pointer.evidence]
    if pointer.experiment is not None:
        evidence.append(pointer.experiment.control_evidence)
    for e in evidence:
        if e is not None and e.kind == "promotion-gate":
            out[e.run_id] = e.report_sha256
    return out


def reconcile_ledger(paths: PromotionPaths, ledger: Ledger) -> tuple[str, ...]:
    """Append the ``look_end`` of every unfinished run the pointer references (D-13.6).

    Such a run crashed after its commit point. The entry is rebuilt from the hash-verified report;
    :class:`PromotionError` if that is impossible (every promote command then stops, except
    ``rollback --to-rrf``).
    """
    notices: list[str] = []
    for start in ledger.read().unfinished_runs():
        read = read_pointer(paths.models, start.profile)
        if read.pointer is None:
            continue
        sha = _references(read.pointer).get(start.run_id)
        if sha is None:
            continue
        report = read_report(paths.run_dir(start.run_id), sha)
        try:
            body = dict(cast("Mapping[str, Any]", report["ledger_end"]))
            body["report_sha256"] = sha
            body["pointer_sha256_after"] = read.pointer.pointer_sha256
            body["recovered"] = True
            body["demotions"] = [
                {**cast("Mapping[str, Any]", d), "report_sha256": sha} for d in body["demotions"]
            ]
            end = LookEndBody.model_validate_json(canonical_json(body))
        except (KeyError, TypeError, ValueError) as exc:
            raise PromotionError(
                f"cannot reconcile run {start.run_id} from its report ({type(exc).__name__})"
            ) from None
        if end.run_id != start.run_id or end.look_key != start.look_key:
            raise PromotionError(f"the report of run {start.run_id} names another look")
        ledger.append(end)
        notices.append(
            f"reconciled run {start.run_id} of {start.profile.value}: its pointer was written but "
            "the ledger entry was missing (check the MLflow tags)"
        )
    return tuple(notices)


# ----------------------------------------------------------------------------- the run
@dataclass(frozen=True, slots=True, eq=False)
class _Served:
    """One served model of the profile and what the gate needs of it."""

    role: _ArmRole
    arm: ArmResolution
    loaded: LoadedModel
    masked: LoadedModel | None

    @property
    def sha(self) -> str:
        return self.loaded.manifest.model_sha256


@dataclass(frozen=True, slots=True, eq=False)
class _Subject:
    """A model of the run: the candidate or a served model."""

    role: _Role
    loaded: LoadedModel
    masked: LoadedModel | None

    @property
    def sha(self) -> str:
        return self.loaded.manifest.model_sha256

    def ledger_model(self) -> LedgerModel:
        return LedgerModel(
            role=self.role,
            version=self.loaded.version,
            model_sha256=self.sha,
            masked_model_sha256=None if self.masked is None else self.masked.manifest.model_sha256,
        )


@dataclass(frozen=True, slots=True, eq=False)
class _Measured:
    results: Mapping[str, ModelResult]
    blocks: Mapping[str, Any]
    deltas: IncumbentDeltas | None
    qrels_sha: str
    lists_sha: str
    info: Mapping[str, str]
    n_pairs: int
    n_new: int
    z: ZOutcome | None = None
    diagnostics: Mapping[str, Any] | None = None  # report-only: never read by a decision


@dataclass(frozen=True, slots=True, eq=False)
class _ZPlan:
    """Condition Z of a run: the verified ensemble and the (stored or committed) settings."""

    verified: VerifiedNullEnsemble
    config: NullModelsConfig


@dataclass(frozen=True, slots=True, eq=False)
class _Judged:
    decision: Decision
    verdicts: tuple[VerdictEntry, ...]
    action: PointerChange

    def served(self) -> tuple[VerdictEntry, ...]:
        return tuple(v for v in self.verdicts if v.role != "candidate")


def _verdicts(
    subjects: tuple[_Subject, ...],
    measured: _Measured,
    priors: Mapping[str, Verdict],
    config: PromotionConfig,
) -> tuple[VerdictEntry, ...]:
    out: list[VerdictEntry] = []
    for s in subjects:
        computed, reasons = table_verdict(measured.results[s.role], config)
        prior = priors.get(s.sha)
        out.append(
            VerdictEntry(
                role=s.role,
                version=s.loaded.version,
                model_sha256=s.sha,
                computed=computed,
                effective=computed if prior is None else prior,
                from_record=prior is not None,
                reasons=reasons,
            )
        )
    return tuple(out)


def _decide(
    profile: RankingProfile,
    subjects: tuple[_Subject, ...],
    incumbent: str | None,
    measured: _Measured,
    priors: Mapping[str, Verdict],
    config: PromotionConfig,
) -> _Judged:
    verdicts = _verdicts(subjects, measured, priors, config)
    candidate = next(v for v in verdicts if v.role == "candidate")
    decision = candidate_decision(
        profile,
        candidate=measured.results["candidate"],
        a_verdict=candidate.effective,
        incumbent=None if incumbent is None else measured.results[incumbent],
        deltas=measured.deltas,
        config=config,
        z=measured.z,
    )
    action = pointer_action(
        decision.decision, {v.role: v.effective for v in verdicts if v.role != "candidate"}
    )
    return _Judged(decision, verdicts, action)


def _delta_json(deltas: IncumbentDeltas | None) -> dict[str, Any] | None:
    if deltas is None:
        return None
    out: dict[str, Any] = {}
    for name, stat in (
        ("tier1_ndcg@10", deltas.t1_ndcg),
        ("tier1_mrr", deltas.t1_mrr),
        ("tier2_ndcg@10", deltas.t2_ndcg),
        ("tier2_mrr", deltas.t2_mrr),
    ):
        out[name] = (
            None
            if stat is None
            else {
                "mean": stat.mean,
                "ci95": [stat.ci_lo, stat.ci_hi],
                "n_queries": stat.n_queries,
                "n_clusters": stat.n_clusters,
            }
        )
    return out


def _digest_sections(measured: _Measured, judged: _Judged) -> dict[str, Any]:
    nulls: dict[str, Any] = {} if measured.z is None else {"null_models": measured.z.to_json()}
    return {
        **nulls,
        "quality": dict(measured.blocks),
        "deltas_incumbent": _delta_json(measured.deltas),
        "conditions": [
            {"id": c.id, "passed": c.passed, "detail": c.detail} for c in judged.decision.conditions
        ],
        "decisions": {
            "candidate": judged.decision.decision,
            "verdicts": [v.model_dump(mode="json") for v in judged.verdicts],
            "action": judged.action,
        },
        "lists_sha256": measured.lists_sha,
    }


class _Gate:
    """The shared steps of a counted look, a negative control and a replay."""

    def __init__(self, paths: PromotionPaths, deps: GateDependencies) -> None:
        self.paths = paths
        self.deps = deps
        self.cfg = gate_eval_config(deps.eval_config, deps.config)

    # -- evaluation + judging
    def measure(
        self,
        profile: RankingProfile,
        record: GateSetRecord,
        subjects: tuple[_Subject, ...],
        incumbent: str | None,
        *,
        out_dir: Path,
        vectors_dir: Path | None,
        recorded_grades: Grades | None = None,
        z: _ZPlan | None = None,
    ) -> _Measured:
        """Evaluate and score. ``recorded_grades`` (replay): use them, never judge or store.

        ``z``: condition Z. The null rankers are evaluated with the others but their lists are
        removed before judging, coverage, the quality blocks and ``lists.parquet`` (D-3).
        """
        models: dict[str, TrainedModel] = {}
        for s in subjects:
            models[s.role] = s.loaded.model
            if s.masked is not None:
                models[s.role + MASKED_SUFFIX] = s.masked.model
        request_models = dict(models)
        random_seeds: dict[str, int] = {}
        if z is not None:
            null_models, random_seeds = null_request_parts(z.verified)
            request_models.update(null_models)
        got = self.deps.evaluator.evaluate(
            EvaluationRequest(profile, record, request_models, out_dir, vectors_dir, random_seeds)
        )
        if any(r.profile != profile.value for r in got.records):
            raise PromotionError("the evaluation returned records of another profile")
        own_records = strip_null_lists(got.records)
        pairs = stage_b_pairs_of(own_records, got.queries)
        n_new = 0
        if recorded_grades is not None:
            grades = recorded_grades
        else:
            store = GradeStore(self.paths.sets_dir / record.eval_set_id)
            grades = store.read()
            missing = [p for p in pairs if p.key not in grades]
            if missing:
                judge = self.deps.judge_factory(record)
                if judge.partition_id != record.identity.judge_partition_id:
                    raise JudgingIncompleteError("the judge is not the registered partition")
                answered = judge.judge(missing)
                wanted = {p.key for p in missing}
                new = {k: v for k, v in answered.items() if k in wanted}
                n_new = len(new)
                grades = store.merge(new)
        hashes = {q.query_hash for q in got.queries.values() if q.profile == profile.value}
        grades = {k: v for k, v in grades.items() if k[0] in hashes}
        snapshot = (
            canonical_json(
                {
                    "schema": "robosearch-gate-qrels-v1",
                    "eval_set_id": record.eval_set_id,
                    "judge_partition_id": record.identity.judge_partition_id,
                    "grades": [[q, s, g] for (q, s), g in sorted(grades.items())],
                },
                indent=1,
            )
            + "\n"
        ).encode("utf-8")
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(out_dir / QRELS_SNAPSHOT, snapshot)
        records = attach_grades(own_records, got.queries, grades_by_query(grades))
        # the ABLATION mask decides whether a twin is expected; a full model's training exclusion
        # (ADR-0019 D-7) makes its own mask non-empty but is not what "mask_empty" means here
        mask_nonempty = bool(ablation_feature_mask(profile))
        results: dict[str, ModelResult] = {}
        blocks: dict[str, Any] = {}
        for s in subjects:
            results[s.role], blocks[s.role] = measure_model(
                profile,
                s.role,
                s.sha,
                records=records,
                dropped=got.dropped,
                gt=got.gt,
                spans=got.spans,
                cfg=self.cfg,
                mask_nonempty=mask_nonempty,
            )
        deltas = (
            None
            if incumbent is None
            else incumbent_deltas(
                profile,
                "candidate",
                incumbent,
                records=records,
                cfg=self.cfg,
                config=self.deps.config,
            )
        )
        rows = list_rows(records)
        write_lists_parquet(out_dir / LISTS_FILE, rows)
        outcome: ZOutcome | None = None
        if z is not None:
            outcome = compute_z(
                got.records,
                profile=profile,
                spec=z.verified.spec,
                config=z.config,
                cfg=self.cfg,
            )
        diagnostics = safe_diagnostics(
            all_records=got.records, records=records, models=models, z=outcome, cfg=self.cfg
        )
        return _Measured(
            results,
            blocks,
            deltas,
            hashlib.sha256(snapshot).hexdigest(),
            lists_digest(rows),
            dict(got.info),
            len(pairs),
            n_new,
            outcome,
            diagnostics,
        )


def _training_identity(lineage: Lineage) -> dict[str, object] | None:
    """What a negative control must share with the candidate it controls: the training data
    (D-10.5: "trained from the same data"). ``None``: the lineage names no training rows."""
    rows = lineage.tier3.training_rows
    if rows is None:
        return None
    return {
        "tier3.training_rows.features_sha256": rows.features_sha256,
        "tier3.cutoff": lineage.tier3.cutoff,
        "tier3.alpha": lineage.tier3.alpha,
        "tier1.frames_manifest_sha256": lineage.tier1.frames_manifest_sha256,
        "tier3.session_manifest_sha256s": lineage.tier3.session_manifest_sha256s,
    }


def _lineage_or_problem(directory: Path, label: str, problems: list[str]) -> Lineage | None:
    try:
        lineage = read_lineage(directory)
        if lineage is not None and (
            lineage.model_sha256 != load_model_version(directory).manifest.model_sha256
        ):
            problems.append(f"{label}: the lineage does not match the model")
        return lineage
    except (LineageError, OSError, ValueError) as exc:
        problems.append(f"{label}: the lineage cannot be verified ({type(exc).__name__})")
        return None


class _PromoteRun:
    def __init__(
        self,
        lock: PromotionLock,
        request: PromoteRequest,
        paths: PromotionPaths,
        deps: GateDependencies,
        rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
    ) -> None:
        self.lock = lock
        self.request = request
        self.profile = request.profile
        self.paths = paths
        self.deps = deps
        self.rrf_only = rrf_only
        self.gate = _Gate(paths, deps)
        self.ledger = Ledger.of(paths)
        self.notices: list[str] = []
        self.candidate_sha: str | None = None
        self.z_plan: _ZPlan | None = None

    # -- outcomes
    def _outcome(self, kind: OutcomeKind, code: int, **fields: Any) -> PromoteOutcome:
        fields.setdefault("notices", tuple(self.notices))
        return PromoteOutcome(kind, self.profile, self.request.eval_set_id, code, **fields)

    def _run_id(self, view: LedgerView, key: str) -> str:
        seed = f"{self.request.eval_set_id}|{self.profile.value}|{key}|{view.next_seq}"
        base = "p4-gate-" + _sha_text(seed)[:12]
        run_id, n = base, 1
        while self.paths.run_dir(run_id).exists():  # left by a run that crashed before its entry
            n += 1
            run_id = f"{base}-{n}"
        return run_id

    def _reject(self, view: LedgerView, reasons: list[str]) -> PromoteOutcome:
        run_id = self._run_id(view, f"rejected|{self.request.candidate_version}")
        try:
            self.ledger.append(
                RunRejectedBody(
                    profile=self.profile,
                    eval_set_id=self.request.eval_set_id,
                    run_id=run_id,
                    candidate_version=self.request.candidate_version,
                    candidate_sha256=self.candidate_sha,
                    negative_control=self.request.negative_control,
                    reasons=tuple(reasons),
                ),
                now=self.deps.clock(),
            )
        except PromotionError as exc:
            self.notices.append(f"the rejection could not be recorded: {exc}")
        return self._outcome("rejected", EXIT_REJECTED, run_id=run_id, reasons=tuple(reasons))

    def _unrecorded(self, reason: str) -> PromoteOutcome:
        return self._outcome(
            "rejected",
            EXIT_REJECTED,
            reasons=(reason,),
            notices=(*self.notices, "nothing was changed and nothing could be recorded"),
        )

    # -- main
    def execute(self) -> PromoteOutcome:
        try:
            self.ledger.read()
            self.notices += reconcile_ledger(self.paths, self.ledger)
            view = self.ledger.read()
        except PromotionError as exc:
            return self._unrecorded(str(exc))
        try:
            candidate = load_candidate(self.paths, self.profile, self.request.candidate_version)
        except CandidateError as exc:
            return self._reject(view, [str(exc)])
        self.candidate_sha = candidate.full.manifest.model_sha256
        ship = self.deps.ship
        if ship is None:
            return self._reject(
                view, [f"the ship config is unavailable: {self.deps.ship_error or 'unknown'}"]
            )
        resolved = resolve_profile(
            self.paths.models, self.profile, ship=ship, rrf_only=self.rrf_only
        )
        if resolved.pointer_status == "invalid":
            return self._reject(view, [f"invalid pointer: {resolved.served.reason}"])
        if resolved.pointer_status == "absent" and self.profile.value in ship.shipped:
            return self._reject(
                view, ["a shipped profile has no pointer: run `promote init` first"]
            )
        try:
            served = self._served(resolved)
        except (OSError, ValueError) as exc:
            return self._reject(view, [f"a served model cannot be loaded ({type(exc).__name__})"])
        incumbent = served[0].role if served else None  # served first, else the control
        subjects = (
            _Subject("candidate", candidate.full, candidate.masked),
            *(_Subject(s.role, s.loaded, s.masked) for s in served),
        )
        rules = rule_config_hashes(self.deps.config, self.deps.eval_config)
        rules_sha = _sha_text(canonical_json(rules))
        shas = {s.role: s.sha for s in served}
        key = _sha_text(
            canonical_json(
                {
                    "candidate": self.candidate_sha,
                    "incumbent": None if incumbent is None else shas[incumbent],
                    "control": shas.get("control"),
                    "rules": rules_sha,
                }
            )
        )
        set_id = self.request.eval_set_id
        look = None
        if not self.request.negative_control:
            look = view.find_look(set_id, self.profile, key)
        if look is not None:
            recorded = all(
                view.verdict_of_record(set_id, self.profile, m.model_sha256) is not None
                for m in look.models
            )
            if look.complete and (recorded or view.is_closed(set_id, self.profile)):
                end = look.last_end
                assert end is not None
                outcome = _replay(self.paths, self.deps, view, end.run_id)
                return outcome
        problems, record = self._checks(view, candidate, served, key, new_look=look is None)
        if problems or record is None:
            return self._reject(view, problems)
        if self.request.negative_control:
            return self._negative_control(view, record, candidate, resolved, subjects, incumbent,
                                          key, rules)  # fmt: skip
        look_no = look.look_no if look is not None else len(view.looks(set_id, self.profile)) + 1
        run_id = self._run_id(view, key)
        body_type = LookStartBody if look is None else LookResumeBody
        start = body_type(
            profile=self.profile,
            eval_set_id=set_id,
            run_id=run_id,
            look_no=look_no,
            look_key=key,
            rules_sha256=rules_sha,
            candidate=subjects[0].ledger_model(),
            served=tuple(s.ledger_model() for s in subjects[1:]),
            pointer_sha256_before=None
            if resolved.pointer is None
            else resolved.pointer.pointer_sha256,
            ab_share_bp=self.request.ab_share_bp,
        )
        try:
            self.ledger.append(start, now=self.deps.clock())
        except PromotionError as exc:
            return self._unrecorded(str(exc))
        vectors = None
        if look is not None:  # a resume reuses the persisted query vectors
            for earlier in reversed(look.starts):
                directory = self.paths.run_dir(cast("LookStartBody", earlier.body).run_id)
                if (directory / "query_vectors.npz").is_file():
                    vectors = directory
                    break
        return self._look(
            view, record, candidate, resolved, served, subjects, incumbent, start, rules, vectors
        )

    # -- checks
    def _served(self, resolved: ProfileResolution) -> tuple[_Served, ...]:
        """Every model that receives traffic: the served arm first, then the control."""
        arms: list[tuple[_ArmRole, ArmResolution]] = [("served", resolved.served)]
        if resolved.experiment is not None:
            arms.append(("control", resolved.experiment.control))
        out: list[_Served] = []
        for role, arm in arms:
            if arm.model is None:
                continue
            assert arm.version is not None
            loaded = load_model_version(self.paths.models / self.profile.value / arm.version)
            masked = load_masked_twin(
                self.paths.masked, self.profile, arm.masked_model_sha256, loaded
            )
            out.append(_Served(role, arm, loaded, masked))
        return tuple(out)

    def _checks(
        self,
        view: LedgerView,
        candidate: Candidate,
        served: tuple[_Served, ...],
        key: str,
        *,
        new_look: bool,
    ) -> tuple[list[str], GateSetRecord | None]:
        """The checks before the look (D-8.2)."""
        problems: list[str] = []
        set_id = self.request.eval_set_id
        nc = self.request.negative_control
        looks = view.looks(set_id, self.profile)
        if nc:
            problems += self._control_problems(candidate.lineage, served, looks)
        else:
            if candidate.lineage.negative_control is not None:
                problems.append("a negative control can only be run with --negative-control")
            if view.is_closed(set_id, self.profile):
                problems.append(
                    "the set is closed for this profile (a served model failed on it): "
                    "register a fresh set"
                )
            if any(not x.complete and x.look_key != key for x in looks):
                problems.append(
                    "another look on this set and profile is incomplete: resume it first"
                )
            budget = self.deps.config.looks.max_per_set_and_profile
            if new_look and len(looks) >= budget:
                problems.append(f"the look budget of this set is exhausted ({budget} looks)")
        sha = candidate.full.manifest.model_sha256
        if any(s.sha == sha for s in served):
            problems.append("the candidate is already served (use `promote replay --run-id`)")
        problems += self._training_problems(candidate)
        record: GateSetRecord | None = None
        try:
            record = load_gate_set(self.paths, view, set_id)
            problems += [f"gate set: {p}" for p in verify_gate_set(record, self.deps.sources)]
            models = [FreshnessModel("candidate", candidate.lineage)]
            for s in served:
                label = f"{s.role} model"
                lineage = _lineage_or_problem(s.loaded.directory, label, problems)
                bootstrap = (
                    s.arm.evidence is not None and s.arm.evidence.kind == "adr-0012-evidence"
                )
                models.append(FreshnessModel(label, lineage, bootstrap))
            problems += freshness_problems(record, models, self.deps.sources, self.deps.config)
        except GateSetError as exc:
            problems.append(str(exc))
        except Exception as exc:  # fail closed: freshness that cannot be checked rejects the run
            problems.append(f"the gate set cannot be checked ({type(exc).__name__})")
        return problems, record

    def _training_problems(self, candidate: Candidate) -> list[str]:
        """Before the look (no look is used by a rejection), for a candidate AND a negative
        control: the trainer config hash its lineage records
        (``config_sha256s["ltr/trainer.yaml"]``) and its training exclusion must both be those of
        the COMMITTED ``trainer.yaml`` (``deps.committed_trainer``; D-7), and a candidate that is
        not a negative control needs a verified null ensemble (D-3). Sets ``self.z_plan`` when Z
        applies."""
        from robosearch.ltr._training.config import TrainerConfigError, config_sha256

        problems: list[str] = []
        try:
            committed = self.deps.committed_trainer()
        except TrainerConfigError as exc:
            return [f"the committed trainer.yaml cannot be read ({type(exc).__name__})"]
        if candidate.lineage.config_sha256s.get(TRAINER_KEY) != config_sha256(committed):
            problems.append(
                "the trainer config hash of the candidate's lineage is not the one of the "
                "committed trainer.yaml"
            )
        try:
            check_committed_exclusion(candidate, committed.exclusion_for(self.profile))
        except CandidateError as exc:
            problems.append(str(exc))
        if self.request.negative_control:
            return problems  # a negative control is judged by the rule without Z
        config = self.deps.config.null_models
        try:
            verified = verify_candidate_nulls(self.paths, candidate, null_spec_of(config))
        except CandidateError as exc:
            problems.append(str(exc))
        else:
            self.z_plan = _ZPlan(verified, config)
        return problems

    def _control_problems(
        self, control: Lineage, served: tuple[_Served, ...], looks: tuple[Look, ...]
    ) -> list[str]:
        """Why ``control`` may not be run as a negative control on this set (D-10.5)."""
        problems: list[str] = []
        seed = self.deps.config.negative_control.shuffle_seed
        if control.negative_control is None:
            problems.append("--negative-control needs a candidate trained as a negative control")
        elif control.negative_control.shuffle_seed != seed:
            problems.append(
                f"the negative control was shuffled with seed "
                f"{control.negative_control.shuffle_seed}, not the seed {seed} of promotion.yaml"
            )
        complete = tuple(x for x in looks if x.complete)
        if not complete:
            problems.append(
                "a negative control needs a complete counted look on this set and profile"
            )
            return problems
        seen = {m.model_sha256 for x in complete for m in x.models}
        problems += [
            f"the {s.role} model {s.loaded.version} is in no complete counted look on this set "
            "and profile: a negative control is never a first look at a served model"
            for s in served
            if s.sha not in seen
        ]
        return problems + self._untied(control, complete)

    def _untied(self, control: Lineage, looks: tuple[Look, ...]) -> list[str]:
        """Empty iff ``control`` was trained on the data of the candidate of one of ``looks``."""
        mine = _training_identity(control)
        if mine is None:
            return [
                "the lineage of the negative control names no training rows: it cannot be tied "
                "to the candidate of a counted look"
            ]
        differences: list[str] = []
        for look in looks:
            counted = look.last_start.candidate
            try:
                loaded = load_model_version(
                    self.paths.candidates / self.profile.value / counted.version
                )
                lineage = read_lineage(loaded.directory)
            except Exception:  # fail closed: a candidate that cannot be verified ties nothing
                lineage, loaded = None, None
            if (
                lineage is None
                or loaded is None
                or loaded.manifest.model_sha256 != counted.model_sha256
                or lineage.model_sha256 != counted.model_sha256
            ):
                differences.append(
                    f"look {look.look_no}: the lineage of its candidate cannot be verified"
                )
                continue
            theirs = _training_identity(lineage)
            if theirs is None:
                differences.append(f"look {look.look_no}: its candidate names no training rows")
                continue
            differing = [name for name, value in mine.items() if theirs[name] != value]
            if not differing:
                return []
            differences.append(f"look {look.look_no} differs in {', '.join(differing)}")
        return [
            "the negative control is not tied to the candidate of a complete counted look on this "
            f"set and profile ({'; '.join(differences)})"
        ]

    # -- report
    def _report(
        self,
        kind: str,
        record: GateSetRecord,
        candidate: Candidate,
        resolved: ProfileResolution,
        served: tuple[_Subject, ...],
        incumbent: str | None,
        measured: _Measured,
        judged: _Judged,
        *,
        run_id: str,
        look_no: int | None,
        key: str,
        rules: Mapping[str, str],
        priors: Mapping[str, Verdict],
    ) -> dict[str, Any]:
        manifest = candidate.full.manifest
        served_json: list[dict[str, Any]] = []
        for s in served:
            arm = resolved.served if s.role == "served" else None
            if s.role == "control" and resolved.experiment is not None:
                arm = resolved.experiment.control
            assert arm is not None
            served_json.append(
                {
                    **s.ledger_model().model_dump(mode="json"),
                    "evidence_kind": None if arm.evidence is None else arm.evidence.kind,
                }
            )
        report: dict[str, Any] = {
            "schema": REPORT_SCHEMA,
            "kind": kind,
            "run_id": run_id,
            "generated_at": self.deps.clock().astimezone(UTC).isoformat(timespec="seconds"),
            "profile": self.profile.value,
            "eval_set_id": record.eval_set_id,
            "look_no": look_no,
            "look_key": key,
            "inputs": {
                "candidate": {
                    "version": manifest.version,
                    "model_sha256": manifest.model_sha256,
                    "manifest_sha256": manifest.manifest_sha256,
                    "masked_model_sha256": candidate.lineage.masked_model_sha256,
                    "lineage_sha256": candidate.lineage.lineage_sha256,
                    "dataset_fingerprint": manifest.dataset_fingerprint,
                    "negative_control": candidate.lineage.negative_control is not None,
                    "training_exclusion": list(candidate.lineage.training_exclusion),
                    "null_ensemble_sha256": candidate.lineage.null_ensemble_sha256,
                    # how it was trained, from its lineage (eta_source: ADR-0008 D-9)
                    "tier3": candidate.lineage.tier3.model_dump(
                        mode="json",
                        include={"cutoff", "n_queries", "eta", "eta_source", "scheme", "alpha"},
                    ),
                },
                "served": served_json,
                "incumbent": incumbent,
                "pointer_sha256_before": None
                if resolved.pointer is None
                else resolved.pointer.pointer_sha256,
                "rule_configs": dict(rules),
                "gate_set": record.identity.model_dump(mode="json"),
                "evaluation": dict(measured.info),
                "tier2_qrels_sha256": measured.qrels_sha,
                "judged_pairs": measured.n_pairs,
                "newly_judged_pairs": measured.n_new,
                "ab_share_bp": self.request.ab_share_bp,
            },
            "settings": self._settings_json(kind),
            "prior_verdicts_of_record": dict(priors),
            "tier1_query_overlap": len(
                set(record.tier1_query_hashes) & set(candidate.lineage.query_hashes)
            ),
            "reasons": list(judged.decision.reasons),
            **_digest_sections(measured, judged),
            # report-only (ADR-0019 D-4): outside quality_digest, no decision reads it
            "diagnostics": None if measured.diagnostics is None else dict(measured.diagnostics),
        }
        report["quality_digest"] = promotion_digest(report)
        return report

    def _settings_json(self, kind: str) -> dict[str, Any]:
        """The promotion settings recorded in a report. A replay applies condition Z iff they hold
        ``null_models`` (D-3), so a negative control, judged WITHOUT Z, records none."""
        settings = self.deps.config.model_dump(mode="json")
        if kind == "negative_control":
            settings.pop("null_models", None)
        return settings

    # -- negative control
    def _negative_control(
        self,
        view: LedgerView,
        record: GateSetRecord,
        candidate: Candidate,
        resolved: ProfileResolution,
        subjects: tuple[_Subject, ...],
        incumbent: str | None,
        key: str,
        rules: Mapping[str, str],
    ) -> PromoteOutcome:
        run_id = self._run_id(view, f"negative_control|{key}")
        run_dir = self.paths.run_dir(run_id)
        before = read_pointer(self.paths.models, self.profile)
        priors = _priors(view, record.eval_set_id, self.profile, subjects)
        try:
            measured = self.gate.measure(
                self.profile, record, subjects, incumbent, out_dir=run_dir, vectors_dir=None
            )  # no Z: a negative control is judged by the rule without condition Z
            judged = _decide(self.profile, subjects, incumbent, measured, priors, self.deps.config)
            result = negative_control_result(judged.decision)
            satisfies = result == "satisfies_promote_rule"
            report = self._report(
                "negative_control",
                record,
                candidate,
                resolved,
                subjects[1:],
                incumbent,
                measured,
                judged,
                run_id=run_id,
                look_no=None,
                key=key,
                rules=rules,
                priors=priors,
            )
            report["intended_action"] = {
                "action": "none",
                "satisfies_promote_rule": satisfies,
                "result": result,
            }
            report["ledger_end"] = None
            report_sha = write_report(run_dir, report)
            after = read_pointer(self.paths.models, self.profile)
            if after.digest != before.digest:
                raise PromotionError("the pointer changed during a negative control")
            self.ledger.append(
                NegativeControlBody(
                    profile=self.profile,
                    eval_set_id=record.eval_set_id,
                    run_id=run_id,
                    candidate=subjects[0].ledger_model(),
                    served=tuple(s.ledger_model() for s in subjects[1:]),
                    report_sha256=report_sha,
                    quality_digest=report["quality_digest"],
                    candidate_decision=judged.decision.decision,
                    satisfies_promote_rule=satisfies,
                    pointer_sha256_before=None
                    if before.pointer is None
                    else before.pointer.pointer_sha256,
                    pointer_sha256_after=None
                    if after.pointer is None
                    else after.pointer.pointer_sha256,
                ),
                now=self.deps.clock(),
            )
        except Exception as exc:
            _log.warning("negative control %s failed", run_id, exc_info=True)
            return self._outcome(
                "incomplete", EXIT_REJECTED, run_id=run_id, reasons=(_describe(exc),)
            )
        evaluable = result != "not_evaluable"
        return self._outcome(
            "negative_control",
            0 if evaluable else EXIT_REJECTED,
            run_id=run_id,
            candidate_decision=judged.decision.decision,
            served=_served_outcomes(judged),
            action="none",
            reasons=judged.decision.reasons,
            satisfies_promote_rule=satisfies if evaluable else None,
            negative_control_result=result,
            conditions=_conditions(judged),
        )

    # -- counted look
    def _look(
        self,
        view: LedgerView,
        record: GateSetRecord,
        candidate: Candidate,
        resolved: ProfileResolution,
        served: tuple[_Served, ...],
        subjects: tuple[_Subject, ...],
        incumbent: str | None,
        start: LookStartBody | LookResumeBody,
        rules: Mapping[str, str],
        vectors: Path | None,
    ) -> PromoteOutcome:
        run_id = start.run_id
        run_dir = self.paths.run_dir(run_id)
        priors = _priors(view, record.eval_set_id, self.profile, subjects)
        written = False
        try:
            measured = self.gate.measure(
                self.profile,
                record,
                subjects,
                incumbent,
                out_dir=run_dir,
                vectors_dir=vectors,
                z=self.z_plan,
            )
            judged = _decide(self.profile, subjects, incumbent, measured, priors, self.deps.config)
            end_body, report = self._end_of(
                record, candidate, resolved, subjects, incumbent, measured, judged, start, rules,
                priors,
            )  # fmt: skip
            report_sha = write_report(run_dir, report)
            self.deps.checkpoint("report_written")
            pointer = self._pointer_of(
                view, candidate, resolved, served, judged, end_body, report_sha
            )
            if judged.action == "promotion":
                publish_model_dir(candidate.full.directory, self.paths.models)
                if candidate.masked is not None:
                    publish_model_dir(candidate.masked.directory, self.paths.masked)
            self.deps.checkpoint("before_pointer_write")
            if pointer is not None:
                write_pointer(self.lock, pointer, expected_digest=resolved.pointer_digest)
                written = True
            self.deps.checkpoint("after_pointer_write")
            self._tag(candidate, served, judged, record.eval_set_id, report_sha)
            self.deps.checkpoint("before_look_end")
            end = end_body.model_copy(
                update={
                    "report_sha256": report_sha,
                    "pointer_sha256_after": end_body.pointer_sha256_before
                    if pointer is None
                    else pointer.pointer_sha256,
                    "demotions": tuple(
                        d.model_copy(update={"report_sha256": report_sha})
                        for d in end_body.demotions
                    ),
                }
            )
            self.ledger.append(end, now=self.deps.clock())
        except Exception as exc:
            _log.warning("gate run %s did not finish", run_id, exc_info=True)
            extra = (
                "the pointer was already written; the next promote command reconciles the ledger"
                if written
                else "serving is unchanged; run the same command again to resume the look"
            )
            return self._outcome(
                "incomplete",
                EXIT_REJECTED,
                run_id=run_id,
                look_no=start.look_no,
                pointer_written=written,
                reasons=(_describe(exc), extra),
            )
        demoted = (
            tuple((d.role, d.version) for d in end.demotions if d.role != "replaced")
            if judged.action == "demotion"
            else ()
        )
        if demoted:
            code = EXIT_DEMOTED
        elif any(v.effective == "not_evaluable" for v in judged.served()):
            code = EXIT_REJECTED
        else:
            code = 0
        return self._outcome(
            "completed",
            code,
            run_id=run_id,
            look_no=start.look_no,
            candidate_decision=judged.decision.decision,
            served=_served_outcomes(judged),
            action=judged.action,
            demoted=demoted,
            pointer_written=written,
            reasons=judged.decision.reasons,
            conditions=_conditions(judged),
        )

    def _end_of(
        self,
        record: GateSetRecord,
        candidate: Candidate,
        resolved: ProfileResolution,
        subjects: tuple[_Subject, ...],
        incumbent: str | None,
        measured: _Measured,
        judged: _Judged,
        start: LookStartBody | LookResumeBody,
        rules: Mapping[str, str],
        priors: Mapping[str, Verdict],
    ) -> tuple[LookEndBody, dict[str, Any]]:
        """The intended ``look_end`` and the report that embeds it (hashes still open)."""
        failing = [v for v in judged.served() if v.effective in FAILING]
        demotions = tuple(
            Demotion(
                role="replaced" if judged.action == "promotion" else cast("_ArmRole", v.role),
                version=v.version,
                model_sha256=v.model_sha256,
                rrf_verdict=cast("Literal['FAIL', 'CONDITIONAL']", v.effective),
                reasons=v.reasons,
                eval_set_id=record.eval_set_id,
                run_id=start.run_id,
                report_sha256=_PLACEHOLDER,
                look_no=start.look_no,
            )
            for v in failing
        )
        new_records: dict[str, VerdictOfRecord] = {}
        for v in judged.verdicts:
            if v.model_sha256 not in priors and v.computed != "not_evaluable":
                new_records[v.model_sha256] = VerdictOfRecord(
                    model_sha256=v.model_sha256, verdict=v.computed
                )
        report = self._report(
            "look",
            record,
            candidate,
            resolved,
            subjects[1:],
            incumbent,
            measured,
            judged,
            run_id=start.run_id,
            look_no=start.look_no,
            key=start.look_key,
            rules=rules,
            priors=priors,
        )
        end = LookEndBody(
            profile=self.profile,
            eval_set_id=record.eval_set_id,
            run_id=start.run_id,
            look_no=start.look_no,
            look_key=start.look_key,
            report_sha256=_PLACEHOLDER,
            quality_digest=report["quality_digest"],
            qrels_sha256=measured.qrels_sha,
            candidate_decision=judged.decision.decision,
            action=judged.action,
            verdicts=judged.verdicts,
            verdicts_of_record=tuple(new_records.values()),
            demotions=demotions,
            closes_set=bool(failing),
            pointer_sha256_before=start.pointer_sha256_before,
            pointer_sha256_after=None if judged.action != "none" else start.pointer_sha256_before,
            reasons=judged.decision.reasons,
        )
        report["intended_action"] = {
            "action": judged.action,
            "ab_share_bp": self.request.ab_share_bp,
            "demotions": [
                {"role": d.role, "version": d.version, "verdict": d.rrf_verdict} for d in demotions
            ],
            "closes_set": end.closes_set,
        }
        report["ledger_end"] = end.model_dump(mode="json")
        return end, report

    def _pointer_of(
        self,
        view: LedgerView,
        candidate: Candidate,
        resolved: ProfileResolution,
        served: tuple[_Served, ...],
        judged: _Judged,
        end: LookEndBody,
        report_sha: str,
    ) -> Pointer | None:
        """The pointer D-13.4 requires (``None``: no write)."""
        before = resolved.pointer
        now = self.deps.clock()
        demotions = tuple(d.model_copy(update={"report_sha256": report_sha}) for d in end.demotions)
        effective = {v.model_sha256: v.effective for v in judged.verdicts}
        recorded = {r.model_sha256: r.verdict for r in end.verdicts_of_record}

        def latest(sha: str) -> str | None:
            """The latest verdict of record, this run's new records included."""
            if sha in recorded:
                return recorded[sha]
            previous = view.latest_verdict_of_record(self.profile, sha)
            return None if previous is None else previous[0]

        if judged.action == "promotion":
            manifest = candidate.full.manifest
            block = ModelBlock(
                manifest.version,
                manifest.model_sha256,
                manifest.manifest_sha256,
                None if candidate.masked is None else candidate.masked.manifest.model_sha256,
                Evidence(
                    kind="promotion-gate",
                    run_id=end.run_id,
                    report_sha256=report_sha,
                    eval_set_id=end.eval_set_id,
                    look_no=end.look_no,
                    fresh=True,
                    rrf_verdict="PASS",
                ),
            )
            control: ModelBlock | None = None
            incumbent = next((s for s in served if s.role == "served"), None)
            if (
                self.request.ab_share_bp < 10_000
                and before is not None
                and incumbent is not None
                and effective.get(incumbent.sha) not in FAILING
                and latest(incumbent.sha) not in FAILING
            ):
                control = before.block()  # a failing incumbent never becomes a control
            return promotion_pointer(
                self.profile,
                before,
                block,
                share_bp=self.request.ab_share_bp,
                control=control,
                replaced=demotions,
                written_at=now,
            )
        if judged.action == "demotion":
            assert before is not None
            failing: dict[_ArmRole, Demotion] = {cast("_ArmRole", d.role): d for d in demotions}
            surviving = {s.sha for s in served if s.role not in failing}
            old = () if before.override is None else before.override.restored
            still = tuple(
                r for r in old if r.model_sha256 in surviving and latest(r.model_sha256) in FAILING
            )
            return demotion_pointer(before, failing, still_restored=still, written_at=now)
        return None

    def _tag(
        self,
        candidate: Candidate,
        served: tuple[_Served, ...],
        judged: _Judged,
        set_id: str,
        report_sha: str,
    ) -> None:
        jobs: list[tuple[str, str, str, dict[str, str], tuple[str, ...]]] = []
        decision = judged.decision.decision
        manifest = candidate.full.manifest
        if decision != "not_evaluable":
            jobs.append(
                (
                    "candidate",
                    manifest.model_sha256,
                    manifest.dataset_fingerprint,
                    {
                        "robosearch.stage": "promoted" if decision == "promote" else "refused",
                        "robosearch.eval_set_id": set_id,
                        "robosearch.report_sha256": report_sha,
                    },
                    tuple(sorted(exclusion_of_lineage(candidate.lineage))),
                )
            )
        if judged.action != "none":
            for s in served:
                verdict = next(v for v in judged.served() if v.model_sha256 == s.sha)
                if verdict.effective not in FAILING:
                    continue
                jobs.append(
                    (
                        f"{s.role} model",
                        s.sha,
                        s.loaded.manifest.dataset_fingerprint,
                        {
                            "robosearch.stage": "demoted",
                            "robosearch.demoted_eval_set_id": set_id,
                            "robosearch.demoted_report_sha256": report_sha,
                            "robosearch.demoted_verdict": verdict.effective,
                        },
                        training_exclusion_of_dir(s.loaded.directory),
                    )
                )
        for label, sha, fingerprint, tags, exclusion in jobs:
            try:
                status = self.deps.tagger(
                    self.profile, sha, fingerprint, tags, training_exclusion=exclusion
                )
            except Exception as exc:  # reported; never undoes the pointer
                status = f"failed ({type(exc).__name__})"
            self.notices.append(f"MLflow tag of the {label}: {status}")


def _priors(
    view: LedgerView, set_id: str, profile: RankingProfile, subjects: tuple[_Subject, ...]
) -> dict[str, Verdict]:
    out: dict[str, Verdict] = {}
    for s in subjects:
        verdict = view.verdict_of_record(set_id, profile, s.sha)
        if verdict is not None:
            out[s.sha] = verdict
    return out


def _served_outcomes(judged: _Judged) -> tuple[ServedOutcome, ...]:
    return tuple(
        ServedOutcome(v.role, v.version, v.model_sha256, v.effective, v.computed, v.from_record)
        for v in judged.served()
    )


def _conditions(judged: _Judged) -> tuple[tuple[str, bool, str], ...]:
    return tuple((c.id, c.passed, c.detail) for c in judged.decision.conditions)


def _describe(exc: BaseException) -> str:
    if isinstance(exc, PromotionError):
        return f"{type(exc).__name__}: {exc}"
    return f"the run failed with {type(exc).__name__} (see the log)"


# ----------------------------------------------------------------------------- replay
def _replay(
    paths: PromotionPaths, deps: GateDependencies, view: LedgerView, run_id: str
) -> PromoteOutcome:
    end = view.end_of_run(run_id)
    if end is None:
        return PromoteOutcome(
            "rejected",
            None,
            None,
            EXIT_REJECTED,
            run_id=run_id,
            reasons=("no completed run of this id is in the ledger",),
        )
    profile, set_id = end.profile, end.eval_set_id

    def failed(reason: str) -> PromoteOutcome:
        return PromoteOutcome(
            "replay", profile, set_id, 1, run_id=run_id, digest_match=False, reasons=(reason,)
        )

    try:
        run_dir = paths.run_dir(run_id)
        report = read_report(run_dir, end.report_sha256)
        inputs = cast("Mapping[str, Any]", report["inputs"])
        record = load_gate_set(paths, view, set_id)
        problems = verify_gate_set(record, deps.sources)
        if problems:
            return failed("gate set: " + "; ".join(problems))
        wanted = cast("Mapping[str, Any]", inputs["candidate"])
        candidate = load_candidate(paths, profile, str(wanted["version"]))
        if candidate.full.manifest.model_sha256 != wanted["model_sha256"]:
            return failed("the candidate differs from the one the run evaluated")
        subjects = [_Subject("candidate", candidate.full, candidate.masked)]
        z_plan: _ZPlan | None = None
        stored_nulls = cast("Mapping[str, Any]", report.get("settings", {})).get("null_models")
        if stored_nulls is not None:  # Z applies iff the stored settings hold null_models (D-3)
            stored = _stored_null_models(stored_nulls)
            z_plan = _ZPlan(verify_candidate_nulls(paths, candidate, null_spec_of(stored)), stored)
        for item in cast("list[Mapping[str, Any]]", inputs["served"]):
            loaded = load_model_version(paths.models / profile.value / str(item["version"]))
            if loaded.manifest.model_sha256 != item["model_sha256"]:
                return failed("a served model differs from the one the run evaluated")
            twin = load_masked_twin(paths.masked, profile, item["masked_model_sha256"], loaded)
            if (twin is None) != (item["masked_model_sha256"] is None):
                return failed("a masked twin of the run is no longer available")
            subjects.append(_Subject(cast("_Role", str(item["role"])), loaded, twin))
        blob = (run_dir / QRELS_SNAPSHOT).read_bytes()
        if hashlib.sha256(blob).hexdigest() != inputs["tier2_qrels_sha256"]:
            return failed("the recorded Tier 2 grades were altered")
        grades = _read_snapshot(blob)
        incumbent = cast("str | None", inputs["incumbent"])
        priors = cast("Mapping[str, Verdict]", report["prior_verdicts_of_record"])
        with tempfile.TemporaryDirectory(prefix="robosearch-replay-") as tmp:
            gate = _Gate(paths, deps)
            measured = gate.measure(
                profile,
                record,
                tuple(subjects),
                incumbent,
                out_dir=Path(tmp),
                vectors_dir=run_dir,
                recorded_grades=grades,
                z=z_plan,
            )
        judged = _decide(profile, tuple(subjects), incumbent, measured, priors, deps.config)
        digest = promotion_digest(_digest_sections(measured, judged))
    except Exception as exc:
        _log.warning("replay of %s failed", run_id, exc_info=True)
        return failed(_describe(exc))
    match = digest == report["quality_digest"] == end.quality_digest
    return PromoteOutcome(
        "replay",
        profile,
        set_id,
        0 if match else 1,
        run_id=run_id,
        look_no=cast("int | None", report["look_no"]),
        candidate_decision=judged.decision.decision,
        served=_served_outcomes(judged),
        action=judged.action,
        digest_match=match,
        reasons=judged.decision.reasons,
        notices=("read-only replay: nothing was written",),
        conditions=_conditions(judged),
    )


def _stored_null_models(raw: object) -> NullModelsConfig:
    """The ``null_models`` of a stored report's settings. It is a historical record, not a config
    to bound: the loader's lower bounds are not applied (a replay must reproduce what ran), but
    every field must be present and of its type."""
    if not isinstance(raw, dict):
        raise ValueError("the stored null_models settings are malformed")
    body = cast("dict[str, Any]", raw)
    ints = (
        "n_shuffled",
        "shuffled_seed_base",
        "n_random",
        "random_seed_base",
        "bootstrap_seed_prefix",
    )
    if any(type(body.get(k)) is not int for k in ints) or not isinstance(
        body.get("ci_lower_bound_gt"), int | float
    ):
        raise ValueError("the stored null_models settings are malformed")
    return NullModelsConfig.model_construct(**{k: body[k] for k in (*ints, "ci_lower_bound_gt")})


def _read_snapshot(blob: bytes) -> Grades:
    import json

    loaded = cast("Mapping[str, Any]", json.loads(blob.decode("utf-8")))
    return {(str(q), str(s)): int(g) for q, s, g in loaded["grades"]}


def _check_request(request: PromoteRequest, rrf_only: frozenset[RankingProfile]) -> None:
    if request.profile in rrf_only:
        raise PromotionUsageError(
            f"{request.profile.value} is served by RRF only (ADR-0019 D-2: default quality filter "
            "plus RRF) and takes no model: `promote run` (also --negative-control) is refused"
        )
    if not VERSION_PATTERN.match(request.candidate_version):
        raise PromotionUsageError("--candidate is not a model version name")
    if not _SET_ID.match(request.eval_set_id):
        raise PromotionUsageError("--eval-set is not an eval set id (16 hex characters)")
    if not 1 <= request.ab_share_bp <= 10_000:
        raise PromotionUsageError("--ab-share-bp must be in 1..10000")
    if request.negative_control and request.ab_share_bp != 10_000:
        raise PromotionUsageError("a negative control takes no A/B share")


def run_promotion(
    settings: Settings,
    request: PromoteRequest,
    *,
    dependencies: GateDependencies | None = None,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> PromoteOutcome:
    """``robosearch promote run`` (see the module docstring). Heavy with the real dependencies:
    run under the heavy lock. Raises :class:`PromotionUsageError` for bad arguments and for a
    profile in ``rrf_only`` (nothing is written); every other end is a :class:`PromoteOutcome`.
    ``rrf_only`` defaults to the ADR-0019 constant; the CLI never overrides it."""
    _check_request(request, rrf_only)
    deps = dependencies or default_dependencies(settings)
    paths = PromotionPaths.from_settings(settings)
    try:
        with promotion_lock(paths, timeout_sec=deps.config.lock_timeout_sec) as lock:
            return _PromoteRun(lock, request, paths, deps, rrf_only).execute()
    except PromotionBusyError as exc:
        return PromoteOutcome(
            "rejected",
            request.profile,
            request.eval_set_id,
            EXIT_REJECTED,
            reasons=(str(exc),),
        )


def replay_run(
    settings: Settings, run_id: str, *, dependencies: GateDependencies | None = None
) -> PromoteOutcome:
    """``robosearch promote replay --run-id``: read-only; it must reproduce the run's digest."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
        raise PromotionUsageError("--run-id is not a run id")
    deps = dependencies or default_dependencies(settings)
    paths = PromotionPaths.from_settings(settings)
    try:
        view = Ledger.of(paths).read()
    except LedgerUnreadableError as exc:
        return PromoteOutcome(
            "rejected", None, None, EXIT_REJECTED, run_id=run_id, reasons=(str(exc),)
        )
    return _replay(paths, deps, view, run_id)
