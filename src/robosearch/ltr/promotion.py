"""The promotion gate, the promoted pointer and what serving loads (ADR-0013; CLAUDE.md 3.2).

L5 facade. ``api/serving.py`` and the CLI import from here only; no HTTP route promotes, demotes,
shares or rolls back (D-12).

Serving (startup, then health at request time):

* :func:`resolve_serving` -> :class:`ServingResolution`: per profile the served (treatment) arm,
  the experiment with its control arm, or why RRF is served (``skip_code``);
* :func:`read_serving_status` -> :class:`ProfileStatus` per profile (D-14), and
  :meth:`ProfileStatus.warnings` for the startup log.

Commands (all take ``Settings``; everything lives under its data directory):

* :func:`init_pointers` (``promote init``), :func:`rollback`, :func:`set_share`;
* :func:`register_gate_set` (``eval gate-set register``);
* :func:`run_promotion` (``promote run``; heavy: heavy lock) and :func:`replay_run`;
* :func:`promotion_status` / :func:`status_lines` (``promote status``), :func:`looks_summary`.

Scope (ADR-0019 D-2): a profile in ``schemas.RRF_ONLY_PROFILES`` (``training_data_mining``) serves
RRF whatever the ship config and the pointer say (skip code ``rrf_only``, reason
:data:`RRF_ONLY_REASON`); ``run_promotion`` (also ``--negative-control``), ``set_share`` and every
``rollback`` but ``to_rrf`` refuse it with :class:`PromotionUsageError` before writing anything;
``init_pointers`` skips it with a notice; ``replay_run`` and ``promotion_status`` are unchanged.
Each of these functions takes ``rrf_only=`` (default: the constant); the CLI never overrides it.

Condition Z (ADR-0019 D-3): ``run_promotion`` needs a candidate with a verified null ensemble
(``models-candidates-null/``), evaluates 99 label-shuffled models and 99 random orderings on the
candidate's pools and requires the candidate to beat both families on Tier 1; the report holds a
``null_models`` section (inside ``quality_digest``) and a report-only ``diagnostics`` block.

Refusals of ``init`` / ``rollback`` / ``share`` / ``register`` raise
:class:`PromotionRefusedError`; bad arguments raise :class:`PromotionUsageError`; a ``promote
run`` always returns a :class:`PromoteOutcome` whose ``exit_code`` is that of D-14 (3 demoted,
4 rejected / incomplete / unverified served model, 0 otherwise).
"""

from __future__ import annotations

from robosearch.ltr._promotion.commands import (
    CommandOutcome,
    LookSummary,
    init_pointers,
    looks_summary,
    promotion_status,
    rollback,
    set_share,
    status_lines,
)
from robosearch.ltr._promotion.config import (
    PromotionConfig,
    load_promotion_config,
    promotion_config_sha256,
)
from robosearch.ltr._promotion.errors import (
    CandidateError,
    GateSetError,
    JudgingIncompleteError,
    LedgerUnreadableError,
    LedgerWriteError,
    PointerConflictError,
    PointerError,
    PromotionBusyError,
    PromotionConfigError,
    PromotionError,
    PromotionRefusedError,
    PromotionUsageError,
)
from robosearch.ltr._promotion.evaluator import (
    EvaluationRequest,
    GateEvaluator,
    GateRecords,
    HarnessGateEvaluator,
)
from robosearch.ltr._promotion.gate_sets import (
    GateSetRecord,
    GateSetRequest,
    GateSources,
    LakeGateSources,
    Tier1Info,
    register_gate_set,
    registered_gate_data,
)
from robosearch.ltr._promotion.judging import LocalStageBJudge, StageBJudge, StageBPair
from robosearch.ltr._promotion.ledger import Ledger, LedgerView
from robosearch.ltr._promotion.paths import PromotionPaths, masked_root_of
from robosearch.ltr._promotion.pointer import Pointer, PointerRead, read_pointer
from robosearch.ltr._promotion.resolve import (
    RRF_ONLY_REASON,
    ArmResolution,
    ArmStatus,
    DemotionStatus,
    ExperimentResolution,
    ExperimentStatus,
    LastGate,
    ProfileResolution,
    ProfileStatus,
    ServingResolution,
    ShipView,
    SkipCode,
    read_serving_status,
    resolve_profile,
    resolve_serving,
)
from robosearch.ltr._promotion.run import (
    EXIT_DEMOTED,
    EXIT_REJECTED,
    GateDependencies,
    ModelTagger,
    PromoteOutcome,
    PromoteRequest,
    ServedOutcome,
    default_dependencies,
    replay_run,
    run_promotion,
)
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

__all__ = [
    "EXIT_DEMOTED",
    "EXIT_REJECTED",
    "RRF_ONLY_REASON",
    "ArmResolution",
    "ArmStatus",
    "CandidateError",
    "CommandOutcome",
    "DemotionStatus",
    "EvaluationRequest",
    "ExperimentResolution",
    "ExperimentStatus",
    "GateDependencies",
    "GateEvaluator",
    "GateRecords",
    "GateSetError",
    "GateSetRecord",
    "GateSetRequest",
    "GateSources",
    "HarnessGateEvaluator",
    "JudgingIncompleteError",
    "LakeGateSources",
    "LastGate",
    "Ledger",
    "LedgerUnreadableError",
    "LedgerView",
    "LedgerWriteError",
    "LocalStageBJudge",
    "LookSummary",
    "ModelTagger",
    "Pointer",
    "PointerConflictError",
    "PointerError",
    "PointerRead",
    "ProfileResolution",
    "ProfileStatus",
    "PromoteOutcome",
    "PromoteRequest",
    "PromotionBusyError",
    "PromotionConfig",
    "PromotionConfigError",
    "PromotionError",
    "PromotionPaths",
    "PromotionRefusedError",
    "PromotionUsageError",
    "RankingProfile",
    "ServedOutcome",
    "ServingResolution",
    "Settings",
    "ShipView",
    "SkipCode",
    "StageBJudge",
    "StageBPair",
    "Tier1Info",
    "default_dependencies",
    "init_pointers",
    "load_promotion_config",
    "looks_summary",
    "masked_root_of",
    "promotion_config_sha256",
    "promotion_status",
    "read_pointer",
    "read_serving_status",
    "register_gate_set",
    "registered_gate_data",
    "replay_run",
    "resolve_profile",
    "resolve_serving",
    "rollback",
    "run_promotion",
    "set_share",
    "status_lines",
]
