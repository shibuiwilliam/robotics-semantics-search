"""``robosearch retrain``: a candidate from feedback logs plus Tier 1 (ADR-0008 D-4 to D-9,
ADR-0013 D-6, D-10.5; CLAUDE.md 3.2 step 6).

One call per ranking profile:

1. the incumbent (what the pointer serves) names the Tier 1 frames version to mix with: its
   lineage, for a bootstrap model the frames set with its dataset fingerprint, and for an RRF
   incumbent (a demoted profile included) the version behind the profile's model in the report of
   ``ship.evidence_run``;
2. the Tier 3 set is built from the feedback and search logs up to the cutoff, leaving out every
   registered gate set (corpora and episodes) and, through the simulator's session journals, the
   seed episode of every simulated query. Without ``real_traffic`` every impression of the build
   that has at least one event must belong to a given session run (an unlisted simulated query
   would leak its seed episode); an unlisted impression without any event is left out and counted
   (``impressions_unknown_session``). A fitted ``eta`` must come from one of the given runs. The
   exclusion counters of the lineage and the report include what the log readers removed before
   the builder saw it (after the cutoff, duplicates): those four are counted over the WHOLE
   feedback log, all profiles;
3. ``alpha`` is chosen on Tier 1 VAL; the masked twin is trained from the same mixed set;
4. the candidate is exported ONLY to the candidate roots, with ``lineage.json`` published
   atomically with it, and logged to MLflow with ``robosearch.stage=candidate``. Nothing under
   ``models/`` is written: serving cannot see it. ``promote run`` is the only way in;
5. with ``negative_control`` a second candidate is trained from the same mixed set with the labels
   shuffled within each query (seeded): the degraded model the gate must refuse;
6. (ADR-0019 D-3) unless ``no_null_ensemble`` (development only) the label-shuffled null models
   of the candidate (sizes and seeds of the promotion config's ``null_models``, committed: 99) are
   trained on its mixed set and published under
   ``models-candidates-null/<profile>/<version>/`` from inside the candidate's own atomic export,
   so the candidate is never visible without them; its lineage names ``nulls.json`` by hash. The
   negative control gets none.

ADR-0019 scope and options (all keyword arguments, defaults keep the old behaviour):

* a profile in ``rrf_only_profiles`` (default ``schemas.RRF_ONLY_PROFILES``) is refused at once
  with :class:`PromotionUsageError`; nothing is read or written (D-2);
* ``trainer_config_path``: a scratch trainer config (development only). Its
  ``feature_exclusions`` reach the full model, the masked twin, the null models and the
  lineage's ``training_exclusion`` (D-7). ``promote run`` rejects, before ``look_start`` (no
  look used), a candidate or a negative control unless BOTH the trainer config hash its lineage
  records (``config_sha256s["ltr/trainer.yaml"]``) equals the hash of the committed
  ``configs/ltr/trainer.yaml`` AND its ``training_exclusion`` equals that file's exclusion for
  the profile. A candidate trained from a scratch config that differs from the committed file in
  ANY hashed field (not only the exclusion) can therefore never be looked at;
* ``RetrainRequest.frames_version`` (+ ``frames_corpus``): the Tier 1 frames to mix with instead
  of the incumbent's; a missing or ambiguous version is refused (D-8);
* ``RetrainRequest.exclude_description_queries``: leave the ``description``-kind Tier 1 queries
  out (the D-6 comparison, and the final candidate when D-6 decided 'no augmentation', D-056);
  ``RetrainRequest.only_sessions``: keep only impressions of the given session
  runs and count every other impression as excluded, with or without events (D-8).

Training loads no model weights but is a large job on real corpora: run under the heavy lock.

``verify-features`` (D-10 item 1) replays the features of the rows a candidate trained on from
feedback against the documents of the training index and the persisted query vectors
(``_labels/tier3_parity.py``). Stop the server first (the index has a single writer)::

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run python scripts/heavy_lock.py -- \\
        uv run --no-sync python -m robosearch.ltr.retrain verify-features \\
        --profile <profile> --candidate <version> --index-name <name> [--json]

``--index-name`` is required and must hold the candidate's training corpus; ``bench-medium`` is
refused (exit 2) while gate G3 is open (ADR-0019 D-1: the original index is frozen and opening it
takes its writer lock), name its clone ``bench-medium-i2`` instead
(``tier3_parity.FROZEN_INDEX_NAMES``).

It writes ``reports/p4-retrain/<version>/feature_parity.json``. Exit codes: 0 every training row
reproduced within 1e-6; 1 a deviation, a missing row or document, nothing checked, or any other
failure; 2 usage (including a frozen index name).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from robosearch.ltr._eval.config import repo_root
from robosearch.ltr._eval.data import resolve_settings
from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._export.lineage import LINEAGE_FILE, Lineage, read_lineage
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._labels.tier3_config import Tier3Config
from robosearch.ltr._labels.tier3_config import config_sha256 as tier3_config_sha256
from robosearch.ltr._labels.tier3_dataset import (
    Propensity,
    Tier3Build,
    Tier3Inputs,
    build_tier3_set,
)
from robosearch.ltr._labels.tier3_mixing import AlphaSelection, select_alpha
from robosearch.ltr._labels.tier3_parity import (
    PARITY_REPORT_FILE,
    IndexOpener,
    ParityReport,
    TrainingIndex,
    frozen_index_refusal,
    verify_training_features,
    write_parity_report,
)
from robosearch.ltr._nulls import (
    NullEnsemble,
    build_null_ensemble,
    null_root_of,
    publish_null_ensemble,
    shuffle_labels_within_query,
)
from robosearch.ltr._promotion.artifacts import dtw_config_sha256
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionRefusedError, PromotionUsageError
from robosearch.ltr._promotion.gate_sets import registered_gate_data
from robosearch.ltr._promotion.nullz import null_spec_of
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.resolve import resolve_profile
from robosearch.ltr.exporter import export_model_dir, load_manifest
from robosearch.ltr.ship import ShipConfig, load_ship_config
from robosearch.ltr.trainer import (
    TrainedModel,
    TrainerConfig,
    TrainerConfigError,
    TrainingSet,
    config_sha256,
    load_trainer_config,
    log_run,
    train_profile,
)
from robosearch.schemas import RRF_ONLY_PROFILES, RankingProfile
from robosearch.settings import Settings

__all__ = [
    "GAIN_NOTE",
    "CandidateRef",
    "IndexOpener",
    "ParityReport",
    "RetrainRequest",
    "RetrainResult",
    "Tier1Source",
    "TrainingIndex",
    "main",
    "retrain",
    "shuffle_labels_within_query",
    "tier1_source",
    "verify_training_features",
]

RETRAIN_SCHEMA: Final[str] = "robosearch-ltr-retrain-v1"
RETRAIN_REPORTS: Final[str] = "p4-retrain"
GAIN_NOTE: Final[str] = (
    "label_gain of the trainer applies to Tier 1 and Tier 3 rows alike: with [0, 1, 3, 15, 63] one "
    "export (grade 4, gain 63) weighs far more in a pair than one play (grade 1, gain 1); this "
    "follows the grade map of the specification (ADR-0008 D-8)"
)


@dataclass(frozen=True, slots=True)
class RetrainRequest:
    """``cutoff``: events and impressions after it are ignored (default: now). ``session_dirs``:
    the run directories of EVERY simulator run whose queries are in the logs. ``real_traffic``:
    allow impressions that belong to no session. ``eta_report``: the fitted ``eta`` (absent: the
    default, recorded as ``assumed``); its session manifest must be that of one of
    ``session_dirs``."""

    profile: RankingProfile
    cutoff: datetime | None = None
    training_corpus: str | None = None  # default: the corpus of the Tier 1 frames
    session_dirs: tuple[Path, ...] = ()
    real_traffic: bool = False
    eta_report: Path | None = None
    negative_control: bool = False
    # ADR-0019 D-8
    exclude_description_queries: bool = False  # development: no ``description`` Tier 1 queries
    frames_version: str | None = None  # explicit Tier 1 frames version (default: the incumbent's)
    frames_corpus: str | None = None  # its corpus when several corpora hold ``frames_version``
    only_sessions: bool = False  # keep only impressions of ``session_dirs``; count all others


@dataclass(frozen=True, slots=True)
class Tier1Source:
    """The frames version the Tier 1 part comes from and why it is that one.

    ``manifest_sha256``: the frames manifest the incumbent's lineage pins (``None``: found by
    dataset fingerprint).
    """

    corpus: str
    version: str
    incumbent: str  # "model <version>" or "rrf"
    reason: str
    manifest_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class CandidateRef:
    version: str
    model_sha256: str
    masked_version: str | None
    masked_model_sha256: str | None
    dataset_fingerprint: str
    mlflow: tuple[str, ...]  # run ids, or why a run could not be logged
    null_ensemble_sha256: str | None = None  # sha256 of nulls.json (ADR-0019 D-3)


@dataclass(frozen=True, slots=True, eq=False)
class RetrainResult:
    status: str  # "ok" | "insufficient_feedback"
    profile: RankingProfile
    candidate: CandidateRef | None
    negative_control: CandidateRef | None
    report: Mapping[str, Any]
    report_path: Path

    def lines(self) -> tuple[str, ...]:
        """Human-readable summary (no absolute path)."""
        out = [f"retrain {self.profile.value}: {self.status}"]
        tier3 = cast("Mapping[str, Any]", self.report["tier3"])
        out.append(
            f"usable Tier 3 queries: {tier3['n_queries']} (minimum {tier3['min_queries']}); "
            f"eta {tier3['eta']} ({tier3['eta_source']})"
        )
        for label, ref in (
            ("candidate", self.candidate),
            ("negative control", self.negative_control),
        ):
            if ref is not None:
                out.append(f"{label}: {ref.version} (masked: {ref.masked_version or 'none'})")
        if self.candidate is not None:
            out.append(f"alpha {self.report['alpha']}")
            nulls = self.report.get("null_ensemble")
            out.append(
                "null ensemble: none (development)"
                if nulls is None
                else f"null ensemble: {nulls['n_shuffled']} shuffled models, sha256 "
                f"{str(nulls['sha256'])[:12]}"
            )
        out.append(GAIN_NOTE)
        return tuple(out)


# ------------------------------------------------------------------------------ Tier 1 source
def _frames_manifests(settings: Settings) -> list[tuple[str, str, dict[str, Any]]]:
    root = settings.labels_dir / "frames"
    out: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted(root.glob("*/*/manifest.json")):
        try:
            manifest = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        out.append((path.parent.parent.name, path.parent.name, manifest))
    return out


def _frames_with_fingerprint(
    settings: Settings, profile: RankingProfile, fingerprint: str, preferred: str | None
) -> tuple[str, str]:
    hits: list[tuple[str, str]] = []
    for corpus, version, manifest in _frames_manifests(settings):
        profiles = cast("Mapping[str, Any]", manifest.get("profiles") or {})
        entry = cast("Mapping[str, Any]", profiles.get(profile.value) or {})
        if entry.get("dataset_fingerprint") == fingerprint:
            hits.append((corpus, version))
    if not hits:
        raise PromotionRefusedError(
            f"{profile.value}: no Tier 1 frames version has the model's dataset fingerprint "
            f"{fingerprint[:12]}"
        )
    return next((h for h in hits if h[1] == preferred), hits[-1])


def _evidence_info(
    settings: Settings, ship: ShipConfig, profile: RankingProfile
) -> Mapping[str, Any]:
    path = Path(settings.reports_dir) / "p3-eval" / ship.evidence_run / "report.json"
    try:
        report = cast("Mapping[str, Any]", json.loads(path.read_text(encoding="utf-8")))
        info = cast("Mapping[str, Any]", report["inputs"]["models"][profile.value])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PromotionRefusedError(
            f"the report of the evidence run {ship.evidence_run} cannot be read "
            f"({type(exc).__name__})"
        ) from None
    return info


def _leak_frames(info: Mapping[str, Any]) -> str | None:
    check = cast("Mapping[str, Any]", info.get("leak_check") or {})
    frames = check.get("frames")
    return frames if isinstance(frames, str) else None


def tier1_source(
    settings: Settings,
    profile: RankingProfile,
    ship: ShipConfig,
    *,
    rrf_only: frozenset[RankingProfile] = RRF_ONLY_PROFILES,
) -> Tier1Source:
    """The Tier 1 frames version of the incumbent (ADR-0008 D-8); refuses an invalid pointer.
    ``rrf_only`` is the scope the incumbent is resolved with (``retrain`` passes its caller's
    ``rrf_only_profiles``; default the ADR-0019 constant)."""
    paths = PromotionPaths.from_settings(settings)
    resolved = resolve_profile(paths.models, profile, ship=ship, rrf_only=rrf_only)
    if resolved.pointer_status == "invalid":
        raise PromotionRefusedError(
            f"{profile.value}: the promoted pointer is invalid: {resolved.served.reason}"
        )
    arm = resolved.served
    if arm.model is None and resolved.experiment is not None:
        arm = resolved.experiment.control
    if arm.model is not None and arm.version is not None:
        directory = paths.models / profile.value / arm.version
        lineage = read_lineage(directory)
        who = f"model {arm.version}"
        if lineage is not None:
            return Tier1Source(
                lineage.tier1.frames_corpus,
                lineage.tier1.frames_version,
                who,
                "the Tier 1 frames recorded in the incumbent's lineage",
                lineage.tier1.frames_manifest_sha256,
            )
        if arm.evidence is None or arm.evidence.kind != "adr-0012-evidence":
            raise PromotionRefusedError(
                f"{profile.value}: the incumbent has no lineage and is not a bootstrap model"
            )
        manifest = load_manifest(directory)
        corpus, version = _frames_with_fingerprint(
            settings,
            profile,
            manifest.dataset_fingerprint,
            _leak_frames(_evidence_info(settings, ship, profile)),
        )
        return Tier1Source(
            corpus, version, who, "the frames set with the bootstrap model's dataset fingerprint"
        )
    info = _evidence_info(settings, ship, profile)
    fingerprint = info.get("dataset_fingerprint")
    if not isinstance(fingerprint, str):
        raise PromotionRefusedError(
            f"{profile.value}: the evidence report names no model dataset for this profile"
        )
    corpus, version = _frames_with_fingerprint(settings, profile, fingerprint, _leak_frames(info))
    return Tier1Source(
        corpus,
        version,
        "rrf",
        f"the frames behind the profile's model in the report of {ship.evidence_run}",
    )


# ------------------------------------------------------------------------------- inputs
@dataclass(frozen=True, slots=True, eq=False)
class _Logs:
    inputs: Tier3Inputs
    stats: Mapping[str, int]
    session_sha256s: tuple[str, ...]
    removed: Mapping[str, int]  # left out before the builder: added to its exclusion counters


def _load_logs(
    settings: Settings,
    request: RetrainRequest,
    cutoff: datetime,
    training_corpus: str,
) -> _Logs:
    from robosearch.ltr.feature_logger import iter_training_frames, read_query_log
    from robosearch.ltr.feedback_log import FeedbackReadStats, read_events, read_impressions
    from robosearch.ltr.simulation import load_seed_episode_ids, load_session_manifest

    seeds: dict[str, str] = {}
    shas: list[str] = []
    if request.session_dirs:
        seeds = load_seed_episode_ids(list(request.session_dirs))
        for directory in request.session_dirs:
            shas.append(load_session_manifest(directory).sha256)
    imp_stats, ev_stats = FeedbackReadStats(), FeedbackReadStats()
    root = settings.feedback_logs_dir
    impressions = read_impressions(root, cutoff=cutoff, stats=imp_stats)
    events = read_events(root, cutoff=cutoff, stats=ev_stats)
    mine = [
        r
        for r in impressions
        if r.ranking_profile is request.profile and r.corpus_name == training_corpus
    ]
    unknown: set[str] = set()
    if not request.real_traffic:
        unknown = {r.query_id for r in mine if r.query_id not in seeds}
        answered = sorted(unknown & {e.query_id for e in events})
        if answered and not request.only_sessions:
            raise PromotionRefusedError(
                f"{len(answered)} impression(s) with feedback belong to none of the given session "
                f"runs (e.g. {answered[0]}): pass every session run directory, or "
                "real_traffic=True if they are not simulated"
            )
        # without an event every item has grade 0 (the builder would drop the query): left out
        # here, so that a query of unknown seed never reaches the builder. With only_sessions the
        # impressions WITH events are left out too; their events then count as
        # ``events_without_impression`` in the builder's exclusions
        impressions = [r for r in impressions if r.query_id not in unknown]
    wanted = {r.query_id for r in impressions if r.ranking_profile is request.profile}
    records = read_query_log(settings.search_logs_dir, query_ids=wanted) if wanted else []
    frames = (
        list(iter_training_frames(settings.search_logs_dir, query_ids=wanted)) if wanted else []
    )
    return _Logs(
        Tier3Inputs(
            impressions=impressions,
            events=events,
            queries=records,
            frames=frames,
            seed_episode_ids=seeds,
        ),
        {
            "impression_rows": imp_stats.rows,
            "impression_duplicates": imp_stats.duplicates,
            "impression_rows_after_cutoff": imp_stats.after_cutoff,
            "event_rows": ev_stats.rows,
            "event_duplicates": ev_stats.duplicates,
            "events_after_cutoff": ev_stats.after_cutoff,
        },
        tuple(sorted(set(shas))),
        {
            "impressions_after_cutoff": imp_stats.after_cutoff,
            "impressions_duplicate": imp_stats.duplicates,
            "events_after_cutoff": ev_stats.after_cutoff,
            "events_duplicate": ev_stats.duplicates,
            "impressions_unknown_session": len(unknown),
        },
    )


def _exclusions_of(build: Tier3Build, removed: Mapping[str, int]) -> dict[str, int]:
    """The builder's exclusion counters plus what was removed before it saw the logs."""
    out = build.exclusions.to_json()
    for name, count in removed.items():
        out[name] = out.get(name, 0) + count
    return out


def _propensity(
    path: Path | None, training_corpus: str, session_sha256s: Collection[str]
) -> tuple[Propensity | None, str | None]:
    if path is None:
        return None, None
    from robosearch.ltr.simulation import propensity_from_eta_report, read_eta_report

    report = read_eta_report(path)
    if report.corpus != training_corpus:
        raise PromotionRefusedError(
            f"the eta report was fitted on corpus {report.corpus!r}, not {training_corpus!r}"
        )
    if report.manifest_sha256 not in session_sha256s:
        raise PromotionRefusedError(
            "the eta report belongs to none of the given session runs (its session manifest "
            "sha256 is none of theirs): pass the run it was fitted on, or refit it with "
            "`python -m robosearch.ltr.simulation fit-eta --run-id <id>` after the run's last "
            "session"
        )
    return propensity_from_eta_report(path), report.sha256


# ------------------------------------------------------------------------------- training
def _episodes_of(ts: TrainingSet) -> set[str]:
    mask = ts.split_mask("train") | ts.split_mask("val")
    out = {str(e) for e in ts.episode_ids[mask].tolist()}
    if ts.seed_episode_ids is not None:
        out |= {str(e) for e in ts.seed_episode_ids[mask].tolist() if e}
    return out


@dataclass(frozen=True, slots=True, eq=False)
class _Context:
    """What both exports (candidate and negative control) share."""

    settings: Settings
    paths: PromotionPaths
    profile: RankingProfile
    trainer: TrainerConfig
    lineage_fields: Mapping[str, Any]
    created_at: datetime
    log_mlflow: bool
    null_root: Path


def _publish_nulls(
    ctx: _Context, ensemble: NullEnsemble, manifest: Any, published: list[Path]
) -> str:
    """Publish the ensemble under the candidate's version (called from inside its export, before
    the candidate becomes visible); removes what it wrote when it fails."""
    target = ctx.null_root / ctx.profile.value / manifest.version
    try:
        sha = publish_null_ensemble(
            ensemble,
            root=ctx.null_root,
            candidate_version=manifest.version,
            candidate_model_sha256=manifest.model_sha256,
            candidate_dataset_fingerprint=manifest.dataset_fingerprint,
            created_at=ctx.created_at,
        )
    except FileExistsError:
        raise  # not ours: never remove it
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    published.append(target)
    return sha


def _export(
    ctx: _Context,
    full: TrainedModel,
    masked: TrainedModel | None,
    training_set: TrainingSet,
    shuffle_seed: int | None,
    ensemble: NullEnsemble | None = None,
) -> CandidateRef:
    """Export the twin first, then the full model (a visible candidate always has its twin).

    With an ``ensemble`` it is published from inside the full model's export (one atomic rename
    later the candidate is visible); if the export fails afterwards the ensemble is removed.
    """
    masked_sha = (
        None if masked is None else hashlib.sha256(masked.model_text().encode("utf-8")).hexdigest()
    )
    control = None if shuffle_seed is None else {"shuffle_seed": shuffle_seed}
    published: list[Path] = []
    nulls_sha: list[str] = []

    def lineage_for(variant: str, twin: str | None) -> Any:
        def files(manifest: Any) -> dict[str, bytes]:
            extra: dict[str, Any] = {}
            if variant == "full" and ensemble is not None:
                sha = _publish_nulls(ctx, ensemble, manifest, published)
                nulls_sha.append(sha)
                extra["null_ensemble_sha256"] = sha
            lineage = Lineage.sealed(
                {
                    **ctx.lineage_fields,
                    **extra,
                    "profile": ctx.profile.value,
                    "variant": variant,
                    "model_sha256": manifest.model_sha256,
                    "masked_model_sha256": twin,
                    "dataset_fingerprint": manifest.dataset_fingerprint,
                    "negative_control": control,
                }
            )
            return {LINEAGE_FILE: lineage.to_json().encode("utf-8")}

        return files

    masked_version: str | None = None
    if masked is not None:
        masked_version = export_model_dir(
            masked,
            root=ctx.paths.candidates_masked,
            created_at=ctx.created_at,
            extra_files=lineage_for("masked", None),
        ).version
    try:
        manifest = export_model_dir(
            full,
            root=ctx.paths.candidates,
            created_at=ctx.created_at,
            extra_files=lineage_for("full", masked_sha),
        )
    except BaseException:
        for directory in published:
            shutil.rmtree(directory, ignore_errors=True)
        raise
    runs: list[str] = []
    if ctx.log_mlflow:
        uri = ctx.trainer.mlflow.tracking_uri or ctx.settings.mlflow_dir.as_uri()
        for variant, model in (("full", full), ("masked", masked)):
            if model is None:
                continue
            sha = hashlib.sha256(model.model_text().encode("utf-8")).hexdigest()
            tags = {
                "robosearch.stage": "candidate",
                "robosearch.model_sha256": sha,
                "robosearch.variant": variant,
            }
            if shuffle_seed is not None:
                tags["robosearch.negative_control"] = "true"
            try:
                runs.append(
                    log_run(
                        model,
                        training_set,
                        tracking_uri=uri,
                        run_name=f"{ctx.profile.value}-candidate-{variant}",
                        extra_tags=tags,
                    )
                )
            except Exception as exc:  # the candidate exists; the gate does not need the run
                runs.append(f"{variant}: MLflow logging failed ({type(exc).__name__})")
    return CandidateRef(
        manifest.version,
        manifest.model_sha256,
        masked_version,
        masked_sha,
        manifest.dataset_fingerprint,
        tuple(runs),
        nulls_sha[0] if nulls_sha else None,
    )


def _train_pair(
    ts: TrainingSet, profile: RankingProfile, cfg: TrainerConfig, full: TrainedModel | None = None
) -> tuple[TrainedModel, TrainedModel | None]:
    mask = tuple(sorted(ablation_feature_mask(profile)))
    model = full if full is not None else train_profile(ts, profile, cfg)
    twin = train_profile(ts, profile, cfg, feature_mask=mask) if mask else None
    return model, twin


def _config_hashes(
    trainer: TrainerConfig, tier3: Tier3Config, tier1_config_sha256: str
) -> dict[str, str]:
    root = repo_root() / "configs"
    out = {
        "ltr/trainer.yaml": config_sha256(trainer),
        "ltr/tier3.yaml": tier3_config_sha256(tier3),
        "ltr/labels.yaml": tier1_config_sha256,
        "search/dtw.yaml": dtw_config_sha256(),
    }
    for name in ("search/profiles.yaml", "ltr/video_legs.yaml"):
        out[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return out


def _write_report(settings: Settings, name: str, report: Mapping[str, Any]) -> Path:
    path = Path(settings.reports_dir) / RETRAIN_REPORTS / name / "report.json"
    atomic_write_bytes(path, (canonical_json(dict(report), indent=1) + "\n").encode("utf-8"))
    return path


_FRAMES_NAME: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _explicit_source(settings: Settings, request: RetrainRequest) -> Tier1Source:
    """The Tier 1 frames of ``request.frames_version`` (ADR-0019 D-8); refused when it does not
    exist or several corpora hold it and none is named."""
    version = request.frames_version
    assert version is not None
    if not _FRAMES_NAME.match(version):
        raise PromotionRefusedError("the frames version is not a valid directory name")
    root = settings.labels_dir / "frames"
    holders = sorted(p.parent.parent.name for p in root.glob(f"*/{version}/manifest.json"))
    corpus = request.frames_corpus
    if corpus is not None:
        if corpus not in holders:
            raise PromotionRefusedError(f"no frames version {version} under the corpus {corpus}")
    elif not holders:
        raise PromotionRefusedError(f"the frames version {version} does not exist")
    elif len(holders) > 1:
        raise PromotionRefusedError(
            f"the frames version {version} exists under several corpora ({', '.join(holders)}): "
            "name the corpus (frames_corpus)"
        )
    else:
        corpus = holders[0]
    return Tier1Source(
        corpus, version, "explicit", "the frames version was given explicitly (ADR-0019 D-8)"
    )


def _without_description(tier1: TrainingSet, qrels: Any) -> tuple[TrainingSet, dict[str, int]]:
    """``tier1`` without its ``description``-kind queries and the number left out per split."""
    counts = {"train": 0, "val": 0, "test": 0}
    drop: set[str] = set()
    for query_id, splits in tier1.by_query(tier1.splits).items():
        try:
            query = qrels.query(query_id)
        except KeyError:
            raise PromotionRefusedError(
                f"Tier 1 query {query_id} of the frames is not in their qrels"
            ) from None
        if query.kind == "description":
            drop.add(query_id)
            counts[str(splits[0])] += 1
    if not drop:
        return tier1, counts
    keep = ~np.isin(tier1.query_ids, sorted(drop))
    return tier1.select(keep), counts


def _scratch_trainer(path: Path) -> TrainerConfig:
    try:
        return load_trainer_config(path)
    except TrainerConfigError as exc:
        reason = "it cannot be read" if isinstance(exc.__cause__, OSError) else str(exc)
        raise PromotionUsageError(f"the scratch trainer config cannot be used: {reason}") from None


def _trainer_section(trainer: TrainerConfig, scratch: bool) -> dict[str, Any]:
    """The report's note on which trainer config was used and whether it is the committed one."""
    matches: bool | None = None
    if scratch:
        try:
            matches = config_sha256(load_trainer_config()) == config_sha256(trainer)
        except TrainerConfigError:
            matches = None
    return {"sha256": config_sha256(trainer), "scratch": scratch, "matches_committed": matches}


def retrain(
    settings: Settings,
    request: RetrainRequest,
    *,
    trainer_config: TrainerConfig | None = None,
    tier3_config: Tier3Config | None = None,
    ship: ShipConfig | None = None,
    promotion_config: PromotionConfig | None = None,
    log_mlflow: bool = True,
    now: datetime | None = None,
    no_null_ensemble: bool = False,
    trainer_config_path: Path | None = None,
    rrf_only_profiles: Collection[RankingProfile] = RRF_ONLY_PROFILES,
) -> RetrainResult:
    """Train and export a candidate of ``request.profile`` (module docstring).

    The configs default to the committed ones; overrides exist for tests.
    ``no_null_ensemble`` (development only) skips the null ensemble of ADR-0019 D-3: the gate
    rejects such a candidate. The ensemble is built with ``null_spec_of(<promotion
    config>.null_models)``, the spec the gate verifies it against. ``trainer_config_path``
    (development only) reads the trainer config from a scratch file instead of the committed one;
    it excludes ``trainer_config``. The gate accepts the candidate (and its negative control) only
    if its lineage's trainer config hash AND its training exclusion equal those of the committed
    ``trainer.yaml`` (checked before ``look_start``); the report's ``trainer_config`` section
    records whether a scratch config matched the committed one.
    ``rrf_only_profiles`` defaults to ``schemas.RRF_ONLY_PROFILES``: a profile in it is refused
    before anything is read or written. Raises :class:`PromotionUsageError` for bad arguments and
    :class:`PromotionRefusedError` when the inputs do not allow a sound build; an unreadable
    ledger or gate-set record raises too (a gate set must never be trained on by omission).
    """
    from robosearch.ltr._collect.frames import load_frames
    from robosearch.ltr._eval.data import load_tier1_dir
    from robosearch.ltr._labels.tier3_config import load_tier3_config

    if request.profile in rrf_only_profiles:  # ADR-0019 D-2: first, so that nothing is written
        raise PromotionUsageError(
            f"{request.profile.value} is served by the default quality filter plus RRF "
            "(ADR-0019 D-2); no model is trained for it"
        )
    if trainer_config is not None and trainer_config_path is not None:
        raise PromotionUsageError(
            "pass either a trainer config object or a scratch trainer config path, not both"
        )
    if request.only_sessions and request.real_traffic:
        raise PromotionUsageError("only_sessions and real_traffic exclude each other")
    if request.only_sessions and not request.session_dirs:
        raise PromotionUsageError("only_sessions needs the session run directories (session_dirs)")
    if request.frames_corpus is not None and request.frames_version is None:
        raise PromotionUsageError("frames_corpus needs frames_version")
    if not request.session_dirs and not request.real_traffic:
        raise PromotionUsageError(
            "pass the simulator session run directories (session_dirs), or real_traffic=True"
        )
    moment = now or datetime.now(UTC)
    cutoff = request.cutoff or moment
    if cutoff.utcoffset() is None:
        raise PromotionUsageError("the cutoff must be timezone-aware")
    profile = request.profile
    scratch = trainer_config_path is not None
    trainer = (
        _scratch_trainer(trainer_config_path)
        if trainer_config_path is not None
        else trainer_config or load_trainer_config()
    )
    exclusion = trainer.exclusion_for(profile)
    tier3 = tier3_config or load_tier3_config()
    ship_cfg = ship or load_ship_config()
    gate_cfg = promotion_config or load_promotion_config()
    paths = PromotionPaths.from_settings(settings)
    gate_corpora, gate_episodes = registered_gate_data(paths)

    source = (
        _explicit_source(settings, request)
        if request.frames_version is not None
        else tier1_source(settings, profile, ship_cfg, rrf_only=frozenset(rrf_only_profiles))
    )
    frames_dir = settings.labels_dir / "frames" / source.corpus / source.version
    sets, frames_manifest = load_frames(frames_dir)
    frames_sha = hashlib.sha256((frames_dir / "manifest.json").read_bytes()).hexdigest()
    if source.manifest_sha256 not in (None, frames_sha):
        raise PromotionRefusedError(
            f"the frames version {source.version} differs from the one in the incumbent's lineage"
        )
    tier1 = sets.get(profile)
    if tier1 is None:
        raise PromotionRefusedError(f"{profile.value}: the frames version holds no set for it")
    qrels_info = cast("Mapping[str, Any]", frames_manifest["qrels"])
    qrels_dir = load_tier1_dir(
        settings.labels_dir / "tier1", source.corpus, str(qrels_info["version"])
    )
    if qrels_dir.manifest_sha256 != qrels_info["manifest_sha256"]:
        raise PromotionRefusedError("the Tier 1 qrels behind the frames changed")
    left_out: dict[str, int] | None = None
    if request.exclude_description_queries:
        tier1, left_out = _without_description(tier1, qrels_dir.qrels)
    training_corpus = request.training_corpus or source.corpus
    if training_corpus in gate_corpora or source.corpus in gate_corpora:
        raise PromotionRefusedError("a registered gate corpus can never be trained on")
    tier1_episodes = _episodes_of(tier1)
    if tier1_episodes & gate_episodes:
        raise PromotionRefusedError("the Tier 1 frames hold episodes of a registered gate set")

    logs = _load_logs(settings, request, cutoff, training_corpus)
    propensity, eta_sha = _propensity(request.eta_report, training_corpus, logs.session_sha256s)
    build: Tier3Build = build_tier3_set(
        logs.inputs,
        profile,
        tier3,
        training_corpus=training_corpus,
        cutoff=cutoff,
        label_gain=trainer.label_gain,
        propensity=propensity,
        gate_corpora=gate_corpora,
        gate_episode_ids=gate_episodes,
    )
    exclusions = _exclusions_of(build, logs.removed)
    stamp = moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    report: dict[str, Any] = {
        "schema": RETRAIN_SCHEMA,
        "profile": profile.value,
        "status": build.status,
        "created_at": moment.astimezone(UTC).isoformat(timespec="seconds"),
        "tier1": {
            "corpus": source.corpus,
            "frames_version": source.version,
            "incumbent": source.incumbent,
            "why": source.reason,
            "qrels_version": qrels_dir.version,
            "description_queries_left_out": left_out,
        },
        "only_sessions": request.only_sessions,
        "trainer_config": _trainer_section(trainer, scratch),
        "training_exclusion": list(exclusion),
        "tier3": {**build.to_json(), "exclusions": exclusions},
        "log_stats": dict(logs.stats),
        "gate_sets_excluded": {
            "corpora": sorted(gate_corpora),
            "n_episodes": len(gate_episodes),
        },
        "eta_report_sha256": eta_sha,
        "session_manifest_sha256s": list(logs.session_sha256s),
        "label_gain_note": GAIN_NOTE,
    }
    if build.status != "ok":
        path = _write_report(settings, f"{profile.value}-{stamp}", report)
        return RetrainResult(build.status, profile, None, None, report, path)

    selection: AlphaSelection = select_alpha(tier1, build, profile, trainer, tier3)
    mixed = selection.mixed.training_set
    full, twin = _train_pair(mixed, profile, trainer, selection.model)
    # the ensemble is trained before anything is exported: a failure leaves no candidate at all
    ensemble = (
        None
        if no_null_ensemble
        else build_null_ensemble(
            mixed,
            profile,
            trainer,
            alpha=selection.alpha,
            spec=null_spec_of(gate_cfg.null_models),  # the sizes the gate verifies against
        )
    )
    keep = tier1.split_mask("train") | tier1.split_mask("val")
    tier1_queries = {str(q) for q in tier1.query_ids[keep].tolist()}
    hashes = set(build.query_hashes)
    for query_id in sorted(tier1_queries):
        try:
            query = qrels_dir.qrels.query(query_id)
        except KeyError:
            raise PromotionRefusedError(
                f"Tier 1 query {query_id} of the frames is not in their qrels"
            ) from None
        if query.query_hash is not None:
            hashes.add(query.query_hash)
    lineage_fields: dict[str, Any] = {
        "training_corpora": sorted({source.corpus, training_corpus}),
        "episode_ids": sorted(_episodes_of(mixed) | set(build.episode_ids)),
        "query_hashes": sorted(hashes),
        "tier1": {
            "frames_corpus": source.corpus,
            "frames_version": source.version,
            "frames_manifest_sha256": frames_sha,
            "qrels_version": qrels_dir.version,
            "qrels_manifest_sha256": qrels_dir.manifest_sha256,
            "n_train_queries": selection.mixed.n1,
            "n_val_queries": tier1.n_queries("val"),
        },
        "tier3": {
            "cutoff": cutoff.astimezone(UTC).isoformat(),
            "training_corpus": training_corpus,
            "n_queries": build.n_queries,
            "n_rows": build.n_rows,
            "grade_counts": {str(g): c for g, c in sorted(build.grade_counts.items())},
            "exclusions": exclusions,
            "eta": build.propensity.eta,
            "eta_source": build.propensity.source,
            "scheme": build.scheme,
            "floor": build.floor,
            "alpha": selection.alpha,
            "val_scores": {str(a): v for a, v in selection.val_scores.items()},
            "val_metric": selection.metric,
            "label_gain": list(build.label_gain),
            "eta_report_sha256": eta_sha,
            "session_manifest_sha256s": list(logs.session_sha256s),
            "training_rows": {
                "segment_ids": {q: list(s) for q, s in sorted(build.row_segment_ids.items())},
                "features_sha256": build.rows_sha256,
            },
        },
        "config_sha256s": _config_hashes(trainer, tier3, qrels_dir.qrels.config_sha256),
        "training_exclusion": list(exclusion),  # left out of the file while empty
    }
    ctx = _Context(
        settings,
        paths,
        profile,
        trainer,
        lineage_fields,
        moment.astimezone(UTC),
        log_mlflow,
        null_root_of(settings.data_dir),
    )
    candidate = _export(ctx, full, twin, mixed, None, ensemble)
    control: CandidateRef | None = None
    if request.negative_control:
        seed = gate_cfg.negative_control.shuffle_seed
        shuffled = shuffle_labels_within_query(mixed, seed)
        control = _export(ctx, *_train_pair(shuffled, profile, trainer), shuffled, seed)
    report.update(
        {
            "alpha": selection.alpha,
            "val_scores": {str(a): v for a, v in selection.val_scores.items()},
            "val_metric": selection.metric,
            "mixed_dataset_fingerprint": mixed.fingerprint(),
            "null_ensemble": None
            if ensemble is None
            else {
                "sha256": candidate.null_ensemble_sha256,
                "n_shuffled": ensemble.spec.n_shuffled,
                "shuffled_seed_base": ensemble.spec.shuffled_seed_base,
                "n_random": ensemble.spec.n_random,
                "random_seed_base": ensemble.spec.random_seed_base,
                "alpha": ensemble.alpha,
            },
            "candidate": _ref_json(candidate),
            "negative_control": None if control is None else _ref_json(control),
        }
    )
    path = _write_report(settings, candidate.version, report)
    return RetrainResult("ok", profile, candidate, control, report, path)


def _ref_json(ref: CandidateRef) -> dict[str, Any]:
    return {
        "version": ref.version,
        "model_sha256": ref.model_sha256,
        "masked_version": ref.masked_version,
        "masked_model_sha256": ref.masked_model_sha256,
        "dataset_fingerprint": ref.dataset_fingerprint,
        "mlflow": list(ref.mlflow),
        "null_ensemble_sha256": ref.null_ensemble_sha256,
    }


# ------------------------------------------------------------------------------------ CLI
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robosearch.ltr.retrain")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser(
        "verify-features",
        help="replay the features of a candidate's Tier 3 training rows (tolerance 1e-6)",
    )
    verify.add_argument(
        "--profile", required=True, choices=[p.value for p in RankingProfile], help="profile"
    )
    verify.add_argument("--candidate", required=True, help="version under models-candidates/")
    verify.add_argument(
        "--index-name",
        required=True,
        help="the index holding the candidate's training corpus (not bench-medium while G3 is "
        "open, ADR-0019 D-1: use its clone)",
    )
    verify.add_argument("--data-dir", default=None, help="default: the settings' data dir")
    verify.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    open_index: IndexOpener | None = None,
) -> int:
    """``python -m robosearch.ltr.retrain verify-features`` (see the module docstring)."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    refusal = frozen_index_refusal(args.index_name)
    if refusal is not None:  # usage: nothing is read, opened or written
        print(f"error: {refusal}", file=sys.stderr)
        return 2
    try:
        resolved = settings or resolve_settings(args.data_dir)
        report = verify_training_features(
            resolved,
            RankingProfile(args.profile),
            args.candidate,
            index_name=args.index_name,
            open_index=open_index,
        )
        if report.lineage_sha256 is not None:  # a known candidate: keep the evidence
            path = Path(resolved.reports_dir) / RETRAIN_REPORTS / report.candidate
            write_parity_report(path / PARITY_REPORT_FILE, report)
    except (OSError, ValueError) as exc:  # no path in the message (invariant 14)
        print(f"error: the command failed with {type(exc).__name__}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report.to_json(), indent=1, sort_keys=True, ensure_ascii=False))
    else:
        print("\n".join(report.lines()))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
