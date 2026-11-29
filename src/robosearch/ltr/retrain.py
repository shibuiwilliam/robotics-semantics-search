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
   shuffled within each query (seeded): the degraded model the gate must refuse.

Training loads no model weights but is a large job on real corpora: run under the heavy lock.

``verify-features`` (D-10 item 1) replays the features of the rows a candidate trained on from
feedback against the documents of the training index and the persisted query vectors
(``_labels/tier3_parity.py``). Stop the server first (the index has a single writer)::

    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run python scripts/heavy_lock.py -- \\
        uv run --no-sync python -m robosearch.ltr.retrain verify-features \\
        --profile <profile> --candidate <version> [--index-name <name>] [--json]

It writes ``reports/p4-retrain/<version>/feature_parity.json``. Exit codes: 0 every training row
reproduced within 1e-6; 1 a deviation, a missing row or document, nothing checked, or any other
failure; 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
    verify_training_features,
    write_parity_report,
)
from robosearch.ltr._promotion.artifacts import dtw_config_sha256
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionRefusedError, PromotionUsageError
from robosearch.ltr._promotion.gate_sets import registered_gate_data
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.resolve import resolve_profile
from robosearch.ltr.exporter import export_model_dir, load_manifest
from robosearch.ltr.ship import ShipConfig, load_ship_config
from robosearch.ltr.trainer import (
    TrainedModel,
    TrainerConfig,
    TrainingSet,
    config_sha256,
    load_trainer_config,
    log_run,
    train_profile,
)
from robosearch.schemas import RankingProfile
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


def tier1_source(settings: Settings, profile: RankingProfile, ship: ShipConfig) -> Tier1Source:
    """The Tier 1 frames version of the incumbent (ADR-0008 D-8); refuses an invalid pointer."""
    paths = PromotionPaths.from_settings(settings)
    resolved = resolve_profile(paths.models, profile, ship=ship)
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
        if answered:
            raise PromotionRefusedError(
                f"{len(answered)} impression(s) with feedback belong to none of the given session "
                f"runs (e.g. {answered[0]}): pass every session run directory, or "
                "real_traffic=True if they are not simulated"
            )
        # without an event every item has grade 0 (the builder would drop the query): left out
        # here, so that a query of unknown seed never reaches the builder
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
def shuffle_labels_within_query(ts: TrainingSet, seed: int) -> TrainingSet:
    """The same set with the labels permuted inside every query (the negative control, D-10.5)."""
    rng = np.random.default_rng(seed)
    y = np.array(ts.y, copy=True)
    start = 0
    for size in ts.group_sizes().tolist():
        y[start : start + size] = rng.permutation(y[start : start + size])
        start += size
    return TrainingSet(
        X=ts.X,
        y=y,
        query_ids=ts.query_ids,
        episode_ids=ts.episode_ids,
        splits=ts.splits,
        weights=ts.weights,
        seed_episode_ids=ts.seed_episode_ids,
        rank_pre=ts.rank_pre,
        feature_names=ts.feature_names,
        spec_hash=ts.spec_hash,
    )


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


def _export(
    ctx: _Context,
    full: TrainedModel,
    masked: TrainedModel | None,
    training_set: TrainingSet,
    shuffle_seed: int | None,
) -> CandidateRef:
    """Export the twin first, then the full model (a visible candidate always has its twin)."""
    masked_sha = (
        None if masked is None else hashlib.sha256(masked.model_text().encode("utf-8")).hexdigest()
    )
    control = None if shuffle_seed is None else {"shuffle_seed": shuffle_seed}

    def lineage_for(variant: str, twin: str | None) -> Any:
        def files(manifest: Any) -> dict[str, bytes]:
            lineage = Lineage.sealed(
                {
                    **ctx.lineage_fields,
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
    manifest = export_model_dir(
        full,
        root=ctx.paths.candidates,
        created_at=ctx.created_at,
        extra_files=lineage_for("full", masked_sha),
    )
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
) -> RetrainResult:
    """Train and export a candidate of ``request.profile`` (module docstring).

    The configs default to the committed ones (the trainer config is unchanged from Phase 3);
    overrides exist for tests. Raises :class:`PromotionUsageError` for bad arguments and
    :class:`PromotionRefusedError` when the inputs do not allow a sound build; an unreadable
    ledger or gate-set record raises too (a gate set must never be trained on by omission).
    """
    from robosearch.ltr._collect.frames import load_frames
    from robosearch.ltr._eval.data import load_tier1_dir
    from robosearch.ltr._labels.tier3_config import load_tier3_config

    if not request.session_dirs and not request.real_traffic:
        raise PromotionUsageError(
            "pass the simulator session run directories (session_dirs), or real_traffic=True"
        )
    moment = now or datetime.now(UTC)
    cutoff = request.cutoff or moment
    if cutoff.utcoffset() is None:
        raise PromotionUsageError("the cutoff must be timezone-aware")
    profile = request.profile
    trainer = trainer_config or load_trainer_config()
    tier3 = tier3_config or load_tier3_config()
    ship_cfg = ship or load_ship_config()
    gate_cfg = promotion_config or load_promotion_config()
    paths = PromotionPaths.from_settings(settings)
    gate_corpora, gate_episodes = registered_gate_data(paths)

    source = tier1_source(settings, profile, ship_cfg)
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
        },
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
    }
    ctx = _Context(
        settings, paths, profile, trainer, lineage_fields, moment.astimezone(UTC), log_mlflow
    )
    candidate = _export(ctx, full, twin, mixed, None)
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
        "--index-name", default=None, help="default: the training corpus of the lineage"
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
