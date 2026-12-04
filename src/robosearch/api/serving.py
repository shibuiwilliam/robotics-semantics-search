"""L6 wiring of the Phase 3 search components (ADR-0001; CLAUDE.md 3.1, 3.2 step 4).

This is the ONLY ``api`` module that imports ``robosearch.ltr`` (a layering test pins it): L4 never
imports L5, so the L5 ``LTRReranker`` and the DTW hook meet the orchestrator here.

* **DTW** (``search.dtw_reranker.make_dtw_attach``, ``workers`` from the settings): the episode
  cache is prewarmed at startup with the ``zarr_uri`` of every episode of the opened index (decision
  D-026), in a daemon thread. Startup waits at most ``DtwServingConfig.prewarm_wait_sec`` for it, a
  failure is logged and reported by ``/v1/health`` and never stops the app, and the thread is
  cancelled (between chunks) at shutdown.
* **LTR** (``ltr.ranker.LTRReranker``): what is served is what the PROMOTED pointers name
  (ADR-0013 D-7; ``ltr.promotion.resolve_serving``, resolved ONCE at startup), never "the latest
  export". A profile whose served arm resolves to no model serves the RRF order with a skip code
  (``ship_config | pointer_invalid | demoted | rrf_fallback | not_promoted | rrf_only``), shown
  by ``/v1/health`` as ``SkippedModel``; one the reranker rejects is ``rejected``. A profile of
  ``schemas.RRF_ONLY_PROFILES`` (ADR-0019 D-2: ``training_data_mining``) is ``rrf_only`` whatever
  the ship config and its pointer say (also with an unreadable ship config or a broken LTR
  wiring); it keeps its feature log, and a demotion its pointer records is still reported. A
  broken pointer or model never stops startup; a broken reranker / logger configuration disables
  LTR (identity order) with a note, it does not stop the app either. Candidate roots are never
  read. The reranker is told the lexical scorer the backend declares (ADR-0014): a model trained
  on another scorer's features is refused (``rejected``, RRF order).
* **A/B split** (D-11): when a pointer carries an experiment, one ``LTRReranker`` per arm (both
  writing to the shared feature log) behind an ``api.ab.AbReranker``; profiles without an
  experiment use the base (treatment) reranker. Without an experiment the wired reranker is the
  plain ``LTRReranker``.
* **Ship config** (ADR-0012 D-8; ``configs/ltr/ship.yaml`` via ``ltr.ship.load_ship_config``): says
  which profiles may serve a bootstrap model; a fallback profile serves a model only under fresh
  promotion-gate evidence (D-7), a demoted shipped profile serves RRF. A missing or invalid ship
  config FAILS SAFE: no model is served for any profile (all RRF), a warning is logged and
  ``/v1/health`` carries the reason; the app still starts. No program edits the file.
* **Loaded state** (what is served, not what is configured): a shipped profile that ends up without
  a served model (no pointer, a demotion, an invalid pointer, a rejected model, LTR unavailable,
  ``log_only``) is listed in ``ShipStatus.shipped_rrf`` with its reason, logged as a warning and
  shown by ``/v1/health`` (``ship.shipped_rrf``). ``ServingInfo.loaded`` is the startup resolution
  reduced to what the rerankers really hold.
* **Promotion status** (D-14): :func:`promotion_health` re-reads pointers and ledger at request
  time (``ltr.promotion.read_serving_status``) for reporting only; the startup log warns about
  every demoted profile, restored failed model and unverified loaded model. Nothing here (and no
  HTTP route) promotes, demotes, shares or rolls back.
* **Dataset export** (``storage.export.DatasetExporter``, :func:`wire_export`): reads the lake
  roots of the media routes and writes archives under ``<data_dir>/<export directory>``; caps from
  ``configs/api/export.yaml``. It needs no index, so ``create_app`` wires it for every mode (a
  degraded app included). An unusable configuration switches export off with a note. The
  corrupted-rollout floor of the training-data export is
  ``rules.training_data_mining.corrupt_stability_below`` of ``configs/ltr/labels.yaml`` (ADR-0009
  D3: read, never copied); when it cannot be read, ``lerobot_v3`` alone is refused (fail closed).
* **Feature log** (``ltr.feature_logger.FeatureLogger`` rooted under the data directory): on unless
  ``LtrServingConfig.log`` is false. A search the routes serve under ``api.recording(False)`` (a
  request a foreign web page could have sent, ADR-0013 D-12) writes no query record, and therefore
  no query vectors and no feature rows. This covers the logger built here, not the logger of a
  reranker the caller injected.
* **Feedback sink** (ADR-0013 D-5; ``ltr.feedback_log.FeedbackLogSink`` rooted at
  ``Settings.feedback_logs_dir``): built unless ``FeedbackServingConfig.enabled`` is false or the
  caller injected a sink (which the caller owns and closes). The routes see it only through the L1
  ``FeedbackSink`` Protocol. A sink that cannot be built never stops startup: ``/v1/feedback``
  answers 503 and ``/v1/health`` says why. Without a feature log the feedback cannot be used for
  training (D-3): logged here and shown by ``/v1/health``.

* **Log mirror** (ADR-0016, :func:`wire_mirror`): only with ``Settings.log_sink = clickhouse``.
  A ``LogShipper`` over a ``ClickHouseLogSink`` becomes the ``on_partition`` listener of the
  feature log and of the feedback sink built here (a caller-injected sink or reranker is left
  alone). Nothing waits for the server: the tables are prepared in a daemon thread, a sink that
  cannot be built is one warning and the app starts without the mirror, and what was not
  delivered is sent later by ``robosearch logs sync``. ``/v1/health`` shows whether it is on, why
  not, and the shipper's counters (:func:`mirror_health`).

Shutdown closers are returned in start order and ``Services.close`` runs them reversed, after the
orchestrator: ``orchestrator -> reranker.close() (both A/B arms) -> logger.close() -> feedback
sink.close() -> log shipper (bounded) -> mirror sink -> DTW (stop prewarm, clear cache)`` and then
the embedders and the backend.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from robosearch.api.ab import AbExperiment, AbReranker
from robosearch.api.config import (
    ApiConfig,
    DtwServingConfig,
    ExportServingConfig,
    FeedbackServingConfig,
    LtrServingConfig,
    ShipLike,
)
from robosearch.api.errors import scrub
from robosearch.api.models import (
    ArmHealth,
    DemotionHealth,
    ExperimentHealth,
    LastGateHealth,
    LogMirrorHealth,
    ModelSkipCode,
    ProfileServingHealth,
    RestoredModelHealth,
    ServedVerdictHealth,
)
from robosearch.api.recording import recording_allowed
from robosearch.index.base import IndexBackend, backend_scorer_id
from robosearch.ltr.base import LogSink, PartitionListener, PartitionShipper
from robosearch.ltr.exporter import list_models
from robosearch.ltr.feature_logger import FeatureLogger, load_logger_config
from robosearch.ltr.promotion import (
    ArmResolution,
    ArmStatus,
    DemotionStatus,
    ProfileStatus,
    PromotionPaths,
    ServingResolution,
    read_serving_status,
    resolve_serving,
)
from robosearch.ltr.ranker import LTRReranker, RankerConfigError, load_ranker_config
from robosearch.ltr.ship import load_ship_config
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    LEXICAL_SCORER_TANTIVY,
    CandidatePayload,
    FeedbackSink,
    ParsedSearchPlan,
    QueryLogRecord,
    QueryVectorKey,
    RankingProfile,
    RecallChannel,
    RecallRequest,
    TsMatch,
    uri_from_local_path,
)
from robosearch.schemas.errors import LogSinkError
from robosearch.search.dtw_reranker import make_dtw_attach
from robosearch.search.ranker import IdentityReranker, QueryContext, Reranker
from robosearch.settings import LogSinkKind, ServiceConfigError, Settings
from robosearch.storage.export import DatasetExporter, load_export_config

__all__ = [
    "AbExperiment",
    "AbReranker",
    "ArmName",
    "DtwHook",
    "ExportWiring",
    "FallbackProfile",
    "FeedbackWiring",
    "LtrWiring",
    "MirrorWiring",
    "ModelSkipCode",
    "PrewarmHandle",
    "PrewarmReport",
    "ProfileMode",
    "RerankerDescription",
    "ServingInfo",
    "ShipStatus",
    "SkippedModel",
    "Wired",
    "build_serving",
    "describe_reranker",
    "dtw_cache_entries",
    "episode_uris",
    "experiment_lines",
    "mirror_health",
    "promotion_health",
    "reranker_stats",
    "resolve_ship",
    "served_versions",
    "ship_summary",
    "wire_export",
    "wire_feedback",
    "wire_ltr",
    "wire_mirror",
]

_log = logging.getLogger(__name__)

_PREWARM_CHUNK: Final[int] = 256
_FETCH_BATCH: Final[int] = 256
_STOP_JOIN_SEC: Final[float] = 5.0
_MAX_REASON: Final[int] = 300
_MAX_GATE_REASONS: Final[int] = 20
_NO_MODELS_NOTE: Final[str] = "no exported model found: serving the RRF order"
_NOT_PROMOTED_HINT: Final[str] = "run `robosearch promote init`; check --models-dir"
_LOG_ONLY_REASON: Final[str] = "the reranker config is log_only: the RRF order is served"
_FEEDBACK_DISABLED: Final[str] = "feedback is disabled by configuration"
_NOT_TRAINABLE: Final[str] = (
    "this server writes no feature log: the recorded feedback cannot be used for training"
)

ArmName = Literal["served", "control"]


class DtwHook(Protocol):
    """What the API needs of the DTW object: the ``DtwAttach`` call plus the cache."""

    def __call__(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> Mapping[str, TsMatch | None]: ...

    def prewarm(self, uris: Iterable[str]) -> int: ...

    def clear_cache(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SkippedModel:
    """An arm of a profile that serves no model (it serves the RRF order)."""

    profile: str
    code: ModelSkipCode
    reason: str  # scrubbed: no absolute path
    arm: ArmName = "served"


@dataclass(frozen=True, slots=True)
class FallbackProfile:
    """A profile on the RRF order, with the reason (configured fallback or unserved shipped)."""

    profile: str
    reason: str


@dataclass(frozen=True, slots=True)
class ShipStatus:
    """The ship config as serving resolved it (ADR-0012 D-8) and what it led to.

    ``shipped`` / ``fallback`` are the CONFIG. The other lists are the LOADED state after the LTR
    wiring (empty before it): ``serving_model`` the shipped profiles whose model is served,
    ``shipped_rrf`` the shipped ones that serve the RRF order instead (with the reason),
    ``promoted_fallback`` the fallback profiles serving a model under a promoted pointer and
    ``demoted`` the profiles whose pointer demoted a served or control model (ADR-0013 D-14).
    ``available=False``: the file was missing or invalid, nothing is shipped and ``error``
    (scrubbed, no path) says why; no model is served for any profile.
    """

    available: bool
    shipped: tuple[str, ...] = ()
    fallback: tuple[FallbackProfile, ...] = ()
    error: str | None = None
    serving_model: tuple[str, ...] = ()
    shipped_rrf: tuple[FallbackProfile, ...] = ()
    promoted_fallback: tuple[str, ...] = ()
    demoted: tuple[str, ...] = ()

    def summary(self) -> str:
        """One line for the startup log: the loaded state of a wired status (see above)."""
        if not self.available:
            line = f"ship config unavailable ({self.error}): no model is served, all profiles RRF"
            if self.demoted:
                line += f"; demoted to RRF: {', '.join(self.demoted)}"
            return line
        return ship_summary(
            self.serving_model,
            [(f.profile, f.reason) for f in self.shipped_rrf],
            [(f.profile, f.reason) for f in self.fallback],
            promoted_fallback=self.promoted_fallback,
            demoted=self.demoted,
        )


def ship_summary(
    serving_model: Sequence[str],
    shipped_rrf: Sequence[tuple[str, str]],
    fallback: Sequence[tuple[str, str]],
    *,
    promoted_fallback: Sequence[str] = (),
    demoted: Sequence[str] = (),
) -> str:
    """The one-line form shared by the startup log and ``serve --check``; ``shipped_rrf`` and
    ``fallback`` are ``(profile, reason)`` pairs. A fallback profile serving a promoted model is
    listed as such, not as an RRF fallback."""

    def listed(pairs: Sequence[tuple[str, str]]) -> str:
        return "; ".join(f"{profile} ({reason})" for profile, reason in pairs)

    parts = [f"serving models: {', '.join(serving_model) or '-'}"]
    if shipped_rrf:
        parts.append(f"shipped but serving RRF: {listed(shipped_rrf)}")
    if promoted_fallback:
        parts.append(f"fallback profiles serving a promoted model: {', '.join(promoted_fallback)}")
    if demoted:
        parts.append(f"demoted to RRF: {', '.join(demoted)}")
    rrf = [(p, r) for p, r in fallback if p not in promoted_fallback]
    parts.append(f"rrf fallback: {listed(rrf) or '-'}")
    return "; ".join(parts)


@dataclass(frozen=True, slots=True)
class PrewarmReport:
    """State of the DTW prewarm: ``episodes`` found, ``cached`` entries after the last chunk."""

    status: Literal["off", "running", "done", "stopped", "failed"]
    episodes: int = 0
    cached: int = 0
    seconds: float = 0.0
    reason: str | None = None


# ----------------------------------------------------------------------------------- DTW prewarm
def episode_uris(
    backend: IndexBackend,
    *,
    max_episodes: int,
    cancel: threading.Event | None = None,
    batch: int = _FETCH_BATCH,
) -> list[str]:
    """The ``zarr_uri`` of every episode of the index (at most ``max_episodes``), sorted.

    Uses only the ``IndexBackend`` protocol: every segment id comes from an uncapped ``param_only``
    recall, ids are grouped by their episode prefix (``<episode_id>:<type>:<n>``) and ONE segment
    per group is fetched, so a 44k-segment index costs ~2k document fetches, not 44k. The prefix
    is only a shortcut: if ids of one episode ever disagreed on it the result would just hold
    that URI twice (de-duplicated) and a mixed prefix could miss a cold-cache episode, never
    return a wrong one.
    """
    total = int(backend.count())
    if total < 1:
        return []
    ranked = backend.recall(
        RecallRequest(channel=RecallChannel.param_only, k=total, plan=ParsedSearchPlan())
    )
    representative: dict[str, str] = {}
    for hit in ranked:
        representative.setdefault(hit.segment_id.split(":", 1)[0], hit.segment_id)
    chosen = list(representative.values())[:max_episodes]
    found: set[str] = set()
    for lo in range(0, len(chosen), batch):
        if cancel is not None and cancel.is_set():
            break
        for document in backend.fetch(chosen[lo : lo + batch]):
            found.add(str(document.uris.zarr_uri))
    return sorted(found)


class PrewarmHandle:
    """Runs ``dtw.prewarm`` over the index's episodes in a daemon thread (cancellable)."""

    def __init__(self, dtw: DtwHook, backend: IndexBackend, config: DtwServingConfig) -> None:
        self._dtw = dtw
        self._backend = backend
        self._config = config
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._report = PrewarmReport("running")
        self._thread = threading.Thread(target=self._run, name="dtw-prewarm", daemon=True)

    def start(self) -> PrewarmHandle:
        self._thread.start()
        return self

    def wait(self, timeout: float) -> bool:
        """Block at most ``timeout`` seconds; True when the prewarm finished (any outcome)."""
        return self._done.wait(timeout)

    def stop(self) -> None:
        """Cancel between chunks and join (bounded); the thread is a daemon either way."""
        self._cancel.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=_STOP_JOIN_SEC)

    def report(self) -> PrewarmReport:
        with self._lock:
            return self._report

    def _set(self, report: PrewarmReport) -> None:
        with self._lock:
            self._report = report

    def _run(self) -> None:
        started = time.perf_counter()
        episodes = 0
        cached = 0
        try:
            uris = episode_uris(
                self._backend, max_episodes=self._config.prewarm_max_episodes, cancel=self._cancel
            )
            episodes = len(uris)
            for lo in range(0, episodes, _PREWARM_CHUNK):
                if self._cancel.is_set():
                    self._set(PrewarmReport("stopped", episodes, cached, _since(started)))
                    return
                cached = int(self._dtw.prewarm(uris[lo : lo + _PREWARM_CHUNK]))
            status: Literal["done", "stopped"] = "stopped" if self._cancel.is_set() else "done"
            self._set(PrewarmReport(status, episodes, cached, _since(started)))
            _log.info(
                "dtw prewarm %s: %d of %d episodes cached in %.1f s",
                status,
                cached,
                episodes,
                _since(started),
            )
        except Exception as exc:  # non-fatal by design: the cache only makes DTW faster
            reason = scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON)
            self._set(PrewarmReport("failed", episodes, cached, _since(started), reason))
            _log.warning("dtw prewarm failed after %.1f s: %s", _since(started), reason)
        finally:
            self._done.set()


def _since(started: float) -> float:
    return time.perf_counter() - started


def dtw_cache_entries(dtw: DtwHook) -> int:
    """Number of episodes in the DTW cache (``prewarm`` of nothing returns the current size)."""
    try:
        return int(dtw.prewarm(()))
    except Exception:
        return 0


# ------------------------------------------------------------------------------- OpenMP check
def omp_conflict_message(
    environ: Mapping[str, str] | None = None,
    modules: Mapping[str, object] | None = None,
    *,
    torch_installed: bool | None = None,
) -> str | None:
    """A one-line error when torch and LightGBM will share the process without OMP_NUM_THREADS=1.

    Two libomp copies (torch's own and the one LightGBM links) abort the process (OMP Error 179)
    or segfault unless ``OMP_NUM_THREADS=1`` was in the environment before they loaded. LightGBM
    is loaded as soon as this module is; torch is imported lazily by the ``hf_local`` embedders,
    so "installed" counts as "will be loaded". Returns ``None`` when the setting is safe, or one
    of the libraries is absent. The arguments exist for tests; the defaults read the process.
    """
    env = os.environ if environ is None else environ
    loaded = sys.modules if modules is None else modules
    if "lightgbm" not in loaded:
        return None
    if torch_installed is None:
        torch_installed = find_spec("torch") is not None
    if not (torch_installed or "torch" in loaded) or env.get("OMP_NUM_THREADS", "").strip() == "1":
        return None
    shown = env.get("OMP_NUM_THREADS", "<unset>")
    return (
        f"OMP_NUM_THREADS={shown} with torch and LightGBM in one process can crash it (OMP Error "
        "179 / segfault); start the server with OMP_NUM_THREADS=1 (`robosearch serve` does)"
    )


# ------------------------------------------------------------------------------------ LTR models
def resolve_ship(config: LtrServingConfig) -> tuple[ShipLike | None, ShipStatus]:
    """The ship config (override, else ``configs/ltr/ship.yaml``) and its :class:`ShipStatus`.

    Never raises: a missing, unreadable or invalid config returns ``(None, unavailable status)``
    (fail safe, ADR-0012 D-8.2) and logs a startup warning.
    """
    try:
        ship: ShipLike = (
            config.ship_config
            if config.ship_config is not None
            else load_ship_config(config.ship_config_path)
        )
        order = [p.value for p in RankingProfile]
        shipped = tuple(p for p in order if p in ship.shipped)
        fallback = tuple(
            FallbackProfile(p, _fallback_reason(ship, p)) for p in order if p not in ship.shipped
        )
    except Exception as exc:
        error = scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON)
        _log.warning(
            "ship config unavailable (%s): no model is served, every profile is RRF", error
        )
        return None, ShipStatus(False, error=error)
    return ship, ShipStatus(True, shipped, fallback)


def _fallback_reason(ship: ShipLike, profile: str) -> str:
    return scrub(
        ship.fallback_reason(profile) or "not listed in shipped_model_profiles", limit=_MAX_REASON
    )


def _skipped_arms(resolution: ServingResolution, shipped: Sequence[str]) -> list[SkippedModel]:
    """One entry per profile whose served arm resolved to no model, with the resolver's code."""
    skipped: list[SkippedModel] = []
    for profile, resolved in resolution.profiles.items():
        arm = resolved.served
        if arm.model is not None:
            continue
        code: ModelSkipCode = arm.skip_code or "not_promoted"
        reason = arm.reason or code
        if code == "not_promoted" and profile.value in shipped:
            reason = f"{reason} ({_NOT_PROMOTED_HINT})"
        reason = scrub(reason, limit=_MAX_REASON)
        skipped.append(SkippedModel(profile.value, code, reason))
        if code == "rrf_only":
            _log.info(
                "the %s profile serves the RRF order only (%s): %s", profile.value, code, reason
            )
        elif code in ("pointer_invalid", "demoted"):
            _log.warning(
                "skipping the %s model (%s): %s; it serves the RRF order",
                profile.value,
                code,
                reason,
            )
        elif code != "ship_config":  # logged once by resolve_ship
            _log.info("not serving a %s model (%s): %s", profile.value, code, reason)
    return skipped


def _rrf_only_arms(resolution: ServingResolution) -> list[SkippedModel]:
    """The served arms the resolver put on the RRF order by scope (``rrf_only``, ADR-0019 D-2)."""
    return [
        SkippedModel(
            profile.value,
            "rrf_only",
            scrub(resolved.served.reason or "rrf_only", limit=_MAX_REASON),
        )
        for profile, resolved in resolution.profiles.items()
        if resolved.served.skip_code == "rrf_only"
    ]


class _RequestGatedFeatureLogger(FeatureLogger):
    """The shared feature log, silent for a query served under ``api.recording(False)``.

    Refusing the query record is enough: ``LTRReranker`` then keeps no pending rows for the query
    (replay needs the record), so neither vectors nor feature rows are written; it counts the query
    as ``log_dropped`` and its ``finalize`` as ``finalize_unknown``. ``log_candidates`` is NOT
    gated: during any request the reranker may flush the rows of OTHER, recorded queries.
    """

    def log_query(
        self,
        record: QueryLogRecord,
        query_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None = None,
    ) -> bool:
        if not recording_allowed():
            return False
        return super().log_query(record, query_vectors)


@dataclass(slots=True)
class LtrWiring:
    """``reranker`` is an ``LTRReranker``, or an ``AbReranker`` over two when a pointer carries an
    experiment. ``loaded`` is the startup resolution reduced to what those rerankers hold (``None``:
    LTR is disabled, or nothing could be resolved)."""

    reranker: LTRReranker | AbReranker | None = None
    logger: FeatureLogger | None = None
    skipped: tuple[SkippedModel, ...] = ()
    note: str | None = None
    ship: ShipStatus | None = None
    loaded: ServingResolution | None = None


def _build_reranker(
    models: dict[RankingProfile, TrainedModel],
    logger: FeatureLogger | None,
    skipped: list[SkippedModel],
    arm: ArmName = "served",
    *,
    scorer_id: str | None = LEXICAL_SCORER_TANTIVY,
) -> LTRReranker:
    """``LTRReranker`` over ``models`` for a backend with the lexical scorer ``scorer_id``; a
    model the reranker rejects or refuses is skipped, not fatal."""
    ranker_config = load_ranker_config()  # a broken config raises here, before any blame is placed

    def build(usable: dict[RankingProfile, TrainedModel], log: FeatureLogger | None) -> LTRReranker:
        return LTRReranker(
            models=usable, logger=log, config=ranker_config, backend_scorer_id=scorer_id
        )

    try:
        reranker = build(models, logger)
    except RankerConfigError:
        accepted: dict[RankingProfile, TrainedModel] = {}
        for profile, model in models.items():
            try:
                probe = build({profile: model}, None)
            except RankerConfigError as exc:
                reason = scrub(str(exc), limit=_MAX_REASON)
                skipped.append(SkippedModel(profile.value, "rejected", reason, arm))
                _log.warning("skipping the %s %s model (rejected): %s", profile.value, arm, reason)
            else:
                probe.close()
                accepted[profile] = model
        reranker = build(accepted, logger)
    for profile, refusal in reranker.refused_models.items():  # logged by the reranker
        skipped.append(
            SkippedModel(profile.value, "rejected", scrub(refusal, limit=_MAX_REASON), arm)
        )
    return reranker


def _version_of(reranker: object, profile: RankingProfile) -> str | None:
    """The model version an arm's ``LTRReranker`` really scores ``profile`` with."""
    if isinstance(reranker, LTRReranker) and not reranker.config.log_only:
        return reranker.model_version(profile)
    return None


def _build_arms(
    resolution: ServingResolution,
    logger: FeatureLogger | None,
    skipped: list[SkippedModel],
    scorer_id: str | None,
) -> LTRReranker | AbReranker:
    """The base reranker, wrapped in an A/B split when the resolution holds experiments."""
    treatment = _build_reranker(resolution.served_models(), logger, skipped, scorer_id=scorer_id)
    experiments = resolution.experiments()
    if not experiments:
        return treatment
    try:
        control = _build_reranker(
            resolution.control_models(), logger, skipped, "control", scorer_id=scorer_id
        )
    except BaseException:
        treatment.close()
        raise
    return AbReranker(
        treatment,
        control,
        {
            profile: AbExperiment(
                experiment.experiment_id,
                experiment.treatment_share_bp,
                control_model_version=_version_of(control, profile),
                treatment_model_version=_version_of(treatment, profile),
            )
            for profile, experiment in experiments.items()
        },
    )


def _loaded_arm(arm: ArmResolution, version: str | None, reason: str) -> ArmResolution:
    """``arm`` as it is really served: a resolved model that no reranker scores with is none."""
    if arm.model is None or version == arm.model_version:
        return arm
    return replace(arm, model=None, model_version=None, skip_code=None, reason=reason)


def _as_loaded(
    resolution: ServingResolution,
    reranker: LTRReranker | AbReranker | None,
    skipped: Sequence[SkippedModel],
) -> ServingResolution:
    """``resolution`` reduced to what ``reranker`` holds (used by the health report). An
    experiment that no A/B wrapper runs is dropped."""
    treatment: object = reranker
    control: object = None
    if isinstance(reranker, AbReranker):
        treatment, control = reranker.treatment, reranker.control
    reasons = {(s.profile, s.arm): s.reason for s in skipped}
    profiles = dict(resolution.profiles)
    for profile, resolved in resolution.profiles.items():
        served = _loaded_arm(
            resolved.served,
            _version_of(treatment, profile),
            reasons.get((profile.value, "served"), _LOG_ONLY_REASON),
        )
        experiment = resolved.experiment
        if experiment is not None:
            if control is None:
                experiment = None
            else:
                experiment = replace(
                    experiment,
                    control=_loaded_arm(
                        experiment.control,
                        _version_of(control, profile),
                        reasons.get((profile.value, "control"), _LOG_ONLY_REASON),
                    ),
                )
        profiles[profile] = replace(resolved, served=served, experiment=experiment)
    return replace(resolution, profiles=profiles)


def _demoted_profiles(resolution: ServingResolution) -> tuple[str, ...]:
    """Profiles whose LOADED pointer records a demotion of its served or control model."""
    return tuple(
        profile.value
        for profile, resolved in resolution.profiles.items()
        if resolved.pointer is not None
        and any(d.role in ("served", "control") for d in resolved.pointer.demotions)
    )


def _loaded_state(
    status: ShipStatus,
    resolution: ServingResolution | None,
    reranker: Reranker | None,
    skipped: Sequence[SkippedModel],
) -> ShipStatus:
    """``status`` plus what ``reranker`` really serves; warns about every unserved shipped one."""
    demoted = () if resolution is None else _demoted_profiles(resolution)
    if not status.available:
        return replace(status, demoted=demoted)
    versions = {} if reranker is None else served_versions(reranker)
    reasons = {s.profile: s.reason for s in skipped if s.arm == "served"}
    served: list[str] = []
    unserved: list[FallbackProfile] = []
    for profile in status.shipped:
        key = RankingProfile(profile)
        if versions.get(key) is not None:
            served.append(profile)
            continue
        # a shipped profile that loaded but is not served has no skip entry: log_only
        reason = reasons.get(profile, _LOG_ONLY_REASON)
        control = _version_of(reranker.control, key) if isinstance(reranker, AbReranker) else None
        if control is not None:
            reason = f"{reason}; the experiment's control arm serves {control}"
        unserved.append(FallbackProfile(profile, reason))
        _log.warning("shipped profile %s serves the RRF order: %s", profile, reason)
    promoted = tuple(
        f.profile for f in status.fallback if versions.get(RankingProfile(f.profile)) is not None
    )
    return replace(
        status,
        serving_model=tuple(served),
        shipped_rrf=tuple(unserved),
        promoted_fallback=promoted,
        demoted=demoted,
    )


def _log_promotion_warnings(loaded: ServingResolution, ledger_path: Path) -> None:
    """The startup warnings of D-14 (demoted, restored failed, unverified, invalid pointer)."""
    try:
        for status in read_serving_status(loaded, ledger_path=ledger_path).values():
            for line in status.warnings():
                _log.warning("promotion: %s", scrub(line, limit=_MAX_REASON))
    except Exception as exc:  # reporting must never change what is served
        _log.warning(
            "the promotion status cannot be read: %s",
            scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON),
        )


def wire_ltr(
    settings: Settings,
    config: LtrServingConfig,
    *,
    scorer_id: str | None = LEXICAL_SCORER_TANTIVY,
    on_partition: PartitionListener | None = None,
) -> LtrWiring:
    """Build the L5 reranker and its feature logger per ``config`` (never raises).

    ``scorer_id``: the lexical scorer of the serving backend (``index.base.backend_scorer_id``;
    ``None``: undeclared, no model may score). ``on_partition``: the log mirror's listener.

    The pointers under the models directory are resolved ONCE, here (ADR-0013 D-7): what they name
    is what is served until the next start; there is no fallback to "latest" or to a previous
    version. Profiles without a served model serve the RRF order and keep logging features. An
    unusable ship config serves no model. With ``enabled=None`` and neither an exported model nor
    a pointer file, nothing is wired. ``LtrWiring.ship`` / ``loaded`` carry the loaded state.
    """
    if config.enabled is False:
        return LtrWiring(note="LTR serving is disabled by configuration")
    root = config.models_dir if config.models_dir is not None else settings.models_dir
    logger: FeatureLogger | None = None
    reranker: LTRReranker | AbReranker | None = None
    status: ShipStatus | None = None
    resolution: ServingResolution | None = None
    try:
        ledger_path = PromotionPaths.from_settings(settings).ledger
        ship, status = resolve_ship(config)
        resolution = resolve_serving(root, ship=ship, ship_error=status.error)
        skipped = _skipped_arms(resolution, status.shipped)
        no_pointer = all(r.pointer_status == "absent" for r in resolution.profiles.values())
        if config.enabled is None and no_pointer and not list_models(root):
            loaded = _as_loaded(resolution, None, skipped)
            _log_promotion_warnings(loaded, ledger_path)
            return LtrWiring(
                skipped=tuple(skipped),
                note=_NO_MODELS_NOTE,
                ship=_loaded_state(status, loaded, None, skipped),
                loaded=loaded,
            )
        omp_problem = omp_conflict_message()
        if omp_problem is not None:
            _log.error("%s", omp_problem)
        note: str | None = omp_problem
        if not status.available:
            unavailable = scrub(f"no model is served: {status.summary()}", limit=_MAX_REASON)
            note = unavailable if note is None else f"{note}; {unavailable}"
        if config.log:
            try:
                logger_config = load_logger_config()
                logger = _RequestGatedFeatureLogger(
                    settings.data_dir / logger_config.log_root,
                    logger_config,
                    on_partition=on_partition,
                )
            except Exception as exc:
                off = scrub(
                    f"feature logging is off: {type(exc).__name__}: {exc}", limit=_MAX_REASON
                )
                _log.warning("%s", off)
                note = off if note is None else f"{note}; {off}"
        reranker = _build_arms(resolution, logger, skipped, scorer_id)
        loaded = _as_loaded(resolution, reranker, skipped)
        ship_state = _loaded_state(status, loaded, reranker, skipped)
        _log_promotion_warnings(loaded, ledger_path)
        return LtrWiring(reranker, logger, tuple(skipped), note, ship_state, loaded)
    except Exception as exc:
        if reranker is not None:
            reranker.close()
        if logger is not None:
            logger.close()
        note = scrub(f"LTR serving is unavailable: {type(exc).__name__}: {exc}", limit=_MAX_REASON)
        _log.error("%s", note)
        if status is None:
            return LtrWiring(note=note)
        affected = set(status.shipped)
        rrf_only: dict[str, SkippedModel] = {}
        if resolution is not None:
            affected |= {p.value for p in resolution.served_models()}
            # an rrf_only profile serves RRF whatever happened to the wiring (ADR-0019 D-2)
            rrf_only = {s.profile: s for s in _rrf_only_arms(resolution)}
        unavailable_models = tuple(
            rrf_only.get(p.value) or SkippedModel(p.value, "ltr_unavailable", note)
            for p in RankingProfile
            if p.value in affected or p.value in rrf_only
        )
        loaded = None if resolution is None else _as_loaded(resolution, None, unavailable_models)
        return LtrWiring(
            skipped=unavailable_models,
            note=note,
            ship=_loaded_state(status, loaded, None, unavailable_models),
            loaded=loaded,
        )


# ----------------------------------------------------------------------------------- feedback
@dataclass(frozen=True, slots=True)
class FeedbackWiring:
    """The feedback sink of the default services, or why there is none (``note``, scrubbed)."""

    sink: FeedbackSink | None = None
    note: str | None = None


def wire_feedback(
    settings: Settings,
    config: FeedbackServingConfig,
    *,
    on_partition: PartitionListener | None = None,
) -> FeedbackWiring:
    """Open the L5 feedback log under ``settings.feedback_logs_dir`` (never raises).
    ``on_partition``: the log mirror's listener."""
    if not config.enabled:
        return FeedbackWiring(note=_FEEDBACK_DISABLED)
    try:
        # imported here so that a broken feedback log only switches feedback off
        from robosearch.ltr.feedback_log import FeedbackLogSink

        sink: FeedbackSink = FeedbackLogSink(settings.feedback_logs_dir, on_partition=on_partition)
    except Exception as exc:
        note = scrub(f"feedback is unavailable: {type(exc).__name__}: {exc}", limit=_MAX_REASON)
        _log.error("%s", note)
        return FeedbackWiring(note=note)
    return FeedbackWiring(sink)


# --------------------------------------------------------------------------------- log mirror
@dataclass(frozen=True, slots=True)
class MirrorWiring:
    """The optional log mirror of a server. ``closers`` are in start order (they must be appended
    before the closers of every log writer); ``configured``: the settings ask for a mirror;
    ``note`` (scrubbed) says why a configured one is off."""

    on_partition: PartitionListener | None = None
    closers: tuple[Callable[[], None], ...] = ()
    shipper: PartitionShipper | None = None
    note: str | None = None
    configured: bool = False


def _mirror_error(exc: BaseException) -> str:
    """The type, plus the message only of the errors whose contract keeps secrets out of it."""
    if isinstance(exc, (LogSinkError, ServiceConfigError)):
        return scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON)
    return type(exc).__name__


def _prepare_tables(sink: LogSink, closing: threading.Event) -> None:
    try:
        sink.ensure_schema()
    except Exception as exc:
        if closing.is_set():  # the server stopped first: nothing to report
            _log.debug("preparing the log mirror tables ended with %s", type(exc).__name__)
            return
        _log.warning(
            "the log mirror tables could not be prepared (%s); the local logs are complete and "
            "`robosearch logs sync` creates the tables and sends what was missed",
            _mirror_error(exc),
        )


def wire_mirror(settings: Settings) -> MirrorWiring:
    """Build the ClickHouse mirror when ``settings.log_sink`` asks for it (never raises, never
    waits for the server)."""
    if settings.log_sink is not LogSinkKind.CLICKHOUSE:
        return MirrorWiring()
    sink: LogSink | None = None
    try:
        # imported only here: the default server needs neither the module nor the extra
        from robosearch.ltr.clickhouse_sink import ClickHouseLogSink
        from robosearch.ltr.log_sink import LogShipper

        sink = ClickHouseLogSink.from_settings(settings)  # does not connect
        shipper = LogShipper(sink)
        closing = threading.Event()
        threading.Thread(
            target=_prepare_tables, args=(sink, closing), name="log-mirror-schema", daemon=True
        ).start()
    except Exception as exc:
        note = f"the log mirror is off: {_mirror_error(exc)}"
        _log.warning("%s", note)
        if sink is not None:
            sink.close()
        return MirrorWiring(note=note, configured=True)

    def close_sink(sink: LogSink = sink) -> None:
        closing.set()
        sink.close()

    return MirrorWiring(shipper.submit, (close_sink, shipper.close), shipper, configured=True)


def mirror_health(mirror: MirrorWiring) -> LogMirrorHealth:
    """The mirror block of ``/v1/health`` (never raises; counters only, no secret, no path)."""
    stats: dict[str, int] | None = None
    if mirror.shipper is not None:
        try:
            counters = asdict(mirror.shipper.stats())
            stats = {name: int(v) for name, v in counters.items() if isinstance(v, int)}
        except Exception as exc:  # health must answer even when the mirror is broken
            _log.warning("the log mirror counters cannot be read: %s", type(exc).__name__)
    return LogMirrorHealth(
        configured=mirror.configured,
        active=mirror.shipper is not None,
        note=mirror.note,
        stats=stats,
    )


# ------------------------------------------------------------------------------------- export
@dataclass(frozen=True, slots=True)
class ExportWiring:
    """The dataset exporter of an app, or why there is none (``note``, scrubbed)."""

    exporter: DatasetExporter | None = None
    note: str | None = None


def corrupt_stability_floor() -> float | None:
    """``rules.training_data_mining.corrupt_stability_below`` of ``configs/ltr/labels.yaml``
    (``None``: unreadable, logged; never raises)."""
    try:
        # imported here so that a broken label module only switches the training-data export off
        from robosearch.ltr.labeler import load_tier1_config

        return load_tier1_config().rules.training_data_mining.corrupt_stability_below
    except Exception as exc:
        _log.error(
            "lerobot_v3 export is off: the corrupted-rollout threshold cannot be read: %s",
            scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON),
        )
        return None


def wire_export(
    settings: Settings,
    config: ExportServingConfig,
    lake_roots: Sequence[Path],
    cameras: Sequence[str],
) -> ExportWiring:
    """Build the L2 exporter over ``lake_roots`` (never raises, touches no data file)."""
    if not config.enabled:
        return ExportWiring(note="dataset export is disabled by configuration")
    try:
        limits = load_export_config(config.config_path)
        exporter = DatasetExporter(
            [uri_from_local_path(Path(r).expanduser().absolute()) for r in lake_roots],
            uri_from_local_path(settings.data_dir / limits.directory),
            limits,
            cameras=cameras,
            corrupt_stability_below=corrupt_stability_floor(),
        )
    except Exception as exc:
        note = scrub(
            f"dataset export is unavailable: {type(exc).__name__}: {exc}", limit=_MAX_REASON
        )
        _log.error("%s", note)
        return ExportWiring(note=note)
    return ExportWiring(exporter)


# ------------------------------------------------------------------------------- introspection
@dataclass(frozen=True, slots=True)
class ProfileMode:
    """How one profile is served: a trained ``model`` (with its version), the ``rrf`` order, or a
    ``custom`` reranker the API cannot introspect."""

    profile: str
    mode: Literal["model", "rrf", "custom"]
    model_version: str | None = None


@dataclass(frozen=True, slots=True)
class RerankerDescription:
    kind: Literal["ltr", "identity", "custom"]
    type_name: str
    log_only: bool
    profiles: tuple[ProfileMode, ...]


def describe_reranker(reranker: Reranker) -> RerankerDescription:
    """The serving mode of every profile under ``reranker`` (of an A/B split: the treatment arm;
    the control arms are in the promotion block of the health report)."""
    name = type(reranker).__name__
    if isinstance(reranker, AbReranker):
        return replace(describe_reranker(reranker.treatment), type_name=name)
    if isinstance(reranker, LTRReranker):
        log_only = reranker.config.log_only
        modes: list[ProfileMode] = []
        for profile in RankingProfile:
            version = None if log_only else reranker.model_version(profile)
            modes.append(ProfileMode(profile.value, "rrf" if version is None else "model", version))
        return RerankerDescription("ltr", name, log_only, tuple(modes))
    if isinstance(reranker, IdentityReranker) and type(reranker) is IdentityReranker:
        return RerankerDescription(
            "identity", name, False, tuple(ProfileMode(p.value, "rrf") for p in RankingProfile)
        )
    return RerankerDescription(
        "custom", name, False, tuple(ProfileMode(p.value, "custom") for p in RankingProfile)
    )


def served_versions(reranker: Reranker) -> dict[RankingProfile, str | None]:
    """``profile -> model_version`` served now (``None``: the RRF order)."""
    return {
        RankingProfile(m.profile): m.model_version for m in describe_reranker(reranker).profiles
    }


def reranker_stats(reranker: Reranker) -> dict[str, int] | None:
    """The ``LTRReranker`` counters (summed over the arms of an A/B split), or ``None``."""
    if isinstance(reranker, AbReranker):
        arms = [reranker_stats(reranker.treatment), reranker_stats(reranker.control)]
        found = [a for a in arms if a is not None]
        if not found:
            return None
        return {key: sum(a.get(key, 0) for a in found) for key in found[0]}
    if isinstance(reranker, LTRReranker):
        return {k: int(v) for k, v in asdict(reranker.stats).items()}
    return None


# ----------------------------------------------------------------------------------- promotion
def experiment_lines(reranker: Reranker) -> tuple[str, ...]:
    """One startup-summary line per A/B experiment ``reranker`` runs."""
    if not isinstance(reranker, AbReranker):
        return ()
    return tuple(
        f"experiment {e.experiment_id} ({profile.value}): treatment "
        f"{e.treatment_model_version or 'rrf'} at {e.treatment_share_bp} bp, control "
        f"{e.control_model_version or 'rrf'}"
        for profile, e in reranker.experiments.items()
    )


def _short(text: str) -> str:
    return scrub(text, limit=_MAX_REASON)


def _arm_health(
    profile: str, arm: ArmStatus, codes: Mapping[tuple[str, str], ModelSkipCode]
) -> ArmHealth:
    code: ModelSkipCode | None = arm.skip_code
    if code is None and arm.model_version is None:
        code = codes.get((profile, arm.role))  # rejected / ltr_unavailable (log_only: none)
    return ArmHealth(
        role=arm.role,
        version=arm.version,
        model_version=arm.model_version,
        skip_code=code,
        reason=None if arm.reason is None else _short(arm.reason),
        fresh_status=arm.fresh_status,
        unverified_reason=arm.unverified_reason,
    )


def _demotion_health(demotion: DemotionStatus) -> DemotionHealth:
    return DemotionHealth(
        role=demotion.role,
        version=demotion.version,
        verdict=demotion.verdict,
        eval_set_id=demotion.eval_set_id,
        run_id=demotion.run_id,
    )


def _profile_health(
    status: ProfileStatus, codes: Mapping[tuple[str, str], ModelSkipCode]
) -> ProfileServingHealth:
    name = status.profile.value
    experiment = status.experiment
    gate = status.last_gate
    return ProfileServingHealth(
        profile=name,
        served=_arm_health(name, status.served, codes),
        control=None if status.control is None else _arm_health(name, status.control, codes),
        experiment=None
        if experiment is None
        else ExperimentHealth(
            experiment_id=experiment.experiment_id,
            treatment_share_bp=experiment.treatment_share_bp,
            control_version=experiment.control_version,
            treatment_version=experiment.treatment_version,
        ),
        pointer=status.pointer,
        restart_required=status.restart_required,
        demoted=status.demoted,
        demotion=None if status.demotion is None else _demotion_health(status.demotion),
        demotions=tuple(_demotion_health(d) for d in status.demotions),
        override=tuple(
            RestoredModelHealth(
                model_sha256=r.model_sha256,
                verdict=r.rrf_verdict,
                eval_set_id=r.eval_set_id,
                run_id=r.run_id,
            )
            for r in status.override
        ),
        ledger=status.ledger,
        last_gate=None
        if gate is None
        else LastGateHealth(
            run_id=gate.run_id,
            eval_set_id=gate.eval_set_id,
            state=gate.state,
            served_verdicts=tuple(
                ServedVerdictHealth(role=role, version=version, verdict=verdict)
                for role, version, verdict in gate.served_verdicts
            ),
            candidate_decision=gate.candidate_decision,
            reasons=tuple(_short(r) for r in gate.reasons[:_MAX_GATE_REASONS]),
        ),
        warnings=tuple(_short(w) for w in status.warnings()),
    )


def promotion_health(info: ServingInfo) -> tuple[ProfileServingHealth, ...] | None:
    """The D-14 report per profile: the loaded arms plus what pointers and ledger say NOW.

    ``None``: no pointer was resolved (LTR disabled, injected reranker) or the report cannot be
    built (logged). Reading it never changes what is served.
    """
    if info.loaded is None or info.ledger_path is None:
        return None
    codes: dict[tuple[str, str], ModelSkipCode] = {
        (s.profile, s.arm): s.code for s in info.skipped_models
    }
    try:
        statuses = read_serving_status(info.loaded, ledger_path=info.ledger_path)
        return tuple(_profile_health(status, codes) for status in statuses.values())
    except Exception as exc:  # health must answer
        _log.warning(
            "the promotion status cannot be read: %s",
            scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON),
        )
        return None


# ------------------------------------------------------------------------------------ assembly
@dataclass(slots=True)
class ServingInfo:
    """What ``/v1/health`` reports about the serving wiring (no path leaves the process).

    ``feedback`` is the sink the routes use (``None``: ``feedback_note`` says why);
    ``logger is None`` means its records cannot be used for training. ``loaded`` and
    ``ledger_path`` are what :func:`promotion_health` reads (``None``: no pointer was resolved).
    """

    dtw: DtwHook | None = None
    logger: FeatureLogger | None = None
    skipped_models: tuple[SkippedModel, ...] = ()
    ltr_note: str | None = None
    ship: ShipStatus | None = None
    prewarm: PrewarmHandle | None = None
    feedback: FeedbackSink | None = None
    feedback_note: str | None = None
    loaded: ServingResolution | None = None
    ledger_path: Path | None = None
    mirror: MirrorWiring = field(default_factory=lambda: MirrorWiring())


@dataclass(slots=True)
class Wired:
    """The result of :func:`build_serving`: inject ``reranker`` / ``dtw``, register ``closers``."""

    reranker: Reranker | None
    dtw: DtwHook | None
    info: ServingInfo
    closers: list[Callable[[], None]] = field(default_factory=lambda: [])

    @property
    def feedback(self) -> FeedbackSink | None:
        return self.info.feedback


def build_serving(
    settings: Settings,
    backend: IndexBackend,
    config: ApiConfig,
    *,
    reranker: Reranker | None = None,
    feedback_sink: FeedbackSink | None = None,
) -> Wired:
    """Wire DTW + LTR + feedback (+ the optional log mirror) for the default services.
    ``reranker`` (given by the caller, who owns it) suppresses the LTR wiring; DTW is wired either
    way. ``feedback_sink`` (also owned by the caller) replaces the default sink unless feedback is
    disabled. Models are bound to the lexical scorer ``backend`` declares. Never raises."""
    info = ServingInfo()
    closers: list[Callable[[], None]] = []

    dtw: DtwHook | None = None
    if config.dtw.enabled:
        try:
            workers = config.dtw.workers if config.dtw.workers is not None else settings.workers
            dtw = make_dtw_attach(workers=workers)
        except Exception as exc:
            _log.error("the DTW hook is unavailable: %s", scrub(f"{type(exc).__name__}: {exc}"))
    info.dtw = dtw
    if dtw is not None:
        if config.dtw.prewarm:
            handle = PrewarmHandle(dtw, backend, config.dtw).start()
            info.prewarm = handle
            if not handle.wait(config.dtw.prewarm_wait_sec):
                _log.warning(
                    "dtw prewarm still running after %.0f s: serving with a partial cache",
                    config.dtw.prewarm_wait_sec,
                )
            _stop = handle.stop
        else:
            _stop = _noop

        def close_dtw(dtw: DtwHook = dtw, stop: Callable[[], None] = _stop) -> None:
            stop()
            dtw.clear_cache()

        closers.append(close_dtw)

    mirror = wire_mirror(settings)
    info.mirror = mirror
    closers.extend(mirror.closers)  # appended first: closed AFTER every log writer

    if feedback_sink is not None and config.feedback.enabled:
        info.feedback = feedback_sink
    else:
        feedback = wire_feedback(settings, config.feedback, on_partition=mirror.on_partition)
        info.feedback = feedback.sink
        info.feedback_note = feedback.note
        if feedback.sink is not None:  # appended first: closed AFTER the reranker and logger
            closers.append(feedback.sink.close)

    chosen = reranker
    if reranker is None:
        wiring = wire_ltr(
            settings,
            config.ltr,
            scorer_id=backend_scorer_id(backend),
            on_partition=mirror.on_partition,
        )
        info.logger = wiring.logger
        info.skipped_models = wiring.skipped
        info.ltr_note = wiring.note
        info.ship = wiring.ship
        info.loaded = wiring.loaded
        if wiring.loaded is not None:
            info.ledger_path = PromotionPaths.from_settings(settings).ledger
        if wiring.ship is not None:
            _log.info("ltr serving: %s", wiring.ship.summary())
        if wiring.reranker is not None:
            for line in experiment_lines(wiring.reranker):
                _log.info("ltr serving: %s", line)
        if wiring.logger is not None:
            closers.append(wiring.logger.close)
        if wiring.reranker is not None:
            closers.append(wiring.reranker.close)  # closed BEFORE the logger (reverse order)
        chosen = wiring.reranker
    else:
        info.ltr_note = "the reranker was injected by the caller"
    if info.feedback is not None and info.logger is None:
        _log.warning("%s", _NOT_TRAINABLE)
    return Wired(chosen, dtw, info, closers)


def _noop() -> None:
    return None
