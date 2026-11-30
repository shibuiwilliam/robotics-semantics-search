"""L5 implementation of the ``Reranker`` Protocol: features -> score -> log (ADR-0001, ADR-0010).

``LTRReranker.rerank`` computes every feature with ``ltr.features.compute_features`` (the ONLY
mapper, invariant 6) from the candidates and the query vectors the orchestrator logged in
``QueryContext.query_vectors`` (nothing is re-encoded), scores the candidates with the model of
``ctx.plan.ranking_profile`` and returns ALL candidates sorted by score descending, ties by RRF
position (``rrf_score`` descending) and then ``candidate_id`` ascending. The position in that
output is the logged ``rank_pre_postprocess``.

``rank_pre_postprocess`` is the RRF position ONLY in RRF mode (``log_only`` collection). In model
mode it is the serving model's rank (B-32): the RRF baseline rank is not a logged column but is
recoverable from the logged ``rrf_rank_score`` feature (``TrainingFrame.rrf_position``,
``(-rrf_rank_score, candidate_id)``, the ``IdentityReranker`` order), and training-frame building
refuses frames whose ``rank_pre_postprocess`` is not that position.

Tie rule (ADR-0009 D1.5, the ``Reranker`` Protocol text of ``search/ranker.py``): the sort key is
``(-score, -rrf_score, candidate_id)`` in model mode and ``(-rrf_score, candidate_id)`` in RRF
mode. The harness (``_eval.metrics.stable_order``) and the trainer metrics (stable sort over the
RRF-ordered pool) break ties the same way, so serving, evaluation and training agree; with fully
tied scores the model order IS the ``IdentityReranker`` order.

Modes (per query)
    * model mode: the profile has a ``TrainedModel`` and ``log_only`` is off; ``score`` is the
      model prediction and ``model_version`` is ``robosearch-ltr-<profile>:<12 hex of sha256 of
      the model text>``.
    * RRF mode (the data-collection mode and the RRF baseline): no model for the profile
      (``on_missing_model: rrf``), ``log_only: true``, or a model error under
      ``on_model_error: rrf``. The order and scores are exactly those of ``IdentityReranker``
      (``rrf_score`` descending, ties by id) and ``model_version`` is ``None``; features are still
      computed and logged so the next training set accumulates.

Lexical-scorer binding (ADR-0014, ``schemas.model_may_score``)
    A model may rank only the candidates of a backend whose lexical scorer produced its training
    data. ``backend_scorer_id`` is what the serving backend declares (``index.base
    .backend_scorer_id``; the default is the local backend's, ``None`` = undeclared, refused); a
    model without a recorded scorer is ``tantivy-bm25-v1``. A refused model behaves as ABSENT:
    it is neither verified nor scored, the profile serves the RRF order (also under
    ``on_missing_model: raise``: a refusal is never an error), ``model_version`` is ``None``, and
    it is counted (``stats.models_refused``) and logged once, at construction
    (``refused_models`` gives the reasons).

Failure policy (decision recorded here; ``configs/ltr/ranker.yaml`` holds the switches)
    * Duplicate candidate ids raise ``ValueError`` (the Protocol).
    * A model that raises, returns the wrong shape or a non-finite score raises ``RerankerError``
      by default: the orchestrator treats a rerank error as a FAILED search, which is intended,
      because silently serving another order would hide a broken model and poison the
      next training set. ``on_model_error: rrf`` serves the RRF order instead and counts it.
    * A feature failure (e.g. a query vector whose length differs from a stored vector: an
      embedding-space mismatch) raises ``RerankerError`` in model mode; in RRF mode the RRF order
      is served, nothing is logged for the query and ``feature_errors`` is counted.
    * Logging NEVER raises into the search path: every logger call is guarded, and drops / errors
      are only counted (``stats``).

Logging (what is written, and when)
    * the ``QueryLogRecord`` and the persisted query vectors are written at RERANK time (one per
      query; a replayable record exists as soon as the query was served);
    * the per-candidate ``FeatureLog`` rows are held (compactly) in a bounded pending map and
      written once, at ``finalize`` (``rank_displayed`` = 1-based position in ``displayed_ids``,
      ``None`` for the rest). If ``finalize`` never comes, the entry is written with
      ``rank_displayed = None`` when it expires (``pending_ttl_sec``, swept lazily on every call
      and by a daemon reaper thread), when the size cap evicts it (oldest first), when the same
      query id is reranked again, or at ``close()`` / interpreter exit. A SIGKILL loses only the
      still-pending queries (at most ``pending_max_queries``); each flush reason is counted.
    * rows of one query carry the rerank timestamp; a late ``finalize`` after the entry was flushed
      is a counted no-op (the features are gone), so IPW sees ``None`` for such a query.
    * if the logger REFUSES the query record (``log_query`` returns False: queue full, invalid
      input) the candidate rows are not written either: replay needs the query record. Acceptance
      is not durability: if the logger's writer fails the accepted query item afterwards (counted
      in ``LoggerStats.errors``), the candidate rows are still written and are then ORPHANED
      (feature rows without a query record). Readers count them (``ReadStats.orphans``) and
      replay skips them.

Thread safety: ``rerank`` / ``finalize`` / ``close`` may be called from many threads. Features are
pure; each model's ``predict`` runs under a per-model lock; the pending map and counters have their
own locks; flushing happens outside every lock.

Layering: imports L1 ``schemas``, L4 ``search.ranker`` (the Protocol types) and L5 siblings only.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from types import TracebackType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._ranker.config import (
    RankerConfig,
    RankerConfigError,
    default_ranker_config_path,
    load_ranker_config,
)
from robosearch.ltr._ranker.pending import PendingMap, PendingQuery
from robosearch.ltr._ranker.rows import build_feature_logs
from robosearch.ltr._ranker.scorer import scorer_refusal
from robosearch.ltr._ranker.stats import Counters, RankerStats
from robosearch.ltr.feature_logger import FeatureLogger, TrainingFrame
from robosearch.ltr.features import compute_features
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    LEXICAL_SCORER_TANTIVY,
    CandidatePayload,
    RankingProfile,
    feature_names,
    feature_spec_hash,
)
from robosearch.search.ranker import QueryContext, RerankedCandidate

__all__ = [
    "LTRReranker",
    "RankerConfig",
    "RankerConfigError",
    "RankerStats",
    "RerankerError",
    "default_ranker_config_path",
    "load_ranker_config",
    "model_version_of",
    "score_logged_features",
]

_LOG: Final[logging.Logger] = logging.getLogger("robosearch.ltr.ranker")
_NAMES: Final[tuple[str, ...]] = feature_names()
_FLUSH_TIMEOUT_SEC: Final[float] = 10.0
_WARN_EVERY_SEC: Final[float] = 10.0
F64 = NDArray[np.float64]


class RerankerError(RuntimeError):
    """Scoring failed (model error, non-finite score, feature failure, missing model by policy).

    The orchestrator treats it as a failed search.
    """


def _utc_now() -> datetime:
    return datetime.now(UTC)


def model_version_of(model: TrainedModel) -> str:
    """``robosearch-ltr-<profile>:<12 hex of sha256(model text)>``: stable for identical models."""
    digest = hashlib.sha256(model.model_text().encode("utf-8")).hexdigest()[:12]
    return f"robosearch-ltr-{model.profile.value}:{digest}"


@dataclass(eq=False)
class _Loaded:
    model: TrainedModel
    version: str
    lock: threading.Lock


def _verify_model(profile: RankingProfile, model: TrainedModel) -> None:
    """Refuse to start with a model that does not fit the RUNNING ``FEATURE_SPEC``."""
    if model.profile is not profile:
        raise RankerConfigError(
            f"model registered for profile {profile.value!r} was trained for profile "
            f"{model.profile.value!r}"
        )
    if model.spec_hash != feature_spec_hash():
        raise RankerConfigError(
            f"model of profile {profile.value!r} was trained against another FEATURE_SPEC "
            f"(model {model.spec_hash[:12]}, running {feature_spec_hash()[:12]}); retrain it"
        )
    if tuple(model.feature_names) != _NAMES:
        raise RankerConfigError(
            f"model of profile {profile.value!r}: feature names/order differ from FEATURE_SPEC"
        )
    used = tuple(model.used_features)
    unknown = [f for f in used if f not in _NAMES]
    if unknown or len(set(used)) != len(used):
        raise RankerConfigError(
            f"model of profile {profile.value!r}: used feature list is invalid "
            f"(unknown {unknown}, duplicates {len(used) - len(set(used))})"
        )
    n_booster = int(model.booster.num_feature())
    if n_booster != len(used):
        raise RankerConfigError(
            f"model of profile {profile.value!r}: booster has {n_booster} features but "
            f"{len(used)} are listed as used"
        )


def _coerce_config(config: RankerConfig | Mapping[str, object] | None) -> RankerConfig:
    if config is None:
        return load_ranker_config()
    if isinstance(config, RankerConfig):
        return config
    try:
        return RankerConfig.model_validate(dict(config))
    except ValueError as exc:
        raise RankerConfigError(f"invalid reranker config: {exc}") from exc


class LTRReranker:
    """Features -> score -> log; see the module docstring for the contract and policies."""

    def __init__(
        self,
        models: Mapping[RankingProfile, TrainedModel] | None = None,
        logger: FeatureLogger | None = None,
        config: RankerConfig | Mapping[str, object] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = _utc_now,
        backend_scorer_id: str | None = LEXICAL_SCORER_TANTIVY,
    ) -> None:
        self._cfg = _coerce_config(config)
        self._loaded: dict[RankingProfile, _Loaded] = {}
        self._refused: dict[RankingProfile, str] = {}
        for key, model in (models or {}).items():
            profile = RankingProfile(key)
            refusal = scorer_refusal(model, backend_scorer_id)
            if refusal is not None:  # absent for this backend: not verified, never scored
                self._refused[profile] = refusal
                continue
            _verify_model(profile, model)
            self._loaded[profile] = _Loaded(model, model_version_of(model), threading.Lock())
        for profile, refusal in self._refused.items():  # only once construction can succeed
            _LOG.warning(
                "model of profile %s refused (%s): the profile serves the RRF order",
                profile.value,
                refusal,
            )
        self._logger = logger
        self._clock = clock
        self._now = now
        self._pending = PendingMap(self._cfg.pending_max_queries, self._cfg.pending_ttl_sec)
        self._counters = Counters()
        self._counters.bump("models_refused", len(self._refused))
        self._closed = False
        self._close_lock = threading.Lock()
        self._warn_lock = threading.Lock()
        self._last_warn = 0.0
        self._stop = threading.Event()
        self._reaper: threading.Thread | None = None
        if logger is not None and self._cfg.reaper_interval_sec > 0:
            self._reaper = threading.Thread(
                target=_reap,
                args=(weakref.ref(self), self._stop, self._cfg.reaper_interval_sec),
                name="ltr-reranker-reaper",
                daemon=True,
            )
            self._reaper.start()
        _LIVE.add(self)

    # ------------------------------------------------------------------ introspection
    @property
    def config(self) -> RankerConfig:
        return self._cfg

    @property
    def stats(self) -> RankerStats:
        return self._counters.snapshot()

    @property
    def pending_count(self) -> int:
        """Queries served but not yet finalized or flushed."""
        return len(self._pending)

    def model_version(self, profile: RankingProfile) -> str | None:
        """The model version served for ``profile`` (None if the profile has no model, or its
        model was refused for the backend)."""
        loaded = self._loaded.get(profile)
        return None if loaded is None else loaded.version

    @property
    def refused_models(self) -> dict[RankingProfile, str]:
        """``profile -> reason`` of the models refused for the backend's lexical scorer."""
        return dict(self._refused)

    # ------------------------------------------------------------------ Reranker protocol
    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        ids = [c.segment_id for c in candidates]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate candidate ids: {dupes}")
        if not candidates:
            return []
        self.sweep()
        profile = ctx.plan.ranking_profile
        loaded = self._select_model(profile)

        try:
            features = [compute_features(ctx, c) for c in candidates]
        except Exception as exc:
            if loaded is not None:
                raise RerankerError(
                    f"feature computation failed for profile {profile.value!r}: {exc}"
                ) from exc
            self._counters.bump("feature_errors")
            self._counters.bump("queries")
            self._counters.bump("rrf_queries")
            self._warn(f"feature computation failed in RRF mode; query not logged: {exc}")
            return _rrf_order(candidates, None)
        matrix: F64 = np.empty((len(candidates), len(_NAMES)), dtype=np.float64)
        for row, feats in enumerate(features):
            matrix[row] = [feats[name] for name in _NAMES]

        scores: list[float] | None = None
        version: str | None = None
        if loaded is not None:
            try:
                scores = self._predict(loaded, profile, matrix, len(candidates))
                version = loaded.version
            except RerankerError as exc:
                if self._cfg.on_model_error == "raise":
                    raise
                self._counters.bump("model_fallbacks")
                self._warn(f"{exc}; serving the RRF order")
        self._counters.bump("queries")
        self._counters.bump("model_queries" if scores is not None else "rrf_queries")

        if scores is not None:
            order = sorted(
                range(len(candidates)),
                key=lambda i: (-scores[i], -candidates[i].rrf_score, ids[i]),
            )
            ranked_scores = [scores[i] for i in order]
        else:
            order = sorted(range(len(candidates)), key=lambda i: (-candidates[i].rrf_score, ids[i]))
            ranked_scores = [candidates[i].rrf_score for i in order]
        ranked = [
            RerankedCandidate(ids[i], float(score), features[i], version)
            for i, score in zip(order, ranked_scores, strict=True)
        ]
        self._record(ctx, candidates, order, matrix, version)
        return ranked

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        """Write the pending rows of ``ctx.query_id`` with ``rank_displayed`` (never raises)."""
        try:
            self.sweep()
            if self._logger is None:
                return
            entry = self._pending.pop(ctx.query_id)
            if entry is None:
                self._counters.bump("finalize_unknown")
                return
            self._counters.bump("finalized")
            ranks: dict[str, int] = {}
            for position, candidate_id in enumerate(displayed_ids, start=1):
                ranks.setdefault(candidate_id, position)
            self._flush(entry, ranks)
        except Exception as exc:  # bookkeeping must never fail the query
            self._counters.bump("log_errors")
            self._warn(f"finalize failed: {exc}")

    # ------------------------------------------------------------------ lifecycle
    def sweep(self) -> int:
        """Flush the entries older than the TTL (``rank_displayed`` None); returns their number."""
        if self._logger is None:
            return 0
        expired = self._pending.pop_expired(self._clock())
        for entry in expired:
            self._counters.bump("flushed_on_expiry")
            self._flush(entry, None)
        return len(expired)

    def close(self) -> None:
        """Flush everything still pending and stop the reaper. Idempotent; does NOT close the
        logger (the caller owns it), but waits (bounded) until its queue is written."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        reaper = self._reaper
        if reaper is not None and reaper is not threading.current_thread():
            reaper.join(timeout=_FLUSH_TIMEOUT_SEC)
        for entry in self._pending.close():
            self._counters.bump("flushed_on_close")
            self._flush(entry, None)
        if self._logger is not None:
            try:
                self._logger.flush(_FLUSH_TIMEOUT_SEC)
            except Exception as exc:
                self._counters.bump("log_errors")
                self._warn(f"logger flush at close failed: {exc}")

    def __enter__(self) -> LTRReranker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ internals
    def _select_model(self, profile: RankingProfile) -> _Loaded | None:
        if self._cfg.log_only:
            return None
        loaded = self._loaded.get(profile)
        if (
            loaded is None
            and profile not in self._refused
            and self._cfg.on_missing_model == "raise"
        ):
            raise RerankerError(f"no model loaded for profile {profile.value!r}")
        return loaded

    def _predict(
        self, loaded: _Loaded, profile: RankingProfile, matrix: F64, n: int
    ) -> list[float]:
        try:
            with loaded.lock:
                raw = loaded.model.predict(matrix, num_threads=self._cfg.predict_num_threads)
        except Exception as exc:
            raise RerankerError(f"model for profile {profile.value!r} failed: {exc}") from exc
        out = np.asarray(raw, dtype=np.float64)
        if out.shape != (n,):
            raise RerankerError(
                f"model for profile {profile.value!r} returned shape {out.shape}, expected ({n},)"
            )
        if not bool(np.isfinite(out).all()):
            bad = int((~np.isfinite(out)).sum())
            raise RerankerError(
                f"model for profile {profile.value!r} produced {bad} non-finite score(s)"
            )
        return out.tolist()

    def _record(
        self,
        ctx: QueryContext,
        candidates: Sequence[CandidatePayload],
        order: Sequence[int],
        matrix: F64,
        version: str | None,
    ) -> None:
        """Log the query record now and park the candidate rows (never raises)."""
        logger = self._logger
        if logger is None:
            return
        if self._closed:
            self._counters.bump("late_after_close")
            return
        try:
            timestamp = self._now()
            ref = logger.ref_for(ctx.query_id) if ctx.query_vectors else None
            record = ctx.to_log_record(
                timestamp=timestamp,
                manifest_feature_spec_hash=feature_spec_hash(),
                model_version=version,
                query_vectors_ref=ref,
                query_text=ctx.query_text,
            )
            if not logger.log_query(record, ctx.query_vectors or None):
                self._counters.bump("log_dropped")
                return  # without its query record the rows could not be replayed
            ordered = np.ascontiguousarray(matrix[np.asarray(order, dtype=np.int64)])
            entry = PendingQuery(
                query_id=ctx.query_id,
                profile=ctx.plan.ranking_profile,
                model_version=version,
                timestamp=timestamp,
                created=self._clock(),
                candidate_ids=tuple(candidates[i].segment_id for i in order),
                feature_names=_NAMES,
                features=ordered,
                inputs=tuple(candidates[i].inputs() for i in order),
            )
            accepted, superseded, expired, evicted = self._pending.add(entry, entry.created)
        except Exception as exc:
            self._counters.bump("log_errors")
            self._warn(f"could not log query {ctx.query_id!r}: {exc}")
            return
        if not accepted:
            self._counters.bump("late_after_close")
            return
        for old, counter in (
            *((e, "flushed_on_expiry") for e in expired),
            *(() if superseded is None else ((superseded, "superseded"),)),
            *((e, "flushed_on_cap") for e in evicted),
        ):
            self._counters.bump(counter)
            self._flush(old, None)

    def _flush(self, entry: PendingQuery, ranks: Mapping[str, int] | None) -> None:
        """Write the rows of ``entry`` (guarded: failures are counted, never raised)."""
        logger = self._logger
        if logger is None:
            return
        try:
            if not logger.log_candidates(build_feature_logs(entry, ranks)):
                self._counters.bump("log_dropped")
        except Exception as exc:
            self._counters.bump("log_errors")
            self._warn(f"could not log the candidates of query {entry.query_id!r}: {exc}")

    def _warn(self, message: str) -> None:
        """Rate-limited warning (this module never logs absolute paths or secrets)."""
        with self._warn_lock:
            now = time.monotonic()
            if self._last_warn != 0.0 and now - self._last_warn < _WARN_EVERY_SEC:
                return
            self._last_warn = now
        _LOG.warning("%s", message)


def _rrf_order(
    candidates: Sequence[CandidatePayload], version: str | None
) -> list[RerankedCandidate]:
    """The ``IdentityReranker`` order (``rrf_score`` descending, ties by id), no features."""
    ordered = sorted(candidates, key=lambda c: (-c.rrf_score, c.segment_id))
    return [RerankedCandidate(c.segment_id, c.rrf_score, None, version) for c in ordered]


def _reap(
    owner: weakref.ReferenceType[LTRReranker], stop: threading.Event, interval: float
) -> None:
    """Reaper thread body: sweep expired entries until the reranker closes or is collected."""
    while not stop.wait(interval):
        reranker = owner()
        if reranker is None:
            return
        try:
            reranker.sweep()
        except Exception:  # sweep() already guards its flushes; stay alive regardless
            _LOG.exception("reranker reaper sweep failed")
        del reranker


_LIVE: weakref.WeakSet[LTRReranker] = weakref.WeakSet()


def _close_all_rerankers() -> None:
    for reranker in list(_LIVE):
        try:
            reranker.close()
        except Exception:
            _LOG.exception("reranker close at exit failed")


atexit.register(_close_all_rerankers)  # registered after feature_logger's: runs BEFORE its close


def score_logged_features(
    model: TrainedModel, frames: Iterable[TrainingFrame], *, num_threads: int | None = None
) -> dict[str, F64]:
    """Offline scores of logged queries: ``{query_id: scores in the frame's candidate order}``.

    The serving-parity oracle: applies ``model`` to the LOGGED feature matrix of each
    ``TrainingFrame`` (candidates ordered by ``rank_pre_postprocess``), exactly what training and
    evaluation see. Refuses a frame of another profile or another feature layout.
    """
    out: dict[str, F64] = {}
    for frame in frames:
        if frame.ranking_profile != model.profile.value:
            raise ValueError(
                f"frame {frame.query_id!r} was served for profile {frame.ranking_profile!r}, "
                f"the model is for {model.profile.value!r}"
            )
        if tuple(frame.feature_names) != tuple(model.feature_names):
            raise ValueError(
                f"frame {frame.query_id!r}: logged feature names/order differ from the model's"
            )
        out[frame.query_id] = model.predict(frame.features, num_threads=num_threads)
    return out
