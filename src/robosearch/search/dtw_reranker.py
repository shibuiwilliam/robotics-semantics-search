"""Exact Subsequence DTW reranking (layer C of the 3-layer time-series search, CLAUDE.md 4.6).

``make_dtw_attach`` builds the ``DtwAttach`` hook of the orchestrator: for the fused candidates
it reads the ``canonical_50hz`` slice around each candidate segment (grouped per episode, one
read per episode, episodes in parallel threads), runs the nogil Numba kernel and returns raw
measurements as ``TsMatch`` (invariant 6: only ``ltr/features.py`` turns them into features).

* Times: ``match_start_sec`` / ``match_end_sec`` are seconds from episode start taken from the
  STORED ``time`` labels of the 50 Hz samples (invariant 2). ``match_end_sec`` is the label of
  the last matched sample plus one 50 Hz period (the half-open end of that sample's block).
* Window: the desired window (segment +- ``pad_sec``, extended to ``min_query_ratio`` x the query,
  capped at ``window.max_window_sec``, ``features.candidate_window``) is SHIFTED into the episode
  when it sticks out over the start or end (``features.fit_window``): its length stays
  ``min(desired, episode length)``, so a query longer than a segment at the episode edge still
  has room to match. A candidate whose desired window misses the episode entirely maps to ``None``.
* Output contract of the raw measurements (``ltr/features.py`` maps them; invariant 6):

  - ``channel_distances`` has one entry for EVERY configured channel (``dtw.yaml: channels``;
    ``ee_lin_vel_norm`` included when configured). A channel the query measures holds the mean
    clipped cost along the optimal path (scale units, in ``[0, cost_clip]``). A channel the
    query did not supply (query ~0 everywhere in it, ``query.inactive_level_scaled``) is not part
    of the distance and holds ``unmeasured.distance_fill`` (default 4.0 = ``cost_clip``, the worst
    possible value, never a 'perfect' 0.0). Such a value is exactly ``distance_fill``; a measured
    channel never exceeds ``cost_clip`` <= ``distance_fill``.
  - ``xcorr_peak`` ALWAYS has ``{total_normal_force_n: peak}`` (the configured xcorr channel).
    ``peak`` is the normalized peak cross-correlation in ``[-1, 1]`` (see ``features.xcorr_peak``)
    and ``unmeasured.xcorr_fill`` (default 0.0 = no evidence) when it is undefined: no force in
    the query, the force channel unmeasured, or a flat query/matched trace.
  - ``TsMatch.distance`` is computed over the measured channels only (unchanged).
* A candidate whose episode cannot be read, whose window is empty or has no match maps to
  ``None``; it is counted in :attr:`DtwReranker.last_report` and never fails the batch.
* Handles: every episode is opened and closed inside the worker (``with``); no handle is kept
  between calls and the thread pool lives for one call. Output does not depend on thread timing.
* Cache (``cache.max_mb``, 0 = off): whole-episode ``canonical_50hz`` arrays (a few tens of KB
  each) of recently used episodes, so repeated candidates skip the Zarr hop entirely. A cold
  read costs ~5 hops onto zarr's single I/O loop per episode (threads scale poorly); an episode
  longer than ``cache.max_episode_samples`` is read per window and never cached.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import CandidatePayload, TsMatch
from robosearch.schemas.raw import CANONICAL_CHANNELS, CANONICAL_DOWNSAMPLE_FACTOR
from robosearch.search._dtw.cache import EpisodeSeries, SeriesCache
from robosearch.search._dtw.config import DtwConfig, DtwConfigError, load_dtw_config
from robosearch.search._dtw.features import (
    PreparedQuery,
    candidate_window,
    fit_window,
    prepare_query,
    series_features,
    xcorr_peak,
)
from robosearch.search._dtw.kernel import DtwMatch, subsequence_dtw
from robosearch.search.ranker import QueryContext
from robosearch.storage.zarr_store import DEFAULT_WINDOW_ATOL_SEC, open_telemetry

__all__ = [
    "DtwConfig",
    "DtwConfigError",
    "DtwReport",
    "DtwReranker",
    "load_dtw_config",
    "make_dtw_attach",
]

_log = logging.getLogger(__name__)

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DtwReport:
    """Outcome counters of the last batch (candidates are counted once each)."""

    n_candidates: int = 0
    n_episodes: int = 0
    n_matched: int = 0
    n_no_match: int = 0  # empty window, too short, no varying query, ...
    n_read_failed: int = 0  # the episode could not be opened or read
    n_cache_hits: int = 0  # episodes served from the in-memory cache
    query_rejected: bool = False  # the whole query waveform was unusable
    elapsed_ms: float = 0.0
    workers: int = 0


@dataclass(frozen=True, slots=True)
class _Job:
    """A candidate with its DESIRED window (not yet fitted into the episode)."""

    segment_id: str
    t0: float
    t1: float


@dataclass(frozen=True, slots=True)
class _EpisodeResult:
    matches: dict[str, TsMatch | None]
    failed: bool
    cache_hit: bool = False


class DtwReranker:
    """Callable ``DtwAttach``: ``(ctx, candidates) -> {segment_id: TsMatch | None}``."""

    def __init__(self, config: DtwConfig, *, workers: int | None = None) -> None:
        self._cfg = config
        self._workers = config.io.workers if workers is None else int(workers)
        if self._workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        self._lock = threading.Lock()
        self._report = DtwReport()
        self._cache = SeriesCache(int(config.cache.max_mb * 1024 * 1024))

    @property
    def config(self) -> DtwConfig:
        return self._cfg

    @property
    def last_report(self) -> DtwReport:
        """Counters of the most recent call (calls from several threads: the last to finish)."""
        with self._lock:
            return self._report

    def prewarm(self, uris: Iterable[str]) -> int:
        """Load the episodes at ``uris`` into the cache (e.g. at server start); returns how many
        are cached afterwards. Unreadable episodes are skipped; a disabled cache loads nothing."""
        if not self._cache.enabled:
            return 0
        todo = sorted({u for u in uris if self._cache.get(u) is None})

        def load(uri: str) -> None:
            try:
                self._load(uri, [])
            except Exception as exc:
                _log.debug("dtw: cannot prewarm an episode: %s: %s", type(exc).__name__, exc)

        workers = min(self._workers, len(todo))
        if workers <= 1:
            for uri in todo:
                load(uri)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dtw") as pool:
                list(pool.map(load, todo))
        return len(self._cache)

    def clear_cache(self) -> None:
        """Forget cached episodes (call after the lake was rewritten in place)."""
        self._cache.clear()

    def __call__(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> Mapping[str, TsMatch | None]:
        t_start = time.perf_counter()
        cfg = self._cfg
        out: dict[str, TsMatch | None] = {c.segment_id: None for c in candidates}
        query = prepare_query(ctx.ts_query_waveform, cfg)
        if query is None or not candidates:
            self._finish(out, t_start, 0, 0, 0, 0, rejected=query is None and bool(candidates))
            return out

        by_uri: dict[str, list[_Job]] = defaultdict(list)
        for cand in candidates:
            seg = cand.segment
            t0, t1 = candidate_window(seg.start_sec, seg.end_sec, query.duration_sec, cfg)
            by_uri[str(seg.uris.zarr_uri)].append(_Job(cand.segment_id, t0, t1))
        tasks = sorted(by_uri.items())  # deterministic order, independent of the input order

        def run(item: tuple[str, list[_Job]]) -> _EpisodeResult:
            return self._episode(item[0], item[1], query)

        workers = min(self._workers, len(tasks))
        if workers <= 1:
            results = [run(t) for t in tasks]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dtw") as pool:
                results = list(pool.map(run, tasks))
        failed_candidates = 0
        hits = 0
        for (_, jobs), res in zip(tasks, results, strict=True):
            out.update(res.matches)
            hits += int(res.cache_hit)
            if res.failed:
                failed_candidates += len(jobs)
        self._finish(out, t_start, len(tasks), failed_candidates, hits, workers, rejected=False)
        return out

    # ------------------------------------------------------------------------------ internals
    def _finish(
        self,
        out: Mapping[str, TsMatch | None],
        t_start: float,
        n_episodes: int,
        n_failed: int,
        n_cache_hits: int,
        workers: int,
        *,
        rejected: bool,
    ) -> None:
        n_matched = sum(1 for m in out.values() if m is not None)
        report = DtwReport(
            n_candidates=len(out),
            n_episodes=n_episodes,
            n_matched=n_matched,
            n_no_match=len(out) - n_matched - n_failed,
            n_read_failed=n_failed,
            n_cache_hits=n_cache_hits,
            query_rejected=rejected,
            elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
            workers=workers,
        )
        with self._lock:
            self._report = report
        if n_failed or rejected:
            _log.warning(
                "dtw: %d of %d candidates unreadable, query rejected=%s",
                n_failed,
                len(out),
                rejected,
            )

    def _load(self, uri: str, jobs: list[_Job]) -> tuple[EpisodeSeries, bool]:
        """The 50 Hz series covering every job window of the episode (and whether it was cached)."""
        cached = self._cache.get(uri)
        if cached is not None:
            return cached, True
        cfg = self._cfg
        with open_telemetry(uri) as reader:
            n_50hz = reader.n_steps // CANONICAL_DOWNSAMPLE_FACTOR
            if n_50hz == 0:
                span = (0.0, 0.0)
            else:  # label span of the 50 Hz axis, one period past the last label
                time_axis = reader.time
                span = (
                    float(time_axis[0]),
                    float(time_axis[CANONICAL_DOWNSAMPLE_FACTOR * (n_50hz - 1)])
                    + 1.0 / cfg.sample_rate_hz,
                )
            whole = self._cache.enabled and n_50hz <= cfg.cache.max_episode_samples
            if whole:  # one read of the (small) whole array, labels from the stored time axis
                lo_sec = span[0] - 1.0
                hi_sec = span[1] + 1.0
            else:
                fitted = [w for j in jobs if (w := fit_window(j.t0, j.t1, *span)) is not None]
                lo_sec = min((w[0] for w in fitted), default=span[0])
                hi_sec = max((w[1] for w in fitted), default=span[0])
            window = reader.read_window_50hz(lo_sec, hi_sec)
        series = EpisodeSeries(window.time, window.arrays["canonical_50hz"], span)
        if whole:
            self._cache.put(uri, series)
        return series, False

    def _episode(self, uri: str, jobs: list[_Job], query: PreparedQuery) -> _EpisodeResult:
        """All candidates of one episode: one load, one kernel run each."""
        none: dict[str, TsMatch | None] = {j.segment_id: None for j in jobs}
        try:
            series, hit = self._load(uri, jobs)
        except Exception as exc:  # one bad episode must not fail the batch
            _log.debug("dtw: cannot read an episode: %s: %s", type(exc).__name__, exc)
            return _EpisodeResult(none, failed=True)
        labels, raw = series.labels, series.canonical
        matches: dict[str, TsMatch | None] = {}
        for job in jobs:
            fitted = fit_window(job.t0, job.t1, *series.span)
            if fitted is None:
                matches[job.segment_id] = None
                continue
            lo = int(np.searchsorted(labels, fitted[0] - DEFAULT_WINDOW_ATOL_SEC, side="left"))
            hi = int(np.searchsorted(labels, fitted[1] - DEFAULT_WINDOW_ATOL_SEC, side="left"))
            matches[job.segment_id] = self._match(raw[lo:hi], labels[lo:hi], query, self._cfg)
        return _EpisodeResult(matches, failed=False, cache_hit=hit)

    @staticmethod
    def _match(
        raw: F32,
        labels: F64,
        query: PreparedQuery,
        cfg: DtwConfig,
    ) -> TsMatch | None:
        if raw.shape[0] == 0:
            return None
        feats = series_features(raw, cfg, query.channels)
        found: DtwMatch | None = subsequence_dtw(
            query.features,
            feats,
            band_ratio=cfg.band_ratio,
            weights=query.weights,
            cost_clip=cfg.cost_clip,
            min_query_range=max(cfg.query.min_range_scaled, 1e-12),
        )
        if found is None:
            return None
        step = (
            float(np.median(np.diff(labels))) if labels.shape[0] > 1 else 1.0 / cfg.sample_rate_hz
        )
        start_sec = float(labels[found.start])
        end_sec = float(labels[found.end]) + step
        peak: float | None = None
        if query.force is not None:
            peak = xcorr_peak(
                query.force,
                np.asarray(
                    raw[found.start : found.end + 1, CANONICAL_CHANNELS.index(cfg.xcorr.channel)],
                    dtype=np.float64,
                ),
                int(cfg.xcorr.max_lag_sec * cfg.sample_rate_hz + 1e-9),
            )
        fill = cfg.unmeasured
        measured = dict(zip(query.channels, found.channel_costs, strict=True))
        return TsMatch(
            distance=found.distance,
            match_start_sec=start_sec,
            match_end_sec=end_sec,
            channel_distances={
                name: float(measured[name]) if name in measured else fill.distance_fill
                for name in cfg.channel_names
            },
            xcorr_peak={cfg.xcorr.channel: fill.xcorr_fill if peak is None else peak},
        )


def make_dtw_attach(
    config: DtwConfig | Path | str | None = None, *, workers: int | None = None
) -> DtwReranker:
    """Build the orchestrator's ``DtwAttach`` hook.

    ``config``: a validated :class:`DtwConfig`, a path to a ``dtw.yaml`` or ``None`` for
    ``configs/search/dtw.yaml``. ``workers`` overrides ``io.workers`` (thread count of the
    per-episode reads and kernels).
    """
    cfg = config if isinstance(config, DtwConfig) else load_dtw_config(config)
    return DtwReranker(cfg, workers=workers)
