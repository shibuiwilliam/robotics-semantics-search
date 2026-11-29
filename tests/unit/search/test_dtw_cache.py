"""The episode series cache: LRU bound, determinism with and without it, prewarm."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.search._dtw.cache import EpisodeSeries, SeriesCache
from robosearch.search._dtw.config import load_dtw_config
from robosearch.search.dtw_reranker import make_dtw_attach
from tests.unit.search.test_dtw_attach import candidate, context, pattern, write

pytestmark = pytest.mark.unit


def series(n: int) -> EpisodeSeries:
    return EpisodeSeries(
        np.arange(n, dtype=np.float64), np.zeros((n, 16), dtype=np.float32), (0.0, float(n))
    )


def test_lru_evicts_the_least_recently_used_within_the_byte_bound() -> None:
    one = series(10).nbytes
    cache = SeriesCache(2 * one)
    cache.put("a", series(10))
    cache.put("b", series(10))
    assert cache.get("a") is not None  # touch a: b is now the oldest
    cache.put("c", series(10))
    assert cache.get("b") is None and cache.get("a") is not None and cache.get("c") is not None
    assert len(cache) == 2 and cache.nbytes == 2 * one
    cache.put("c", series(10))  # replacing does not double count
    assert cache.nbytes == 2 * one
    cache.put("big", series(1000))  # larger than the whole cache: not stored
    assert cache.get("big") is None
    cache.clear()
    assert len(cache) == 0 and cache.nbytes == 0


def test_disabled_cache_stores_nothing_and_entries_are_read_only() -> None:
    cache = SeriesCache(0)
    cache.put("a", series(3))
    assert not cache.enabled and cache.get("a") is None
    entry = series(3)
    with pytest.raises(ValueError, match="read-only"):
        entry.canonical[0, 0] = 1.0


def test_results_are_identical_cold_warm_and_without_a_cache(tmp_path: Path) -> None:
    uris = [write(tmp_path, n, plant=200 + 10 * n, seed=n) for n in range(1, 4)]
    cands = [candidate(n, n, uris[n - 1], 4.25) for n in range(1, 4)]
    ctx = context(pattern())
    cfg = load_dtw_config()
    cached = make_dtw_attach(cfg, workers=2)
    cold = cached(ctx, cands)
    assert cached.last_report.n_cache_hits == 0
    warm = cached(ctx, cands)
    assert cached.last_report.n_cache_hits == 3
    off = make_dtw_attach(cfg.with_cache_mb(0), workers=2)
    uncached = off(ctx, cands)
    assert off.last_report.n_cache_hits == 0
    for key, value in cold.items():
        a, b, c = value, warm[key], uncached[key]
        assert a is not None and b is not None and c is not None
        assert a.model_dump() == b.model_dump() == c.model_dump()
    cached.clear_cache()
    cached(ctx, cands)
    assert cached.last_report.n_cache_hits == 0


def test_prewarm_loads_episodes_and_skips_unreadable_ones(tmp_path: Path) -> None:
    uris = [write(tmp_path, n, plant=200, seed=n) for n in range(1, 4)]
    attach = make_dtw_attach(workers=2)
    loaded = attach.prewarm([*uris, str(tmp_path / "missing" / "telemetry.zarr")])
    assert loaded == 3
    attach(context(pattern()), [candidate(1, 1, uris[0], 4.25)])
    assert attach.last_report.n_cache_hits == 1
    off = make_dtw_attach(load_dtw_config().with_cache_mb(0))
    assert off.prewarm(uris) == 0


def test_an_episode_longer_than_the_cache_limit_is_read_per_window(tmp_path: Path) -> None:
    uri = write(tmp_path, 1, plant=200, seed=1)
    cfg = load_dtw_config()
    small = cfg.model_copy(
        update={"cache": cfg.cache.model_copy(update={"max_episode_samples": 100})}
    )
    attach = make_dtw_attach(small, workers=1)
    out = attach(context(pattern()), [candidate(1, 1, uri, 4.25)])
    match = next(iter(out.values()))
    assert match is not None and match.distance == pytest.approx(0.0, abs=1e-5)
    attach(context(pattern()), [candidate(1, 1, uri, 4.25)])
    assert attach.last_report.n_cache_hits == 0  # never cached
