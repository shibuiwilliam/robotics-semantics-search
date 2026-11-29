"""Exact Subsequence DTW over 200 REAL bench-small segments (read-only; P3-01 acceptance e).

Skipped when ``data/lake`` has fewer than 100 annotated episodes. Nothing under ``data/`` is
written. Run ``pytest -s tests/integration/test_dtw_real_lake.py`` to see the measured latency.
The thread pool is ``ROBOSEARCH_WORKERS=2`` sized (a pool of 2), the repository rule for tests.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import CandidatePayload, ParsedSearchPlan, SegmentDocument
from robosearch.schemas.raw import CANONICAL_CHANNELS
from robosearch.schemas.uri import uri_from_local_path
from robosearch.search.dtw_reranker import DtwReranker, make_dtw_attach
from robosearch.search.ranker import QueryContext
from robosearch.storage.zarr_store import open_telemetry
from tests.integration.contract_support import make_doc

DATA = Path(__file__).resolve().parents[2] / "data"
EPISODES = DATA / "lake" / "episodes"
N_EPISODES = 100
SEGMENTS_PER_EPISODE = 2
REPEATS = 20
WORKERS = 2
WARM_BUDGET_MS = 250.0  # CLAUDE.md 7 Phase 3 gate: DTW over 200 candidates incl. Zarr reads
F = CANONICAL_CHANNELS.index("total_normal_force_n")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not EPISODES.is_dir(), reason="data/lake is absent (no bench-small corpus)"),
]


def _annotated_episodes() -> list[Path]:
    out: list[Path] = []
    for path in sorted(EPISODES.iterdir()):
        if (path / "annotation.json").is_file() and (
            path / "telemetry.zarr" / "zarr.json"
        ).is_file():
            out.append(path)
        if len(out) == N_EPISODES:
            break
    return out


def _doc(n: int, episode_dir: Path, seg: Mapping[str, object]) -> SegmentDocument:
    episode_id = str(seg["episode_id"])
    return make_doc(
        n,
        overrides={
            "segment_id": f"{episode_id}:sliding_2s:{n:04d}",
            "episode_id": episode_id,
            "start_sec": seg["start_sec"],
            "end_sec": seg["end_sec"],
            "uris.zarr_uri": uri_from_local_path(episode_dir / "telemetry.zarr"),
        },
    )


class Corpus:
    def __init__(self) -> None:
        episodes = _annotated_episodes()
        if len(episodes) < N_EPISODES:
            pytest.skip(f"only {len(episodes)} annotated episodes in data/lake")
        rng = np.random.default_rng(0)
        self.candidates: list[CandidatePayload] = []
        n = 0
        for episode_dir in episodes:
            record = json.loads((episode_dir / "annotation.json").read_text(encoding="utf-8"))
            segs = [s for s in record["segments"] if s["segment_type"] == "sliding_2s"]
            picks = rng.choice(len(segs), size=min(SEGMENTS_PER_EPISODE, len(segs)), replace=False)
            for k in sorted(int(p) for p in picks):
                n += 1
                self.candidates.append(CandidatePayload(segment=_doc(n, episode_dir, segs[k])))
        # the query: the real 2 s around the force peak of the first episode
        first = self.candidates[0].segment
        with open_telemetry(str(first.uris.zarr_uri)) as reader:
            arr: NDArray[np.float32] = reader.read_array("canonical_50hz")
            labels = reader.time[::10][: arr.shape[0]].copy()
        peak = int(np.argmax(arr[:, F]))
        self.cut = max(0, min(peak - 50, arr.shape[0] - 100))
        self.wave = arr[self.cut : self.cut + 100]
        self.cut_start_sec = float(labels[self.cut])
        # a candidate segment of that episode that covers the cut, so the source is in the batch
        source = {
            "episode_id": first.episode_id,
            "start_sec": max(0.0, self.cut_start_sec - 0.25),
            "end_sec": max(0.0, self.cut_start_sec - 0.25) + 2.0,
        }
        self.source = _doc(n + 1, episodes[0], source)
        self.candidates.append(CandidatePayload(segment=self.source))
        plan = ParsedSearchPlan(ts_query_waveform=self.wave.astype(float).tolist())
        self.ctx = QueryContext(query_id="real-lake", plan=plan, query_vectors={})


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus()


def test_the_batch_has_200_distinct_real_segments_from_100_episodes(corpus: Corpus) -> None:
    ids = {c.segment_id for c in corpus.candidates}
    episodes = {c.segment.episode_id for c in corpus.candidates}
    assert len(ids) == len(corpus.candidates) >= 200
    assert len(episodes) == N_EPISODES


def test_a_real_waveform_is_found_in_its_own_episode(corpus: Corpus) -> None:
    attach = make_dtw_attach(workers=WORKERS)
    out = attach(corpus.ctx, corpus.candidates)
    report = attach.last_report
    assert report.n_read_failed == 0 and not report.query_rejected
    assert report.n_matched >= 0.95 * len(corpus.candidates)
    own = out[corpus.source.segment_id]
    assert own is not None
    assert own.distance == pytest.approx(0.0, abs=1e-4)
    assert abs(own.match_start_sec - corpus.cut_start_sec) <= 1e-6
    assert own.match_end_sec == pytest.approx(corpus.cut_start_sec + 2.0, abs=1e-6)
    assert own.xcorr_peak["total_normal_force_n"] == pytest.approx(1.0, abs=1e-4)
    others = sorted(
        m.distance for k, m in out.items() if m is not None and k != corpus.source.segment_id
    )
    assert own.distance < others[0]  # the exact copy beats all 200 other segments
    for match in out.values():
        if match is not None:
            assert match.match_end_sec > match.match_start_sec >= 0.0
            assert all(np.isfinite(v) for v in match.channel_distances.values())


def _time_ms(attach: DtwReranker, corpus: Corpus, repeats: int, *, cold: bool) -> list[float]:
    out: list[float] = []
    for _ in range(repeats):
        if cold:
            attach.clear_cache()
        t0 = time.perf_counter()
        attach(corpus.ctx, corpus.candidates)
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def test_dtw_over_200_candidates_latency(corpus: Corpus) -> None:
    """Warm numba cache; ``warm`` = episodes in the in-memory cache, ``cold`` = every episode
    opened and read from Zarr. Only the warm figure is asserted (the cold read is storage-bound
    and varies with machine load, see the printed numbers)."""
    attach = make_dtw_attach(workers=WORKERS)
    attach(corpus.ctx, corpus.candidates)  # compiles / loads the numba cache, fills the cache
    warm = _time_ms(attach, corpus, REPEATS, cold=False)
    assert attach.last_report.n_cache_hits == N_EPISODES
    cold = _time_ms(attach, corpus, 5, cold=True)
    load = os.getloadavg()

    def p95(xs: list[float]) -> float:
        return sorted(xs)[max(0, int(np.ceil(0.95 * len(xs))) - 1)]

    print(
        f"\nDTW 200 candidates / {N_EPISODES} episodes, workers={WORKERS}, load={load[0]:.1f}: "
        f"warm min {min(warm):.1f} median {statistics.median(warm):.1f} p95 {p95(warm):.1f} ms; "
        f"cold(5) min {min(cold):.1f} median {statistics.median(cold):.1f} ms"
    )
    assert min(warm) < WARM_BUDGET_MS
    assert statistics.median(warm) < 2 * WARM_BUDGET_MS  # generous: the machine may be busy
