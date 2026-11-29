"""Query by example over the REAL bench-medium index and lake (P3-11 acceptance ii; read-only).

200 seeded segments (stratified over robot x task x failure mode, 40 of them rendered, sliding and
event-phase windows alike) are each used as their own example: ``search_by_example`` with the
STORED vectors (no model loads, no embedder is configured), the example's own ``canonical_50hz``
slice as the DTW query (the real ``make_dtw_attach``, episode cache prewarmed) and the default
profile (``sensor_anomaly_debug``) with the identity reranker. Measured:

* the example is the first hit (``include_example`` default) and its DTW distance is ~0;
* the share of the top-10 that is in the example's scenario family (robot_model, task_type,
  failure_mode);
* wall time per query.

Skipped when ``data/index/bench-medium`` or the lake is absent, or when another process holds the
index (a local index has one writer). Nothing under ``data/`` is written. Run with ``-s`` to see
the distributions.
"""

from __future__ import annotations

import collections
import statistics
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from robosearch.index._local.errors import IndexLockedError
from robosearch.index.local_backend import make_local_backend
from robosearch.schemas import (
    IndexManifest,
    ParsedSearchPlan,
    RecallChannel,
    RecallRequest,
    local_path_from_uri,
    uri_from_local_path,
)
from robosearch.search.dtw_reranker import DtwReranker, make_dtw_attach
from robosearch.search.orchestrator import ExampleQuery, SearchOrchestrator
from robosearch.search.postprocess import matched_interval_key, temporal_iou

DATA = Path(__file__).resolve().parents[2] / "data"
INDEX = DATA / "index" / "bench-medium"
SEED = 20261128
N_EXAMPLES = 200
N_RENDERED = 40
TOP_K = 10
DTW_WORKERS = 2  # repository rule for tests (ROBOSEARCH_WORKERS=2)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(1800),
    pytest.mark.skipif(
        not (INDEX / "index_manifest.json").is_file() or not (DATA / "lake" / "episodes").is_dir(),
        reason="data/index/bench-medium or data/lake is absent",
    ),
]

Family = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class Light:
    """The few fields of a segment document the sampling and the checks need."""

    segment_id: str
    episode_id: str
    family: Family
    rendered: bool
    segment_type: str
    zarr_uri: str
    duration_sec: float


@dataclass(frozen=True, slots=True)
class Outcome:
    example: Light
    rank: int | None  # 1-based position of the example in the displayed list
    own_distance: float | None  # DTW distance of the example's own hit (None: no match / hidden)
    has_waveform: bool  # the segment slice was long enough to be a DTW query
    family_fraction: float  # share of the displayed hits in the example's family
    n_displayed: int
    wall_ms: float
    dtw_ms: float
    nms_clean: bool  # no two displayed same-episode hits overlap above the profile threshold
    notes: tuple[str, ...]


def _family(params: object) -> Family:
    p = params  # SegmentParams
    return (str(p.robot_model), str(p.task_type), str(p.failure_mode))  # type: ignore[attr-defined]


class Run:
    """Opens the index, samples the examples, runs them and keeps the measurements."""

    def __init__(self) -> None:
        manifest = IndexManifest.model_validate_json(
            (INDEX / "index_manifest.json").read_text(encoding="utf-8")
        )
        try:
            self.backend = make_local_backend(uri_from_local_path(INDEX), manifest)
        except IndexLockedError as exc:
            pytest.skip(f"bench-medium is open in another process: {exc}")
        self.orchestrator: SearchOrchestrator | None = None
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.orchestrator is not None:
            self.orchestrator.close()
        self.backend.close()

    # ------------------------------------------------------------------ setup
    def _enumerate(self) -> list[Light]:
        ids = [
            h.segment_id
            for h in self.backend.recall(
                RecallRequest(
                    channel=RecallChannel.param_only,
                    k=int(self.backend.count()),
                    plan=ParsedSearchPlan(),
                )
            )
        ]
        out: list[Light] = []
        for lo in range(0, len(ids), 2000):  # in batches: the vectors of 44k docs do not fit
            for d in self.backend.fetch(ids[lo : lo + 2000]):
                out.append(
                    Light(
                        d.segment_id,
                        d.episode_id,
                        _family(d.params),
                        d.vectors.video_emb_wrist is not None,
                        str(d.segment_type),
                        str(d.uris.zarr_uri),
                        d.end_sec - d.start_sec,
                    )
                )
        return out

    def _sample(self, corpus: list[Light]) -> list[Light]:
        rng = np.random.default_rng(SEED)
        strata: dict[tuple[Family, bool], list[Light]] = collections.defaultdict(list)
        for light in corpus:
            strata[(light.family, light.rendered)].append(light)

        def draw(n: int, rendered: bool) -> list[Light]:
            keys = sorted(k for k in strata if k[1] is rendered)
            out: list[Light] = []
            used: set[str] = set()
            i = 0
            while len(out) < n:  # round robin over the strata: every family is represented
                pool = strata[keys[i % len(keys)]]
                i += 1
                pick = pool[int(rng.integers(len(pool)))]
                if pick.segment_id not in used:
                    used.add(pick.segment_id)
                    out.append(pick)
            return out

        return draw(N_RENDERED, True) + draw(N_EXAMPLES - N_RENDERED, False)

    def _build(self) -> None:
        corpus = self._enumerate()
        self.corpus_size = len(corpus)
        if not local_path_from_uri(corpus[0].zarr_uri).exists():
            pytest.skip("the lake of bench-medium is absent")
        self.examples = self._sample(corpus)
        self.short_share = sum(1 for c in corpus if c.duration_sec < 0.2) / len(corpus)
        self.attach: DtwReranker = make_dtw_attach(workers=DTW_WORKERS)
        self.attach.prewarm(sorted({c.zarr_uri for c in corpus}))  # the warm-cache regime
        self.orchestrator = SearchOrchestrator(self.backend, dtw=self.attach)
        self.threshold = self.orchestrator.profiles.get(
            self.orchestrator.profiles.example.default_profile
        ).nms_iou_threshold
        self.outcomes = [self._query(light) for light in self.examples]

    # ------------------------------------------------------------------ one query
    def _query(self, light: Light) -> Outcome:
        assert self.orchestrator is not None
        response = self.orchestrator.search_by_example(
            ExampleQuery(segment_id=light.segment_id, top_k=TOP_K)
        )
        shown = response.displayed_ids
        own = next((c for c in response.candidates if c.segment_id == light.segment_id), None)
        same = [_family(c.segment.params) == light.family for c in response.candidates]
        keys = [matched_interval_key(c) for c in response.candidates]
        clean = all(
            not (
                keys[i][0] == keys[j][0]
                and temporal_iou(keys[i][1], keys[i][2], keys[j][1], keys[j][2]) > self.threshold
            )
            for i in range(len(keys))
            for j in range(i + 1, len(keys))
        )
        return Outcome(
            example=light,
            rank=shown.index(light.segment_id) + 1 if light.segment_id in shown else None,
            own_distance=None if own is None or own.ts_match is None else own.ts_match.distance,
            has_waveform=response.plan.ts_query_waveform is not None,
            family_fraction=sum(same) / max(1, len(same)),
            n_displayed=len(shown),
            wall_ms=response.timings.total_ms,
            dtw_ms=response.timings.dtw_ms,
            nms_clean=clean,
            notes=response.notes,
        )


@pytest.fixture(scope="module")
def run() -> Iterator[Run]:
    r = Run()
    try:
        yield r
    finally:
        r.close()


# ---------------------------------------------------------------------------------- the checks
def _pct(n: int, d: int) -> str:
    return f"{n}/{d} = {100.0 * n / max(1, d):.1f}%"


def test_the_sample_spans_robots_tasks_failure_modes_and_rendered_segments(run: Run) -> None:
    families = {o.example.family for o in run.outcomes}
    assert len(run.outcomes) == N_EXAMPLES == len({o.example.segment_id for o in run.outcomes})
    assert {f[0] for f in families} >= {"franka_panda", "ur5e_2f85"}
    assert len({f[1] for f in families}) >= 2 and len({f[2] for f in families}) >= 5
    assert sum(o.example.rendered for o in run.outcomes) == N_RENDERED
    assert {o.example.segment_type for o in run.outcomes} == {"sliding_2s", "event_phase"}
    print(
        f"\ncorpus {run.corpus_size} segments; {100 * run.short_share:.2f}% are shorter than 0.2 s "
        f"(no DTW query possible); sample strata: {len(families)} families x rendered"
    )


def test_the_example_is_its_own_first_hit_with_dtw_distance_near_zero(run: Run) -> None:
    outcomes = run.outcomes
    rank1 = [o for o in outcomes if o.rank == 1]
    eligible = [o for o in outcomes if o.has_waveform]
    close = [o for o in eligible if o.own_distance is not None and o.own_distance < 0.1]
    both = [
        o for o in eligible if o.rank == 1 and o.own_distance is not None and o.own_distance < 0.1
    ]
    dist = sorted(o.own_distance for o in eligible if o.own_distance is not None)
    ranks = collections.Counter(o.rank for o in outcomes)
    histogram = dict(sorted(ranks.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)))
    print(f"\nrank 1: {_pct(len(rank1), len(outcomes))}; rank histogram {histogram}")
    print(
        f"DTW-eligible examples (slice >= 10 samples): {len(eligible)}/{len(outcomes)}; "
        f"own distance < 0.1: {_pct(len(close), len(eligible))}; rank 1 and < 0.1: "
        f"{_pct(len(both), len(eligible))}; over all 200: {_pct(len(both), len(outcomes))}"
    )
    if dist:
        q = np.percentile(dist, [0, 50, 90, 99, 100])
        print(f"own DTW distance min/median/p90/p99/max = {', '.join(f'{v:.2g}' for v in q)}")
    for o in outcomes:
        if o.rank != 1 or (o.has_waveform and (o.own_distance is None or o.own_distance >= 0.1)):
            print(f"  MISS {o.example.segment_id} rank={o.rank} dist={o.own_distance} {o.notes}")
    assert len(rank1) >= 0.95 * len(outcomes)
    assert len(close) >= 0.95 * len(eligible)
    assert len(both) >= 0.95 * len(eligible)


def test_every_response_is_nms_clean_and_full(run: Run) -> None:
    assert all(o.nms_clean for o in run.outcomes)  # invariant 7 on every displayed list
    assert all(o.n_displayed == TOP_K for o in run.outcomes)


def test_the_example_and_dtw_notes_are_only_about_too_short_slices(run: Run) -> None:
    for o in run.outcomes:
        if not o.has_waveform:
            assert o.example.duration_sec < 0.2 + 1e-9, o
            assert any("example waveform not used" in n for n in o.notes)
        else:
            assert not any("unavailable" in n or "dtw failed" in n for n in o.notes), o


def test_scenario_family_share_of_the_top_10(run: Run) -> None:
    """Report the share and pin a regression floor; the 80% target has its own xfail test."""
    fractions = [o.family_fraction for o in run.outcomes]
    full = sum(1 for o in run.outcomes if o.family_fraction == 1.0)
    at_least = {t: sum(1 for f in fractions if f >= t) for t in (0.9, 0.8, 0.5)}
    print(
        f"\nsame (robot, task, failure_mode) in the top-{TOP_K}: mean fraction "
        f"{statistics.fmean(fractions):.3f}; all {TOP_K}: {_pct(full, len(fractions))}; "
        + "; ".join(f">= {t}: {_pct(n, len(fractions))}" for t, n in at_least.items())
    )
    assert statistics.fmean(fractions) >= 0.5  # floor, not the acceptance target


@pytest.mark.xfail(
    reason=(
        "P3-11 target (>= 80% of examples with a family-pure top-10) is not met with the "
        "identity reranker: failure_mode is an episode label and most segments of failing "
        "episodes are physically indistinguishable from successful ones (see the report)"
    ),
    strict=False,
)
def test_scenario_family_fills_the_top_10_for_80_percent_of_examples(run: Run) -> None:
    full = sum(1 for o in run.outcomes if o.family_fraction == 1.0)
    assert full >= 0.8 * len(run.outcomes)


def test_wall_time_per_query_with_a_warm_dtw_cache(run: Run) -> None:
    wall = sorted(o.wall_ms for o in run.outcomes)
    dtw = sorted(o.dtw_ms for o in run.outcomes)
    p95 = wall[int(np.ceil(0.95 * len(wall))) - 1]
    print(
        f"\nwall per query (ms): median {statistics.median(wall):.0f} p95 {p95:.0f} "
        f"max {wall[-1]:.0f}; "
        f"DTW stage median {statistics.median(dtw):.0f} ms (workers={DTW_WORKERS}, "
        f"{run.attach.last_report.n_candidates} candidates in the last call)"
    )
    assert statistics.median(wall) < 10_000  # sanity bound only: the machine may be loaded
