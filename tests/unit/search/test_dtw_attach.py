"""``make_dtw_attach`` end to end on small Zarr episodes written with ``write_episode``."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import CandidatePayload, ParsedSearchPlan, TsMatch
from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS
from robosearch.schemas.uri import uri_from_local_path
from robosearch.search._dtw.config import load_dtw_config
from robosearch.search.dtw_reranker import DtwReranker, make_dtw_attach
from robosearch.search.orchestrator import DtwAttach
from robosearch.search.ranker import QueryContext
from robosearch.storage import zarr_store as zs
from tests.integration.contract_support import episode_id_of, make_doc

pytestmark = pytest.mark.unit

F = CANONICAL_CHANNELS.index("total_normal_force_n")
SLIP = CANONICAL_CHANNELS.index("max_slip_vel_mps")
STEPS = 5000  # 10 s at 500 Hz -> 500 canonical_50hz samples
T_OFFSET = 0.25  # stored time does not start at 0: seconds must come from the labels
PATTERN_AT = 200  # 50 Hz sample index of the planted pattern (4.0 s after the first label)
M = 100


def pattern() -> NDArray[np.float32]:
    """A 2 s force spike (40 N) followed by a slip burst; 100 samples at 50 Hz."""
    t = np.arange(M, dtype=np.float64)
    w = np.zeros((M, C_CANON))
    w[:, F] = 40.0 * np.exp(-0.5 * ((t - 30.0) / 4.0) ** 2) + 5.0
    w[:, SLIP] = 0.3 * np.exp(-0.5 * ((t - 60.0) / 5.0) ** 2)
    return w.astype(np.float32)


def background(rng: np.random.Generator) -> NDArray[np.float64]:
    n = STEPS // 10
    out = np.zeros((n, C_CANON))
    smooth = np.convolve(rng.normal(size=n + 20), np.ones(10) / 10.0, mode="same")[10 : n + 10]
    out[:, F] = 8.0 + 2.0 * smooth
    out[:, SLIP] = 0.01 * np.abs(smooth)
    return out


def write(tmp_path: Path, n: int, *, plant: int | None, seed: int) -> str:
    rng = np.random.default_rng(seed)
    base = background(rng)
    if plant is not None:
        base[plant : plant + M] = pattern()
    canonical = np.repeat(base, 10, axis=0).astype(np.float32)  # 50 Hz block mean == base
    t = T_OFFSET + np.arange(STEPS, dtype=np.float64) * 0.002
    zeros = np.zeros((STEPS, 4), dtype=np.float32)
    arrays = zs.EpisodeArrays.from_buffers(
        time=t,
        qpos=zeros,
        qvel=zeros,
        qacc=zeros,
        ctrl=zeros,
        act=np.zeros((STEPS, 0), dtype=np.float32),
        actuator_force=zeros,
        sensordata=zeros,
        canonical=canonical,
        contact_summary=np.zeros((STEPS, 8), dtype=np.float32),
    )
    uri = uri_from_local_path(tmp_path / f"ep{n}" / "telemetry.zarr")
    zs.write_episode(uri, arrays, episode_id=episode_id_of(n))
    return uri


def candidate(n: int, ep: int, uri: str, start: float) -> CandidatePayload:
    seg = make_doc(
        n,
        episode=ep,
        start_sec=start,
        overrides={"uris.zarr_uri": uri, "segment_id": f"{episode_id_of(ep)}:sliding_2s:{n:04d}"},
    )
    return CandidatePayload(segment=seg)


def context(wave: NDArray[np.float32] | None) -> QueryContext:
    plan = ParsedSearchPlan(
        ts_query_waveform=None if wave is None else [[float(v) for v in row] for row in wave]
    )
    return QueryContext(query_id="q1", plan=plan, query_vectors={})


@pytest.fixture
def lake(tmp_path: Path) -> dict[str, str]:
    return {
        "planted": write(tmp_path, 1, plant=PATTERN_AT, seed=1),
        "plain": write(tmp_path, 2, plant=None, seed=2),
        "second": write(tmp_path, 3, plant=PATTERN_AT + 50, seed=3),
    }


def test_attach_finds_the_planted_pattern_with_exact_labels(lake: dict[str, str]) -> None:
    attach = make_dtw_attach(workers=2)
    # the pattern spans label times 0.25 + [4.0, 6.0): a segment [4.5, 6.5) overlaps it
    cands = [
        candidate(1, 1, lake["planted"], 4.25),
        candidate(2, 2, lake["plain"], 4.25),
        candidate(3, 1, lake["planted"], 0.25),  # far from the pattern
    ]
    out = attach(context(pattern()), cands)
    assert set(out) == {c.segment_id for c in cands}
    hit, miss, far = (out[c.segment_id] for c in cands)
    assert isinstance(hit, TsMatch) and miss is not None and far is not None
    assert hit.distance == pytest.approx(0.0, abs=1e-5)
    assert hit.match_start_sec == pytest.approx(T_OFFSET + 0.02 * PATTERN_AT, abs=1e-9)
    assert hit.match_end_sec == pytest.approx(T_OFFSET + 0.02 * (PATTERN_AT + M), abs=1e-9)
    assert hit.distance < 0.1 * miss.distance and hit.distance < 0.1 * far.distance
    cfg = load_dtw_config()
    assert set(hit.channel_distances) == set(cfg.channel_names)  # every configured channel
    measured = ("total_normal_force_n", "max_slip_vel_mps")  # the pattern supplies these only
    for name, value in hit.channel_distances.items():
        if name in measured:
            assert value == pytest.approx(0.0, abs=1e-5)
        else:  # unmeasured: the configured worst value, never 'perfect'
            assert value == cfg.unmeasured.distance_fill
    assert hit.xcorr_peak == {"total_normal_force_n": pytest.approx(1.0, abs=1e-5)}
    assert 0.0 <= (miss.xcorr_peak.get("total_normal_force_n", 0.0) or 0.0) <= 1.0
    report = attach.last_report
    assert (report.n_candidates, report.n_episodes, report.n_matched) == (3, 2, 3)
    assert report.n_read_failed == 0 and not report.query_rejected


def test_the_hook_type_fits_the_orchestrator() -> None:
    hook: DtwAttach = make_dtw_attach(workers=1)
    assert isinstance(hook, DtwReranker)


def test_a_time_warped_query_is_still_found(lake: dict[str, str]) -> None:
    q = pattern()
    idx = np.linspace(0.0, M - 1.0, 112)  # 1.12x stretch
    warped = np.stack([np.interp(idx, np.arange(M), q[:, c]) for c in range(C_CANON)], axis=1)
    out = make_dtw_attach(workers=2)(
        context(warped.astype(np.float32)), [candidate(1, 1, lake["planted"], 4.25)]
    )
    match = next(iter(out.values()))
    assert match is not None
    lo, hi = T_OFFSET + 0.02 * PATTERN_AT, T_OFFSET + 0.02 * (PATTERN_AT + M)
    inter = max(0.0, min(match.match_end_sec, hi) - max(match.match_start_sec, lo))
    union = max(match.match_end_sec, hi) - min(match.match_start_sec, lo)
    assert inter / union >= 0.7


def test_workers_and_candidate_order_do_not_change_the_result(lake: dict[str, str]) -> None:
    cands = [
        candidate(n, 1 + n % 3, lake[("planted", "plain", "second")[n % 3]], 0.25 + n * 0.5)
        for n in range(12)
    ]
    ctx = context(pattern())
    a = make_dtw_attach(workers=1)(ctx, cands)
    b = make_dtw_attach(workers=4)(ctx, list(reversed(cands)))
    assert list(a) == [c.segment_id for c in cands]
    assert a.keys() == b.keys()
    for key in a:
        x, y = a[key], b[key]
        assert (x is None) == (y is None)
        if x is not None and y is not None:
            assert x.model_dump() == y.model_dump()


def test_one_bad_episode_does_not_fail_the_batch(
    lake: dict[str, str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corrupt = tmp_path / "corrupt" / "telemetry.zarr"
    corrupt.mkdir(parents=True)
    (corrupt / "zarr.json").write_text("{not json", encoding="utf-8")
    missing = uri_from_local_path(tmp_path / "gone" / "telemetry.zarr")
    cands = [
        candidate(1, 1, lake["planted"], 4.25),
        candidate(2, 2, uri_from_local_path(corrupt), 4.0),
        candidate(3, 3, missing, 4.0),
    ]
    attach = make_dtw_attach(workers=2)
    with caplog.at_level(logging.WARNING):
        out = attach(context(pattern()), cands)
    assert out[cands[0].segment_id] is not None
    assert out[cands[1].segment_id] is None and out[cands[2].segment_id] is None
    assert attach.last_report.n_read_failed == 2 and attach.last_report.n_matched == 1
    assert "2 of 3" in caplog.text
    assert str(tmp_path) not in caplog.text  # no absolute paths in logs


def test_empty_window_and_short_windows_map_to_none(lake: dict[str, str]) -> None:
    attach = make_dtw_attach(workers=1)
    past_end = candidate(1, 1, lake["planted"], 50.0)  # 50 s into a 10 s episode
    out = attach(context(pattern()), [past_end])
    assert out == {past_end.segment_id: None}
    assert attach.last_report.n_no_match == 1 and attach.last_report.n_read_failed == 0
    # a segment at the episode tail is shifted into the episode, a query longer than the whole
    # episode still cannot match
    tail = candidate(2, 1, lake["planted"], 9.5)
    assert attach(context(pattern()), [tail])[tail.segment_id] is not None


def test_unusable_queries_yield_no_matches_and_no_reads(lake: dict[str, str]) -> None:
    attach = make_dtw_attach(workers=2)
    cands = [candidate(1, 1, lake["planted"], 4.25)]
    flat = np.zeros((100, C_CANON), dtype=np.float32)
    flat[:, F] = 5.0
    for wave in (None, flat, np.zeros((100, C_CANON), dtype=np.float32), pattern()[:5]):
        out = attach(context(wave), cands)
        assert out == {cands[0].segment_id: None}
    assert attach.last_report.query_rejected
    assert attach(context(pattern()), []) == {}


def test_a_query_without_force_reports_the_worst_fill_not_perfect(lake: dict[str, str]) -> None:
    cfg = load_dtw_config()
    q = pattern()
    q[:, F] = 0.0
    out = make_dtw_attach(workers=1)(context(q), [candidate(1, 1, lake["planted"], 4.25)])
    match = next(iter(out.values()))
    assert match is not None
    force = "total_normal_force_n"
    assert match.channel_distances[force] == cfg.unmeasured.distance_fill >= cfg.cost_clip
    assert match.channel_distances["max_slip_vel_mps"] == pytest.approx(0.0, abs=1e-5)
    assert match.xcorr_peak == {force: cfg.unmeasured.xcorr_fill}  # no evidence, not 1.0 / absent
    assert match.distance == pytest.approx(0.0, abs=1e-5)  # over the measured channels only


def test_a_near_zero_force_query_is_unmeasured_too(lake: dict[str, str]) -> None:
    cfg = load_dtw_config()
    q = pattern()
    q[:, F] = 1e-4 * np.sin(np.arange(M))  # sensor noise: below inactive_level_scaled * scale
    out = make_dtw_attach(workers=1)(context(q), [candidate(1, 1, lake["planted"], 4.25)])
    match = next(iter(out.values()))
    assert match is not None
    assert match.channel_distances["total_normal_force_n"] == cfg.unmeasured.distance_fill
    assert match.xcorr_peak == {"total_normal_force_n": cfg.unmeasured.xcorr_fill}


def test_a_measured_force_beats_the_unmeasured_fill(lake: dict[str, str]) -> None:
    attach = make_dtw_attach(workers=1)
    cand = [candidate(1, 1, lake["planted"], 4.25)]
    with_force = next(iter(attach(context(pattern()), cand).values()))
    q = pattern()
    q[:, F] = 0.0
    without = next(iter(attach(context(q), cand).values()))
    assert with_force is not None and without is not None
    f = "total_normal_force_n"
    assert with_force.channel_distances[f] < without.channel_distances[f]
    assert with_force.xcorr_peak[f] > without.xcorr_peak[f]


def test_a_query_longer_than_a_segment_at_the_episode_start_matches(tmp_path: Path) -> None:
    """The window is shifted into the episode instead of being clipped (backlog B-31)."""
    uri = write(tmp_path, 7, plant=0, seed=7)  # the 2 s pattern starts at the first label
    q = np.zeros((200, C_CANON), dtype=np.float32)  # 4 s query = pattern + 2 s of background
    q[:M] = pattern()
    q[M:, F] = 8.0
    cand = candidate(1, 7, uri, T_OFFSET)  # segment [0.25, 2.25)
    match = next(iter(make_dtw_attach(workers=1)(context(q), [cand]).values()))
    assert match is not None  # a window clipped at the start would be shorter than the query
    assert match.match_start_sec == pytest.approx(T_OFFSET, abs=1e-9)
    assert match.match_end_sec - match.match_start_sec >= 0.8 * 4.0


def test_a_pattern_in_the_outer_part_of_a_long_segment_is_searched(tmp_path: Path) -> None:
    uri = write(tmp_path, 8, plant=PATTERN_AT + 90, seed=8)  # label times 0.25 + [5.8, 7.8)
    cand = candidate(1, 8, uri, T_OFFSET + 1.0)
    long_seg = cand.segment.model_copy(update={"end_sec": T_OFFSET + 7.0})  # a 6 s segment
    out = make_dtw_attach(workers=1)(context(pattern()), [CandidatePayload(segment=long_seg)])
    match = next(iter(out.values()))
    assert match is not None and match.distance == pytest.approx(0.0, abs=1e-5)
    assert match.match_start_sec == pytest.approx(T_OFFSET + 0.02 * (PATTERN_AT + 90), abs=1e-9)


def test_a_segment_at_the_episode_end_is_shifted_back(tmp_path: Path) -> None:
    uri = write(tmp_path, 9, plant=STEPS // 10 - M, seed=9)  # pattern ends at the last label
    cand = candidate(1, 9, uri, T_OFFSET + 8.0)  # segment [8.25, 10.25)
    match = next(iter(make_dtw_attach(workers=1)(context(pattern()), [cand]).values()))
    assert match is not None and match.distance == pytest.approx(0.0, abs=1e-5)
    assert match.match_end_sec == pytest.approx(T_OFFSET + 10.0, abs=1e-9)


def test_uncached_long_episode_path_shifts_the_window_too(tmp_path: Path) -> None:
    uri = write(tmp_path, 10, plant=0, seed=10)
    cfg = load_dtw_config().with_cache_mb(0.0)  # per-window read, no whole-episode cache
    q = np.zeros((200, C_CANON), dtype=np.float32)
    q[:M] = pattern()
    q[M:, F] = 8.0
    cand = candidate(1, 10, uri, T_OFFSET)
    match = next(iter(make_dtw_attach(cfg, workers=1)(context(q), [cand]).values()))
    assert match is not None and match.match_start_sec == pytest.approx(T_OFFSET, abs=1e-9)


def test_explicit_config_and_worker_validation() -> None:
    cfg = load_dtw_config().with_workers(3)
    assert make_dtw_attach(cfg).config.io.workers == 3
    assert make_dtw_attach(cfg, workers=1).last_report.n_candidates == 0
    with pytest.raises(ValueError, match="workers"):
        make_dtw_attach(workers=0)
