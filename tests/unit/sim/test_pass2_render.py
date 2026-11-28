"""Hermetic unit tests of ``sim.pass2_render`` (P1-10): no GL, no real MuJoCo.

Covers frame-time mapping, the ADR-0007 shard runner (real spawned fake workers: crash, hang,
stall, kill of grandchildren), shard splitting, the config, ``run_pass2`` bookkeeping with a fake
worker target, and a spy test (fake MuJoCo module) proving ``mj_forward`` precedes every
``update_scene``/render, the ``Renderer`` is used inside its ``with`` block and never from a
non-main thread. The real-GL tests live in ``tests/sim_smoke/test_pass2_render_impl.py``.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, Self, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.settings import Settings
from robosearch.sim._pass2.frames import plan_frames
from robosearch.sim._pass2.shards import ShardJob, ShardStatus, run_shards
from robosearch.sim.pass2_render import (
    DivergedEpisodeError,
    Pass2Config,
    Pass2RenderConfig,
    load_pass2_config,
    render_episode,
    run_pass2,
    split_shards,
)
from robosearch.sim.pass2_select import load_pass2_select_config
from robosearch.storage import run_manifest as rm
from robosearch.storage import zarr_store as zs
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from robosearch.storage.video_io import read_depth_mm, read_seg_ids
from tests.unit.sim import _fake_shard_workers as fw

pytestmark = pytest.mark.unit

F64 = NDArray[np.float64]
TIMESTEP = 0.002
FPS = 30.0
_HALF = TIMESTEP / 2.0
_ID_STEM = "01JDK3M9Q2R7T5V8X1ZB4C6D0"  # + one Crockford char = a valid 26-char ULID


def regular_time(n_steps: int, t0: float = 0.0) -> F64:
    return t0 + np.arange(n_steps, dtype=np.float64) * TIMESTEP


def assert_sla(time_sec: F64, ts: F64, fps: float = FPS, timestep: float = TIMESTEP) -> float:
    """The CLAUDE.md 1.3 check: np.isin membership plus the timestep/2 bound."""
    assert bool(np.isin(ts, time_sec).all())
    err: F64 = np.abs(ts - np.arange(ts.shape[0], dtype=np.float64) / fps)
    assert bool((err <= timestep / 2.0 + 1e-12).all())
    return float(err.max())


# ------------------------------------------------------------------------------- frame times
@pytest.mark.parametrize("n_steps", [1, 2, 17, 501, 5001])
def test_regular_grid_frames_are_nearest_steps_and_meet_the_sla(n_steps: int) -> None:
    t = regular_time(n_steps)
    plan = plan_frames(t, FPS, TIMESTEP)
    assert plan.n_dropped == 0
    assert plan.n_frames == math.floor((t[-1] + _HALF) * FPS + 1e-9) + 1
    assert_sla(t, plan.timestamps_sec)
    assert bool(np.array_equal(plan.timestamps_sec, t[plan.step_index]))  # exact stored values
    assert plan.timestamps_sec.dtype == np.float64
    # nearest: no other stored step is closer to k / fps
    targets = np.arange(plan.n_frames) / FPS
    best = np.abs(t[None, :] - targets[:, None]).min(axis=1)
    assert bool(np.allclose(np.abs(plan.timestamps_sec - targets), best, atol=1e-12))


def test_ten_second_episode_has_301_frames_and_error_below_half_step() -> None:
    t = regular_time(5000)  # 0 .. 9.998 s
    plan = plan_frames(t, FPS, TIMESTEP)
    assert plan.n_frames == 300  # last frame k=299 -> 9.9667 s; k=300 would be 10 s > end + dt/2
    assert plan.max_abs_error_sec <= _HALF + 1e-12
    assert plan.max_abs_error_sec == pytest.approx(assert_sla(t, plan.timestamps_sec))


def test_frame_times_use_search_not_index_arithmetic() -> None:
    """On a time axis that is NOT 500 Hz the mapping still holds (no ``round(t/dt)``)."""
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.0015, 0.0025, 4000))
    t = t - t[0]  # starts at 0
    plan = plan_frames(t, FPS, 0.0025)  # the declared timestep bounds the error
    ts = plan.timestamps_sec
    assert bool(np.isin(ts, t).all())
    assert_sla(t, ts, FPS, 0.0025)
    wrong = np.rint(np.arange(plan.n_frames) / FPS / 0.002).astype(int)
    assert not np.array_equal(plan.step_index, np.minimum(wrong, t.shape[0] - 1))


def test_tie_picks_the_earlier_step() -> None:
    t = np.array([0.0, 0.2], dtype=np.float64)
    plan = plan_frames(t, 5.0, 0.2)  # frame 1 targets 0.2 exactly -> the step at 0.2
    assert plan.timestamps_sec.tolist() == [0.0, 0.2]
    t2 = np.array([0.0, 0.4], dtype=np.float64)
    plan2 = plan_frames(t2, 5.0, 0.4)  # frame 1 targets 0.2: midway between 0.0 and 0.4
    assert plan2.step_index.tolist()[:2] == [0, 0]


def test_first_step_later_than_half_timestep_is_refused() -> None:
    with pytest.raises(ValueError, match="frame 0"):
        plan_frames(regular_time(100, t0=TIMESTEP), FPS, TIMESTEP)


def test_first_step_within_half_timestep_is_accepted() -> None:
    plan = plan_frames(regular_time(100, t0=0.0009), FPS, TIMESTEP)
    assert plan.n_frames >= 1
    assert float(plan.timestamps_sec[0]) == pytest.approx(0.0009)


def test_gap_truncates_to_the_valid_prefix_and_reports_the_drop() -> None:
    t = np.concatenate([regular_time(100), 5.0 + regular_time(100)])  # 0.2 s .. 5.0 s hole
    plan = plan_frames(t, FPS, TIMESTEP)
    assert plan.n_frames == 6  # k=0..5 (0.1667 s); k=6 (0.2 s) is 2 ms from the last step 0.198 s
    assert plan.n_dropped > 0
    assert_sla(t, plan.timestamps_sec)


def test_single_step_episode_has_one_frame() -> None:
    plan = plan_frames(np.zeros(1, dtype=np.float64), FPS, TIMESTEP)
    assert plan.n_frames == 1 and plan.timestamps_sec.tolist() == [0.0]


def test_duration_shorter_than_one_frame_period_has_one_frame() -> None:
    plan = plan_frames(regular_time(10), FPS, TIMESTEP)  # 0.018 s < 1/30 s
    assert plan.n_frames == 1


@pytest.mark.parametrize(
    ("time_sec", "fps", "timestep", "match"),
    [
        (np.array([0.0, 0.0]), 30.0, 0.002, "strictly"),
        (np.array([], dtype=np.float64), 30.0, 0.002, "at least one"),
        (np.array([0.0, np.nan]), 30.0, 0.002, "finite"),
        (np.zeros((2, 2)), 30.0, 0.002, "1-D"),
        (regular_time(10), 0.0, 0.002, "fps"),
        (regular_time(10), 30.0, -1.0, "timestep"),
    ],
)
def test_plan_frames_rejects_bad_inputs(
    time_sec: F64, fps: float, timestep: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        plan_frames(time_sec, fps, timestep)


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(1, 2500),
    fps=st.sampled_from([10.0, 24.0, 30.0, 60.0]),
    jitter=st.floats(0.0, 0.4),
    seed=st.integers(0, 2**16),
)
def test_property_every_frame_is_stored_and_within_bound(
    n: int, fps: float, jitter: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    steps = np.full(n, TIMESTEP) * (1.0 + jitter * rng.uniform(-1.0, 1.0, n))
    t = np.cumsum(steps) - steps[0]
    bound = TIMESTEP * (1.0 + jitter)
    plan = plan_frames(t, fps, bound)
    assert bool(np.isin(plan.timestamps_sec, t).all())
    err = np.abs(plan.timestamps_sec - np.arange(plan.n_frames) / fps)
    assert bool((err <= bound / 2.0 + 1e-12).all())
    assert bool((np.diff(plan.step_index) >= 0).all())


# ------------------------------------------------------------------------------ shard splits
@pytest.mark.parametrize(
    ("n", "cap", "workers", "expect_shards"),
    [(0, 40, 4, 0), (1, 40, 4, 1), (3, 40, 8, 3), (10, 40, 4, 4), (100, 40, 4, 4), (101, 40, 2, 3)],
)
def test_split_shards_bounds_and_coverage(
    n: int, cap: int, workers: int, expect_shards: int
) -> None:
    ids = [f"e{i:04d}" for i in range(n)]
    shards = split_shards(ids, shard_episodes=cap, workers=workers)
    assert len(shards) == expect_shards
    assert sorted(e for s in shards for e in s) == ids
    assert all(len(s) <= cap for s in shards)
    if shards:
        sizes = [len(s) for s in shards]
        assert max(sizes) - min(sizes) <= 1
        assert shards[0][:2] == ids[0 : 2 * len(shards) : len(shards)][:2]  # round robin


def test_split_shards_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        split_shards(["a"], shard_episodes=0, workers=1)
    with pytest.raises(ValueError):
        split_shards(["a"], shard_episodes=1, workers=0)


# ------------------------------------------------------------------------------------ config
def test_shipped_config_has_both_sections_and_selection_is_unchanged() -> None:
    cfg = load_pass2_config()
    assert cfg.selection == load_pass2_select_config()
    r = cfg.render
    assert (r.fps, r.width, r.height) == (30.0, 320, 240)
    assert r.cameras == ("wrist_cam", "third_person_cam")
    assert r.shard_episodes == 40 and r.max_workers == 8 and r.workers is None


@pytest.mark.parametrize(
    "bad",
    [
        {"fps": 0},
        {"width": 321},
        {"cameras": []},
        {"cameras": ["a", "a"]},
        {"cameras": ["Wrist/../x"]},
        {"shard_episodes": 0},
        {"unknown_key": 1},
        {"stall_timeout_sec": -1},
    ],
)
def test_render_config_rejects_invalid_values(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Pass2RenderConfig.model_validate(bad)


# -------------------------------------------------------------------------------- shard runner
def _collect() -> tuple[list[tuple[str, object]], Callable[[str, object], None]]:
    got: list[tuple[str, object]] = []

    def on_message(shard_id: str, message: object) -> None:
        got.append((shard_id, message))

    return got, on_message


def _pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _wait_gone(pid: int, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if _pid_gone(pid):
            return True
        time.sleep(0.05)
    return _pid_gone(pid)


def _ignore(shard_id: str, message: object) -> None:
    """A do-nothing ``on_message``."""


def test_runner_delivers_messages_and_reports_ok() -> None:
    got, on_message = _collect()
    jobs = [ShardJob(f"s{i}", [f"a{i}", f"b{i}"], 60.0) for i in range(3)]
    reports = run_shards(jobs, fw.echo, max_workers=2, on_message=on_message)
    assert {r.shard_id for r in reports} == {"s0", "s1", "s2"}
    assert all(r.status is ShardStatus.OK and r.exitcode == 0 and not r.killed for r in reports)
    assert sorted(m for _, (_, m) in cast("list[tuple[str, tuple[str, str]]]", got)) == sorted(
        f"{x}{i}" for i in range(3) for x in "ab"
    )
    assert all(r.n_messages == 2 for r in reports)


def test_runner_never_exceeds_max_workers() -> None:
    spans: list[tuple[float, float]] = []

    def on_message(_: str, message: object) -> None:
        _, start, end = cast("tuple[str, float, float]", message)
        spans.append((start, end))

    jobs = [ShardJob(f"s{i}", 0.6, 60.0) for i in range(4)]
    run_shards(jobs, fw.record_times, max_workers=2, on_message=on_message)
    assert len(spans) == 4
    for probe in (s for s, _ in spans):
        assert sum(1 for s, e in spans if s <= probe + 1e-6 < e) <= 2


def test_runner_kills_a_hung_shard_and_its_grandchild_at_the_deadline() -> None:
    got, on_message = _collect()
    t0 = time.monotonic()
    reports = run_shards(
        [ShardJob("hang", None, 4.0)], fw.hang_with_grandchild, max_workers=1, on_message=on_message
    )
    assert time.monotonic() - t0 < 30
    (rep,) = reports
    assert rep.status is ShardStatus.DEADLINE and rep.killed and not rep.survived_kill
    assert rep.exitcode == -9
    (_, pids) = got[0]
    _, worker_pid, grandchild_pid = cast("tuple[str, int, int]", pids)
    assert rep.pid == worker_pid
    assert _wait_gone(worker_pid)
    assert _wait_gone(
        grandchild_pid
    )  # the whole process group was killed (ffmpeg survives otherwise)


def test_runner_kills_a_stalled_shard() -> None:
    got, on_message = _collect()
    reports = run_shards(
        [ShardJob("stall", None, 120.0)],
        fw.stall_after_one,
        max_workers=1,
        on_message=on_message,
        stall_sec=3.0,
    )
    (rep,) = reports
    assert rep.status is ShardStatus.STALLED and rep.killed and rep.n_messages == 1
    assert [m for _, m in got] == [("first",)]
    assert rep.pid is not None and _wait_gone(rep.pid)


def test_runner_reports_a_crashed_worker() -> None:
    got, on_message = _collect()
    (rep,) = run_shards(
        [ShardJob("c", None, 60.0)], fw.crash_after_one, max_workers=1, on_message=on_message
    )
    assert rep.status is ShardStatus.CRASHED and rep.exitcode == 3 and not rep.killed
    assert [m for _, m in got] == [("first",)]  # message sent before the crash is delivered


def test_runner_reports_an_exception_with_its_text() -> None:
    (rep,) = run_shards(
        [ShardJob("r", None, 60.0)], fw.raise_error, max_workers=1, on_message=_ignore
    )
    assert rep.status is ShardStatus.CRASHED and rep.exitcode == 1
    assert rep.error is not None and "RuntimeError: boom inside the worker" in rep.error


def test_runner_kills_a_worker_that_will_not_exit_after_done() -> None:
    (rep,) = run_shards(
        [ShardJob("lingers", None, 60.0)],
        fw.exit_hang_after_done,
        max_workers=1,
        on_message=_ignore,
        kill_grace_sec=1.0,
    )
    assert rep.status is ShardStatus.OK and rep.killed and not rep.survived_kill


def test_runner_failure_in_on_message_kills_all_workers() -> None:
    pids: list[int] = []

    def on_message(shard_id: str, message: object) -> None:
        _, worker_pid, _ = cast("tuple[str, int, int]", message)
        pids.append(worker_pid)
        raise RuntimeError("parent callback failed")

    with pytest.raises(RuntimeError, match="parent callback failed"):
        run_shards(
            [ShardJob("hang", None, 120.0)],
            fw.hang_with_grandchild,
            max_workers=1,
            on_message=on_message,
        )
    assert len(pids) == 1 and _wait_gone(pids[0])


def test_runner_validates_arguments() -> None:
    ok = ShardJob("a", None, 1.0)
    with pytest.raises(ValueError):
        run_shards([ok], fw.echo, max_workers=0, on_message=_ignore)
    with pytest.raises(ValueError):
        run_shards([ok, ok], fw.echo, max_workers=1, on_message=_ignore)
    with pytest.raises(ValueError):
        run_shards([ShardJob("b", None, 0.0)], fw.echo, max_workers=1, on_message=_ignore)
    with pytest.raises(ValueError):
        run_shards([ok], fw.echo, max_workers=1, on_message=_ignore, stall_sec=0.0)


# ------------------------------------------------------------------- run_pass2 with a fake worker
def _episode_id(ch: str) -> str:
    return _ID_STEM + ch


def _episode(base: EpisodeRecord, ch: str, **update: Any) -> EpisodeRecord:
    return EpisodeRecord.model_validate(
        {
            **base.model_dump(),
            "episode_id": _episode_id(ch),
            "run_id": "run-fake",
            "rendered": False,
            **update,
        }
    )


@pytest.fixture
def lake(tmp_path: Path) -> tuple[Settings, Catalog]:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", workers=2)
    return settings, Catalog(LakePaths.from_settings(settings))


def _config(**render: Any) -> Pass2Config:
    base: dict[str, Any] = {
        "workers": 2,
        "shard_episodes": 2,
        "shard_deadline_base_sec": 15.0,
        "episode_deadline_sec": 5.0,
        "stall_timeout_sec": None,
    }
    sel = load_pass2_select_config().model_copy(
        update={"render_fraction": None, "render_count": 100}
    )
    return Pass2Config(selection=sel, render=Pass2RenderConfig(**{**base, **render}))


def _seed_catalog(catalog: Catalog, base: EpisodeRecord, chars: str, **update: Any) -> list[str]:
    rows = [_episode(base, c, **update) for c in chars]
    catalog.append_episodes(rows)
    return [r.episode_id for r in rows]


def test_run_pass2_renders_selection_updates_catalog_and_is_resumable(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord]
) -> None:
    settings, catalog = lake
    ids = _seed_catalog(catalog, fixture_episodes[0], "ABCDF")
    first = run_pass2(
        _config(),
        run_id="run-fake",
        settings=settings,
        max_render=3,
        shard_target=fw.fake_render_shard,
    )
    assert len(first.rendered) == 3 and first.selected == 3 and not first.failed
    assert catalog.count_episodes(rendered=True) == 3
    assert (
        first.frames == 3 * 30 * 2
        and first.mp4_bytes == 3 * 1000
        and first.bytes_per_episode()["depth"] == 2000
    )
    assert first.frames_per_sec > 0 and first.episodes_per_sec > 0 and first.killed_shards == 0
    state = rm.open_run(settings.runs_dir / "pass2-run-fake")
    assert state.summary()["claimed"] == 0  # every claim was released once the catalog flipped
    state.close()

    second = run_pass2(
        _config(), run_id="run-fake", settings=settings, shard_target=fw.fake_render_shard
    )
    assert set(second.rendered) == set(ids) - set(first.rendered)  # picks up the rest only
    third = run_pass2(
        _config(), run_id="run-fake", settings=settings, shard_target=fw.fake_render_shard
    )
    assert third.rendered == () and third.selected == 0 and third.n_shards == 0
    assert catalog.count_episodes(rendered=True) == 5


def test_run_pass2_explicit_ids_skip_rendered_diverged_and_unknown(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord]
) -> None:
    settings, catalog = lake
    base = fixture_episodes[0]
    catalog.append_episodes(
        [
            _episode(base, "A"),
            _episode(base, "B", rendered=True),
            _episode(base, "C", task_success=False, failure_mode="divergence"),
        ]
    )
    summary = run_pass2(
        _config(),
        run_id="run-fake",
        settings=settings,
        episode_ids=[_episode_id("A"), _episode_id("B"), _episode_id("C"), _episode_id("D")],
        shard_target=fw.fake_render_shard,
    )
    assert summary.rendered == (_episode_id("A"),)
    assert (summary.skipped_rendered, summary.skipped_diverged, summary.skipped_missing) == (
        1,
        1,
        1,
    )
    diverged = catalog.get_episode(_episode_id("C"))
    assert diverged is not None and diverged.rendered is False


def test_run_pass2_selection_never_picks_diverged_episodes(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord]
) -> None:
    settings, catalog = lake
    base = fixture_episodes[0]
    catalog.append_episodes(
        [_episode(base, "A"), _episode(base, "B", task_success=False, failure_mode="divergence")]
    )
    summary = run_pass2(
        _config(), run_id="run-fake", settings=settings, shard_target=fw.fake_render_shard
    )
    assert summary.rendered == (_episode_id("A"),)


def test_run_pass2_records_failures_and_retries_killed_shard_leftovers(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord]
) -> None:
    settings, catalog = lake
    # one shard (cap 4, 1 worker): A ok, H hangs (killed at the deadline), B and C never started
    # and must be re-queued in a second round; E reports an error and is not retried.
    ids = _seed_catalog(catalog, fixture_episodes[0], "AHBCE")
    cfg = _config(
        workers=1, shard_episodes=5, shard_deadline_base_sec=10.0, episode_deadline_sec=0.5
    )
    summary = run_pass2(
        cfg,
        run_id="run-fake",
        settings=settings,
        episode_ids=ids,
        shard_target=fw.fake_render_shard,
    )
    h, e = _episode_id("H"), _episode_id("E")
    assert set(summary.rendered) == {_episode_id(c) for c in "ABC"}
    assert set(summary.failed) == {h, e}
    assert "deadline" in summary.failed[h] and "injected failure" in summary.failed[e]
    assert summary.killed_shards == 1 and summary.unprocessed == ()
    assert catalog.count_episodes(rendered=True) == 3
    state = rm.open_run(settings.runs_dir / "pass2-run-fake")
    assert state.last_error(h) is not None and "deadline" in (state.last_error(h) or "")
    assert state.summary()["claimed"] == 0 and state.summary()["failed"] == 2
    state.close()
    assert all(r.pid is not None and _wait_gone(r.pid) for r in summary.shard_reports)


def test_run_pass2_crashed_worker_fails_only_the_culprit(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord]
) -> None:
    settings, catalog = lake
    ids = _seed_catalog(catalog, fixture_episodes[0], "AXB")
    cfg = _config(workers=1, shard_episodes=3)
    summary = run_pass2(
        cfg,
        run_id="run-fake",
        settings=settings,
        episode_ids=ids,
        shard_target=fw.fake_render_shard,
    )
    assert set(summary.rendered) == {_episode_id("A"), _episode_id("B")}
    assert list(summary.failed) == [_episode_id("X")]
    assert "crashed" in summary.failed[_episode_id("X")]


def test_run_pass2_gives_up_requeueing_after_max_rounds(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord]
) -> None:
    settings, catalog = lake
    ids = _seed_catalog(catalog, fixture_episodes[0], "XABCD")  # X crashes the shard first
    cfg = _config(workers=1, shard_episodes=5, max_rounds=1)
    summary = run_pass2(
        cfg,
        run_id="run-fake",
        settings=settings,
        episode_ids=ids,
        shard_target=fw.fake_render_shard,
    )
    assert list(summary.failed) == [ids[0]]
    assert set(summary.unprocessed) == set(ids[1:])  # released, not retried (max_rounds=1)
    state = rm.open_run(settings.runs_dir / "pass2-run-fake")
    assert state.summary()["claimed"] == 0  # leftovers were released, not left claimed
    state.close()
    again = run_pass2(
        _config(workers=1, shard_episodes=5),
        run_id="run-fake",
        settings=settings,
        episode_ids=ids[1:],
        shard_target=fw.fake_render_shard,
    )
    assert set(again.rendered) == set(ids[1:])  # a later call resumes them


def test_run_pass2_releases_claims_when_the_parent_fails(
    lake: tuple[Settings, Catalog],
    fixture_episodes: list[EpisodeRecord],
    monkeypatch: pytest.MonkeyPatch,
    private_tmp: Path,
) -> None:
    settings, catalog = lake
    ids = _seed_catalog(catalog, fixture_episodes[0], "ABC")

    def broken(self: Catalog, rows: Any) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(Catalog, "append_episodes", broken)
    with pytest.raises(OSError, match="disk full"):
        run_pass2(
            _config(workers=1, shard_episodes=3),
            run_id="run-fake",
            settings=settings,
            episode_ids=ids,
            shard_target=fw.fake_render_shard,
        )
    state = rm.open_run(settings.runs_dir / "pass2-run-fake")
    summary = state.summary()
    state.close()
    assert summary["claimed"] == 0 and summary["failed"] == 0  # released, no attempt counted
    assert _pass2_tmp_dirs(private_tmp) == []  # and the shard temp dirs were swept (N3)


def test_run_pass2_unknown_run_is_a_noop(lake: tuple[Settings, Catalog]) -> None:
    settings, _ = lake
    summary = run_pass2(
        _config(), run_id="no-such-run", settings=settings, shard_target=fw.fake_render_shard
    )
    assert summary.selected == 0 and summary.rendered == ()


# --------------------------------------------------------------- spy: fake MuJoCo module
NQ, NV, NU, NA = 7, 6, 2, 0
H, W = 16, 24
CAMS = ("wrist_cam", "third_person_cam")


class LoggedArray(np.ndarray):  # type: ignore[type-arg]
    """ndarray that logs every in-place assignment (a state mutation) to ``log``."""

    log: list[tuple[str, ...]]
    label: str

    def __setitem__(self, key: Any, value: Any) -> None:
        self.log.append(("set", self.label))
        super().__setitem__(key, value)


def logged(shape: tuple[int, ...], log: list[tuple[str, ...]], label: str) -> Any:
    arr = np.zeros(shape, dtype=np.float64).view(LoggedArray)
    arr.log = log
    arr.label = label
    return arr


class FakeData:
    def __init__(self, model: FakeModel, log: list[tuple[str, ...]]) -> None:
        self._log = log
        self._time = 0.0
        self.qpos = logged((model.nq,), log, "qpos")
        self.qvel = logged((model.nv,), log, "qvel")
        self.ctrl = logged((model.nu,), log, "ctrl")
        self.act = logged((model.na,), log, "act")
        self.mocap_pos = logged((model.nmocap, 3), log, "mocap_pos")
        self.mocap_quat = logged((model.nmocap, 4), log, "mocap_quat")

    @property
    def time(self) -> float:
        return self._time

    @time.setter
    def time(self, value: float) -> None:
        self._log.append(("set", "time"))
        self._time = value


class FakeModel:
    def __init__(self, nmocap: int = 0) -> None:
        self.nq, self.nv, self.nu, self.na, self.nmocap = NQ, NV, NU, NA, nmocap
        self.vis = SimpleNamespace(
            map=SimpleNamespace(zfar=50.0),
            global_=SimpleNamespace(offwidth=640, offheight=480),
        )
        self.stat = SimpleNamespace(extent=2.0)  # far plane = 100 m


class FakeRenderer:
    """Records the call order; refuses to render when closed or from a non-main thread."""

    def __init__(self, mj: FakeMujoco, model: FakeModel, height: int, width: int) -> None:
        self.mj, self.h, self.w = mj, height, width
        self.open = False
        self.depth = False
        self.seg = False
        self.mj.log.append(("renderer_new", str(height), str(width)))

    def __enter__(self) -> Self:
        self.open = True
        self.mj.log.append(("renderer_open",))
        return self

    def __exit__(
        self, et: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.open = False
        self.mj.log.append(("renderer_close",))

    def _check(self, what: str) -> None:
        assert self.open, f"{what} outside the Renderer's with block"
        assert threading.current_thread() is threading.main_thread(), f"{what} off the main thread"

    def update_scene(self, data: FakeData, camera: str) -> None:
        self._check("update_scene")
        self.mj.log.append(("update_scene", camera))

    def enable_depth_rendering(self) -> None:
        self.depth = True

    def disable_depth_rendering(self) -> None:
        self.depth = False

    def enable_segmentation_rendering(self) -> None:
        self.seg = True

    def disable_segmentation_rendering(self) -> None:
        self.seg = False

    def render(self) -> NDArray[Any]:
        self._check("render")
        mode = "depth" if self.depth else "seg" if self.seg else "rgb"
        self.mj.log.append(("render", mode))
        self.mj.n_renders += 1
        if self.mj.fail_at_render is not None and self.mj.n_renders >= self.mj.fail_at_render:
            raise RuntimeError("injected render failure")
        if mode == "rgb":
            return np.full((self.h, self.w, 3), self.mj.n_renders % 251, dtype=np.uint8)
        if mode == "depth":
            depth = np.full((self.h, self.w), 100.0, dtype=np.float32)  # far plane everywhere
            depth[:, : self.w // 2] = 1.2  # left half: an object at 1.2 m
            return depth
        seg = np.full((self.h, self.w, 2), -1, dtype=np.int32)
        seg[:, : self.w // 2] = (3, 5)  # left half: geom 3
        seg[:2, self.w // 2 : self.w // 2 + 2] = (7, 9)  # a 2x2 non-geom object (type 9)
        return seg


class FakeMujoco:
    """A minimal ``mujoco`` stand-in that logs the calls that matter for invariants 5 and 10."""

    def __init__(self, nmocap: int = 0, fail_at_render: int | None = None) -> None:
        self.log: list[tuple[str, ...]] = []
        self.snapshots: list[tuple[float, Any, Any, Any]] = []
        self.n_renders = 0
        self.fail_at_render = fail_at_render
        self.mjtObj = SimpleNamespace(mjOBJ_CAMERA=1, mjOBJ_GEOM=5)
        self.model = FakeModel(nmocap)

    def MjData(self, model: FakeModel) -> FakeData:
        return FakeData(model, self.log)

    def Renderer(self, model: FakeModel, height: int, width: int) -> FakeRenderer:
        return FakeRenderer(self, model, height, width)

    def mj_name2id(self, model: FakeModel, objtype: int, name: str) -> int:
        return CAMS.index(name) if name in CAMS else -1

    def mj_forward(self, model: FakeModel, data: FakeData) -> None:
        self.log.append(("forward",))
        self.snapshots.append(
            (data.time, np.array(data.qpos), np.array(data.mocap_pos), np.array(data.ctrl))
        )

    def loader(self, xml_text: str) -> FakeModel:
        assert xml_text == "<mujoco/>"
        return self.model


def make_episode_files(
    tmp_path: Path, *, n_steps: int = 401, nmocap: int = 0, nan_qpos: bool = False, seed: int = 0
) -> tuple[LakePaths, str, zs.EpisodeArrays]:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    episode_id = _episode_id("A")
    rng = np.random.default_rng(seed)
    t = regular_time(n_steps)

    def block(width: int) -> NDArray[np.float32]:
        return rng.normal(size=(n_steps, width)).astype(np.float32)

    qpos = block(NQ)
    if nan_qpos:
        qpos[5, 0] = np.nan
    arrays = zs.EpisodeArrays(
        time=t,
        qpos=qpos,
        qvel=block(NV),
        qacc=block(NV),
        ctrl=block(NU),
        act=np.zeros((n_steps, NA), dtype=np.float32),
        actuator_force=block(NU),
        sensordata=block(3),
        canonical=block(16),
        contact_summary=block(8),
        mocap_pos=rng.normal(size=(n_steps, nmocap, 3)).astype(np.float32) if nmocap else None,
        mocap_quat=rng.normal(size=(n_steps, nmocap, 4)).astype(np.float32) if nmocap else None,
    )
    zs.write_episode(paths.telemetry_zarr(episode_id), arrays, episode_id=episode_id)
    write_bytes(paths.mjcf(episode_id), b"<mujoco/>")
    return paths, episode_id, arrays


def run_fake(paths: LakePaths, episode_id: str, mj: FakeMujoco, **kwargs: Any) -> Any:
    return render_episode(
        episode_id,
        paths,
        CAMS,
        FPS,
        (W, H),
        mujoco_module=mj,
        model_loader=mj.loader,
        write_batch_frames=kwargs.pop("write_batch_frames", 4),
        **kwargs,
    )


def test_spy_forward_precedes_every_update_scene_and_render(tmp_path: Path) -> None:
    paths, eid, _arrays = make_episode_files(tmp_path)
    mj = FakeMujoco()
    result = run_fake(paths, eid, mj)
    log = mj.log
    n_frames = result.n_frames
    assert n_frames == 25 and len(CAMS) == 2

    assert log.count(("forward",)) == n_frames * len(CAMS)
    assert sum(1 for e in log if e[0] == "update_scene") == n_frames * len(CAMS)
    assert sum(1 for e in log if e[0] == "render") == n_frames * len(CAMS) * 3
    for i, event in enumerate(log):
        if event[0] == "update_scene":
            assert log[i - 1] == ("forward",), f"update_scene #{i} not directly after mj_forward"
        if event[0] == "render":
            j = i
            while log[j][0] != "update_scene":  # walk back to the update_scene feeding this render
                assert log[j][0] in ("render", "renderer_open"), f"state touched before render #{i}"
                j -= 1
    # every state assignment is followed by a forward before the next render
    pending_set = False
    for event in log:
        if event[0] == "set":
            pending_set = True
        elif event[0] == "forward":
            pending_set = False
        elif event[0] in ("update_scene", "render"):
            assert not pending_set, f"{event} after an un-forwarded state assignment"
    # per camera the three renders are rgb, depth, seg in this order
    modes = [e[1] for e in log if e[0] == "render"]
    assert modes == ["rgb", "depth", "seg"] * (n_frames * len(CAMS))


def test_spy_renderer_is_inside_with_and_closed_afterwards(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco()
    run_fake(paths, eid, mj)
    kinds = [e[0] for e in mj.log]
    assert kinds.count("renderer_new") == 1 and kinds.count("renderer_open") == 1
    open_at, close_at = kinds.index("renderer_open"), kinds.index("renderer_close")
    assert kinds.index("renderer_new") < open_at < close_at
    assert close_at == len(kinds) - 1 or all(
        k not in ("render", "update_scene", "forward") for k in kinds[close_at:]
    )
    assert all(
        open_at < i < close_at for i, k in enumerate(kinds) if k in ("render", "update_scene")
    )


def test_renderer_is_closed_even_when_a_render_fails(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco(fail_at_render=40)
    with pytest.raises(RuntimeError, match="injected render failure"):
        run_fake(paths, eid, mj)
    assert mj.log[-1] == ("renderer_close",)


def test_spy_replays_the_nearest_stored_step_and_its_exact_time(tmp_path: Path) -> None:
    paths, eid, arrays = make_episode_files(tmp_path, nmocap=2)
    mj = FakeMujoco(nmocap=2)
    result = run_fake(paths, eid, mj)
    plan = plan_frames(arrays.time, FPS, TIMESTEP)
    assert len(mj.snapshots) == plan.n_frames * len(CAMS)
    for n, (t_data, qpos, mocap_pos, ctrl) in enumerate(mj.snapshots):
        k = n // len(CAMS)
        idx = int(plan.step_index[k])
        assert t_data == arrays.time[idx]  # data.time is the stored time, exactly
        assert np.array_equal(qpos, arrays.qpos[idx].astype(np.float64))
        assert arrays.mocap_pos is not None
        assert np.array_equal(mocap_pos, arrays.mocap_pos[idx].astype(np.float64))
        assert np.array_equal(ctrl, arrays.ctrl[idx].astype(np.float64))
    assert result.max_ts_error_sec <= _HALF + 1e-12


def test_outputs_sync_sla_and_encodings(tmp_path: Path) -> None:
    paths, eid, arrays = make_episode_files(tmp_path)
    mj = FakeMujoco()
    result = run_fake(paths, eid, mj)
    with zs.open_telemetry(paths.telemetry_zarr(eid)) as reader:
        assert reader.camera_names() == tuple(sorted(CAMS))
        for cam in CAMS:
            ts = reader.read_frame_timestamps(cam)
            assert ts.dtype == np.float64 and ts.shape == (result.n_frames,)
            assert_sla(arrays.time, ts)
    for cam in CAMS:
        assert local_path_from_uri(paths.video(eid, cam, "rgb")).is_file()
        depth = read_depth_mm(paths.video(eid, cam, "depth"))
        seg = read_seg_ids(paths.video(eid, cam, "seg"))
        assert depth.shape == (result.n_frames, H, W) and depth.dtype == np.uint16
        assert seg.shape == (result.n_frames, H, W) and seg.dtype == np.int32
        assert bool((depth[:, :, : W // 2] == 1200).all())  # 1.2 m -> 1200 mm
        assert bool((depth[:, :, W // 2 :] == 0).all())  # far plane (100 m) -> 0, not saturated
        assert bool((seg[:, :, : W // 2] == 3).all())  # geom ids kept
        assert bool((seg[:, 2:, W // 2 :] == -1).all())  # background
        assert bool((seg[:, :2, W // 2 : W // 2 + 2] == -2).all())  # non-geom object
    assert result.mp4_bytes > 0 and result.depth_bytes > 0 and result.seg_bytes > 0


def test_thread_is_refused_before_any_renderer_exists(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco()
    errors: list[BaseException] = []

    def target() -> None:
        try:
            run_fake(paths, eid, mj)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(30)
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "main thread" in str(errors[0])
    assert mj.log == []  # no renderer was created, no state touched


def test_failed_render_leaves_no_outputs(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco(fail_at_render=60)
    with pytest.raises(RuntimeError, match="injected"):
        run_fake(paths, eid, mj)
    episode_dir = local_path_from_uri(paths.episode_dir(eid))
    names = sorted(p.name for p in episode_dir.iterdir())
    assert names == ["model.xml", "telemetry.zarr"], names  # no mp4/zarr/tmp debris
    with zs.open_telemetry(paths.telemetry_zarr(eid)) as reader:
        assert reader.camera_names() == ()


def test_rerender_replaces_previous_outputs_idempotently(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    first = run_fake(paths, eid, FakeMujoco())
    second = run_fake(paths, eid, FakeMujoco())
    assert (first.n_frames, first.mp4_bytes > 0) == (second.n_frames, True)
    assert sorted(p.name for p in local_path_from_uri(paths.episode_dir(eid)).iterdir()) == sorted(
        [
            "model.xml",
            "telemetry.zarr",
            *(f"{c}.mp4" for c in CAMS),
            *(f"{c}_depth.zarr" for c in CAMS),
            *(f"{c}_seg.zarr" for c in CAMS),
        ]
    )


def test_diverged_episode_is_never_rendered(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco()
    with pytest.raises(DivergedEpisodeError):
        run_fake(paths, eid, mj, failure_mode=FailureMode.divergence)
    assert mj.log == []


def test_non_finite_state_is_refused(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path, nan_qpos=True)
    mj = FakeMujoco()
    with pytest.raises(DivergedEpisodeError, match="non-finite"):
        run_fake(paths, eid, mj)
    assert mj.log == []


def test_unknown_camera_and_model_mismatch_are_refused_before_writing(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco()
    with pytest.raises(ValueError, match="nope_cam"):
        render_episode(
            eid,
            paths,
            ("wrist_cam", "nope_cam"),
            FPS,
            (W, H),
            mujoco_module=mj,
            model_loader=mj.loader,
        )
    mj2 = FakeMujoco()
    mj2.model.nq = NQ + 1
    with pytest.raises(ValueError, match="does not match"):
        run_fake(paths, eid, mj2)
    assert mj.log == [] and mj2.log == []
    assert not local_path_from_uri(paths.video(eid, "wrist_cam", "rgb")).exists()


def test_odd_size_is_refused(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path)
    mj = FakeMujoco()
    with pytest.raises(ValueError, match="even"):
        render_episode(eid, paths, CAMS, FPS, (W + 1, H), mujoco_module=mj, model_loader=mj.loader)


def test_offscreen_buffer_is_raised_for_large_sizes(tmp_path: Path) -> None:
    paths, eid, _ = make_episode_files(tmp_path, n_steps=20)
    mj = FakeMujoco()
    render_episode(eid, paths, CAMS[:1], FPS, (800, 600), mujoco_module=mj, model_loader=mj.loader)
    assert mj.model.vis.global_.offwidth == 800 and mj.model.vis.global_.offheight == 600


def test_gap_in_time_axis_renders_only_the_valid_prefix(tmp_path: Path) -> None:
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    eid = _episode_id("A")
    n = 200
    t = np.concatenate([regular_time(100), 5.0 + regular_time(100)])
    rng = np.random.default_rng(1)

    def block(w: int) -> NDArray[np.float32]:
        return rng.normal(size=(n, w)).astype(np.float32)

    arrays = zs.EpisodeArrays(
        time=t,
        qpos=block(NQ),
        qvel=block(NV),
        qacc=block(NV),
        ctrl=block(NU),
        act=np.zeros((n, NA), dtype=np.float32),
        actuator_force=block(NU),
        sensordata=block(3),
        canonical=block(16),
        contact_summary=block(8),
    )
    zs.write_episode(paths.telemetry_zarr(eid), arrays, episode_id=eid)
    write_bytes(paths.mjcf(eid), b"<mujoco/>")
    mj = FakeMujoco()
    result = run_fake(paths, eid, mj)
    assert result.n_frames == 6 and result.n_dropped_frames > 0
    with zs.open_telemetry(paths.telemetry_zarr(eid)) as reader:
        assert_sla(t, reader.read_frame_timestamps(CAMS[0]))


# ------------------------------------------------------------ RV-1 N3: temp-dir sweeping
def _pass2_tmp_dirs(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("robosearch-pass2-*"))


@pytest.fixture
def private_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect ``tempfile`` so leftovers of ``run_pass2`` are visible (and never leak)."""
    import tempfile

    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def test_rmtree_really_removes_a_populated_directory(tmp_path: Path) -> None:
    from robosearch.sim.pass2_render import _rmtree  # pyright: ignore[reportPrivateUsage]

    victim = tmp_path / "robosearch-pass2-abc"
    (victim / "nested" / "deeper").mkdir(parents=True)
    (victim / "nested" / "deeper" / "f.bin").write_bytes(b"1")
    (victim / "g.bin").write_bytes(b"2")
    _rmtree(victim)
    assert not victim.exists()
    _rmtree(victim)  # already gone: no error


def test_run_pass2_removes_every_shard_temp_dir_after_success(
    lake: tuple[Settings, Catalog], fixture_episodes: list[EpisodeRecord], private_tmp: Path
) -> None:
    from tests.unit.sim import _fake_tmp_workers as ftw

    settings, catalog = lake
    ids = _seed_catalog(catalog, fixture_episodes[0], "ABCD")
    summary = run_pass2(
        _config(workers=2, shard_episodes=2),
        run_id="run-fake",
        settings=settings,
        episode_ids=ids,
        shard_target=ftw.scratch_then_render,
    )
    assert len(summary.rendered) == 4 and summary.n_shards == 2
    assert _pass2_tmp_dirs(private_tmp) == []


def test_run_pass2_removes_temp_dirs_even_when_the_parent_fails(
    lake: tuple[Settings, Catalog],
    fixture_episodes: list[EpisodeRecord],
    monkeypatch: pytest.MonkeyPatch,
    private_tmp: Path,
) -> None:
    """``run_round``'s clean-up flushed the catalog first; a failing flush skipped the sweep."""
    settings, catalog = lake
    ids = _seed_catalog(catalog, fixture_episodes[0], "ABC")

    def broken(self: Catalog, rows: Any) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(Catalog, "append_episodes", broken)
    with pytest.raises(OSError, match="disk full"):
        run_pass2(
            _config(workers=1, shard_episodes=3),
            run_id="run-fake",
            settings=settings,
            episode_ids=ids,
            shard_target=fw.fake_render_shard,
        )
    assert _pass2_tmp_dirs(private_tmp) == []
