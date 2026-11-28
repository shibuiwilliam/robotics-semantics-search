"""Unit tests for the resumable shard ledger (``robosearch.storage.run_manifest``)."""

from __future__ import annotations

import json
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import JsonValue

from robosearch.storage import run_manifest as rm
from robosearch.storage.run_manifest import (
    ConfigMismatchError,
    RunManifest,
    RunManifestError,
    ShardClaimError,
    config_sha256,
    create_run,
    default_worker_id,
    new_run_id,
    open_run,
    resolve_run_id,
    shard,
)

pytestmark = pytest.mark.unit

CONFIG: dict[str, JsonValue] = {"robot": "franka", "episodes": 50, "seed": 42}
SHARDS = [f"ep{i:03d}" for i in range(10)]


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _make(tmp_path: Path, **kwargs: Any) -> RunManifest:
    manifest = create_run(tmp_path / "runs", "pass1", CONFIG, run_id="run-a")
    if kwargs:
        return RunManifest(manifest.run_dir, **kwargs)
    return manifest


def _events(manifest: RunManifest) -> list[dict[str, Any]]:
    path = manifest.run_dir / "events.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# --------------------------------------------------------------- identity / latest
def test_new_run_id_format_sortable_and_seeded() -> None:
    t1 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    t2 = datetime(2026, 1, 2, 3, 4, 6, tzinfo=UTC)
    a = new_run_id(t1, np.random.default_rng(7))
    b = new_run_id(t1, np.random.default_rng(7))
    assert a == b
    assert re.fullmatch(r"20260102T030405Z-[0-9a-f]{8}", a)
    assert new_run_id(t2, np.random.default_rng(7)) > a
    assert new_run_id(t1, np.random.default_rng(8)) != a


def test_new_run_id_does_not_touch_global_random_state() -> None:
    before = np.random.get_state()[1].copy()  # pyright: ignore[reportUnknownMemberType]  # noqa: NPY002
    new_run_id()
    new_run_id(rng=np.random.default_rng(1))
    after = np.random.get_state()[1]  # pyright: ignore[reportUnknownMemberType]  # noqa: NPY002
    assert np.array_equal(before, after)


def test_create_open_and_latest_resolution(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    first = create_run(runs, "pass1", CONFIG, run_id="20260101T000000Z-aaaaaaaa")
    assert first.run_id == "20260101T000000Z-aaaaaaaa"
    assert first.meta.stage == "pass1"
    assert first.meta.config_sha256 == config_sha256(CONFIG)
    assert first.meta.created.tzinfo is not None
    manifest_json = json.loads((first.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest_json) == {"run_id", "stage", "created", "config_sha256", "schema_version"}
    assert str(tmp_path) not in json.dumps(manifest_json)  # no absolute paths persisted

    assert resolve_run_id(runs, "latest") == first.run_id
    second = create_run(runs, "pass2", CONFIG)
    assert resolve_run_id(runs, "latest") == second.run_id
    assert resolve_run_id(runs, first.run_id) == first.run_id
    assert (runs / "LATEST").read_text(encoding="utf-8").strip() == second.run_id
    assert not list(runs.glob(".LATEST.*"))  # temp files cleaned up

    reopened = open_run(first.run_dir, CONFIG)
    assert reopened.meta == first.meta


def test_create_run_rejects_duplicates_and_bad_ids(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    create_run(runs, "pass1", CONFIG, run_id="r1")
    with pytest.raises(FileExistsError, match="r1"):
        create_run(runs, "pass1", CONFIG, run_id="r1")
    for bad in ("../x", "a/b", "", ".hidden"):
        with pytest.raises(ValueError, match="invalid run id"):
            create_run(runs, "pass1", CONFIG, run_id=bad)


def test_resolve_run_id_errors(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    with pytest.raises(FileNotFoundError, match="no LATEST run"):
        resolve_run_id(runs, "latest")
    runs.mkdir()
    (runs / "LATEST").write_text("ghost\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="ghost"):
        resolve_run_id(runs, "latest")
    (runs / "LATEST").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        resolve_run_id(runs, "latest")
    with pytest.raises(FileNotFoundError, match="missing"):
        resolve_run_id(runs, "nope")


def test_open_run_requires_manifest(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(RunManifestError, match="not a run directory"):
        open_run(tmp_path / "empty")


def test_config_sha256_is_canonical() -> None:
    a: dict[str, JsonValue] = {"b": 1, "a": [1, 2], "c": {"y": 1, "x": 2}}
    b: dict[str, JsonValue] = {"c": {"x": 2, "y": 1}, "a": [1, 2], "b": 1}
    assert config_sha256(a) == config_sha256(b)
    assert config_sha256(a) != config_sha256({"b": 2})
    with pytest.raises(ValueError, match="Out of range"):
        config_sha256({"x": float("nan")})


# --------------------------------------------------------------- claim / done / pending
def test_claim_done_pending_summary_outputs(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert m.pending(SHARDS) == SHARDS
    assert m.claim("ep001")
    assert m.pending(SHARDS) == [s for s in SHARDS if s != "ep001"]
    m.mark_done("ep001", {"episode_id": "e-1", "uri": "file:///lake/e-1"})
    assert m.is_done("ep001")
    assert not m.is_done("ep002")
    assert m.pending(SHARDS) == [s for s in SHARDS if s != "ep001"]
    assert m.claim("ep002")
    summary = m.summary(SHARDS)
    assert summary == {
        "done": 1,
        "exhausted": 0,
        "claimed": 1,
        "stale": 0,
        "failed": 0,
        "idle": 8,
    }
    assert m.outputs() == {"ep001": {"episode_id": "e-1", "uri": "file:///lake/e-1"}}
    assert m.pending(["ep003", "ep000", "ep003"]) == ["ep003", "ep000"]  # order kept, deduped


def test_double_claim_and_claim_after_done_return_false(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert m.claim("a")
    assert not m.claim("a")
    other = RunManifest(m.run_dir)  # a second handle (like another process) sees the claim
    assert not other.claim("a")
    m.mark_done("a", {})
    assert not other.claim("a")
    assert not m.claim("a")


def test_mark_done_rejects_non_json_outputs(tmp_path: Path) -> None:
    m = _make(tmp_path)
    with pytest.raises(ValueError, match="outputs"):
        m.mark_done("a", {"x": float("nan")})
    assert _events(m) == []  # nothing was logged


def test_release_makes_shard_claimable_without_counting_attempt(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert m.claim("a")
    m.release("a")
    assert m.pending(["a"]) == ["a"]
    assert m.summary()["failed"] == 0
    assert m.claim("a")


# --------------------------------------------------------------- stale claims
def test_stale_claim_recovered_by_ttl_and_heartbeat_extends(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    assert m.claim("a", ttl_sec=10.0)
    clock.now += 5
    assert not m.claim("a")
    assert m.summary()["claimed"] == 1
    assert m.heartbeat("a")
    clock.now += 8  # 13 s after claim but only 8 s after heartbeat
    assert not m.claim("a")
    clock.now += 3  # 11 s after heartbeat
    assert m.summary()["stale"] == 1
    assert m.pending(["a"]) == ["a"]
    assert m.claim("a", ttl_sec=10.0, worker="other:1:1")
    assert not m.heartbeat("a", worker=default_worker_id())  # the original worker lost it
    clock.now += 1
    assert m.heartbeat("a", worker="other:1:1")


def test_heartbeat_without_claim_is_false(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert not m.heartbeat("never-claimed")


# --------------------------------------------------------------- retry / exhaustion
def test_failed_shards_retry_until_exhausted(tmp_path: Path) -> None:
    m = _make(tmp_path)
    for attempt in (1, 2):
        assert m.claim("a")
        assert m.mark_failed("a", f"boom {attempt}") == attempt
        assert m.pending(["a"]) == ["a"]
        assert m.summary()["failed"] == 1
    assert m.claim("a")
    assert m.mark_failed("a", "boom 3") == 3
    assert m.pending(["a"]) == []
    assert not m.claim("a")
    assert m.summary()["exhausted"] == 1
    assert m.last_error("a") == "boom 3"
    assert not m.is_done("a")


def test_max_attempts_is_configurable(tmp_path: Path) -> None:
    m = _make(tmp_path, max_attempts=1)
    assert m.claim("a")
    m.mark_failed("a", "x")
    assert m.summary()["exhausted"] == 1
    with pytest.raises(ValueError, match="max_attempts"):
        RunManifest(m.run_dir, max_attempts=0)


# --------------------------------------------------------------- corruption
def test_truncated_last_line_is_tolerated_then_trimmed(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert m.claim("a")
    m.mark_done("a", {"k": 1})
    path = m.run_dir / "events.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"t":1.0,"ev":"do')  # torn write, no newline

    reader = RunManifest(m.run_dir)
    assert reader.is_done("a")
    assert reader.corrupt_lines == 1
    assert reader.outputs() == {"a": {"k": 1}}

    assert reader.claim("b")  # writing trims the torn tail first
    assert reader.corrupt_lines == 1
    fresh = RunManifest(m.run_dir)
    assert fresh.corrupt_lines == 0
    assert fresh.is_done("a")
    assert fresh.summary()["claimed"] == 1


def test_garbage_newline_terminated_last_line_is_tolerated(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    with (m.run_dir / "events.jsonl").open("ab") as handle:
        handle.write(b"\x00\x00not json\n")
    reader = RunManifest(m.run_dir)
    assert reader.summary()["claimed"] == 1
    assert reader.corrupt_lines == 1


def test_valid_last_line_missing_newline_is_kept(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    path = m.run_dir / "events.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    reader = RunManifest(m.run_dir)
    assert reader.corrupt_lines == 0
    reader.mark_done("a", {})
    assert [e["ev"] for e in _events(reader)] == ["claim", "done"]


def test_corrupt_middle_line_raises_naming_the_line(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    m.mark_done("a", {})
    m.claim("b")
    path = m.run_dir / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1][: len(lines[1]) // 2]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RunManifestError, match=r"line 2"):
        RunManifest(m.run_dir).summary()


def test_structurally_invalid_event_is_corrupt(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    path = m.run_dir / "events.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"t":1.0,"ev":"explode","shard":"a"}\n')
        handle.write(b'{"t":2.0,"ev":"release","shard":"a"}\n')
    with pytest.raises(RunManifestError, match=r"line 2"):
        RunManifest(m.run_dir).summary()


# --------------------------------------------------------------- config guard
def test_config_mismatch_raises_and_override_is_recorded(tmp_path: Path) -> None:
    m = _make(tmp_path)
    other: dict[str, JsonValue] = {**CONFIG, "episodes": 51}
    open_run(m.run_dir, CONFIG)  # same config is fine
    with pytest.raises(ConfigMismatchError, match="allow_config_change"):
        open_run(m.run_dir, other)
    assert _events(m) == []

    changed = open_run(m.run_dir, other, allow_config_change=True)
    events = _events(m)
    assert [e["ev"] for e in events] == ["config_change"]
    assert events[0]["old_sha"] == config_sha256(CONFIG)
    assert events[0]["new_sha"] == config_sha256(other)
    assert changed.config_sha256 == config_sha256(other)
    open_run(m.run_dir, other)  # the new config is now the current one
    with pytest.raises(ConfigMismatchError, match="resumed with"):
        open_run(m.run_dir, CONFIG)
    assert changed.meta.config_sha256 == config_sha256(CONFIG)  # manifest.json stays immutable


# --------------------------------------------------------------- shard() helper
def test_shard_helper_success_records_outputs(tmp_path: Path) -> None:
    m = _make(tmp_path)
    with shard(m, "a") as ctx:
        assert m.summary()["claimed"] == 1
        ctx.outputs["episode_id"] = "e-a"
    assert m.is_done("a")
    assert m.outputs()["a"] == {"episode_id": "e-a"}


def test_shard_helper_failure_marks_failed_and_reraises(tmp_path: Path) -> None:
    m = _make(tmp_path)
    with pytest.raises(RuntimeError, match="kaboom"), shard(m, "a"):
        raise RuntimeError("kaboom")
    assert not m.is_done("a")
    assert m.summary()["failed"] == 1
    assert m.last_error("a") == "RuntimeError: kaboom"
    assert m.pending(["a"]) == ["a"]


def test_shard_helper_keyboard_interrupt_releases_without_attempt(tmp_path: Path) -> None:
    m = _make(tmp_path)
    with pytest.raises(KeyboardInterrupt, match="stop now"), shard(m, "a"):
        raise KeyboardInterrupt("stop now")
    assert m.summary()["failed"] == 0
    assert m.summary()["claimed"] == 0
    assert m.pending(["a"]) == ["a"]
    assert [e["ev"] for e in _events(m)] == ["claim", "release"]


def test_shard_helper_refuses_unavailable_shard(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    with pytest.raises(ShardClaimError, match="actively claimed"), shard(m, "a"):
        pytest.fail("body must not run")


# --------------------------------------------------------------- fold determinism
def test_event_log_fold_is_deterministic(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    m.claim("a")
    m.mark_done("a", {"x": [1, 2]})
    m.claim("b")
    m.mark_failed("b", "e1")
    m.claim("c", ttl_sec=1.0)
    clock.now += 100
    copy_dir = tmp_path / "copy"
    shutil.copytree(m.run_dir, copy_dir)

    def snapshot(manifest: RunManifest) -> tuple[Any, ...]:
        return (
            manifest.summary(SHARDS),
            manifest.outputs(),
            manifest.pending(SHARDS),
            manifest.last_error("b"),
        )

    first = RunManifest(m.run_dir, clock=clock)
    second = RunManifest(m.run_dir, clock=clock)
    replay = RunManifest(copy_dir, clock=clock)
    assert snapshot(first) == snapshot(second) == snapshot(replay) == snapshot(m)
    assert snapshot(first) == snapshot(first)  # re-reading is idempotent


# --------------------------------------------------------------- multi-process
_SPAWN = multiprocessing.get_context("spawn")


def _claim_loop(run_dir: str, shards: list[str], queue: Any) -> None:
    manifest = RunManifest(Path(run_dir))
    mine: list[str] = []
    for shard_id in shards:
        if manifest.claim(shard_id, ttl_sec=600.0):
            mine.append(shard_id)
            manifest.mark_done(shard_id, {"pid": os.getpid()})
    queue.put(mine)


def _hold(run_dir: str, claimed: list[str], done: list[str], ready: MpEvent) -> None:
    manifest = RunManifest(Path(run_dir))
    for shard_id in claimed:
        assert manifest.claim(shard_id, ttl_sec=3600.0)
    for shard_id in done:
        manifest.mark_done(shard_id, {"by": "child"})
    ready.set()
    time.sleep(120)


def _spawn_and_kill(run_dir: Path, claimed: list[str], done: list[str]) -> None:
    ready = _SPAWN.Event()
    proc = _SPAWN.Process(target=_hold, args=(str(run_dir), claimed, done, ready))
    proc.start()
    try:
        assert ready.wait(60), "child never became ready"
    finally:
        assert proc.pid is not None
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(30)  # reap, so the pid is really gone (not a zombie)
    assert proc.exitcode == -signal.SIGKILL


def test_eight_processes_claim_every_shard_exactly_once(tmp_path: Path) -> None:
    m = _make(tmp_path)
    shards = [f"s{i:02d}" for i in range(50)]
    queue = _SPAWN.Queue()
    procs = [
        _SPAWN.Process(target=_claim_loop, args=(str(m.run_dir), shards, queue)) for _ in range(8)
    ]
    for proc in procs:
        proc.start()
    results: list[list[str]] = [queue.get(timeout=90) for _ in procs]
    for proc in procs:
        proc.join(30)
        assert proc.exitcode == 0

    claimed = [s for mine in results for s in mine]
    assert sorted(claimed) == shards  # none lost, none duplicated
    events = _events(m)
    assert [e["shard"] for e in events if e["ev"] == "claim"].count("s00") == 1
    claim_shards = [e["shard"] for e in events if e["ev"] == "claim"]
    assert sorted(claim_shards) == shards
    assert len([e for e in events if e["ev"] == "done"]) == 50
    assert m.pending(shards) == []
    assert m.summary(shards)["done"] == 50
    assert RunManifest(m.run_dir).corrupt_lines == 0


def test_dead_pid_claim_is_recovered_without_waiting_for_ttl(tmp_path: Path) -> None:
    m = _make(tmp_path)
    _spawn_and_kill(m.run_dir, claimed=["a"], done=[])
    # the child's claim has a 1 h TTL, but its process no longer exists
    assert m.summary()["stale"] == 1
    assert m.pending(["a"]) == ["a"]
    assert m.claim("a")
    assert not m.claim("a")


def test_crash_between_claim_and_done_resumes_only_unfinished(tmp_path: Path) -> None:
    m = _make(tmp_path)
    shards = ["a", "b", "c", "d"]
    # child finishes "a", claims "b" and is killed before marking it done; "c","d" untouched
    _spawn_and_kill(m.run_dir, claimed=["a", "b"], done=["a"])

    resumed = open_run(m.run_dir, CONFIG)
    todo = resumed.pending(shards)
    assert todo == ["b", "c", "d"]
    processed: list[str] = []
    for shard_id in todo:
        with shard(resumed, shard_id) as ctx:
            processed.append(shard_id)
            ctx.outputs["ok"] = True
    assert processed == ["b", "c", "d"]
    assert resumed.pending(shards) == []
    assert resumed.outputs()["a"] == {"by": "child"}
    assert set(resumed.outputs()) == set(shards)
    # a rerun after completion does nothing
    assert open_run(m.run_dir, CONFIG).pending(shards) == []


# =============================================================================== P0-25 hardening
def _raw_event(manifest: RunManifest, **fields: Any) -> None:
    """Append a hand-written event line (simulates another process / a past crash)."""
    with (manifest.run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(fields) + "\n")


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()  # reaped: the pid is really gone
    return proc.pid


def _stolen(tmp_path: Path) -> tuple[FakeClock, RunManifest]:
    """Worker A claimed with a 10 s TTL, the TTL expired, worker B stole the claim."""
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    assert m.claim("a", ttl_sec=10.0, worker="A")
    clock.now += 11
    assert m.claim("a", ttl_sec=100.0, worker="B")
    return clock, m


# --------------------------------------------------------------- 1. stale-worker events
def test_late_fail_from_stale_worker_does_not_clear_new_claim(tmp_path: Path) -> None:
    _, m = _stolen(tmp_path)
    attempts = m.mark_failed("a", "late boom", worker="A")
    assert attempts == 1  # only the abandonment counted, not A's late failure
    assert m.summary()["claimed"] == 1
    assert not m.claim("a", worker="C")
    assert m.heartbeat("a", worker="B")
    assert m.last_error("a") != "late boom"
    assert m.ignored_events == 1


def test_late_release_from_stale_worker_does_not_clear_new_claim(tmp_path: Path) -> None:
    _, m = _stolen(tmp_path)
    m.release("a", worker="A")
    assert m.summary()["claimed"] == 1
    assert not m.claim("a", worker="C")
    assert m.ignored_events == 1


def test_late_done_from_stale_worker_is_ignored_when_claim_was_stolen(tmp_path: Path) -> None:
    _, m = _stolen(tmp_path)
    assert m.mark_done("a", {"x": 1}, worker="A") is False
    assert not m.is_done("a")
    assert m.outputs() == {}
    assert m.summary()["claimed"] == 1
    assert m.ignored_events == 1
    assert m.mark_done("a", {"x": 2}, worker="B") is True
    assert m.outputs() == {"a": {"x": 2}}


def test_late_done_is_accepted_when_nobody_else_holds_the_shard(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    assert m.claim("a", ttl_sec=10.0, worker="A")
    clock.now += 11  # stale, but nobody stole it
    assert m.mark_done("a", {"x": 1}, worker="A") is True
    assert m.is_done("a")
    assert m.ignored_events == 0


def test_stale_holder_events_after_abandonment_are_ignored(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    assert m.claim("a", ttl_sec=10.0, worker="A")
    clock.now += 11
    assert m.claim("a", ttl_sec=10.0, worker="B")
    m.release("a", worker="B")  # claim is now free again
    assert m.mark_failed("a", "A is late", worker="A") == 1  # abandonment only
    assert m.ignored_events == 1


def test_shard_helper_passes_its_worker_through(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    with shard(m, "a", ttl_sec=10.0, worker="A"):
        clock.now += 11
        assert m.claim("a", worker="B")  # stolen while A is still running
    assert not m.is_done("a")  # A's late done does not count
    assert m.summary()["claimed"] == 1
    assert m.ignored_events == 1


def test_later_events_default_to_the_worker_that_claimed(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert m.claim("a", worker="custom-worker")
    assert m.heartbeat("a")
    m.mark_done("a", {"ok": True})
    assert m.is_done("a")
    assert m.ignored_events == 0


def test_fail_after_done_is_ignored(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert m.claim("a", worker="A")
    m.mark_done("a", {}, worker="A")
    m.mark_failed("a", "too late", worker="A")
    assert m.is_done("a")
    assert m.ignored_events == 1


# --------------------------------------------------------------- 2. crash-looping shards
def test_crash_looping_shard_is_exhausted_not_forever_stale(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)  # max_attempts = 3
    results: list[bool] = []
    for i in range(20):  # claim, then the worker "dies" (TTL expires)
        results.append(m.claim("a", ttl_sec=5.0, worker=f"w{i}"))
        clock.now += 6
    assert results == [True, True, True] + [False] * 17
    assert m.summary()["exhausted"] == 1
    assert m.pending(["a"]) == []
    assert [e["ev"] for e in _events(m)].count("abandoned") == 3


def test_stale_claim_on_last_attempt_already_counts_as_exhausted(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock, max_attempts=2)
    assert m.claim("a", ttl_sec=5.0, worker="w0")
    clock.now += 6
    assert m.claim("a", ttl_sec=5.0, worker="w1")  # abandonment 1
    clock.now += 6
    assert m.summary()["exhausted"] == 1  # stealing would be abandonment 2
    assert m.pending(["a"]) == []
    assert not m.claim("a", worker="w2")


def test_dead_pid_abandonment_counts_attempts(tmp_path: Path) -> None:
    m = _make(tmp_path, max_attempts=2)
    host = rm.default_worker_id().split(":")[0]
    for i in range(2):
        _raw_event(
            m,
            t=time.time(),
            ev="claim",
            shard="a",
            worker=f"dead{i}",
            host=host,
            pid=_dead_pid(),
            ttl=3600.0,
        )
        assert m.claim("a", ttl_sec=60.0, worker=f"live{i}") is (i == 0)
    assert m.summary()["exhausted"] == 1


# --------------------------------------------------------------- 3. host id cached once
def test_hostname_is_cached_and_roaming_does_not_break_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _make(tmp_path)
    assert m.claim("a")  # default worker id embeds the host name
    monkeypatch.setattr(socket, "gethostname", lambda: "roamed.local")
    assert m.heartbeat("a")
    assert rm.default_worker_id().split(":")[0] != "roamed.local"
    m.mark_done("a", {})
    assert m.is_done("a")


def test_roaming_hostname_does_not_make_dead_holder_look_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _make(tmp_path)  # populates the per-process host cache
    host = socket.gethostname()
    _raw_event(
        m,
        t=time.time(),
        ev="claim",
        shard="a",
        worker="gone",
        host=host,
        pid=_dead_pid(),
        ttl=3600.0,
    )
    monkeypatch.setattr(socket, "gethostname", lambda: "roamed.local")
    fresh = RunManifest(m.run_dir)
    assert fresh.summary()["stale"] == 1  # dead pid on *this* host, however it is named now
    assert fresh.claim("a")


def test_claim_events_store_the_cached_host(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    assert _events(m)[0]["host"] == socket.gethostname()


# --------------------------------------------------------------- 4. reads under the lock
def test_concurrent_readers_and_writers_do_not_race(tmp_path: Path) -> None:
    m = _make(tmp_path)
    stop = threading.Event()
    errors: list[BaseException] = []
    per_writer = 25

    def writer(index: int) -> None:
        try:
            for i in range(per_writer):
                sid = f"w{index}-{i}"
                assert m.claim(sid)
                m.mark_done(sid, {"i": i})
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def reader() -> None:
        try:
            while not stop.is_set():
                m.summary()
                m.outputs()
                m.pending([f"w{k}-{i}" for k in range(3) for i in range(per_writer)])
        except BaseException as exc:
            errors.append(exc)

    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        writers = [threading.Thread(target=writer, args=(k,)) for k in range(3)]
        readers = [threading.Thread(target=reader) for _ in range(3)]
        for t in readers + writers:
            t.start()
        for t in writers:
            t.join(60)
        stop.set()
        for t in readers:
            t.join(60)
    finally:
        sys.setswitchinterval(previous)
    assert errors == []
    assert m.summary()["done"] == 3 * per_writer


# --------------------------------------------------------------- 5. reserved ids, cleanup
@pytest.mark.parametrize(
    "bad",
    ["latest", "LATEST", "Latest", "lAtEsT", "manifest.json", "Manifest.JSON", "events.jsonl"],
)
def test_reserved_run_ids_are_rejected_without_side_effects(tmp_path: Path, bad: str) -> None:
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="reserved"):
        create_run(runs, "pass1", CONFIG, run_id=bad)
    assert not runs.exists() or list(runs.iterdir()) == []
    create_run(runs, "pass1", CONFIG, run_id="fine")  # nothing is wedged


def test_failed_create_run_leaves_no_stray_directory(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "LATEST").mkdir()  # makes the LATEST update fail after manifest.json was written
    with pytest.raises(OSError, match="LATEST"):
        create_run(runs, "pass1", CONFIG, run_id="r1")
    assert not (runs / "r1").exists()


def test_failed_atomic_write_keeps_old_content_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    create_run(runs, "pass1", CONFIG, run_id="r1")

    def boom(src: object, dst: object) -> None:
        raise OSError("disk on fire")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk on fire"):
        create_run(runs, "pass1", CONFIG, run_id="r2")
    monkeypatch.undo()
    assert (runs / "LATEST").read_text(encoding="utf-8").strip() == "r1"
    assert not (runs / "r2").exists()
    assert [p.name for p in runs.iterdir() if p.name.startswith(".")] == []
    assert sorted(p.name for p in runs.iterdir()) == ["LATEST", "r1"]


def test_resolve_latest_validates_the_pointer_content(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (tmp_path / "outside").mkdir()  # runs/../outside exists
    (runs / "LATEST").write_text("../outside\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LATEST"):
        resolve_run_id(runs, "latest")
    (runs / "LATEST").write_text("manifest.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LATEST"):
        resolve_run_id(runs, "latest")


def test_only_the_literal_latest_is_an_alias(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    create_run(runs, "pass1", CONFIG, run_id="r1")
    with pytest.raises(ValueError, match="reserved"):
        resolve_run_id(runs, "LATEST")


# --------------------------------------------------------------- 6. lock-free summary
def test_read_run_summary_counts_without_creating_a_lock(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    m.claim("a")
    m.mark_done("a", {"k": 1})
    m.claim("b")
    m.claim("c", ttl_sec=1.0, worker="x")
    m.mark_failed("c", "e", worker="x")
    (m.run_dir / "events.jsonl.lock").unlink(missing_ok=True)
    before = sorted(p.name for p in m.run_dir.iterdir())

    summary = rm.read_run_summary(m.run_dir, clock=clock)
    assert summary.meta == m.meta
    assert summary.counts == {
        "done": 1,
        "exhausted": 0,
        "claimed": 1,
        "stale": 0,
        "failed": 1,
        "idle": 0,
    }
    assert summary.corrupt_lines == 0
    assert summary.config_sha256 == config_sha256(CONFIG)
    assert sorted(p.name for p in m.run_dir.iterdir()) == before  # no lock file appeared


def test_read_run_summary_tolerates_torn_tail_and_does_not_trim_it(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    path = m.run_dir / "events.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"t":1.0,"ev":"do')
    raw = path.read_bytes()
    summary = rm.read_run_summary(m.run_dir)
    assert summary.corrupt_lines == 1
    assert summary.counts["claimed"] == 1
    assert path.read_bytes() == raw


def test_read_run_summary_works_on_a_read_only_directory(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    m.mark_done("a", {})
    m.claim("b")
    m.close()
    (m.run_dir / "events.jsonl.lock").unlink(missing_ok=True)
    m.run_dir.chmod(0o555)
    (m.run_dir / "events.jsonl").chmod(0o444)
    try:
        summary = rm.read_run_summary(m.run_dir)
        assert summary.counts["done"] == 1
        assert summary.counts["claimed"] == 1
        assert not (m.run_dir / "events.jsonl.lock").exists()
    finally:
        m.run_dir.chmod(0o755)
        (m.run_dir / "events.jsonl").chmod(0o644)


def test_read_run_summary_without_events_and_with_corrupt_middle(tmp_path: Path) -> None:
    m = _make(tmp_path)
    assert rm.read_run_summary(m.run_dir).counts["done"] == 0
    m.claim("a")
    m.claim("b")
    m.claim("c")
    path = m.run_dir / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = "{not json"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RunManifestError, match=r"line 2"):
        rm.read_run_summary(m.run_dir)
    with pytest.raises(RunManifestError, match="not a run directory"):
        rm.read_run_summary(tmp_path / "nope")


# --------------------------------------------------------------- 7. persistence hygiene
def _recorded_error(m: RunManifest, error: str) -> str:
    assert m.claim("e")
    m.mark_failed("e", error)
    stored = [e for e in _events(m) if e["ev"] == "fail"][-1]["error"]
    assert isinstance(stored, str)
    return stored


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("failed reading /Users/alice/data/ep1.h5: boom", "/Users/alice"),
        ("cannot open /var/folders/x4/T/tmp123/file", "/var/folders"),
        ("bad C:\\Users\\bob\\x.txt here", "bob"),
        ("bad ~/secret_dir/x here", "secret_dir"),
        ("request failed api_key=abc123XYZ end", "abc123XYZ"),
        ("auth token=tok_987654 failed", "tok_987654"),
        ("Authorization: Bearer eyJhbGciOi.payload.sig rejected", "eyJhbGciOi"),
        ("openai said sk-proj-ABCDEF1234567890 is invalid", "sk-proj-ABCDEF1234567890"),
        ("GET https://user:hunter2@example.com/x", "hunter2"),
    ],
)
def test_fail_errors_are_scrubbed_before_storing(tmp_path: Path, raw: str, secret: str) -> None:
    m = _make(tmp_path)
    stored = _recorded_error(m, raw)
    assert secret not in stored
    assert secret not in (m.last_error("e") or "")
    assert "<path>" in stored or "<redacted>" in stored


def test_scrub_keeps_uris_and_ordinary_text(tmp_path: Path) -> None:
    m = _make(tmp_path)
    text = "KeyError: 'x' while reading file:///lake/ep1 and s3://bucket/a/b (a/b ratio 1 / 2)"
    assert _recorded_error(m, text) == text


def test_fail_error_is_capped_at_2000_chars(tmp_path: Path) -> None:
    m = _make(tmp_path)
    stored = _recorded_error(m, "x" * 5000)
    assert len(stored) == 2000
    assert len(m.last_error("e") or "") == 2000


@pytest.mark.parametrize(
    "outputs",
    [
        {"p": "/Users/alice/ep1.h5"},
        {"nested": {"deep": ["ok", "/etc/passwd"]}},
        {"p": "~/data"},
        {"p": "C:\\data\\x"},
        {"/abs": "key-is-path"},
        {"x": float("nan")},
        {"x": [1.0, float("inf")]},
        {"x": 2**60},
    ],
)
def test_mark_done_rejects_paths_and_non_finite_before_appending(
    tmp_path: Path, outputs: dict[str, JsonValue]
) -> None:
    m = _make(tmp_path)
    assert m.claim("a")
    before = _events(m)
    with pytest.raises(ValueError, match="outputs"):
        m.mark_done("a", outputs)
    assert _events(m) == before
    assert not m.is_done("a")


def test_mark_done_accepts_uris_and_plain_values(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    out: dict[str, JsonValue] = {
        "uri": "file:///lake/ep1",
        "remote": "s3://b/k",
        "n": 3,
        "x": 0.5,
        "ids": ["a", "b"],
        "none": None,
        "rel": "a/b",
    }
    m.mark_done("a", out)
    assert m.outputs()["a"] == out


def test_shard_routes_invalid_outputs_to_mark_failed(tmp_path: Path) -> None:
    m = _make(tmp_path)
    with pytest.raises(ValueError, match="outputs"), shard(m, "a") as ctx:
        ctx.outputs["bad"] = float("nan")
    assert m.summary()["claimed"] == 0  # the claim did not linger
    assert m.summary()["failed"] == 1
    assert "outputs" in (m.last_error("a") or "")
    assert m.pending(["a"]) == ["a"]


# --------------------------------------------------------------- 8. validation / robustness
@pytest.mark.parametrize("ttl", [0.0, -1.0, float("nan"), float("inf")])
def test_claim_and_heartbeat_validate_ttl(tmp_path: Path, ttl: float) -> None:
    m = _make(tmp_path)
    with pytest.raises(ValueError, match="ttl_sec"):
        m.claim("a", ttl_sec=ttl)
    assert m.claim("a")
    with pytest.raises(ValueError, match="ttl_sec"):
        m.heartbeat("a", ttl_sec=ttl)


def test_heartbeat_can_change_the_ttl(tmp_path: Path) -> None:
    clock = FakeClock()
    m = _make(tmp_path, clock=clock)
    assert m.claim("a", ttl_sec=10.0)
    assert m.heartbeat("a", ttl_sec=100.0)
    clock.now += 50
    assert not m.claim("a")  # still live thanks to the longer TTL


def test_outputs_returns_defensive_copies(tmp_path: Path) -> None:
    m = _make(tmp_path)
    m.claim("a")
    payload: dict[str, JsonValue] = {"ids": ["x", "y"], "meta": {"k": 1}}
    m.mark_done("a", payload)
    payload["ids"] = ["mutated"]  # the caller's dict is not aliased either
    got = m.outputs()
    ids = got["a"]["ids"]
    assert isinstance(ids, list)
    ids.append("z")
    got["a"]["extra"] = 1
    assert m.outputs() == {"a": {"ids": ["x", "y"], "meta": {"k": 1}}}


def test_pid_liveness_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _make(tmp_path)
    host = socket.gethostname()

    def claim_event(shard_id: str, pid: int) -> None:
        _raw_event(
            m,
            t=time.time(),
            ev="claim",
            shard=shard_id,
            worker=shard_id,
            host=host,
            pid=pid,
            ttl=3600,
        )

    claim_event("zero", 0)
    claim_event("negative", -5)
    claim_event("noperm", 424242)
    claim_event("gone", 424243)

    def fake_kill(pid: int, sig: int) -> None:
        assert sig == 0
        if pid == 424242:
            raise PermissionError(1, "not permitted")
        raise ProcessLookupError(3, "no such process")

    monkeypatch.setattr(os, "kill", fake_kill)
    fresh = RunManifest(m.run_dir)
    assert fresh.pending(["zero", "negative", "noperm", "gone"]) == ["zero", "negative", "gone"]
    assert fresh.summary() == {
        "done": 0,
        "exhausted": 0,
        "claimed": 1,
        "stale": 3,
        "failed": 0,
        "idle": 0,
    }


def test_shrunk_or_replaced_log_refolds_from_scratch(tmp_path: Path) -> None:
    m = _make(tmp_path)
    for sid in ("a", "b", "c"):
        m.claim(sid)
        m.mark_done(sid, {})
    assert m.summary()["done"] == 3
    path = m.run_dir / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:2]), encoding="utf-8")  # truncated in place
    assert m.summary()["done"] == 1
    assert m.summary()["claimed"] == 0
    # replaced by a different file that is longer than what we had consumed
    path.unlink()
    other = [
        json.dumps({"t": 1.0, "ev": "done", "shard": f"z{i}", "worker": "w", "outputs": {}})
        for i in range(8)
    ]
    path.write_text("\n".join(other) + "\n", encoding="utf-8")
    assert m.summary()["done"] == 8
    assert m.is_done("z7")
    assert not m.is_done("a")


def test_unclaimed_events_without_worker_are_corrupt(tmp_path: Path) -> None:
    m = _make(tmp_path)
    _raw_event(m, t=1.0, ev="done", shard="a", outputs={})
    _raw_event(m, t=2.0, ev="release", shard="a", worker="w")
    with pytest.raises(RunManifestError, match=r"line 1"):
        m.summary()


# --------------------------------------------------------------- 9. append fd reuse
def test_many_operations_reuse_one_append_descriptor(tmp_path: Path) -> None:
    m = _make(tmp_path)
    for i in range(30):
        sid = f"s{i}"
        m.claim(sid)
        m.mark_done(sid, {})
    fresh = RunManifest(m.run_dir)
    assert fresh.summary()["done"] == 30
    m.close()
    assert m.summary()["done"] == 30  # usable again after close (re-opens lazily)
    m.claim("late")
    assert RunManifest(m.run_dir).summary()["claimed"] == 1


# --------------------------------------------------------------- 16-process SIGKILL stress
def _stress_worker(run_dir: str, shards: list[str], delay: float) -> None:
    manifest = RunManifest(Path(run_dir))
    for shard_id in shards:
        if manifest.claim(shard_id, ttl_sec=600.0):
            time.sleep(delay)  # a window in which SIGKILL leaves a dangling claim
            manifest.mark_done(shard_id, {"pid": os.getpid()})


def test_sixteen_process_sigkill_stress_never_corrupts_or_duplicates(tmp_path: Path) -> None:
    m = _make(tmp_path, max_attempts=50)  # kills are the point here, not exhaustion
    shards = [f"s{i:02d}" for i in range(60)]
    procs = [
        _SPAWN.Process(target=_stress_worker, args=(str(m.run_dir), shards, 0.01))
        for _ in range(16)
    ]
    for proc in procs:
        proc.start()
    rng = np.random.default_rng(0)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and m.summary(shards)["done"] < 15:
        time.sleep(0.01)
    victims = [procs[int(i)] for i in rng.choice(len(procs), size=8, replace=False)]
    for victim in victims:
        if victim.pid is not None and victim.is_alive():
            os.kill(victim.pid, signal.SIGKILL)
    for proc in procs:
        proc.join(60)
    # a final sweep resumes whatever the killed workers left behind
    for shard_id in m.pending(shards):
        with shard(m, shard_id) as ctx:
            ctx.outputs["pid"] = os.getpid()

    reader = RunManifest(m.run_dir)
    assert reader.summary(shards)["done"] == len(shards)
    assert reader.pending(shards) == []
    done_events = [e["shard"] for e in _events(m) if e["ev"] == "done"]
    assert sorted(done_events) == shards  # every shard done exactly once
    assert reader.corrupt_lines == 0
    assert reader.ignored_events == 0
