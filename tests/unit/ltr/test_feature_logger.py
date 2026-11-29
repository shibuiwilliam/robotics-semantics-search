"""Feature logger: round trip, layout, rotation, queue policy, concurrency, duplicates, sweep."""

from __future__ import annotations

import importlib
import logging
import os
import re
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr import feature_logger as fl
from robosearch.ltr._logging import layout
from robosearch.ltr.feature_logger import (
    NOT_DISPLAYED,
    FeatureLogError,
    FeatureLogger,
    FeatureLoggerConfig,
    FeatureSpecMismatch,
    LoggerConfigError,
    ReadStats,
    iter_training_frames,
    load_logger_config,
    load_query_vectors,
    query_vectors_ref_for,
    read_feature_logs,
    read_query_log,
)
from robosearch.schemas import feature_names
from robosearch.settings import get_settings

from .test_feature_logger_support import T0, K, World, make_world

pq: Any = importlib.import_module("pyarrow.parquet")  # pyarrow ships no type info

PART = re.compile(r"part-\d{6}-[0-9a-f]{32}\.parquet")


def cfg(**kw: object) -> FeatureLoggerConfig:
    base: dict[str, object] = {"flush_interval_sec": 60.0, "block_timeout_sec": 0.02}
    base.update(kw)
    return FeatureLoggerConfig.model_validate(base)


def partitions(root: Path, kind: str) -> list[Path]:
    return sorted(p for p in (root / kind).rglob("*") if p.is_file() and PART.fullmatch(p.name))


def log_world(lg: FeatureLogger, w: World) -> None:
    assert lg.log_query(w.record, w.vectors)
    assert lg.log_candidates(w.logs)


# ------------------------------------------------------------------------------ config
def test_default_config_loads_and_resolves_under_data_dir(tmp_path: Path) -> None:
    config = load_logger_config()
    assert config.queue_max_items >= 1 and config.full_policy in ("block", "drop")
    lg = FeatureLogger.from_settings(config)
    try:
        assert lg.root == get_settings().search_logs_dir
    finally:
        lg.close()


def test_config_rejects_unknown_keys_and_unsafe_roots(tmp_path: Path) -> None:
    bad = tmp_path / "x.yaml"
    bad.write_text("version: 1\nsurprise: 3\n", encoding="utf-8")
    with pytest.raises(LoggerConfigError):
        load_logger_config(bad)
    for root in ("/abs/path", "../up", "a/../b", "C:\\x", ""):
        bad.write_text(f"version: 1\nlog_root: '{root}'\n", encoding="utf-8")
        with pytest.raises(LoggerConfigError):
            load_logger_config(bad)
    with pytest.raises(LoggerConfigError):
        load_logger_config(tmp_path / "missing.yaml")


# ------------------------------------------------------------------------------ round trip
def test_round_trip_records_vectors_and_layout(tmp_path: Path) -> None:
    w = make_world(12)
    with FeatureLogger(tmp_path, cfg()) as lg:
        assert w.record.query_vectors_ref == lg.ref_for("Q-1")
        log_world(lg, w)
    assert read_query_log(tmp_path) == [w.record]
    assert read_feature_logs(tmp_path) == w.logs
    stored = load_query_vectors(w.record.query_vectors_ref or "", tmp_path)
    assert list(stored) == list(w.vectors)
    for key, vec in w.vectors.items():
        assert stored[key].dtype == np.float32
        assert stored[key].tobytes() == vec.tobytes()  # bit-exact
    # layout: dt partition of the record timestamp, final names only, no temp leftovers
    (q_part,) = partitions(tmp_path, "queries")
    (f_part,) = partitions(tmp_path, "features")
    assert q_part.parent.name == f_part.parent.name == "dt=2026-11-27"
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".logtmp")]
    table = pq.read_table(f_part)
    names = feature_names()
    assert len(names) >= 36
    for name in names:
        assert str(table.schema.field(f"f_{name}").type) == "double"
    assert {"query_id", "candidate_id", "rank_pre_postprocess", "rank_displayed"} <= set(
        table.column_names
    )
    assert {"model_version", "timestamp", "candidate_json"} <= set(table.column_names)
    stats = lg.stats
    assert (stats.enqueued, stats.written, stats.dropped, stats.errors) == (13, 13, 0, 0)


def test_persisted_ref_is_not_an_absolute_host_path(tmp_path: Path) -> None:
    w = make_world(2)
    with FeatureLogger(tmp_path, cfg()) as lg:
        log_world(lg, w)
    (part,) = partitions(tmp_path, "queries")
    raw = part.read_bytes()
    assert str(tmp_path).encode() not in raw
    ref = lg.ref_for("Q-1")
    assert ref == query_vectors_ref_for("Q-1") and ref.startswith("file:///search-log/vectors/")
    assert str(tmp_path) not in ref
    good_digest = ref.rsplit("/", 1)[1].removesuffix(".npz")
    shard = good_digest[:2]
    for foreign in (  # right grammar and shard, wrong anchor: never resolved
        f"file:///elsewhere/vectors/{shard}/{good_digest}.npz",
        f"file://{tmp_path}/vectors/{shard}/{good_digest}.npz",
        f"s3://bucket/search-log/vectors/{shard}/{good_digest}.npz",
    ):
        with pytest.raises(FeatureLogError):
            layout.vectors_path(tmp_path, foreign)
    assert layout.vectors_path(tmp_path, ref) == tmp_path / "vectors" / shard / f"{good_digest}.npz"
    for bad in (
        "file:///elsewhere/vectors/ab/" + "a" * 64 + ".npz",
        "file:///search-log/vectors/ab/../../x.npz",
        "file:///search-log/vectors/zz/" + "a" * 64 + ".npz",
        "file:///search-log/vectors/ab/" + "a" * 64 + ".npz",  # shard mismatch
    ):
        with pytest.raises(FeatureLogError):
            layout.vectors_path(tmp_path, bad)


def test_unicode_and_odd_query_ids_get_safe_refs(tmp_path: Path) -> None:
    qid = "クエリ 1/../x"
    w = make_world(2, query_id=qid)
    with FeatureLogger(tmp_path, cfg()) as lg:
        log_world(lg, w)
    assert read_query_log(tmp_path)[0].query_id == qid
    assert load_query_vectors(lg.ref_for(qid), tmp_path)[K.text_to_text_emb].shape == (4,)


# ------------------------------------------------------------------------------ rotation
def test_rotation_by_rows(tmp_path: Path) -> None:
    with FeatureLogger(tmp_path, cfg(max_rows_per_partition=100)) as lg:
        for i in range(3):
            w = make_world(300, query_id=f"Q-{i}", id_prefix=f"S{i}")
            log_world(lg, w)
    parts = partitions(tmp_path, "features")
    assert len(parts) == 9
    assert all(pq.read_metadata(p).num_rows == 100 for p in parts)
    assert lg.stats.written == 900 + 3


def test_rotation_by_bytes(tmp_path: Path) -> None:
    with FeatureLogger(tmp_path, cfg(max_bytes_per_partition=4096)) as lg:
        log_world(lg, make_world(60))
    parts = partitions(tmp_path, "features")
    assert len(parts) > 3
    assert sum(pq.read_metadata(p).num_rows for p in parts) == 60


def test_rotation_by_time_makes_rows_visible_before_close(tmp_path: Path) -> None:
    lg = FeatureLogger(tmp_path, cfg(flush_interval_sec=0.05))
    try:
        log_world(lg, make_world(5))
        deadline = time.monotonic() + 10
        while not partitions(tmp_path, "features") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert partitions(tmp_path, "features") and partitions(tmp_path, "queries")
    finally:
        lg.close()


def test_close_flushes_the_final_partial_partition(tmp_path: Path) -> None:
    lg = FeatureLogger(tmp_path, cfg(max_rows_per_partition=10_000, flush_interval_sec=3600))
    log_world(lg, make_world(7))
    time.sleep(0.2)
    assert not partitions(tmp_path, "features")  # still buffered
    lg.close()
    assert len(read_feature_logs(tmp_path)) == 7
    assert len(read_query_log(tmp_path)) == 1
    lg.close()  # idempotent


def test_flush_method_publishes_buffers(tmp_path: Path) -> None:
    with FeatureLogger(tmp_path, cfg(flush_interval_sec=3600)) as lg:
        log_world(lg, make_world(4))
        assert lg.flush(timeout=10)
        assert len(read_feature_logs(tmp_path)) == 4


def test_partition_is_split_by_row_timestamp_date(tmp_path: Path) -> None:
    day2 = T0 + timedelta(days=1)
    with FeatureLogger(tmp_path, cfg()) as lg:
        log_world(lg, make_world(3, query_id="A", timestamp=T0))
        log_world(lg, make_world(3, query_id="B", timestamp=day2, id_prefix="B"))
    dirs = sorted(p.name for p in (tmp_path / "features").iterdir())
    assert dirs == ["dt=2026-11-27", "dt=2026-11-28"]
    only_second = read_feature_logs(tmp_path, date_from=date(2026, 11, 28))
    assert {log.query_id for log in only_second} == {"B"}
    assert [r.query_id for r in read_query_log(tmp_path, date_to=date(2026, 11, 27))] == ["A"]


# ------------------------------------------------------------------------------ queue policy
class Gate:
    """Blocks the writer inside ``_handle`` until released (deterministic full queue)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        original = FeatureLogger._handle  # pyright: ignore[reportPrivateUsage]

        def slow(logger: FeatureLogger, item: Any) -> None:
            self.entered.set()
            self.release.wait(30)
            original(logger, item)

        monkeypatch.setattr(FeatureLogger, "_handle", slow)


def test_queue_full_blocks_then_drops_and_counts_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    gate = Gate(monkeypatch)
    w = make_world(300)
    lg = FeatureLogger(tmp_path, cfg(queue_max_items=2, block_timeout_sec=0.05))
    try:
        with caplog.at_level(logging.WARNING, logger="robosearch.ltr.feature_logger"):
            assert lg.log_candidates(w.logs)  # taken by the writer, which then blocks
            assert gate.entered.wait(10)
            assert lg.log_candidates(w.logs) and lg.log_candidates(w.logs)  # fill the queue
            start = time.perf_counter()
            assert lg.log_candidates(w.logs) is False  # full: waits ~block_timeout, then drops
            waited = time.perf_counter() - start
            assert 0.04 <= waited < 2.0
        assert lg.stats.dropped == 300  # records, not calls
        assert lg.stats.enqueued == 900
        assert any("dropp" in r.getMessage().lower() for r in caplog.records)
    finally:
        gate.release.set()
        lg.close()
    stats = lg.stats
    assert stats.written == 900 and stats.errors == 0 and stats.dropped == 300
    assert len(read_feature_logs(tmp_path, dedupe=False)) == 900  # nothing queued was lost


def test_drop_policy_never_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Gate(monkeypatch)
    w = make_world(10)
    lg = FeatureLogger(tmp_path, cfg(queue_max_items=1, full_policy="drop", block_timeout_sec=5))
    try:
        assert lg.log_candidates(w.logs)
        assert gate.entered.wait(10)
        assert lg.log_candidates(w.logs)
        start = time.perf_counter()
        assert lg.log_candidates(w.logs) is False
        assert time.perf_counter() - start < 0.5
        assert lg.log_query(w.record, w.vectors) is False
        assert lg.stats.dropped == 11
    finally:
        gate.release.set()
        lg.close()


def test_offered_equals_enqueued_plus_dropped_under_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = Gate(monkeypatch)
    w = make_world(5)
    lg = FeatureLogger(tmp_path, cfg(queue_max_items=3, block_timeout_sec=0.0))
    try:
        offered = 0
        for _ in range(20):
            lg.log_candidates(w.logs)
            offered += 5
        stats = lg.stats
        assert stats.enqueued + stats.dropped == offered
        assert stats.dropped > 0
    finally:
        gate.release.set()
        lg.close()
    assert lg.stats.written + lg.stats.errors == lg.stats.enqueued


# ------------------------------------------------------------------------------ misuse
def test_log_after_close_is_dropped_not_raised(tmp_path: Path) -> None:
    w = make_world(3)
    lg = FeatureLogger(tmp_path, cfg())
    lg.close()
    assert lg.log_query(w.record, w.vectors) is False
    assert lg.log_candidates(w.logs) is False
    assert lg.stats.dropped == 1 + 3 and lg.stats.enqueued == 0
    assert not partitions(tmp_path, "features") and not partitions(tmp_path, "queries")


def test_invalid_query_inputs_are_rejected_without_raising(tmp_path: Path) -> None:
    w = make_world(2)
    other = make_world(2, query_id="Q-2")
    with FeatureLogger(tmp_path, cfg()) as lg:
        assert lg.log_query(w.record, None) is False  # vector_keys but no vectors
        wrong_ref = w.record.model_copy(
            update={"query_vectors_ref": other.record.query_vectors_ref}
        )
        assert lg.log_query(wrong_ref, w.vectors) is False  # ref of another query
        missing_key = {k: v for k, v in w.vectors.items() if k is not K.motion_to_canonical}
        assert lg.log_query(w.record, missing_key) is False  # keys != vector_keys
        bad = dict(w.vectors)
        bad[K.text_to_text_emb] = np.array([np.nan, 1, 2, 3], dtype=np.float32)
        assert lg.log_query(w.record, bad) is False  # non-finite
        assert lg.stats.dropped == 4 and lg.stats.enqueued == 0
    assert not partitions(tmp_path, "queries")
    assert not (tmp_path / "vectors").exists()


def test_query_without_vectors_needs_no_ref(tmp_path: Path) -> None:
    w = make_world(2, query_id="Q-nv", with_vectors=False)
    with FeatureLogger(tmp_path, cfg()) as lg:
        assert lg.log_query(w.record, None)
        assert lg.log_query(w.record.model_copy(update={"query_id": "Q-nv2"}), {})
    assert {r.query_id for r in read_query_log(tmp_path)} == {"Q-nv", "Q-nv2"}
    assert not (tmp_path / "vectors").exists()


def test_caller_mutating_vectors_after_the_call_does_not_corrupt_the_log(tmp_path: Path) -> None:
    w = make_world(2)
    vectors = {k: v.copy() for k, v in w.vectors.items()}
    expected = {k: v.copy() for k, v in w.vectors.items()}
    with FeatureLogger(tmp_path, cfg(flush_interval_sec=3600)) as lg:
        lg.log_query(w.record, vectors)
        for v in vectors.values():
            v[:] = 123.0
    stored = load_query_vectors(w.record.query_vectors_ref or "", tmp_path)
    for k, v in expected.items():
        assert stored[k].tobytes() == v.tobytes()


# ------------------------------------------------------------------------------ concurrency
def test_four_concurrent_producers_lose_nothing(tmp_path: Path) -> None:
    n_threads, n_queries, n_cands = 4, 25, 20
    worlds = {
        (t, q): make_world(n_cands, query_id=f"Q-{t}-{q}", id_prefix=f"T{t}Q{q}", seed=t * 100 + q)
        for t in range(n_threads)
        for q in range(n_queries)
    }
    results: list[bool] = []
    lock = threading.Lock()
    lg = FeatureLogger(tmp_path, cfg(queue_max_items=100_000, max_rows_per_partition=500))

    def producer(t: int) -> None:
        for q in range(n_queries):
            w = worlds[(t, q)]
            ok = lg.log_query(w.record, w.vectors) and lg.log_candidates(w.logs)
            with lock:
                results.append(ok)

    threads = [threading.Thread(target=producer, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    lg.close()
    assert all(results) and len(results) == n_threads * n_queries
    total = n_threads * n_queries
    stats = lg.stats
    assert stats.enqueued == total * (1 + n_cands) and stats.written == stats.enqueued
    assert stats.dropped == 0 and stats.errors == 0
    read = ReadStats()
    logs = read_feature_logs(tmp_path, stats=read)
    assert len(logs) == total * n_cands and read.duplicates == 0
    assert len({(x.query_id, x.candidate_id) for x in logs}) == len(logs)
    assert len(read_query_log(tmp_path)) == total


# ------------------------------------------------------------------------------ duplicates
def test_duplicates_keep_last_by_timestamp_and_are_counted(tmp_path: Path) -> None:
    w = make_world(4)
    first = w.logs[0].model_copy(update={"rank_displayed": None})
    later = w.logs[0].model_copy(
        update={"rank_displayed": 3, "timestamp": w.logs[0].timestamp + timedelta(seconds=5)}
    )
    with FeatureLogger(tmp_path, cfg()) as lg:
        lg.log_query(w.record, w.vectors)
        lg.log_candidates([later])  # newer row written FIRST ...
        assert lg.flush(10)
        lg.log_candidates([first, *w.logs[1:]])  # ... older duplicate lands in a later partition
        lg.log_query(w.record, w.vectors)  # a retry of the query as well
    stats = ReadStats()
    logs = {x.candidate_id: x for x in read_feature_logs(tmp_path, stats=stats)}
    assert stats.duplicates == 1
    assert logs[w.logs[0].candidate_id].rank_displayed == 3  # last BY TIMESTAMP, not by file
    qstats = ReadStats()
    assert len(read_query_log(tmp_path, stats=qstats)) == 1 and qstats.duplicates == 1
    raw = read_feature_logs(tmp_path, dedupe=False)
    assert len(raw) == 5
    tstats = ReadStats()
    frames = list(iter_training_frames(tmp_path, stats=tstats))
    assert tstats.duplicates == 1 and len(frames) == 1 and len(frames[0].candidate_ids) == 4
    assert frames[0].rank_displayed[0] == 3


def test_timestamp_tie_prefers_the_later_row(tmp_path: Path) -> None:
    w = make_world(1)
    a = w.logs[0].model_copy(update={"rank_displayed": 1})
    b = w.logs[0].model_copy(update={"rank_displayed": 2})
    with FeatureLogger(tmp_path, cfg()) as lg:
        lg.log_candidates([a, b])
    (only,) = read_feature_logs(tmp_path)
    assert only.rank_displayed == 2


# ------------------------------------------------------------------------------ training frames
def test_iter_training_frames_matrix_order_and_ranks(tmp_path: Path) -> None:
    w1 = make_world(6, query_id="Q-a", seed=1, id_prefix="A")
    w2 = make_world(5, query_id="Q-b", seed=2, id_prefix="B", timestamp=T0 + timedelta(minutes=1))
    with FeatureLogger(tmp_path, cfg()) as lg:
        for w in (w2, w1):
            log_world(lg, w)
    frames = list(iter_training_frames(tmp_path))
    assert [f.query_id for f in frames] == ["Q-a", "Q-b"]  # by query time
    names = feature_names()
    for frame, w in zip(frames, (w1, w2), strict=True):
        assert frame.feature_names == names
        assert (
            frame.features.shape == (len(w.logs), len(names)) and frame.features.dtype == np.float64
        )
        expected = np.array([[log.features[n] for n in names] for log in w.logs])
        assert np.array_equal(frame.features, expected)  # exact, FEATURE_SPEC order
        assert list(frame.candidate_ids) == [log.candidate_id for log in w.logs]
        assert list(frame.rank_pre_postprocess) == list(range(1, len(w.logs) + 1))
        assert list(frame.rank_displayed[-2:]) == [NOT_DISPLAYED, NOT_DISPLAYED]
        assert frame.rank_displayed[0] == 1
        assert np.array_equal(frame.weights, np.ones(len(w.logs)))
        assert frame.model_version == "model-v1"
    assert list(iter_training_frames(tmp_path, profile="no_such_profile")) == []
    only = list(iter_training_frames(tmp_path, query_ids={"Q-b"}))
    assert [f.query_id for f in only] == ["Q-b"]


def test_empty_root_reads_empty(tmp_path: Path) -> None:
    assert read_query_log(tmp_path / "nothing") == []
    assert read_feature_logs(tmp_path / "nothing") == []
    assert list(iter_training_frames(tmp_path / "nothing")) == []


# ------------------------------------------------------------------------------ readers vs junk
def test_reader_ignores_temp_and_unknown_files(tmp_path: Path) -> None:
    w = make_world(5)
    with FeatureLogger(tmp_path, cfg()) as lg:
        log_world(lg, w)
    fdir = tmp_path / "features" / "dt=2026-11-27"
    qdir = tmp_path / "queries" / "dt=2026-11-27"
    uuid32 = "a" * 32
    (fdir / f".part-000099-{uuid32}.parquet.4242.deadbeef.logtmp").write_bytes(b"PAR1 half")
    (fdir / f"part-000099-{uuid32}.parquet.tmp").write_bytes(b"not parquet")
    (fdir / "notes.txt").write_text("hello")
    (fdir / "part-bad.parquet").write_bytes(b"garbage")
    (qdir / "README").write_text("x")
    (tmp_path / "features" / "dt=garbage").mkdir()
    (tmp_path / "features" / "dt=garbage" / f"part-000001-{uuid32}.parquet").write_bytes(b"x")
    (tmp_path / "features" / "stray.parquet").write_bytes(b"x")
    assert read_feature_logs(tmp_path) == w.logs
    assert read_query_log(tmp_path) == [w.record]
    assert len(list(iter_training_frames(tmp_path))) == 1


def test_corrupt_final_named_partition_raises_clearly(tmp_path: Path) -> None:
    fdir = tmp_path / "features" / "dt=2026-11-27"
    fdir.mkdir(parents=True)
    (fdir / f"part-000001-{'b' * 32}.parquet").write_bytes(b"not parquet at all")
    with pytest.raises(FeatureLogError):
        read_feature_logs(tmp_path)


def test_partition_from_another_feature_spec_is_refused(tmp_path: Path) -> None:
    w = make_world(3)
    with FeatureLogger(tmp_path, cfg()) as lg:
        log_world(lg, w)
    (part,) = partitions(tmp_path, "features")
    table = pq.read_table(part)
    meta = dict(table.schema.metadata or {})
    meta[b"robosearch.feature_names"] = b'["something_else"]'
    pq.write_table(table.replace_schema_metadata(meta), part)
    with pytest.raises(FeatureSpecMismatch):
        read_feature_logs(tmp_path)
    with pytest.raises(FeatureSpecMismatch):
        list(iter_training_frames(tmp_path))


# ------------------------------------------------------------------------------ startup sweep
def _dead_pid() -> int:
    proc = subprocess.run(
        [sys.executable, "-c", "import os;print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(proc.stdout.strip())


def test_startup_sweep_removes_only_stale_own_temp_files(tmp_path: Path) -> None:
    w = make_world(2)
    with FeatureLogger(tmp_path, cfg()) as lg:
        log_world(lg, w)
    fdir = tmp_path / "features" / "dt=2026-11-27"
    vdir = next(p for p in (tmp_path / "vectors").iterdir() if p.is_dir())
    dead = _dead_pid()
    uuid32 = "c" * 32
    dead_tmp = fdir / f".part-000007-{uuid32}.parquet.{dead}.0123abcd.logtmp"
    dead_vec = vdir / f".{'d' * 64}.npz.{dead}.0123abcd.logtmp"
    live_tmp = fdir / f".part-000008-{uuid32}.parquet.{os.getpid()}.0123abcd.logtmp"
    old_live = fdir / f".part-000009-{uuid32}.parquet.{os.getpid()}.89abcdef.logtmp"
    foreign = fdir / f".something-else.{dead}.0123abcd.tmp"
    unknown = fdir / "keep-me.txt"
    similar = fdir / f".part-000001-{uuid32}.parquet.{dead}.xyz.logtmp"  # not 8 hex
    for p in (dead_tmp, dead_vec, live_tmp, old_live, foreign, unknown, similar):
        p.write_bytes(b"x")
    ancient = time.time() - 10_000
    os.utime(old_live, (ancient, ancient))
    lg2 = FeatureLogger(tmp_path, cfg(stale_temp_after_sec=3600))
    lg2.close()
    assert lg2.swept == 3  # dead_tmp, dead_vec, old_live (live + fresh one is kept)
    assert not dead_tmp.exists() and not dead_vec.exists() and not old_live.exists()
    assert live_tmp.exists() and foreign.exists() and unknown.exists() and similar.exists()
    assert read_feature_logs(tmp_path) == w.logs  # real data untouched


# ------------------------------------------------------------------------------ misc hygiene
def test_scrub_message_removes_paths_and_secrets() -> None:
    text = "failed writing /Users/me/data/logs/x.parquet api_key=sk-abc123 ~/secret/a.txt ok"
    out = layout.scrub_message(text)
    assert "/Users" not in out and "sk-abc123" not in out and "~/secret" not in out
    assert "failed writing" in out


def test_write_failure_is_counted_scrubbed_and_does_not_stop_the_logger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = {"n": 0}
    real = layout._replace  # pyright: ignore[reportPrivateUsage]

    def flaky(src: Path, dst: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(f"disk exploded at {src}")
        real(src, dst)

    monkeypatch.setattr(layout, "_replace", flaky)
    w = make_world(4)
    with (
        caplog.at_level(logging.WARNING, logger="robosearch.ltr.feature_logger"),
        FeatureLogger(tmp_path, cfg()) as lg,
    ):
        lg.log_candidates(w.logs)
        assert lg.flush(10)
        assert lg.stats.errors == 4 and lg.stats.written == 0
        w2 = make_world(3, query_id="Q-2", id_prefix="N")
        lg.log_candidates(w2.logs)
    assert lg.stats.written == 3 and lg.stats.errors == 4
    assert [x.query_id for x in read_feature_logs(tmp_path)] == ["Q-2"] * 3
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "disk exploded" in messages and str(tmp_path) not in messages
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".logtmp")]


def test_logger_never_imports_api_or_reads_environment_secrets() -> None:
    source = Path(fl.__file__).read_text(encoding="utf-8")
    assert "robosearch.api" not in source and "os.environ" not in source
