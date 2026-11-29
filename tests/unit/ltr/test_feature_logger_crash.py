"""Crash safety of the feature logger: injected failures at the rename and a real SIGKILL."""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._logging import layout
from robosearch.ltr.feature_logger import (
    FeatureLogger,
    FeatureLoggerConfig,
    iter_training_frames,
    load_query_vectors,
    read_feature_logs,
    read_query_log,
)

from .test_feature_logger_support import make_world

pq: Any = importlib.import_module("pyarrow.parquet")  # pyarrow ships no type info

REPO = Path(__file__).resolve().parents[3]
FINAL = re.compile(r"part-\d{6}-[0-9a-f]{32}\.parquet")


def cfg(**kw: object) -> FeatureLoggerConfig:
    base: dict[str, object] = {"flush_interval_sec": 3600.0, "block_timeout_sec": 0.02}
    base.update(kw)
    return FeatureLoggerConfig.model_validate(base)


def visible(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.parquet") if FINAL.fullmatch(p.name)]


def temps(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.name.endswith(".logtmp")]


class Kill(BaseException):
    """Stands in for anything that unwinds a thread without being an ``Exception``."""


def test_exception_before_replace_leaves_no_visible_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def boom(src: Path, dst: Path) -> None:
        seen.append(dst.name)
        raise OSError("rename failed")

    monkeypatch.setattr(layout, "_replace", boom)
    w = make_world(6)
    with FeatureLogger(tmp_path, cfg()) as lg:
        lg.log_query(w.record, w.vectors)
        lg.log_candidates(w.logs)
        assert lg.flush(10)
    assert seen  # the failure point was really reached
    assert not visible(tmp_path) and not temps(tmp_path)
    assert lg.stats.written == 0 and lg.stats.errors == 7
    assert read_feature_logs(tmp_path) == [] and read_query_log(tmp_path) == []
    assert list(iter_training_frames(tmp_path)) == []


def test_partial_parquet_write_never_becomes_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = pq.write_table

    def torn(table: object, where: object, **kw: object) -> None:
        real(table, where, **kw)  # type: ignore[arg-type]
        fh = where
        assert hasattr(fh, "truncate") and hasattr(fh, "tell")
        fh.truncate(fh.tell() // 2)  # type: ignore[union-attr]
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", torn)
    w = make_world(8)
    with FeatureLogger(tmp_path, cfg()) as lg:
        lg.log_candidates(w.logs)
        assert lg.flush(10)
    assert not visible(tmp_path) and not temps(tmp_path)
    assert lg.stats.errors == 8
    monkeypatch.undo()
    with FeatureLogger(tmp_path, cfg()) as lg2:  # the log keeps working afterwards
        lg2.log_candidates(w.logs)
    assert read_feature_logs(tmp_path) == w.logs


def test_dying_writer_thread_loses_nothing_visible_and_close_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layout._replace  # pyright: ignore[reportPrivateUsage]
    fired = {"n": 0}

    def die_once(src: Path, dst: Path) -> None:
        if dst.name.startswith("part-") and fired["n"] == 0:
            fired["n"] = 1
            raise Kill
        real(src, dst)

    monkeypatch.setattr(layout, "_replace", die_once)
    w = make_world(9)
    lg = FeatureLogger(tmp_path, cfg())
    try:
        lg.log_query(w.record, w.vectors)
        lg.log_candidates(w.logs)
        lg.flush(timeout=2)  # the writer dies handling this
        deadline = time.monotonic() + 10
        while lg._thread.is_alive() and time.monotonic() < deadline:  # pyright: ignore[reportPrivateUsage]
            time.sleep(0.01)
        assert not lg._thread.is_alive()  # pyright: ignore[reportPrivateUsage]
        assert not visible(tmp_path) and not temps(tmp_path)  # nothing half-written is visible
        assert read_feature_logs(tmp_path) == []  # readers still work
        before = lg.stats
        assert lg.log_candidates(w.logs) is False  # dead writer: dropped immediately, no hang
        assert lg.stats.dropped == before.dropped + 9
    finally:
        start = time.perf_counter()
        lg.close()  # must not hang; recovers the buffered rows inline
        assert time.perf_counter() - start < 5
    assert read_feature_logs(tmp_path) == w.logs
    assert read_query_log(tmp_path) == [w.record]
    assert lg.stats.written == 10 and lg.stats.errors == 0


def test_fsync_precedes_rename_for_every_published_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, str]] = []
    real_replace = layout._replace  # pyright: ignore[reportPrivateUsage]
    real_fsync = layout._fsync  # pyright: ignore[reportPrivateUsage]

    def replace(src: Path, dst: Path) -> None:
        events.append(("replace", dst.name))
        real_replace(src, dst)

    def fsync(fd: int) -> None:
        events.append(("fsync", ""))
        real_fsync(fd)

    monkeypatch.setattr(layout, "_replace", replace)
    monkeypatch.setattr(layout, "_fsync", fsync)
    w = make_world(3)
    with FeatureLogger(tmp_path, cfg()) as lg:
        lg.log_query(w.record, w.vectors)
        lg.log_candidates(w.logs)
    replaces = [i for i, e in enumerate(events) if e[0] == "replace"]
    assert len(replaces) == 3  # vectors, queries partition, features partition
    previous = -1
    for index in replaces:
        # at least one fsync (the temp file's) happened since the previous publication
        assert any(e[0] == "fsync" for e in events[previous + 1 : index]), events
        previous = index
    # the first fsync after a replace is the directory fsync, still after the rename
    assert events[replaces[0] + 1][0] == "fsync"


# ------------------------------------------------------------------------------ SIGKILL
_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig
    from tests.unit.ltr.test_feature_logger_support import make_world

    root = Path(sys.argv[1])
    config = FeatureLoggerConfig(
        max_rows_per_partition=40, flush_interval_sec=0.01, queue_max_items=100000
    )
    lg = FeatureLogger(root, config)
    i = 0
    while True:
        w = make_world(30, query_id=f"Q-{i}", id_prefix=f"S{i}", seed=i % 7)
        lg.log_query(w.record, w.vectors)
        lg.log_candidates(w.logs)
        i += 1
        if i == 3:
            print("READY", flush=True)
    """
)


@pytest.mark.parametrize("extra_delay_sec", [0.0, 0.07, 0.31])
def test_sigkill_while_logging_leaves_only_readable_partitions(
    tmp_path: Path, extra_delay_sec: float
) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(REPO / "src")])
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"  # imports done, logging started
        deadline = time.monotonic() + 60
        while len(visible(tmp_path)) < 6 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(extra_delay_sec)
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == -signal.SIGKILL
    parts = visible(tmp_path)
    assert len(parts) >= 6
    for part in parts:  # every visible partition is a complete, readable Parquet file
        meta = pq.read_metadata(part)
        assert meta.num_rows == pq.read_table(part).num_rows > 0
    logs = read_feature_logs(tmp_path)
    queries = read_query_log(tmp_path)
    assert logs and queries
    assert list(iter_training_frames(tmp_path))
    for record in queries:  # a visible query row always has its durable vector file
        assert record.query_vectors_ref is not None
        assert load_query_vectors(record.query_vectors_ref, tmp_path)
    # leftovers (if the kill hit mid-write) are hidden temps owned by the dead pid ...
    left = temps(tmp_path)
    assert all(layout.TEMP_NAME_RE.fullmatch(p.name) for p in left)
    # ... and the next logger's startup sweep removes them without touching real data
    n_before = len(read_feature_logs(tmp_path))
    with FeatureLogger(tmp_path, cfg()) as relaunch:
        assert relaunch.swept == len(left)
    assert not temps(tmp_path)
    assert len(read_feature_logs(tmp_path)) == n_before


# ------------------------------------------------------------------------ interpreter exit (B-37)
_ATEXIT_ONLY = """
import sys
from pathlib import Path

from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig
from tests.unit.ltr.test_feature_logger_support import make_world

world = make_world(6)
assert "pandas" not in sys.modules, "precondition: nothing may have imported pandas yet"
logger = FeatureLogger(Path(sys.argv[1]), FeatureLoggerConfig(flush_interval_sec=3600.0))
assert logger.log_query(world.record, world.vectors)
assert logger.log_candidates(world.logs)
# neither flush() nor close(): only the atexit handler of the module closes the logger
"""


def test_rows_survive_when_only_the_atexit_handler_closes_a_logger_that_never_wrote(
    tmp_path: Path,
) -> None:
    """B-37: pyarrow imports pandas on its first array build, which raises at interpreter exit
    ("can't register atexit after shutdown"); the logger warms that path at construction."""
    assert importlib.util.find_spec("pandas") is not None, "the failure needs pandas installed"
    env = {**os.environ, "PYTHONPATH": f"{REPO / 'src'}{os.pathsep}{REPO}", "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _ATEXIT_ONLY, str(tmp_path)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rows = read_feature_logs(tmp_path)
    assert len(rows) == 6, proc.stderr
    records = read_query_log(tmp_path)
    assert [r.query_id for r in records] == ["Q-1"]
    ref = records[0].query_vectors_ref
    assert ref is not None
    assert set(load_query_vectors(ref, tmp_path)) == set(records[0].vector_keys)
    assert "partition write failed" not in proc.stderr and not temps(tmp_path)
