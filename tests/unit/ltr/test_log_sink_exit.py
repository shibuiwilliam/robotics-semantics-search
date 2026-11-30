"""Interpreter exit with a live mirror and nothing closed explicitly (ADR-0016).

Whatever order the logger modules and ``log_sink`` were imported in, the partitions the writers
still hold are written locally and reach the mirror before the shipper closes. The local flush
never depends on the mirror, and the exit stays bounded.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr.feature_logger import read_feature_logs, read_query_log
from robosearch.ltr.feedback_log import read_events, read_impressions

REPO = Path(__file__).resolve().parents[3]
ORDERS = ("writers_first", "log_sink_first")

CHILD = textwrap.dedent(
    """
    import atexit, json, sys, threading
    from pathlib import Path

    root, order, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    state = {"kinds": []}

    def report():
        stats = state["shipper"].stats()
        print(json.dumps({
            "accepted": stats.accepted, "shipped": stats.shipped, "failed": stats.failed,
            "dropped": stats.dropped, "pending": stats.pending,
            "kinds": sorted(state["kinds"]), "late": state.get("late"),
        }), flush=True)

    atexit.register(report)  # registered first, so it runs after every other exit handler

    def late():
        # an application's own exit handler, registered between the two imports
        world, logger, feedback = state["world"], state["logger"], state["feedback"]
        state["late"] = [
            logger.log_candidates(world.logs[:1]),
            feedback.record_impression(make_impression("Q-late")),
        ]

    WRITERS = ("robosearch.ltr.feature_logger", "robosearch.ltr._feedback.writer")
    if order == "writers_first":
        import robosearch.ltr.feature_logger, robosearch.ltr.feedback_log
        assert "robosearch.ltr.log_sink" not in sys.modules
        atexit.register(late)
        import robosearch.ltr.log_sink
    else:
        import robosearch.ltr.log_sink
        assert not [name for name in WRITERS if name in sys.modules]
        import robosearch.ltr.feature_logger, robosearch.ltr.feedback_log

    from robosearch.ltr._logging import layout
    from robosearch.ltr.feature_logger import FeatureLogger
    from robosearch.ltr.feedback_log import FeedbackLogSink
    from robosearch.ltr.log_sink import LogShipper
    from tests.unit.ltr.test_feature_logger_support import make_world
    from tests.unit.ltr.test_feedback_log_support import make_event, make_impression
    from tests.unit.ltr.test_log_sink_support import logger_config

    class Sink:
        def ensure_schema(self):
            pass

        def write(self, kind, entries):
            if mode == "hung_mirror":
                threading.Event().wait()
            state["kinds"].append(kind.value)
            return len(entries)

    if mode == "stalled_disk":
        real = layout._replace

        def replace(src, dst):
            if "search" in dst.parts and dst.suffix == ".parquet":
                threading.Event().wait()
            real(src, dst)

        layout._replace = replace

    shipper = state["shipper"] = LogShipper(Sink())
    config = logger_config(close_timeout_sec=1.0)
    logger = state["logger"] = FeatureLogger(root / "search", config, on_partition=shipper.submit)
    feedback = state["feedback"] = FeedbackLogSink(
        root / "feedback", flush_interval_sec=3600.0, on_partition=shipper.submit
    )
    world = state["world"] = make_world(5)
    logger.log_query(world.record, world.vectors)
    logger.log_candidates(world.logs)
    feedback.record_impression(make_impression())
    feedback.record_events([make_event(1)])
    # nothing is closed
    """
)


@dataclass
class Exit:
    report: dict[str, Any]
    seconds: float
    stderr: str


def run_child(root: Path, order: str, mode: str) -> Exit:
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, str(root), order, mode],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    seconds = time.monotonic() - started
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    return Exit(json.loads(proc.stdout.strip().splitlines()[-1]), seconds, proc.stderr)


def assert_local_complete(root: Path, order: str) -> None:
    assert len(read_query_log(root / "search")) == 1
    assert len(read_feature_logs(root / "search")) == 5
    assert len(read_events(root / "feedback")) == 1
    expected = {"Q-1", "Q-late"} if order == "writers_first" else {"Q-1"}
    assert {r.query_id for r in read_impressions(root / "feedback")} == expected


@pytest.mark.parametrize("order", ORDERS)
def test_the_last_partitions_reach_the_mirror_whatever_the_import_order(
    tmp_path: Path, order: str
) -> None:
    result = run_child(tmp_path, order, "ok")
    report = result.report
    # events (written at once), then queries, features and impressions flushed at exit
    assert {"events", "queries", "features", "impressions"} <= set(report["kinds"]), report
    assert report["failed"] == 0 and report["pending"] == 0
    assert report["shipped"] == report["accepted"] >= 4
    if order == "writers_first":
        # what a later exit handler logs is still written locally; only the mirror misses it
        assert report["late"] == [True, True], report
    else:
        assert report["dropped"] == 0, report
    assert_local_complete(tmp_path, order)


@pytest.mark.parametrize("order", ORDERS)
def test_a_hung_mirror_neither_blocks_the_local_flush_nor_the_exit(
    tmp_path: Path, order: str
) -> None:
    result = run_child(tmp_path, order, "hung_mirror")
    assert result.report["shipped"] == 0
    assert result.seconds < 30.0
    assert_local_complete(tmp_path, order)


@pytest.mark.parametrize("order", ORDERS)
def test_the_exit_is_bounded_when_the_local_disk_stalls(tmp_path: Path, order: str) -> None:
    result = run_child(tmp_path, order, "stalled_disk")
    assert result.seconds < 45.0
    assert read_query_log(tmp_path / "search") == []  # the stalled log has nothing visible
    assert len(read_events(tmp_path / "feedback")) == 1
    assert read_impressions(tmp_path / "feedback")
