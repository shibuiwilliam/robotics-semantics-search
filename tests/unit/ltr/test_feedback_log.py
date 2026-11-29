"""``FeedbackLogSink``: the pinned fixture outcomes, status precedence, replay after a restart,
layout on disk, rejected input, write failures and startup loading (ADR-0013 D-1 to D-5)."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._logging import layout
from robosearch.ltr._logging.rows import to_us
from robosearch.ltr.feedback_log import (
    FeedbackLogError,
    FeedbackLogSink,
    read_assignments,
    read_events,
    read_impressions,
)
from robosearch.schemas import (
    MAX_EVENTS_PER_QUERY,
    FeedbackAction,
    FeedbackEvent,
    FeedbackOutcome,
    FeedbackSink,
    FeedbackStatus,
    FeedbackSubmission,
    FeedbackWriteError,
    ImpressionRecord,
    RankingProfile,
)

from .test_feedback_log_support import (
    T0,
    event_id,
    fixture_assignments,
    fixture_batches,
    fixture_events,
    fixture_impressions,
    make_assignment,
    make_event,
    make_impression,
    pq,
    quiet_sink,
    record_fixture_impressions,
    stored_events,
    stored_rows,
    temps,
    visible,
    write_raw,
)

pytestmark = pytest.mark.unit


def statuses(outcomes: tuple[FeedbackOutcome, ...]) -> list[str]:
    return [o.status.value for o in outcomes]


# ----------------------------------------------------------------------------- contract
def test_satisfies_the_protocol_and_defaults(tmp_path: Path) -> None:
    sink: FeedbackSink = FeedbackLogSink(tmp_path / "feedback")
    try:
        assert isinstance(sink, FeedbackSink)
        assert (tmp_path / "feedback").is_dir()
        stats = sink.stats()
        assert all(isinstance(v, int) and v == 0 for v in stats.values()), stats
        assert sink.record_events([]) == ()
        assert sink.flush(0.0) is True
    finally:
        sink.close()
        sink.close()  # idempotent
    assert visible(tmp_path) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_impression_index": 0},
        {"queue_max_items": 0},
        {"max_rows_per_partition": 0},
        {"flush_interval_sec": 0.0},
        {"close_timeout_sec": -1.0},
        {"flush_interval_sec": float("nan")},
    ],
)
def test_constructor_rejects_nonsense(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        FeedbackLogSink(tmp_path, **kwargs)


def test_fixture_batches_have_the_pinned_outcomes(tmp_path: Path) -> None:
    batches = fixture_batches()
    with quiet_sink(tmp_path) as sink:
        record_fixture_impressions(sink)
        for batch in batches:
            outcomes = sink.record_events(batch.events)
            assert statuses(outcomes) == list(batch.expected)
            assert [o.event_id for o in outcomes] == [e.event_id for e in batch.events]
        stats = sink.stats()
    flat = [s for b in batches for s in b.expected]
    for status in FeedbackStatus:
        assert stats[f"events_{status.value}"] == flat.count(status.value)
    # the stored events are the accepted prefix of the events fixture, in that order
    accepted = stored_events(tmp_path)
    assert accepted == fixture_events()[: len(accepted)]
    assert len(accepted) == flat.count("accepted")
    assert read_events(tmp_path) == accepted
    assert {r.query_id: r for r in read_impressions(tmp_path)} == {
        r.query_id: r for r in fixture_impressions()
    }
    assert {r.query_id: r for r in read_assignments(tmp_path)} == {
        r.query_id: r for r in fixture_assignments()
    }


def test_replay_after_a_restart_writes_nothing_new(tmp_path: Path) -> None:
    batches = fixture_batches()
    with quiet_sink(tmp_path) as sink:
        record_fixture_impressions(sink)
        for batch in batches:
            sink.record_events(batch.events)
    before = visible(tmp_path)
    with quiet_sink(tmp_path) as again:
        assert again.stats()["known_event_ids"] == 6
        assert again.stats()["impression_index_size"] == 4
        for batch in batches:
            replayed = statuses(again.record_events(batch.events))
            # every id accepted before is now known; rejected events stay rejected
            expected = [("duplicate" if s == "accepted" else s) for s in batch.expected]
            assert replayed == expected
        assert again.stats()["events_accepted"] == 0
        assert visible(tmp_path) == before
        # a NEW event for an old impression is accepted (the index was reloaded)
        old = fixture_impressions()[1]
        new = make_event(99, old.query_id, old.items[2].segment_id)
        assert statuses(again.record_events([new])) == ["accepted"]
    assert len(visible(tmp_path, "events")) == len([p for p in before if "events" in p.parts]) + 1


# ----------------------------------------------------------------------------- precedence
def test_known_event_id_wins_over_every_other_status(tmp_path: Path) -> None:
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        first = make_event(1, client_timestamp=T0)
        assert statuses(sink.record_events([first])) == ["accepted"]
        tokyo = timezone(timedelta(hours=9))
        resent = [
            make_event(1, client_timestamp=T0.astimezone(tokyo), received_at=T0 + timedelta(1)),
        ]
        assert statuses(sink.record_events(resent)) == ["duplicate"]  # same instant
        changed = [
            make_event(1, client_timestamp=None),
            make_event(1, client_timestamp=T0 + timedelta(microseconds=1)),
            make_event(1, "nope", client_timestamp=T0),
            make_event(1, segment_id="SEG-9", client_timestamp=T0),
            make_event(1, action=FeedbackAction.export, client_timestamp=T0),
            make_event(1, action=FeedbackAction.play, watched_sec=2.0, client_timestamp=T0),
        ]
        for event in changed:
            assert statuses(sink.record_events([event])) == ["conflict"], event
    assert stored_events(tmp_path) == [first]


def test_rejected_events_do_not_use_up_their_id(tmp_path: Path) -> None:
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        batch = [
            make_event(1, "later"),
            make_event(1, segment_id="SEG-9"),
            make_event(1),
            make_event(1),
            make_event(1, segment_id="SEG-1"),
        ]
        assert statuses(sink.record_events(batch)) == [
            "unknown_query",
            "not_displayed",
            "accepted",
            "duplicate",
            "conflict",
        ]
        sink.record_impression(make_impression("later"))
        assert statuses(sink.record_events([make_event(2, "later")])) == ["accepted"]


def test_query_limit_is_per_query_and_survives_a_restart(tmp_path: Path) -> None:
    n = MAX_EVENTS_PER_QUERY
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        sink.record_impression(make_impression("Q-2"))
        first = sink.record_events([make_event(i) for i in range(n - 1)])
        assert set(statuses(first)) == {"accepted"}
        edge = sink.record_events(
            [make_event(n), make_event(n + 1), make_event(n + 2, "Q-2"), make_event(n)]
        )
        assert statuses(edge) == ["accepted", "query_limit", "accepted", "duplicate"]
    with quiet_sink(tmp_path) as again:
        again.record_impression(make_impression("Q-3"))
        out = again.record_events(
            [
                make_event(n + 1),  # refused before: still limited
                make_event(0),
                make_event(n + 3, segment_id="SEG-9"),  # not_displayed precedes query_limit
                make_event(n + 4, "Q-3"),
            ]
        )
        assert statuses(out) == ["query_limit", "duplicate", "not_displayed", "accepted"]
    assert sum(e.query_id == "Q-1" for e in stored_events(tmp_path)) == n


# ----------------------------------------------------------------------------- layout
def test_layout_columns_dates_and_one_partition_per_batch(tmp_path: Path) -> None:
    tokyo = timezone(timedelta(hours=9))
    late = datetime(2026, 11, 30, 8, 0, tzinfo=tokyo)  # still 2026-11-29 in UTC
    next_day = datetime(2026, 11, 30, 0, 0, 1, tzinfo=UTC)
    impression = make_impression(timestamp=late, model_version=None)
    assignment = make_assignment(timestamp=late)
    with quiet_sink(tmp_path) as sink:
        assert sink.record_impression(impression, assignment)
        assert sink.record_impression(make_impression("Q-2", timestamp=next_day))
        sink.record_events([make_event(1), make_event(2, segment_id="SEG-1")])
        sink.record_events([make_event(3, received_at=next_day)])
        sink.record_events([make_event(3, received_at=next_day)])  # duplicate: no file
        sink.record_events([make_event(4, "unknown")])
    relative = [p.relative_to(tmp_path).parts[:2] for p in visible(tmp_path)]
    assert sorted(relative) == [
        ("assignments", "dt=2026-11-29"),
        ("events", "dt=2026-11-29"),
        ("events", "dt=2026-11-30"),
        ("impressions", "dt=2026-11-29"),
        ("impressions", "dt=2026-11-30"),
    ]
    assert all(p.is_file() for p in tmp_path.rglob("*.parquet"))
    expected_columns = {
        "impressions": [
            "query_id",
            "timestamp",
            "ranking_profile",
            "model_version",
            "record_json",
        ],
        "assignments": [
            "query_id",
            "timestamp",
            "ranking_profile",
            "model_version",
            "record_json",
        ],
        "events": ["event_id", "query_id", "segment_id", "timestamp", "record_json"],
    }
    for kind, columns in expected_columns.items():
        for path in visible(tmp_path, kind):
            schema = pq.read_schema(path)
            assert schema.names == columns
            for name in columns:
                assert str(schema.field(name).type) == (
                    "int64" if name == "timestamp" else "string"
                )
    shown = stored_rows(tmp_path, "impressions")[0]
    assert shown["record_json"] == impression.model_dump_json()
    assert shown["timestamp"] == to_us(late) and shown["model_version"] is None
    assigned = stored_rows(tmp_path, "assignments")[0]
    assert assigned["record_json"] == assignment.model_dump_json()
    assert assigned["model_version"] == assignment.model_version  # the arm's
    event = stored_rows(tmp_path, "events")[0]
    assert event["record_json"] == make_event(1).model_dump_json()
    assert (event["event_id"], event["segment_id"]) == (event_id(1), "SEG-0")
    assert event["timestamp"] == to_us(T0)


def test_nothing_is_written_outside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "logs" / "feedback"
    (tmp_path / "logs").mkdir()
    before = set(tmp_path.rglob("*"))
    with quiet_sink(root) as sink:
        sink.record_impression(make_impression(), make_assignment())
        sink.record_events([make_event(1)])
    created = set(tmp_path.rglob("*")) - before
    assert created and all(p == root or root in p.parents for p in created)
    for kind in ("impressions", "assignments", "events"):
        for row in stored_rows(root, kind):
            assert str(tmp_path) not in row["record_json"]


def test_partition_counter_continues_after_a_restart(tmp_path: Path) -> None:
    for i in range(3):
        with quiet_sink(tmp_path) as sink:
            sink.record_impression(make_impression(f"Q-{i}"))
    numbers = [int(p.name.split("-")[1]) for p in visible(tmp_path)]
    assert sorted(numbers) == [1, 2, 3]


# ----------------------------------------------------------------------------- malformed input
def _broken_impression(**changes: Any) -> ImpressionRecord:
    values = {name: getattr(make_impression(), name) for name in ImpressionRecord.model_fields}
    return ImpressionRecord.model_construct(**{**values, **changes})


def test_record_impression_never_raises_and_rejects_malformed_input(tmp_path: Path) -> None:
    impression = make_impression()
    other_profile = make_assignment(profile=RankingProfile.scene_discovery)
    bad_assignment = make_assignment().model_copy(update={"bucket": 10_001})
    duplicated = (impression.items[0], impression.items[0])
    cases: list[tuple[Any, Any]] = [
        (None, None),
        ({"query_id": "Q-1"}, None),
        (impression.model_dump(), None),
        (_broken_impression(items=()), None),
        (_broken_impression(items=duplicated), None),
        (_broken_impression(query_id="a/b"), None),
        (_broken_impression(timestamp=datetime(2026, 11, 29)), None),
        (_broken_impression(timestamp="yesterday"), None),
        (
            _broken_impression(timestamp=datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=9)))),
            None,
        ),
        (impression, "treatment"),
        (impression, bad_assignment),
        (impression, make_assignment("Q-2")),
        (impression, other_profile),
    ]
    with quiet_sink(tmp_path) as sink:
        for shown, assignment in cases:
            assert sink.record_impression(shown, assignment) is False, (shown, assignment)
        stats = sink.stats()
        assert stats["impressions_dropped"] == len(cases)
        assert stats["impressions_dropped_invalid"] == len(cases)
        assert stats["impressions_accepted"] == 0 and stats["impression_index_size"] == 0
        assert statuses(sink.record_events([make_event(1)])) == ["unknown_query"]
    assert visible(tmp_path) == []


def test_record_events_rejects_a_malformed_batch_as_a_whole(tmp_path: Path) -> None:
    good = make_event(1)
    values = {name: getattr(good, name) for name in FeedbackEvent.model_fields}

    def broken(**changes: Any) -> FeedbackEvent:
        return FeedbackEvent.model_construct(**{**values, **changes})

    submission = FeedbackSubmission(
        event_id=event_id(2), query_id="Q-1", segment_id="SEG-0", action=FeedbackAction.export
    )
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        for bad in (submission, good.model_dump(), None):
            with pytest.raises(TypeError):
                sink.record_events([good, bad])  # type: ignore[list-item]
        for bad_event in (
            broken(event_id="X"),
            broken(action=FeedbackAction.play),  # watched_sec missing
            broken(watched_sec=float("nan")),
            broken(received_at=datetime(2026, 11, 29)),
            broken(received_at="now"),
            broken(schema_version=2),
        ):
            with pytest.raises(ValueError, match="invalid FeedbackEvent"):
                sink.record_events([good, bad_event])
        with pytest.raises(ValueError, match="one partition"):
            sink.record_events([good, make_event(3, received_at=T0 + timedelta(days=1))])
        assert sink.stats()["known_event_ids"] == 0 and visible(tmp_path, "events") == []
        assert statuses(sink.record_events([good])) == ["accepted"]


# ----------------------------------------------------------------------------- failures, close
def _fail_events(monkeypatch: pytest.MonkeyPatch, kind: str, secret: str) -> None:
    real = layout._replace  # pyright: ignore[reportPrivateUsage]

    def replace(src: Path, dst: Path) -> None:
        if dst.parent.parent.name == kind:
            raise OSError(errno.ENOSPC, "No space left on device", secret)
        real(src, dst)

    monkeypatch.setattr(layout, "_replace", replace)


def test_failed_event_write_acknowledges_and_remembers_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "/Users/someone/private/api_key=sk-123/events.parquet"
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        _fail_events(monkeypatch, "events", secret)
        batch = [make_event(1), make_event(2), make_event(3, "unknown")]
        with pytest.raises(FeedbackWriteError) as caught:
            sink.record_events(batch)
        message = str(caught.value)
        assert "No space left" in message
        assert "/" not in message and "sk-123" not in message
        assert caught.value.__cause__ is None and caught.value.__suppress_context__
        assert "someone" not in caplog.text and "sk-123" not in caplog.text
        assert visible(tmp_path, "events") == [] and temps(tmp_path) == []
        stats = sink.stats()
        assert stats["event_write_failures"] == 1 and stats["known_event_ids"] == 0
        assert stats["events_accepted"] == 0 and stats["events_unknown_query"] == 0
        monkeypatch.undo()
        assert statuses(sink.record_events(batch)) == ["accepted", "accepted", "unknown_query"]
    assert len(stored_events(tmp_path)) == 2


def test_failed_fsync_leaves_no_event_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())

        def boom(fd: int) -> None:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

        monkeypatch.setattr(layout, "_fsync", boom)
        with pytest.raises(FeedbackWriteError):
            sink.record_events([make_event(1)])
        assert visible(tmp_path, "events") == [] and temps(tmp_path) == []
        monkeypatch.undo()
        assert statuses(sink.record_events([make_event(1)])) == ["accepted"]


def test_event_is_fsynced_and_renamed_before_the_call_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    real_replace = layout._replace  # pyright: ignore[reportPrivateUsage]
    real_fsync = layout._fsync  # pyright: ignore[reportPrivateUsage]

    def replace(src: Path, dst: Path) -> None:
        calls.append("replace")
        real_replace(src, dst)

    def fsync(fd: int) -> None:
        calls.append("fsync")
        real_fsync(fd)

    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        monkeypatch.setattr(layout, "_replace", replace)
        monkeypatch.setattr(layout, "_fsync", fsync)
        sink.record_events([make_event(1)])
        assert calls.count("replace") == 1
        at = calls.index("replace")
        assert "fsync" in calls[:at]  # the new directories and the temp file
        assert "fsync" in calls[at + 1 :]  # the directory, after the rename
        assert len(visible(tmp_path, "events")) == 1


def test_closed_sink_refuses_everything_and_keeps_the_queued(tmp_path: Path) -> None:
    sink = quiet_sink(tmp_path)
    sink.record_impression(make_impression())
    assert visible(tmp_path) == []
    sink.close()
    assert len(visible(tmp_path, "impressions")) == 1
    assert sink.flush(1.0) is True
    assert sink.record_impression(make_impression("Q-2")) is False
    assert sink.stats()["impressions_dropped_closed"] == 1
    for batch in ([make_event(1)], []):
        with pytest.raises(FeedbackWriteError, match="closed"):
            sink.record_events(batch)
    assert visible(tmp_path, "events") == []
    assert [r.query_id for r in read_impressions(tmp_path)] == ["Q-1"]


def test_interpreter_exit_writes_queued_impressions(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    code = (
        "import sys; from pathlib import Path\n"
        "from tests.unit.ltr.test_feedback_log_support import make_impression, quiet_sink\n"
        "sink = quiet_sink(Path(sys.argv[1]))\n"
        "assert sink.record_impression(make_impression())\n"
        "del sink\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo), str(repo / "src")])
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], cwd=repo, env=env, check=True, timeout=90
    )
    assert [r.query_id for r in read_impressions(tmp_path)] == ["Q-1"]


# ----------------------------------------------------------------------------- impression index
def test_impression_index_is_bounded_oldest_first(tmp_path: Path) -> None:
    with quiet_sink(tmp_path, max_impression_index=2) as sink:
        for i in range(3):
            sink.record_impression(make_impression(f"Q-{i}", timestamp=T0 + timedelta(seconds=i)))
        assert sink.stats()["impression_index_evicted"] == 1
        out = sink.record_events([make_event(i, f"Q-{i}") for i in range(3)])
        assert statuses(out) == ["unknown_query", "accepted", "accepted"]


def test_restart_loads_the_newest_queries_up_to_the_cap(tmp_path: Path) -> None:
    day = timedelta(days=1)
    stamps = {"old": T0 - 3 * day, "mid": T0 - day, "new-a": T0, "new-b": T0 + timedelta(hours=1)}
    with quiet_sink(tmp_path) as sink:
        for query_id in ("new-b", "old", "new-a", "mid"):  # write order is not time order
            sink.record_impression(make_impression(query_id, timestamp=stamps[query_id]))
            assert sink.flush(10.0)
    with quiet_sink(tmp_path, max_impression_index=3) as again:
        assert again.stats()["impression_index_size"] == 3
        names = ["old", "mid", "new-a", "new-b"]
        out = again.record_events([make_event(i, q) for i, q in enumerate(names)])
        assert statuses(out) == ["unknown_query", "accepted", "accepted", "accepted"]
        again.record_impression(make_impression("fresh", timestamp=T0 + 2 * day))
        more = again.record_events([make_event(10, "mid"), make_event(11, "new-a")])
        assert statuses(more) == ["unknown_query", "accepted"]  # the oldest was evicted


def test_the_later_impression_of_a_query_wins_before_and_after_a_restart(tmp_path: Path) -> None:
    newer = make_impression(segments=("NEW",), timestamp=T0 + timedelta(seconds=5))
    older = make_impression(segments=("OLD",), timestamp=T0)
    tie = make_impression("T", segments=("FIRST",))
    tie_later = make_impression("T", segments=("SECOND",))
    probe = [
        make_event(1, segment_id="OLD"),
        make_event(2, segment_id="NEW"),
        make_event(3, "T", "FIRST"),
        make_event(4, "T", "SECOND"),
    ]
    expected = ["not_displayed", "accepted", "not_displayed", "accepted"]
    with quiet_sink(tmp_path) as sink:
        for record in (newer, older, tie, tie_later):
            assert sink.record_impression(record)
            assert sink.flush(10.0)
        assert statuses(sink.record_events(probe)) == expected
    assert {r.query_id: r for r in read_impressions(tmp_path)} == {"Q-1": newer, "T": tie_later}
    with quiet_sink(tmp_path) as again:
        fresh = [e.model_copy(update={"event_id": event_id(10 + i)}) for i, e in enumerate(probe)]
        assert statuses(again.record_events(fresh)) == expected


# ----------------------------------------------------------------------------- damaged logs
def _garbage(root: Path, kind: str) -> Path:
    directory = root / kind / "dt=2026-11-29"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"part-000900-{'a' * 32}.parquet"
    path.write_bytes(b"not parquet")
    return path


def test_unreadable_event_log_fails_closed_without_paths(tmp_path: Path) -> None:
    _garbage(tmp_path, "events")
    with pytest.raises(FeedbackLogError) as caught:
        quiet_sink(tmp_path)
    assert str(tmp_path) not in str(caught.value) and "events/dt=2026-11-29" in str(caught.value)


def test_invalid_event_record_fails_closed(tmp_path: Path) -> None:
    broken = make_event(1).model_copy(update={"event_id": "zz"})
    write_raw(tmp_path, events=[broken])
    with pytest.raises(FeedbackLogError, match="invalid FeedbackEvent"):
        quiet_sink(tmp_path)
    with pytest.raises(FeedbackLogError):
        read_events(tmp_path)


def test_unreadable_impressions_are_skipped_and_counted(tmp_path: Path) -> None:
    bad = make_impression("bad").model_copy(update={"corpus_name": ""})
    write_raw(tmp_path, impressions=[make_impression("ok"), bad])
    _garbage(tmp_path, "impressions")
    with quiet_sink(tmp_path) as sink:
        assert sink.stats()["load_errors"] == 2
        out = sink.record_events([make_event(1, "ok"), make_event(2, "bad")])
        assert statuses(out) == ["accepted", "unknown_query"]
    with pytest.raises(FeedbackLogError):
        read_impressions(tmp_path)  # a training build never skips silently


def test_startup_ignores_foreign_files_and_sweeps_stale_temps(tmp_path: Path) -> None:
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())
        sink.record_events([make_event(1)])
    directory = visible(tmp_path, "events")[0].parent
    name = f"part-000009-{'b' * 32}.parquet"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=60)
    stale = directory / f".{name}.{dead.pid}.0123abcd.logtmp"
    live = directory / f".{name}.{os.getpid()}.0123abcd.logtmp"
    foreign = directory / "notes.txt"
    for path in (stale, live, foreign, directory / "part-1.parquet"):
        path.write_bytes(b"junk")
    with quiet_sink(tmp_path) as again:
        assert again.stats()["swept_temps"] == 1
        assert statuses(again.record_events([make_event(1)])) == ["duplicate"]
    assert not stale.exists() and live.exists() and foreign.exists()


def test_two_processes_may_both_accept_and_readers_keep_the_first(tmp_path: Path) -> None:
    a, b = quiet_sink(tmp_path), quiet_sink(tmp_path)
    try:
        a.record_impression(make_impression())
        b.record_impression(make_impression())
        later = make_event(1, received_at=T0 + timedelta(minutes=5))
        earlier = make_event(1, segment_id="SEG-1", received_at=T0)
        assert statuses(b.record_events([later])) == ["accepted"]
        assert statuses(a.record_events([earlier])) == ["accepted"]
    finally:
        a.close()
        b.close()
    assert len(stored_events(tmp_path)) == 2
    assert read_events(tmp_path) == [earlier]
    with quiet_sink(tmp_path) as c:  # the reloaded state is that of the first row
        assert statuses(c.record_events([earlier])) == ["duplicate"]
        assert statuses(c.record_events([later])) == ["conflict"]
