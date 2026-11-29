"""Readers and the join of the feedback log to the search log: duplicates, orphans, exclusions,
the cutoff and the profile filter (ADR-0013 D-2, ADR-0008 D-2 and D-4)."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig, read_feature_logs
from robosearch.ltr.feedback_log import (
    ExclusionReason,
    FeedbackJoin,
    FeedbackJoinStats,
    FeedbackReadStats,
    OrphanReason,
    join_feedback,
    read_assignments,
    read_events,
    read_impressions,
)
from robosearch.schemas import ImpressionRecord, RankingProfile, feature_names
from tests import fixture_support as fs

from .test_feature_logger_support import World, make_world
from .test_feedback_log_support import (
    T0,
    event_id,
    fixture_assignments,
    fixture_events,
    fixture_impressions,
    make_assignment,
    make_event,
    make_impression,
    quiet_sink,
    write_raw,
)

pytestmark = pytest.mark.unit

DAY = timedelta(days=1)


def log_worlds(search: Path, *worlds: World) -> None:
    config = FeatureLoggerConfig(flush_interval_sec=3600.0)
    with FeatureLogger(search, config) as logger:
        for world in worlds:
            assert logger.log_query(world.record, world.vectors)
            assert logger.log_candidates(world.logs)


def world(query_id: str, n: int = 6) -> World:
    return make_world(n, query_id=query_id, id_prefix=query_id, seed=n)


def shown_of(w: World, *, timestamp: datetime = T0) -> ImpressionRecord:
    """The impression the server would record for ``w`` (the rows with a displayed rank)."""
    displayed = [log.candidate_id for log in w.logs if log.rank_displayed is not None]
    return make_impression(
        w.record.query_id,
        displayed,
        timestamp=timestamp,
        profile=w.record.ranking_profile,
    )


def assert_everything_accounted(join: FeedbackJoin) -> None:
    s: FeedbackJoinStats = join.stats
    assert s.impressions == (
        s.joined
        + s.impressions_other_profile
        + s.no_query_record
        + s.no_feature_rows
        + s.missing_item_rows
        + s.profile_mismatch
        + s.rank_mismatch
    )
    assert s.events == (
        s.events_joined
        + s.events_other_profile
        + s.events_excluded_query
        + s.events_no_impression
        + s.events_not_displayed
    )
    assert s.joined == len(join.queries)
    assert len(join.excluded) == s.impressions - s.joined - s.impressions_other_profile
    assert s.events_joined == sum(len(q.events) for q in join.queries)
    assert len(join.orphan_events) == s.events_no_impression + s.events_not_displayed
    assert len(join.orphan_assignments) == s.assignments_no_impression


def test_empty_logs_join_to_nothing(tmp_path: Path) -> None:
    join = join_feedback(tmp_path / "feedback", tmp_path / "search")
    assert join.queries == () and set(asdict(join.stats).values()) == {0}
    assert read_events(tmp_path) == [] and read_impressions(tmp_path) == []
    assert read_assignments(tmp_path) == []


def test_join_carries_impression_assignment_events_and_logged_features(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    w = world("A", 6)
    log_worlds(search, w)
    impression = shown_of(w)
    profile = w.record.ranking_profile
    assignment = make_assignment("A", profile=profile)
    first = make_event(1, "A", impression.items[2].segment_id)
    second = make_event(2, "A", impression.items[0].segment_id, received_at=T0 + DAY)
    with quiet_sink(feedback) as sink:
        sink.record_impression(impression, assignment)
        sink.record_events([second])  # arrival order is not log order
        sink.record_events([first])
    join = join_feedback(feedback, search)
    assert_everything_accounted(join)
    (query,) = join.queries
    assert query.query_id == "A" and query.query == w.record
    assert query.impression == impression and query.assignment == assignment
    assert query.events == (first, second)
    # the frame holds EVERY logged candidate; item_rows picks the displayed ones in display order
    assert len(query.frame.candidate_ids) == 6 and len(impression.items) == 4
    assert [query.frame.candidate_ids[i] for i in query.item_rows] == [
        item.segment_id for item in impression.items
    ]
    logged = {log.candidate_id: log for log in read_feature_logs(search)}
    for row, candidate in enumerate(query.frame.candidate_ids):
        expected = [logged[candidate].features[n] for n in feature_names()]
        np.testing.assert_array_equal(query.frame.features[row], expected)
    assert sorted(query.frame.rrf_position.tolist()) == list(range(1, 7))
    assert join.excluded == () and join.orphan_events == () and join.stats.events_joined == 2
    assert join.stats.unlisted_displayed_rows == 0


def test_rank_displayed_may_be_null_but_must_not_disagree(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    never_finalised, swapped, extra = world("null"), world("swapped"), world("extra")
    never_finalised = replace(
        never_finalised,
        logs=[x.model_copy(update={"rank_displayed": None}) for x in never_finalised.logs],
    )
    log_worlds(search, never_finalised, swapped, extra)
    ids = [log.candidate_id for log in swapped.logs[:4]]
    profile = swapped.record.ranking_profile
    event = make_event(1, "swapped", ids[0])
    write_raw(
        feedback,
        impressions=[
            make_impression("null", ["null-3", "null-0"], profile=profile),
            make_impression("swapped", [ids[1], ids[0], ids[2], ids[3]], profile=profile),
            make_impression("extra", ["extra-0", "extra-1"], profile=profile),
        ],
        events=[event],
    )
    join = join_feedback(feedback, search)
    assert_everything_accounted(join)
    assert {q.query_id for q in join.queries} == {"null", "extra"}
    assert [(e.query_id, e.reason) for e in join.excluded] == [
        ("swapped", ExclusionReason.rank_mismatch)
    ]
    assert join.stats.rank_mismatch == 1 and join.stats.events_excluded_query == 1
    assert join.stats.unlisted_displayed_rows == 2  # "extra" logged ranks 3 and 4 as shown


def test_every_orphan_and_exclusion_is_counted_once(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    ok, partial, other, no_rows = world("ok"), world("partial"), world("other"), world("norows")
    log_worlds(search, ok, partial, other, replace(no_rows, logs=[]))
    profile = ok.record.ranking_profile
    wrong = next(p for p in RankingProfile if p != profile)
    impressions = [
        shown_of(ok),
        make_impression("noquery", profile=profile),
        make_impression("norows", profile=profile),
        make_impression("partial", ["partial-0", "never-logged"], profile=profile),
        make_impression("other", ["other-0"], profile=wrong),
    ]
    events = [
        make_event(1, "ok", "ok-0"),
        make_event(2, "ok", "ok-5"),  # logged but not displayed
        make_event(3, "ghost", "ghost-0"),  # no impression
        make_event(4, "noquery", "SEG-0"),
        make_event(5, "partial", "partial-0"),
        make_event(6, "noquery", "SEG-9"),  # not displayed, whatever happens to the query
    ]
    assignments = [
        make_assignment("ok", profile=wrong),  # disagrees with its impression
        make_assignment("lost", profile=profile),
        make_assignment("noquery", profile=profile),
    ]
    write_raw(feedback, impressions=impressions, events=events, assignments=assignments)
    join = join_feedback(feedback, search)
    assert_everything_accounted(join)
    assert {e.query_id: e.reason for e in join.excluded} == {
        "noquery": ExclusionReason.no_query_record,
        "norows": ExclusionReason.no_feature_rows,
        "partial": ExclusionReason.missing_item_rows,
        "other": ExclusionReason.profile_mismatch,
    }
    assert [q.query_id for q in join.queries] == ["ok"]
    assert join.queries[0].assignment is None
    assert {(o.event.event_id, o.reason) for o in join.orphan_events} == {
        (event_id(2), OrphanReason.not_displayed),
        (event_id(3), OrphanReason.no_impression),
        (event_id(6), OrphanReason.not_displayed),
    }
    assert join.orphan_assignments == ("lost",)
    s = join.stats
    assert (s.assignments, s.assignments_no_impression, s.assignments_profile_mismatch) == (3, 1, 1)
    assert (s.events_joined, s.events_excluded_query) == (1, 2)


def test_profile_filter_keeps_unattributable_orphans(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    w = world("mine")
    log_worlds(search, w)
    profile = w.record.ranking_profile
    wrong = next(p for p in RankingProfile if p != profile)
    write_raw(
        feedback,
        impressions=[shown_of(w), make_impression("theirs", profile=wrong)],
        events=[
            make_event(1, "mine", "mine-0"),
            make_event(2, "theirs", "SEG-0"),
            make_event(3, "theirs", "SEG-9"),
            make_event(4, "ghost", "SEG-0"),
        ],
    )
    join = join_feedback(feedback, search, profile=profile)
    assert_everything_accounted(join)
    assert [q.query_id for q in join.queries] == ["mine"] and join.excluded == ()
    s = join.stats
    assert (s.impressions_other_profile, s.events_other_profile) == (1, 2)
    assert (s.events_joined, s.events_no_impression) == (1, 1)
    none = join_feedback(feedback, search, profile=wrong)
    assert_everything_accounted(none)
    assert [(e.query_id, e.reason) for e in none.excluded] == [
        ("theirs", ExclusionReason.no_query_record)
    ]


def test_duplicates_impressions_keep_the_last_events_the_first(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    w = world("A")
    log_worlds(search, w)
    log_worlds(search, w)  # a retried search-log write
    profile = w.record.ranking_profile
    stale = make_impression("A", ["A-1"], profile=profile, timestamp=T0 - DAY)
    final = shown_of(w)
    tie_lost = make_impression("A", ["A-2"], profile=profile)  # same stamp, written earlier
    first = make_event(1, "A", "A-0")
    later = make_event(1, "A", "A-1", received_at=T0 + DAY)
    tie_first = make_event(2, "A", "A-2")
    tie_second = make_event(2, "A", "A-3")
    write_raw(
        feedback,
        impressions=[tie_lost, final, stale],
        events=[later, first, tie_first, tie_second],
    )
    stats = FeedbackReadStats()
    assert read_impressions(feedback, stats=stats) == [final]
    assert (stats.partitions, stats.rows, stats.duplicates) == (3, 3, 2)
    stats = FeedbackReadStats()
    assert read_events(feedback, stats=stats) == [first, tie_first]
    assert (stats.rows, stats.duplicates) == (4, 2)
    join = join_feedback(feedback, search)
    assert_everything_accounted(join)
    assert join.queries[0].impression == final
    assert join.queries[0].events == (first, tie_first)
    s = join.stats
    assert (s.impression_duplicates, s.event_duplicates) == (2, 2)
    assert (s.query_log_duplicates, s.feature_log_duplicates) == (1, 6)


def test_cutoff_is_inclusive_and_makes_a_build_reproducible(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    a, b = world("A"), world("B")
    log_worlds(search, a, b)
    cutoff = T0 + timedelta(hours=1)
    with quiet_sink(feedback) as sink:
        sink.record_impression(shown_of(a), make_assignment("A", profile=a.record.ranking_profile))
        sink.record_events([make_event(1, "A", "A-0", received_at=cutoff)])
    before = join_feedback(feedback, search, cutoff=cutoff)
    with quiet_sink(feedback) as sink:  # the log keeps growing after the build
        sink.record_impression(shown_of(b, timestamp=cutoff + DAY))
        sink.record_impression(
            make_impression("A", ["A-3"], profile=a.record.ranking_profile, timestamp=cutoff + DAY)
        )
        late = make_event(2, "A", "A-3", received_at=cutoff + timedelta(microseconds=1))
        assert sink.record_events([late])[0].status.value == "accepted"
    after = join_feedback(feedback, search, cutoff=cutoff)
    assert_everything_accounted(after)
    for build in (before, after):
        assert [q.query_id for q in build.queries] == ["A"]
        assert [e.event_id for e in build.queries[0].events] == [event_id(1)]
        assert build.queries[0].impression == shown_of(a)
    s = after.stats
    assert (s.impressions_after_cutoff, s.events_after_cutoff) == (2, 1)
    assert read_events(feedback, cutoff=cutoff - timedelta(microseconds=1)) == []
    assert read_assignments(feedback, cutoff=T0 - DAY) == []
    assert {q.query_id for q in join_feedback(feedback, search).queries} == {"B"}
    with pytest.raises(ValueError, match="timezone-aware"):
        join_feedback(feedback, search, cutoff=datetime(2026, 11, 29))


def test_fixture_logs_join_with_pinned_counts(tmp_path: Path) -> None:
    feedback, search = tmp_path / "feedback", tmp_path / "search"
    record = fs.load_query_log().model_copy(update={"vector_keys": (), "query_vectors_ref": None})
    with FeatureLogger(search, FeatureLoggerConfig(flush_interval_sec=3600.0)) as logger:
        assert logger.log_query(record)
        assert logger.log_candidates(fs.load_feature_logs())
    write_raw(
        feedback,
        impressions=fixture_impressions(),
        assignments=fixture_assignments(),
        events=fixture_events(),
    )
    join = join_feedback(feedback, search)
    assert_everything_accounted(join)
    (query,) = join.queries
    assert query.query_id == "fixture-query-0001" and query.assignment is None
    assert [e.event_id for e in query.events] == [e.event_id for e in fixture_events()[:2]]
    s = join.stats
    assert (s.impressions, s.joined, s.no_query_record) == (4, 1, 3)
    assert (s.events, s.event_duplicates) == (7, 1)
    assert (s.events_joined, s.events_excluded_query, s.events_no_impression) == (2, 4, 1)
    assert (s.assignments, s.assignments_no_impression) == (3, 0)
    only = join_feedback(feedback, search, profile=RankingProfile.sensor_anomaly_debug)
    assert_everything_accounted(only)
    assert only.queries == () and only.stats.impressions_other_profile == 2
