"""The session driver against an in-memory server: streams, eta recovery, determinism, resume."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._labels.queries import WaveformSpec
from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr._labels.tier3_clicks import ClickModel, SimulatedActions
from robosearch.ltr._simulation.journal import (
    JOURNAL_FILE,
    FeedbackDone,
    FeedbackSearch,
    SwapSession,
    read_journal,
)
from robosearch.ltr._simulation.sessions import events_of
from robosearch.ltr._simulation.world import (
    GradeBook,
    build_query_pool,
    default_plan_of,
    search_body,
)
from robosearch.ltr.simulation import (
    SimulationError,
    SimulationResult,
    SimulationSetup,
    default_run_id,
    fit_eta_for_run,
    load_seed_episode_ids,
    load_session_manifest,
    main,
    propensity_from_eta_report,
    read_eta_report,
    run_simulation,
)
from robosearch.schemas import FeedbackAction
from robosearch.storage.lake_paths import LakePaths

from .test_collect_support import source_reader
from .test_simulation_support import (
    ANOMALY,
    MINING,
    FakeServer,
    Reply,
    ServerDied,
    fake_server,
    plan_of,
    rerun,
    settings_at,
    setup_for,
    sim_config,
    table,
)

# ------------------------------------------------------------------------------ pieces


def _actions(clicked: Sequence[int], long: Sequence[int], book: Sequence[int],
             export: Sequence[int], n: int = 4) -> SimulatedActions:  # fmt: skip
    def mask(at: Sequence[int]) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        out = np.zeros(n, dtype=np.bool_)
        out[list(at)] = True
        return out

    return SimulatedActions(mask(clicked), mask(clicked), mask(long), mask(book), mask(export))


def test_events_follow_the_actions() -> None:
    ids = ["s0", "s1", "s2", "s3"]
    actions = _actions(clicked=[0, 2], long=[0], book=[0], export=[0])
    events = events_of(
        "q", ids, actions, np.random.default_rng(1), min_play_sec=2.0, long_play_max_sec=10.0
    )
    assert [(e.segment_id, e.action.value) for e in events] == [
        ("s0", "play"), ("s0", "bookmark"), ("s0", "export"), ("s2", "play"),
    ]  # fmt: skip
    assert events[0].watched_sec is not None and 2.0 <= events[0].watched_sec <= 10.0
    assert events[3].watched_sec is not None and 0.0 <= events[3].watched_sec < 2.0
    assert len({e.event_id for e in events}) == 4
    again = events_of(
        "q", ids, actions, np.random.default_rng(1), min_play_sec=2.0, long_play_max_sec=10.0
    )
    assert again == events  # a resubmission is the same event
    other = events_of(
        "q2", ids, actions, np.random.default_rng(1), min_play_sec=2.0, long_play_max_sec=10.0
    )
    assert {e.event_id for e in other}.isdisjoint(e.event_id for e in events)


def test_watch_times_stay_on_their_side_of_the_threshold() -> None:
    n = 4000
    ids = [f"s{i}" for i in range(n)]
    for long in (True, False):
        actions = _actions(range(n), range(n) if long else [], [], [], n=n)
        events = events_of(
            "q", ids, actions, np.random.default_rng(2), min_play_sec=2.0, long_play_max_sec=2.001
        )
        watched = [e.watched_sec for e in events if e.watched_sec is not None]
        assert len(watched) == n
        assert min(watched) >= 2.0 if long else max(watched) < 2.0


def test_the_query_pool_holds_train_fold_seeds_only() -> None:
    pool = build_query_pool(
        table(), load_tier1_config(), profiles=(ANOMALY, MINING), per_profile=60, seed=1,
        n_folds=5, fold_seed=0,
    )  # fmt: skip
    assert set(pool) == {ANOMALY, MINING}
    for profile, queries in pool.items():
        assert 0 < len(queries) < 60  # the val / test seeds are left out
        for q in queries:
            assert q.profile is profile
            assert episode_split(q.seed_episode_id, 5, 0) == "train"


def test_unknown_segments_are_an_error() -> None:
    pool = build_query_pool(
        table(), load_tier1_config(), profiles=(ANOMALY,), per_profile=10, seed=1,
        n_folds=5, fold_seed=0,
    )  # fmt: skip
    book = GradeBook(table(), load_tier1_config())
    with pytest.raises(SimulationError, match="not in the labelled corpus"):
        book.grades(pool[ANOMALY][0], ["01ZZZZZZZZZZZZZZZZZZZZZZZZ:sliding_2s:000"])


# ------------------------------------------------------------------------------ runs
def _run(tmp_path: Path, **server: Any) -> tuple[SimulationSetup, FakeServer, SimulationResult]:
    setup = setup_for(tmp_path)
    fake = fake_server(setup, **server)
    return setup, fake, run_simulation(fake, setup)


def test_a_run_records_everything_in_the_manifest(tmp_path: Path) -> None:
    setup, server, result = _run(tmp_path)
    manifest = result.manifest
    assert (manifest.status, result.problems) == ("complete", ())
    raw = manifest.raw
    assert raw["click_model"] == asdict(ClickModel()) and manifest.eta_true == 1.0
    assert raw["seeds"]["run"] == 8 and raw["seeds"]["query"] == 20260
    assert raw["corpus"]["name"] == "synthetic" and manifest.corpus == "synthetic"
    assert raw["split"] == {"n_folds": 5, "seed": 0, "seed_episode_fold": "train"}
    counts = raw["sessions"]
    assert counts["feedback"]["completed"] == counts["feedback"]["planned"] == 24
    assert counts["swap"]["counted"] == 30
    assert {q.query_id for q in manifest.queries} == set(server.shown)  # every server query
    assert len(manifest.queries) == 54
    assert all(episode_split(q.seed_episode_id, 5, 0) == "train" for q in manifest.queries)
    assert raw["seed_episode_ids"] == sorted({q.seed_episode_id for q in manifest.queries})
    assert raw["example_episode_ids"] == []
    assert manifest.seed_episode_ids() == load_seed_episode_ids([setup.run_dir])
    assert load_session_manifest(setup.run_dir / "manifest.json").sha256 == manifest.sha256
    # feedback was posted for feedback queries only, and everything sent was accepted
    streams = {q.query_id: q.stream for q in manifest.queries}
    assert server.events and all(
        streams[e["query_id"]] == "feedback" for e in server.events.values()
    )
    sent = sum(counts["feedback"]["events"].values())
    assert sent == len(server.events)
    # a small run is not enough for a usable eta
    assert result.eta is not None and result.eta.status == "insufficient_sessions"
    assert result.eta_within_tolerance is None
    assert read_eta_report(setup.eta_report_path).status == "insufficient_sessions"
    # operational files carry no local path
    for path in (*setup.run_dir.iterdir(), setup.eta_report_path):
        assert str(tmp_path) not in path.read_text(encoding="utf-8"), path.name


def test_actions_use_the_ground_truth_grades(tmp_path: Path) -> None:
    setup = setup_for(tmp_path, sim_config(feedback={"sessions_per_profile": 150}))
    server = fake_server(setup)
    run_simulation(server, setup, streams=("feedback",))
    pool = build_query_pool(
        setup.table, setup.tier1, profiles=(ANOMALY, MINING), per_profile=60, seed=20260,
        n_folds=5, fold_seed=0,
    )  # fmt: skip
    queries = {q.query_id: q for qs in pool.values() for q in qs}
    book = GradeBook(setup.table, setup.tier1)
    clicked = np.zeros(5)
    shown = np.zeros(5)
    for record in read_journal(setup.run_dir):
        if not isinstance(record, FeedbackSearch):
            continue
        grades = book.grades(queries[record.tier1_query_id], record.segment_ids)
        of = dict(zip(record.segment_ids, grades.tolist(), strict=True))
        first = record.segment_ids[0]
        shown[of[first]] += 1  # rank 1 is always examined with eta_true 1
        for event in record.events:
            if event.action is FeedbackAction.bookmark:
                assert of[event.segment_id] >= 3
            if event.action is FeedbackAction.export:
                assert of[event.segment_id] >= 3
            if event.action is FeedbackAction.play and event.segment_id == first:
                clicked[of[first]] += 1
    assert shown[4] > 20  # the server puts relevant items first
    model = ClickModel()
    rate = clicked[4] / shown[4]
    expected = float(model.attractiveness(np.array([4]))[0])
    assert abs(rate - expected) < 4 * np.sqrt(expected * (1 - expected) / shown[4]) + 1e-9


@pytest.mark.parametrize("eta_true", [0.5, 1.0, 1.5])
def test_swap_sessions_recover_eta_within_the_tolerance(tmp_path: Path, eta_true: float) -> None:
    """ADR-0008 D-9 acceptance through the driver: 22,000 randomised impressions, seed 8."""
    config = sim_config(swap={"impressions": 22000}, eta={"bootstrap": 1000})
    setup = setup_for(tmp_path, config, eta_true=eta_true)
    server = fake_server(setup)
    result = run_simulation(server, setup, streams=("swap",))
    fit = result.eta
    assert fit is not None and fit.status == "ok"
    assert fit.n_impressions == 22000 and min(fit.impressions) >= 1000
    assert fit.eta is not None and fit.se_eta is not None
    assert abs(fit.eta - eta_true) <= 0.10, (eta_true, fit.eta, fit.se_eta, fit.c)
    assert result.eta_within_tolerance is True
    assert server.feedback_posts == 0 and not server.events
    assert propensity_from_eta_report(setup.eta_report_path).eta == fit.eta
    report = read_eta_report(setup.eta_report_path)
    assert report.manifest_sha256 == result.manifest.sha256
    assert report.raw["provenance"]["run_id"] == setup.run_id


def test_the_swap_session_exchanges_rank_one_with_r(tmp_path: Path) -> None:
    setup = setup_for(tmp_path, sim_config(swap={"impressions": 200}))
    server = fake_server(setup)
    result = run_simulation(server, setup, streams=("swap",))
    swaps = [r for r in read_journal(setup.run_dir) if isinstance(r, SwapSession)]
    assert len(swaps) == 200 and all(r.counted for r in swaps)
    ranks = {r.r for r in swaps}
    assert ranks == set(range(1, 11))
    for record in swaps:
        assert record.probe_segment_id == server.shown[record.query_id][0]
        assert record.n_hits == 10
    assert result.eta is not None and sum(result.eta.impressions) == 200
    assert sum(result.eta.clicks) == sum(r.clicked for r in swaps)
    first, sha = fit_eta_for_run(setup.run_dir, setup.eta_report_path)
    assert first == result.eta and sha == result.eta_report_sha256  # a refit is identical


def test_short_lists_are_not_counted_and_r_stays_within_n(tmp_path: Path) -> None:
    setup = setup_for(tmp_path, sim_config(swap={"impressions": 40}))
    result = run_simulation(fake_server(setup, short_every=4), setup, streams=("swap",))
    swaps = [r for r in read_journal(setup.run_dir) if isinstance(r, SwapSession)]
    short = [r for r in swaps if r.n_hits < 10]
    assert short and all(not r.counted and r.r is not None and r.r <= r.n_hits for r in short)
    assert sum(r.counted for r in swaps) == 40
    assert result.manifest.raw["sessions"]["swap"]["short_lists_not_counted"] == len(short)
    counted_short = sim_config(swap={"impressions": 40, "require_full_depth": False})
    other = setup_for(tmp_path / "b", counted_short)
    run_simulation(fake_server(other, short_every=4), other, streams=("swap",))
    assert all(r.counted for r in read_journal(other.run_dir) if isinstance(r, SwapSession))


def test_the_attempt_limit_ends_a_stream_that_cannot_fill_its_sample(tmp_path: Path) -> None:
    setup = setup_for(tmp_path, sim_config(swap={"impressions": 20}))
    result = run_simulation(fake_server(setup, short_every=1), setup, streams=("swap",))
    counts = result.manifest.raw["sessions"]["swap"]
    assert (counts["searched"], counts["counted"]) == (40, 0)  # 20 * max_attempts_factor
    assert result.manifest.status == "incomplete"
    assert result.eta is not None and result.eta.status == "degenerate"


# ------------------------------------------------------------------------------ determinism
def test_a_run_is_deterministic_under_its_seed(tmp_path: Path) -> None:
    setup = setup_for(tmp_path / "a")
    first = run_simulation(fake_server(setup, nonce="a"), setup)
    twin = rerun(setup, tmp_path / "b")
    second = run_simulation(fake_server(twin, nonce="b"), twin)
    assert first.manifest.behaviour_sha256 == second.manifest.behaviour_sha256
    assert first.eta == second.eta
    ids_a = {q.query_id for q in first.manifest.queries}
    assert ids_a.isdisjoint(q.query_id for q in second.manifest.queries)
    reseeded = setup_for(tmp_path / "c", sim_config(seed=9))
    third = run_simulation(fake_server(reseeded), reseeded)
    assert third.manifest.behaviour_sha256 != first.manifest.behaviour_sha256


def test_the_default_run_id_names_seed_eta_and_config() -> None:
    base = sim_config()
    assert default_run_id(base, 1.0).startswith("sim-s8-eta1-")
    assert default_run_id(base, 0.5) != default_run_id(base, 1.0)
    assert default_run_id(sim_config(top_k=11), 1.0) != default_run_id(base, 1.0)


# ------------------------------------------------------------------------------ resume
def _clean_digest(tmp_path: Path) -> str:
    setup = setup_for(tmp_path / "clean")
    return run_simulation(fake_server(setup), setup).manifest.behaviour_sha256


@pytest.mark.parametrize("die_on_search", [7, 30])  # in the feedback and in the swap stream
def test_resume_after_a_crash_finishes_the_same_run(tmp_path: Path, die_on_search: int) -> None:
    setup = setup_for(tmp_path / "run")
    with pytest.raises(ServerDied):
        run_simulation(fake_server(setup, die_on_search=die_on_search), setup)
    assert load_session_manifest(setup.run_dir).status == "incomplete"
    second = fake_server(setup, nonce="b")
    result = run_simulation(second, setup)
    assert result.manifest.status == "complete"
    assert result.manifest.behaviour_sha256 == _clean_digest(tmp_path)
    assert second.searches == 54 - (die_on_search - 1)  # nothing finished runs again
    again = fake_server(setup, nonce="c")
    run_simulation(again, setup)
    assert again.searches == 0 and again.feedback_posts == 0


def test_unacknowledged_events_are_sent_again_not_searched_again(tmp_path: Path) -> None:
    setup = setup_for(tmp_path / "run")
    server = fake_server(setup, die_on_feedback=3)
    with pytest.raises(ServerDied):
        run_simulation(server, setup)
    records = read_journal(setup.run_dir)
    searched = [r for r in records if isinstance(r, FeedbackSearch)]
    done = {r.query_id for r in records if isinstance(r, FeedbackDone)}
    pending = [r for r in searched if r.query_id not in done]
    assert len(pending) == 1 and pending[0].events  # written ahead of the post
    assert pending[0].query_id in load_seed_episode_ids([setup.run_dir])
    before = server.searches
    result = run_simulation(server, setup)  # the same server still knows the impression
    assert result.manifest.status == "complete"
    assert server.searches - before == 54 - before
    assert {e.event_id for e in pending[0].events} <= set(server.events)
    assert result.manifest.behaviour_sha256 == _clean_digest(tmp_path)


def test_a_lost_impression_makes_the_session_run_again(tmp_path: Path) -> None:
    setup = setup_for(tmp_path / "run")
    with pytest.raises(ServerDied):
        run_simulation(fake_server(setup, die_on_feedback=3), setup)
    fresh = fake_server(setup, nonce="b")  # knows nothing of the old query
    result = run_simulation(fresh, setup)
    assert result.manifest.status == "complete"
    assert result.manifest.behaviour_sha256 == _clean_digest(tmp_path)
    # the abandoned query stays on record with its seed episode
    assert len(result.manifest.queries) == 55
    assert len(load_seed_episode_ids([setup.run_dir])) == 55


def test_a_torn_journal_tail_is_dropped(tmp_path: Path) -> None:
    setup = setup_for(tmp_path / "run")
    with pytest.raises(ServerDied):
        run_simulation(fake_server(setup, die_on_search=7), setup)
    with open(setup.run_dir / JOURNAL_FILE, "ab") as handle:
        handle.write(b'{"type": "feedback", "key": "torn')
    result = run_simulation(fake_server(setup, nonce="b"), setup)
    assert result.manifest.behaviour_sha256 == _clean_digest(tmp_path)
    blob = (setup.run_dir / JOURNAL_FILE).read_bytes()
    assert b"torn" not in blob
    (setup.run_dir / JOURNAL_FILE).write_bytes(b"garbage\n" + blob)
    with pytest.raises(SimulationError, match="line 1"):
        read_journal(setup.run_dir)


# ------------------------------------------------------------------------------ failures
def test_a_few_failed_searches_are_journaled_and_retried(tmp_path: Path) -> None:
    setup = setup_for(tmp_path)
    result = run_simulation(fake_server(setup, fail_searches={2, 3}), setup, streams=("feedback",))
    assert result.manifest.status == "incomplete"
    assert result.manifest.raw["sessions"]["feedback"]["failed"] == 2
    server = fake_server(setup, nonce="b")
    retried = run_simulation(server, setup, streams=("feedback",))
    assert server.searches == 2 and retried.manifest.status == "complete"
    assert retried.manifest.raw["sessions"]["feedback"]["failed"] == 0


def test_a_rejected_request_is_not_retried(tmp_path: Path) -> None:
    setup = setup_for(tmp_path)
    server = fake_server(setup)

    class Rejecting:
        def get(self, url: str) -> Reply:
            return server.get(url)

        def post(self, url: str, *, json: Any = None) -> Reply:
            if url == "/v1/search" and server.searches == 1:
                server.searches += 1
                return Reply(422, {"code": "invalid_search"})
            return server.post(url, json=json)

    result = run_simulation(Rejecting(), setup, streams=("feedback",))
    counts = result.manifest.raw["sessions"]["feedback"]
    assert (counts["unsearchable"], counts["failed"], counts["completed"]) == (1, 0, 23)
    assert result.manifest.status == "complete"
    again = fake_server(setup, nonce="b")
    run_simulation(again, setup, streams=("feedback",))
    assert again.searches == 0


def test_too_many_failed_searches_abort(tmp_path: Path) -> None:
    setup = setup_for(tmp_path)
    with pytest.raises(SimulationError, match="searches failed"):
        run_simulation(fake_server(setup, fail_searches=set(range(1, 100))), setup)
    assert load_session_manifest(setup.run_dir).status == "incomplete"


@pytest.mark.parametrize("status", ["unknown_query", "not_displayed", "conflict"])
def test_refused_events_stop_the_run(tmp_path: Path, status: str) -> None:
    setup = setup_for(tmp_path)
    with pytest.raises(SimulationError, match=status):
        run_simulation(fake_server(setup, refuse=status), setup, streams=("feedback",))


def test_a_server_that_cannot_record_feedback_is_refused(tmp_path: Path) -> None:
    setup = setup_for(tmp_path)
    server = fake_server(setup, usable=False)
    with pytest.raises(SimulationError, match="cannot record training feedback"):
        run_simulation(server, setup)
    assert server.searches == 0 and not setup.run_dir.exists()
    assert run_simulation(server, setup, streams=("swap",)).manifest.status == "complete"
    wrong = fake_server(setup, corpus="bench-medium")
    with pytest.raises(SimulationError, match="corpus mismatch"):
        run_simulation(wrong, setup)
    with pytest.raises(SimulationError, match="streams"):
        run_simulation(server, setup, streams=())


def test_a_run_id_cannot_be_reused_for_another_run(tmp_path: Path) -> None:
    setup = setup_for(tmp_path, run_id="mine")
    run_simulation(fake_server(setup), setup, streams=("feedback",))
    reseeded = replace(setup_for(tmp_path, sim_config(seed=9), run_id="mine"))
    with pytest.raises(SimulationError, match="another identity"):
        run_simulation(fake_server(reseeded), reseeded)
    with pytest.raises(SimulationError, match="server"):
        run_simulation(fake_server(setup, served="v2"), setup)
    with pytest.raises(SimulationError, match="run id"):
        setup_for(tmp_path, run_id="../escape")
    with pytest.raises(SimulationError, match="eta_true"):
        setup_for(tmp_path, eta_true=3.5)


def test_records_lost_by_the_server_fail_the_run(tmp_path: Path) -> None:
    setup = setup_for(tmp_path)
    server = fake_server(setup)

    class Losing:
        def get(self, url: str) -> Reply:
            return server.get(url)

        def post(self, url: str, *, json: Any = None) -> Reply:
            server.impression_errors = 1
            return server.post(url, json=json)

    result = run_simulation(Losing(), setup, streams=("feedback",))
    assert result.manifest.status == "failed" and "impression_errors" in result.problems[0]


def test_empty_result_lists_are_recorded_and_never_counted(tmp_path: Path) -> None:
    setup = setup_for(tmp_path, sim_config(swap={"impressions": 5}))
    server = fake_server(setup)

    class Empty:
        def get(self, url: str) -> Reply:
            return server.get(url)

        def post(self, url: str, *, json: Any = None) -> Reply:
            assert url == "/v1/search"  # nothing was shown, so nothing is ever posted
            body = server.post(url, json=json).json()
            return Reply(200, {**body, "hits": []})

    result = run_simulation(Empty(), setup)
    counts = result.manifest.raw["sessions"]
    assert counts["feedback"]["zero_hit"] == counts["feedback"]["completed"] == 24
    assert counts["swap"]["zero_hit"] == counts["swap"]["searched"] == 10
    assert counts["swap"]["counted"] == 0 and result.manifest.status == "incomplete"


def test_the_default_planner_uses_the_repository_router(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []

    def source(lake: object, spec: WaveformSpec) -> np.ndarray[Any, np.dtype[np.float32]]:
        del lake
        read.append(spec.segment_id)
        return source_reader(100)(spec)

    monkeypatch.setattr("robosearch.ltr._simulation.world.read_waveform_source", source)
    planned = default_plan_of(LakePaths.from_settings(settings_at(tmp_path)))
    pool = build_query_pool(
        table(), load_tier1_config(), profiles=(ANOMALY, MINING), per_profile=30, seed=1,
        n_folds=5, fold_seed=0,
    )  # fmt: skip
    for queries in pool.values():
        for query in queries:
            call = planned(query)
            assert call.profile is query.profile and call.query_id == query.query_id
    assert read == [q.waveform.segment_id for q in pool[ANOMALY] if q.waveform is not None]


def test_planned_requests_are_valid_api_bodies() -> None:
    from robosearch.api.models import SearchBody

    pool = build_query_pool(
        table(), load_tier1_config(), profiles=(ANOMALY, MINING), per_profile=60, seed=20260,
        n_folds=5, fold_seed=0,
    )  # fmt: skip
    kinds: set[str] = set()
    for queries in pool.values():
        for query in queries:
            call = plan_of(query)
            kinds.add(call.route)
            body = SearchBody.model_validate_json(json.dumps(search_body(call, 10)))
            assert body.profile is query.profile and body.top_k == 10
            assert body.plan == call.plan and body.query == call.text
    assert {"text", "waveform", "structured"} <= kinds


# ------------------------------------------------------------------------------ command line
def test_command_line_usage_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run"]) == 2
    assert "--transport" in capsys.readouterr().err
    assert main(["run", "--streams", "nope", "--transport", "a:b"]) == 2
    assert main(["run", "--transport", "no_such_module:open"]) == 1
    assert "cannot load --transport" in capsys.readouterr().err
    assert main(["run", "--transport", "not-a-spec"]) == 1
    assert main(["fit-eta", "--run-id", "absent"]) == 1
    assert main(["verify", "--run-id", "../x"]) == 1
    with pytest.raises(SystemExit):
        main(["unknown"])
