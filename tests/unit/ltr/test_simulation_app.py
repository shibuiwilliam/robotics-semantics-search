"""The simulator against the REAL API app (default wiring, mock-tier embedders, no DTW).

The server writes the impressions, the feedback events and the feature log itself; the checks are
that they join without an unexplained orphan and that the Tier 3 builder accepts them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr._simulation.journal import FeedbackSearch, SwapSession, read_journal
from robosearch.ltr._simulation.transport import read_server_snapshot
from robosearch.ltr.feature_logger import iter_training_frames, read_query_log
from robosearch.ltr.feedback_log import (
    FeedbackLogSink,
    join_feedback,
    read_events,
    read_impressions,
)
from robosearch.ltr.labeler import episode_split as labeler_split
from robosearch.ltr.simulation import (
    SetupBuilder,
    SimulationError,
    SimulationSetup,
    SimulatorConfig,
    build_setup,
    load_seed_episode_ids,
    load_session_manifest,
    main,
    verify_run,
    verify_session_logs,
)
from robosearch.schemas import FeedbackAction, FeedbackEvent, FeedbackStatus
from robosearch.settings import Settings

from .test_simulation_support import (
    ANOMALY,
    MINING,
    as_transport,
    build_index,
    open_app,
    plan_of,
    sim_config,
    table,
)
from .test_tier3_support import tier3_config

SMALL = {
    "feedback": {"sessions_per_profile": 20},
    "swap": {"impressions": 15},
}


def _builder() -> SetupBuilder:
    def build(
        settings: Settings, config: SimulatorConfig, eta_true: float | None, run_id: str | None
    ) -> SimulationSetup:
        return build_setup(settings, config, eta_true, run_id, table=table(), plan_of=plan_of)

    return build


@dataclass(frozen=True)
class AppRun:
    settings: Settings
    run_dir: Path
    summaries: Sequence[dict[str, object]]
    codes: Sequence[int]


def _config_file(root: Path) -> Path:
    path = root / "simulator.yaml"
    text = yaml.safe_dump(sim_config(**SMALL).model_dump(mode="json"))  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return path


def _app_run(root: Path, capsys: pytest.CaptureFixture[str]) -> AppRun:
    """``main`` twice: the feedback stream, then the swap stream (resuming the same run)."""
    settings = build_index(root)
    config = _config_file(root)
    codes: list[int] = []
    summaries: list[dict[str, object]] = []
    spec = f"{open_app.__module__}:open_app"
    for streams, injected in (("feedback", True), ("swap", False)):
        command = ["--config", str(config), "run", "--run-id", "app", "--streams", streams]
        codes.append(
            main(
                command if injected else [*command, "--transport", spec],
                open_transport=open_app if injected else None,
                settings=settings,
                setup_builder=_builder(),
            )
        )
        summaries.append(json.loads(capsys.readouterr().out))
    return AppRun(settings, settings.data_dir / "reports/p4/sim/app", summaries, codes)


def test_a_session_run_through_the_api_joins_and_trains(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _app_run(tmp_path, capsys)
    settings = run.settings
    feedback_summary, swap_summary = run.summaries
    # exit 0: complete and verified; exit 3: 15 swap impressions give no usable eta
    assert run.codes == [0, 3], run.summaries
    assert feedback_summary["status"] == swap_summary["status"] == "complete"
    for summary in run.summaries:
        check = summary["verification"]
        assert isinstance(check, dict) and check["ok"] and check["orphan_events"] == 0
    manifest = load_session_manifest(run.run_dir)
    assert manifest.status == "complete"
    assert manifest.raw["server"]["modes"]["sensor_anomaly_debug"] == "rrf"

    search_root = settings.data_dir / "logs" / "search"
    check = verify_session_logs(run.run_dir, settings.feedback_logs_dir, search_root)
    assert check.ok, check.problems
    assert check.feedback_queries == check.feedback_joined == 40
    swaps = manifest.raw["sessions"]["swap"]
    assert swaps["counted"] == 15  # lists shorter than max_rank are searched but not counted
    assert swaps["searched"] == 15 + swaps["short_lists_not_counted"]
    assert check.swap_queries == check.swap_joined == swaps["searched"] - swaps["zero_hit"]
    assert check.events_expected == check.events_joined > 0
    assert (check.orphan_events, check.unfinished_queries, dict(check.excluded)) == (0, 0, {})

    # the whole log, not only what the run knows about: nothing unexplained
    join = join_feedback(settings.feedback_logs_dir, search_root)
    assert join.excluded == () and join.orphan_events == () and join.orphan_assignments == ()
    assert join.stats.joined == join.stats.impressions == 40 + check.swap_queries
    assert join.stats.events == join.stats.events_joined == check.events_expected
    swap_ids = {r.query_id for r in read_journal(run.run_dir) if isinstance(r, SwapSession)}
    assert not swap_ids & {e.query_id for e in read_events(settings.feedback_logs_dir)}
    for joined in join.queries:  # impression ranks are the displayed ranks of the feature log
        logged = joined.frame.rank_displayed[joined.item_rows].tolist()
        assert logged == [item.rank for item in joined.impression.items]

    _check_tier3(run)


def _check_tier3(run: AppRun) -> None:
    from robosearch.ltr._labels.tier3_dataset import Tier3Inputs, build_tier3_set

    settings = run.settings
    search_root = settings.data_dir / "logs" / "search"
    seeds = load_seed_episode_ids([run.run_dir])
    assert all(labeler_split(e, 5, 0) == episode_split(e, 5, 0) == "train" for e in seeds.values())
    inputs = Tier3Inputs(
        impressions=read_impressions(settings.feedback_logs_dir),
        events=read_events(settings.feedback_logs_dir),
        queries=read_query_log(search_root),
        frames=list(iter_training_frames(search_root)),
        seed_episode_ids=seeds,
    )
    for profile in (ANOMALY, MINING):
        build = build_tier3_set(
            inputs,
            profile,
            tier3_config(),
            training_corpus="synthetic",
            cutoff=datetime.now(UTC),
            label_gain=(0, 1, 3, 15, 63),
            gate_corpora=(),
            gate_episode_ids=(),
        )
        counts = build.exclusions
        assert build.status == "ok" and build.training_set is not None
        assert (
            counts.queries_without_query_record,
            counts.queries_missing_features,
            counts.queries_rank_mismatch,
            counts.queries_profile_mismatch,
            counts.queries_bad_episode_id,
            counts.queries_heldout_seed,
            counts.events_without_impression,
            counts.events_not_displayed,
            counts.events_duplicate,
        ) == (0,) * 9, counts.to_json()
        assert counts.items_heldout_fold > 0  # displayed val / test items are left out (D-4)
        mine = {
            r.query_id
            for r in read_journal(run.run_dir)
            if isinstance(r, FeedbackSearch) and r.profile is profile and r.events
        }
        assert set(build.query_ids) <= mine  # swap queries (no events) never train


def test_two_fresh_data_directories_give_the_same_behaviour(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _app_run(tmp_path / "a", capsys)
    second = _app_run(tmp_path / "b", capsys)
    a, b = load_session_manifest(first.run_dir), load_session_manifest(second.run_dir)
    assert a.behaviour_sha256 == b.behaviour_sha256
    assert {q.query_id for q in a.queries}.isdisjoint(q.query_id for q in b.queries)
    assert a.raw["sessions"] == b.raw["sessions"]


def test_verification_reports_missing_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _app_run(tmp_path, capsys)
    nowhere = tmp_path / "empty"
    nowhere.mkdir()
    check = verify_session_logs(run.run_dir, run.settings.feedback_logs_dir, nowhere)
    shown = check.feedback_queries + check.swap_queries
    assert not check.ok and check.excluded == {"no_query_record": shown}
    assert check.problem_count >= shown > 20 and len(check.problems) == 20
    search_root = run.settings.data_dir / "logs" / "search"
    blind = verify_session_logs(run.run_dir, nowhere, search_root)
    assert not blind.ok and blind.feedback_joined == 0
    # the verify and fit-eta commands over the same directories
    config = str(_config_file(tmp_path))
    command = ["--config", config, "verify", "--run-id", "app"]
    assert main(command, settings=run.settings) == 0
    assert json.loads(capsys.readouterr().out)["verification"]["ok"] is True
    refit = ["--config", config, "fit-eta", "--run-id", "app"]
    assert main(refit, settings=run.settings) == 3
    assert json.loads(capsys.readouterr().out)["eta_fit"]["impressions"] == 15


def test_verification_reports_lost_and_foreign_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _app_run(tmp_path, capsys)
    settings = run.settings
    search_root = settings.data_dir / "logs" / "search"
    # a feedback event on a swap impression (the simulator never sends one)
    swap = next(r for r in read_journal(run.run_dir) if isinstance(r, SwapSession) and r.n_hits)
    assert swap.probe_segment_id is not None
    sink = FeedbackLogSink(settings.feedback_logs_dir)
    outcome = sink.record_events(
        [
            FeedbackEvent(
                event_id="f" * 32,
                query_id=swap.query_id,
                segment_id=swap.probe_segment_id,
                action=FeedbackAction.bookmark,
                received_at=datetime.now(UTC),
            )
        ]
    )
    sink.close()
    assert outcome[0].status is FeedbackStatus.accepted
    extra = verify_session_logs(run.run_dir, settings.feedback_logs_dir, search_root)
    assert extra.problems == (f"swap query {swap.query_id} has feedback events",)
    # one acknowledged event partition disappears
    sorted((settings.feedback_logs_dir / "events").rglob("*.parquet"))[0].unlink()
    lost = verify_session_logs(run.run_dir, settings.feedback_logs_dir, search_root)
    assert lost.events_joined < lost.events_expected
    assert any("differ from the events sent" in p for p in lost.problems)


def test_verify_fails_for_an_unknown_run_and_for_a_run_without_a_query(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    config = str(_config_file(tmp_path))
    command = ["--config", config, "verify", "--run-id", "never"]
    assert main(command, settings=settings) == 1
    captured = capsys.readouterr()
    assert "unknown run id 'never'" in captured.err and captured.out == ""
    assert str(tmp_path) not in captured.err
    # a known run whose journal holds no query: nothing was verified, so it cannot pass
    run_dir = settings.data_dir / "reports/p4/sim/never"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}", encoding="utf-8")
    for journal in (None, b""):
        if journal is not None:
            (run_dir / "journal.jsonl").write_bytes(journal)
        assert main(command, settings=settings) == 1
        check = json.loads(capsys.readouterr().out)["verification"]
        assert check["ok"] is False and check["problem_count"] == 1
        assert (check["feedback_queries"], check["swap_queries"]) == (0, 0)
        assert "no query was verified" in check["problems"][0]


def test_verification_without_a_query_does_not_wait_for_the_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(seconds: float) -> None:
        raise AssertionError("waited although nothing can ever be verified")

    monkeypatch.setattr("robosearch.ltr.simulation.time.sleep", never)
    settings = Settings(data_dir=tmp_path / "data")
    result = verify_run(settings, tmp_path / "absent", timeout_sec=3600.0)
    assert not result.ok and result.nothing_to_verify


def test_a_non_loopback_base_url_is_explained(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robosearch.api.app import create_app
    from robosearch.api.config import ApiConfig, DtwServingConfig, LtrServingConfig
    from robosearch.ltr.simulation import run_simulation

    settings = build_index(tmp_path)
    app = create_app(
        settings,
        media_roots=[],
        config=ApiConfig(ltr=LtrServingConfig(enabled=True), dtw=DtwServingConfig(enabled=False)),
    )
    setup = _builder()(settings, sim_config(**SMALL), None, "remote")
    with TestClient(app) as client:  # Host: testserver
        transport = as_transport(client)
        assert read_server_snapshot(transport).corpus_name == "synthetic"
        with pytest.raises(SimulationError, match="loopback"):
            run_simulation(transport, setup, streams=("feedback",))
