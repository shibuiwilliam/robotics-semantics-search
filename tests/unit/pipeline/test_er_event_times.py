"""Regression: the frames-only ER judge must not need goal-threshold hashes (P7-B3).

``er judge run`` asks for the stored times of an episode's detector events (the event-first frame
rule). It used to open a full :class:`GroundTruthReader`, whose fail-closed config-hash check
(``scenario_config_sha256`` / ``controller_configs_sha256``) refused every Phase 1 to 5 episode
(``bench-medium``) that was simulated before the hashes existed. Events do not depend on the goal
thresholds, so :func:`detector_event_times` skips the check, while every consumer that scores a
goal predicate keeps :meth:`GroundTruthReader.open` and its refusal.

No lake, no MuJoCo model, no GL: the lake reads are replaced by in-memory fakes.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch import cli_er
from robosearch.pipeline._er import ConfigMismatchError, GroundTruthReader, load_gt_config
from robosearch.pipeline._er import ground_truth as gt
from robosearch.pipeline._er.ground_truth import controller_configs_sha256, detector_event_times
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.uri import uri_from_local_path
from robosearch.sim.robot_descriptor import load_robot_descriptor
from robosearch.storage.lake_paths import LakePaths
from tests.unit.pipeline._er_fixtures import irregular_time, make_reader

EPISODE_ID = "01KB3W4W4Q2HFJMSMD1E6DSDET"


def _doc(*, with_hashes: bool, place_height_m: float | None = 0.45) -> dict[str, Any]:
    params: dict[str, Any] = {"target_object": "cylinder"}
    if with_hashes:
        params["controller_configs_sha256"] = controller_configs_sha256()
        params["scenario_config_sha256"] = "0" * 64
    else:  # a bench-medium-like episode: the simulator wrote the controller hash only
        params["controller_configs_sha256"] = controller_configs_sha256()
    layout: dict[str, Any] = {} if place_height_m is None else {"place_height_m": place_height_m}
    return {
        "episode": {
            "episode_id": EPISODE_ID,
            "task_type": "pick_and_place",
            "robot_model": "franka_panda",
            "task_success": True,
            "failure_mode": "none",
            "controller_params": params,
        },
        "scenario": {"layout": layout},
        "applied_params": {"object_body": "object_cylinder"},
        "outcome": {"metrics": {}},
    }


class _FakeTelemetry:
    def __init__(self, time: np.ndarray[Any, np.dtype[np.float64]]) -> None:
        self.time = time

    def __enter__(self) -> _FakeTelemetry:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def lake(tmp_path: Path) -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path.resolve()))


def _patch_lake(
    monkeypatch: pytest.MonkeyPatch,
    doc: dict[str, Any],
    events: Sequence[TimedPhysicsEvent],
    seen_support: list[float | None],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    time = irregular_time(3000)

    def read_bytes(_uri: str) -> bytes:
        return json.dumps(doc).encode("utf-8")

    def open_telemetry(_uri: str) -> _FakeTelemetry:
        return _FakeTelemetry(time)

    monkeypatch.setattr(gt, "read_bytes", read_bytes)
    monkeypatch.setattr(gt, "open_telemetry", open_telemetry)

    def detect(_uri: str, support: float | None) -> tuple[TimedPhysicsEvent, ...]:
        seen_support.append(support)
        return tuple(events)

    monkeypatch.setattr(gt, "_detect_events", detect)
    return time


def _events() -> tuple[TimedPhysicsEvent, ...]:
    return (
        TimedPhysicsEvent(t_sec=0.31, token=PhysicsEventType.CONTACT_START, magnitude=1.0),
        TimedPhysicsEvent(t_sec=1.07, token=PhysicsEventType.TANGENTIAL_SLIP, magnitude=2.0),
    )


def test_event_times_need_no_stored_scenario_hash(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    seen: list[float | None] = []
    time = _patch_lake(monkeypatch, _doc(with_hashes=False), _events(), seen)
    times = detector_event_times(lake, EPISODE_ID)
    assert len(times) == 2
    assert bool(np.isin(times, time).all())  # stored times only (invariant 2)
    assert times == tuple(sorted(times))
    table_z = load_robot_descriptor("franka_panda").table_top_z_m
    assert seen[0] == pytest.approx(0.45 - table_z)  # stored place height above the table top


def test_event_times_without_place_height_pass_no_support(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    seen: list[float | None] = []
    _patch_lake(monkeypatch, _doc(with_hashes=False, place_height_m=None), (), seen)
    assert detector_event_times(lake, EPISODE_ID) == ()
    assert seen == [None]


def test_event_times_refuse_another_episode(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    _patch_lake(monkeypatch, _doc(with_hashes=False), (), [])
    with pytest.raises(gt.GroundTruthError, match="another episode"):
        detector_event_times(lake, "01KB3W4W4Q2HFJMSMD1E6DSDEX")


def test_event_times_equal_the_reader_detector_events(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    time = _patch_lake(monkeypatch, _doc(with_hashes=False), _events(), [])
    reader = make_reader(events=_events())
    assert np.array_equal(reader.time_sec, time)
    assert detector_event_times(lake, EPISODE_ID) == tuple(
        e.t_sec for e in reader.detector_events()
    )


def test_goal_scoring_reader_still_fails_closed_without_the_hash(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    """The bench / audit path (``GroundTruthReader.open``) refuses the same episode."""
    _patch_lake(monkeypatch, _doc(with_hashes=False), _events(), [])
    with pytest.raises(ConfigMismatchError, match="no stored scenario_config_sha256"):
        GroundTruthReader.open(lake, EPISODE_ID, config=load_gt_config())


def test_goal_scoring_reader_still_refuses_a_differing_hash(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    _patch_lake(monkeypatch, _doc(with_hashes=True), _events(), [])
    with pytest.raises(ConfigMismatchError, match="scenario config files changed"):
        GroundTruthReader.open(lake, EPISODE_ID, config=load_gt_config())


def test_cli_judge_event_times_do_not_open_a_goal_reader(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths
) -> None:
    _patch_lake(monkeypatch, _doc(with_hashes=False), _events(), [])

    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("the judge must not open a GroundTruthReader")

    monkeypatch.setattr(GroundTruthReader, "open", forbidden)
    assert len(cli_er._event_times(lake, EPISODE_ID)) == 2  # pyright: ignore[reportPrivateUsage]
