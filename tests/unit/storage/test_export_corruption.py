"""Corrupted rollouts are never training data (ADR-0009 D3; CLAUDE.md 1.3) and every format
records the outcomes and non-finite counts of its items (review RV-4 A)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.schemas import FailureMode
from robosearch.storage.export import (
    DatasetExporter,
    ExportConfigError,
    ExportError,
    ExportErrorKind,
    ExportFormat,
    ExportRequest,
    ExportResult,
)
from tests.integration.contract_support import episode_id_of
from tests.unit.storage.export_support import (
    STABILITY_FLOOR,
    exporter,
    extract_result,
    nearest_steps,
    plant_episode,
    segment_id,
)
from tests.unit.storage.test_export_formats import manifest_of
from tests.unit.storage.test_zarr_store import make_arrays

pytestmark = pytest.mark.unit

ALL = tuple(ExportFormat)
INSPECTION = (ExportFormat.parquet, ExportFormat.hdf5)
DIVERGED: dict[str, Any] = {
    "failure_mode": FailureMode.divergence,
    "task_success": False,
    "physics_stability_score": 0.0,
}


def request(fmt: ExportFormat, *numbers: int) -> ExportRequest:
    return ExportRequest(fmt, episode_ids=tuple(episode_id_of(n) for n in numbers or (0,)))


def refused(made: DatasetExporter, wanted: ExportRequest) -> ExportError:
    with pytest.raises(ExportError) as caught:
        made.export(wanted)
    return caught.value


def assert_nothing_published(tmp_path: Path) -> None:
    root = tmp_path / "exports"
    assert not root.exists() or list(root.iterdir()) == []


def items_of(tmp_path: Path, result: ExportResult, name: str = "out") -> list[dict[str, Any]]:
    return manifest_of(extract_result(tmp_path, result.export_id, name))["items"]


def test_the_floor_of_the_repository_configuration_is_the_adr_value() -> None:
    assert STABILITY_FLOOR == 0.8  # ADR-0009 D3 / D6; a change there needs a new ADR


def test_a_diverged_rollout_with_finite_data_is_refused(tmp_path: Path) -> None:
    """RV-4 A, first reproduction: divergence, failed, stability 0 used to export with no note."""
    plant_episode(
        tmp_path / "lake", 0, steps=600, cameras=(), segments=((1, 0.0),), outcome=DIVERGED
    )
    made = exporter(tmp_path)
    for wanted in (
        request(ExportFormat.lerobot_v3),
        ExportRequest(ExportFormat.lerobot_v3, segment_ids=(segment_id(0, 1),)),
    ):
        error = refused(made, wanted)
        assert (error.kind, error.code) == (ExportErrorKind.unprocessable, "corrupted_rollout")
        assert "failure_mode=divergence" in error.detail
        assert "physics_stability_score=0.0" in error.detail
        assert str(tmp_path) not in str(error)
    assert_nothing_published(tmp_path)


@pytest.mark.parametrize("fmt", INSPECTION)
def test_inspection_formats_keep_a_diverged_rollout_and_record_it(
    tmp_path: Path, fmt: ExportFormat
) -> None:
    arrays = make_arrays(600)
    arrays.qvel[301, 1] = np.nan
    arrays.qvel[302, 0] = np.inf
    arrays.sensordata[7, 0] = -np.inf
    plant_episode(tmp_path / "lake", 0, arrays=arrays, cameras=(), segments=(), outcome=DIVERGED)
    [item] = items_of(tmp_path, exporter(tmp_path).export(request(fmt)))
    assert item["task_success"] is False and item["failure_mode"] == "divergence"
    assert item["physics_stability_score"] == 0.0
    assert item["nonfinite_values"] == {"qvel": 2, "sensordata": 1}


@pytest.mark.parametrize("fmt", ALL)
def test_every_format_records_the_outcomes_of_a_clean_item(
    tmp_path: Path, fmt: ExportFormat
) -> None:
    plant_episode(tmp_path / "lake", 0, steps=600, cameras=(), segments=())
    [item] = items_of(tmp_path, exporter(tmp_path).export(request(fmt)))
    assert item["task_success"] is True and item["failure_mode"] == "none"
    assert item["physics_stability_score"] == 0.99 and item["nonfinite_values"] == {}


@pytest.mark.parametrize(
    "outcome",
    [
        {"failure_mode": FailureMode.divergence, "task_success": False},  # stable score
        {"physics_stability_score": float(np.nextafter(STABILITY_FLOOR, 0.0))},  # only unstable
    ],
    ids=["divergence", "below_floor"],
)
def test_each_corruption_criterion_refuses_on_its_own(
    tmp_path: Path, outcome: dict[str, Any]
) -> None:
    plant_episode(tmp_path / "lake", 0, steps=600, cameras=(), segments=(), outcome=outcome)
    made = exporter(tmp_path)
    assert refused(made, request(ExportFormat.lerobot_v3)).code == "corrupted_rollout"
    assert_nothing_published(tmp_path)
    for fmt in INSPECTION:
        made.export(request(fmt))


@pytest.mark.parametrize(
    "outcome",
    [
        {"physics_stability_score": STABILITY_FLOOR},  # the floor itself is not "below"
        {"task_success": False, "failure_mode": FailureMode.slip},
        {"task_success": False, "failure_mode": FailureMode.drop},
    ],
    ids=["at_floor", "slip", "drop"],
)
def test_a_failed_but_physically_valid_rollout_is_exported_and_recorded(
    tmp_path: Path, outcome: dict[str, Any]
) -> None:
    plant_episode(tmp_path / "lake", 0, steps=600, cameras=(), segments=(), outcome=outcome)
    result = exporter(tmp_path).export(request(ExportFormat.lerobot_v3))
    out = extract_result(tmp_path, result.export_id)
    manifest = manifest_of(out)
    [item] = manifest["items"]
    for key, value in outcome.items():
        assert item[key] == value
    assert manifest["refused_as_corrupted"]["physics_stability_score_below"] == STABILITY_FLOOR


def test_the_floor_is_the_one_the_caller_configures(tmp_path: Path) -> None:
    outcome = {"physics_stability_score": 0.6}
    plant_episode(tmp_path / "lake", 0, steps=600, cameras=(), segments=(), outcome=outcome)
    assert refused(exporter(tmp_path), request(ExportFormat.lerobot_v3)).code == "corrupted_rollout"
    exporter(tmp_path, corrupt_stability_below=0.5).export(request(ExportFormat.lerobot_v3))


def test_one_corrupted_item_refuses_the_whole_selection(tmp_path: Path) -> None:
    root = tmp_path / "lake"
    plant_episode(root, 0, steps=600, cameras=(), segments=())
    plant_episode(root, 1, steps=600, cameras=(), segments=(), outcome=DIVERGED)
    error = refused(exporter(tmp_path), request(ExportFormat.lerobot_v3, 0, 1))
    assert error.code == "corrupted_rollout" and "1 of 2 items" in error.detail
    assert episode_id_of(1) in error.detail and episode_id_of(0) not in error.detail
    assert_nothing_published(tmp_path)
    exporter(tmp_path).export(request(ExportFormat.lerobot_v3, 0))


def off_grid_step(steps: int, near: int) -> int:
    """A 500 Hz step that no row of the 30 fps grid uses."""
    arrays = make_arrays(steps)
    grid = set(nearest_steps(arrays.time).tolist())
    step = near
    while step in grid:
        step += 1
    return step


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    "name",
    [
        "qpos",
        "qvel",
        "qacc",
        "ctrl",
        "actuator_force",
        "sensordata",
        "canonical",
        "contact_summary",
    ],
)
def test_non_finite_values_between_the_video_frames_are_refused(
    tmp_path: Path, name: str, value: float
) -> None:
    """RV-4 A, second reproduction: only the frame rows were checked."""
    arrays = make_arrays(600)
    step = off_grid_step(600, 101)
    getattr(arrays, name)[step, 0] = value
    plant_episode(tmp_path / "lake", 0, arrays=arrays, cameras=(), segments=())
    error = refused(exporter(tmp_path), request(ExportFormat.lerobot_v3))
    assert (error.kind, error.code) == (ExportErrorKind.unprocessable, "non_finite_data")
    assert f"{name}: " in error.detail
    assert_nothing_published(tmp_path)


def test_off_grid_non_finite_values_are_refused_for_a_rendered_item_too(tmp_path: Path) -> None:
    arrays = make_arrays(600)
    arrays.ctrl[off_grid_step(600, 55), 0] = np.nan
    plant_episode(tmp_path / "lake", 0, arrays=arrays, segments=())
    assert refused(exporter(tmp_path), request(ExportFormat.lerobot_v3)).code == "non_finite_data"
    assert_nothing_published(tmp_path)


def test_only_the_window_of_a_segment_is_checked_for_non_finite_values(tmp_path: Path) -> None:
    """Segment ``[1.0, 3.0)`` s = steps 500..1499 of 2000."""
    arrays = make_arrays(2000)
    arrays.qpos[200, 0] = np.nan  # before the window
    arrays.qpos[1800, 0] = np.inf  # after it
    plant_episode(tmp_path / "lake", 0, arrays=arrays, cameras=(), segments=((1, 1.0),))
    made = exporter(tmp_path)
    wanted = ExportRequest(ExportFormat.lerobot_v3, segment_ids=(segment_id(0, 1),))
    [item] = items_of(tmp_path, made.export(wanted))
    assert item["nonfinite_values"] == {}
    assert refused(made, request(ExportFormat.lerobot_v3)).code == "non_finite_data"
    arrays = make_arrays(2000)
    arrays.qpos[off_grid_step(2000, 777), 0] = np.nan
    plant_episode(tmp_path / "other", 0, arrays=arrays, cameras=(), segments=((1, 1.0),))
    inside = exporter(tmp_path, tmp_path / "other")
    assert refused(inside, wanted).code == "non_finite_data"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.5])
def test_an_invalid_floor_is_refused_at_construction(tmp_path: Path, bad: float) -> None:
    with pytest.raises(ExportConfigError):
        exporter(tmp_path, corrupt_stability_below=bad)


def test_without_a_floor_the_training_format_is_off_and_inspection_works(tmp_path: Path) -> None:
    plant_episode(tmp_path / "lake", 0, steps=600, cameras=(), segments=())
    made = exporter(tmp_path, corrupt_stability_below=None)
    error = refused(made, request(ExportFormat.lerobot_v3))
    assert error.kind is ExportErrorKind.unavailable
    assert error.code == "corruption_rule_unavailable"
    assert_nothing_published(tmp_path)
    for fmt in INSPECTION:
        made.export(request(fmt))
