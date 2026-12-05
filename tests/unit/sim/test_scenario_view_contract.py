"""The scenario goals read only ``CONSUMED_VIEW_FIELDS``, and the MJX view fills them (G6-8).

``OutcomeMonitor`` is shared by every Pass 1 backend (ADR-0018). The Phase 6 goals ``PushGoal``
(topple / upright check) and ``StackGoal`` (base collapse) read the body orientation ``xmat``.
``MjxEngine.unsupported`` (MJX 4.0.1) accepts several Franka scenario scenes (for instance
``bin_place``, ``shelf_place`` and ``push_slide`` with a sphere, ``pick_and_place`` with a box,
sphere or capsule), so the MJX host view must fill ``xmat`` like every other consumed field; a
view that left it unset would freeze the tilt at a stale value and silently change the topple,
collapse and success verdicts. ``test_pass1_view_contract.py`` runs only the legacy tasks,
so these scenario episodes are recorded here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim._mjx.view import HostViewWriter
from robosearch.sim._pass1 import episode as episode_mod
from robosearch.sim.base import CONSUMED_VIEW_FIELDS
from robosearch.sim.pass1_physics import Pass1Config, episode_jobs
from robosearch.storage.lake_paths import LakePaths
from tests.unit.sim.test_pass1_mjx_view import _arrays  # pyright: ignore[reportPrivateUsage]
from tests.unit.sim.test_pass1_view_contract import (
    ALLOWED_C_CALLS,
    RecordingEngine,
    RecordingView,
)

mj: Any = import_mujoco()

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _c_calls_take_the_real_data(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """The allowed MuJoCo calls receive the real ``MjData`` behind the recording view."""

    def unwrapping(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            return real(*(a.target if isinstance(a, RecordingView) else a for a in args))

        return call

    for name in ALLOWED_C_CALLS:
        monkeypatch.setattr(mj, name, unwrapping(getattr(mj, name)))


def _box_sweep(scenario: str, other: str) -> Pass1Config:
    """Two Franka episodes of ``scenario``: a box target (orientation observable) and ``other``."""
    return Pass1Config.model_validate(
        {
            "robot_models": ["franka_panda"],
            "scenario_mix": [],
            "families": [
                {
                    "kind": "sweep",
                    "scenario": scenario,
                    "axis": "target_object",
                    "values": ["box", other],
                    "n_bases": 1,
                }
            ],
            "n_episodes": 2,
            "run_seed": 68,
            "workers": 0,
            "max_steps": 150,
        }
    )


@pytest.mark.parametrize(("scenario", "other"), [("push_slide", "sphere"), ("stack", "cylinder")])
def test_scenario_goals_read_only_the_listed_view_fields(
    tmp_path: Path, scenario: str, other: str
) -> None:
    cfg = _box_sweep(scenario, other)
    (job,) = [j for j in episode_jobs(cfg) if j.params["target_object"] == "box"]
    assert episode_mod.compile_job_scene(job, cfg).scenario is not None
    paths = LakePaths.from_settings(
        Settings(_env_file=None, data_dir=tmp_path)  # pyright: ignore[reportCallIssue]
    )
    engine = RecordingEngine()
    episode_mod.run_episode(job, cfg, paths, run_id="view", engine=engine)
    assert "xmat" in engine.reads, "the tilt check of the scenario goal did not run"
    assert engine.reads - set(CONSUMED_VIEW_FIELDS) == set(), (
        "add these reads to sim.base.CONSUMED_VIEW_FIELDS and fill them in sim/_mjx/view.py"
    )


def test_the_mjx_view_writes_the_body_orientation() -> None:
    """``HostViewWriter`` copies ``xmat`` (a box tilted 35 deg about a horizontal axis)."""
    model = mj.MjModel.from_xml_string(  # a free box only: no contact rows to fake
        "<mujoco><worldbody><body name='b'><freejoint/>"
        "<geom type='box' size='.02 .02 .02'/></body></worldbody></mujoco>"
    )
    data = mj.MjData(model)
    angle = np.deg2rad(35.0)
    data.qpos[3:7] = [np.cos(angle / 2), np.sin(angle / 2) * 0.6, np.sin(angle / 2) * 0.8, 0.0]
    mj.mj_forward(model, data)
    assert data.ncon == 0
    arrays = _arrays(model, data)
    view = mj.MjData(model)
    view.xmat[...] = np.nan  # a stale view must not survive the write
    HostViewWriter(model, view, None).write(arrays, time_sec=0.0, qvel_before=np.zeros(model.nv))
    want = np.asarray(data.xmat, dtype=np.float32).astype(np.float64)
    assert np.array_equal(np.asarray(view.xmat), want)
    assert abs(float(view.xmat[1][8]) - float(np.cos(angle))) < 1e-6
