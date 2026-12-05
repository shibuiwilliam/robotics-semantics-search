"""The shared Pass 1 code reads only ``CONSUMED_VIEW_FIELDS`` of the host view (ADR-0018).

A non-reference engine fills exactly those fields; anything else the controller, the outcome
monitor, the canonical recorder, the buffers or the divergence checks read would be unset or stale
there. Whole episodes (``run_episode``: both robots, both tasks, and a penetration divergence) run
on the reference engine behind a view that records every attribute read.

MuJoCo C functions cannot take the recording view, so a new call on ``data`` fails here until it
is added to :data:`ALLOWED_C_CALLS` -- after the fields it reads are in the tuple.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robosearch.schemas.physics import PhysicsBackend
from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim._engine.reference import MujocoEngine
from robosearch.sim._pass1 import episode as episode_mod
from robosearch.sim.base import CONSUMED_VIEW_FIELDS, EpisodeEngine, UnsupportedFeature
from robosearch.sim.canonical import CanonicalRecorder
from robosearch.sim.pass1_physics import EpisodeJob, Pass1Config, episode_jobs
from robosearch.storage.lake_paths import LakePaths

mj: Any = import_mujoco()

pytestmark = pytest.mark.unit

ALLOWED_C_CALLS: tuple[str, ...] = (
    "mj_forward",  # controller reset: writes the view (the engine owns the state)
    "mj_jacSite",  # differential IK: reads cdof, subtree_com, site_xpos (all in the tuple)
)
NOT_READ_FROM_PYTHON = {"cdof", "mocap_pos", "mocap_quat", "xmat"}
"""Listed fields these episodes do not read in Python: ``cdof`` is read inside ``mj_jacSite``;
the project scenes have no mocap body; ``xmat`` is read only by the scenario goals (recorded in
``test_scenario_view_contract.py``)."""


class RecordingView:
    """Forwards to a real ``MjData`` (or its contact list), recording attribute reads."""

    def __init__(self, target: Any, reads: set[str], prefix: str = "") -> None:
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "_reads", reads)
        object.__setattr__(self, "_prefix", prefix)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.__dict__["target"], name)
        if name == "contact" and not self.__dict__["_prefix"]:
            return RecordingView(value, self.__dict__["_reads"], "contact.")
        self.__dict__["_reads"].add(self.__dict__["_prefix"] + name)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.__dict__["target"], name, value)


class _RecordingEpisode:
    def __init__(self, inner: EpisodeEngine, reads: set[str]) -> None:
        self._inner = inner
        self._view = RecordingView(inner.view, reads)

    @property
    def view(self) -> Any:
        return self._view

    def reset(self, keyframe_id: int | None) -> None:
        self._inner.reset(keyframe_id)

    def step(self) -> None:
        self._inner.step()

    def close(self) -> None:
        self._inner.close()

    def __enter__(self) -> _RecordingEpisode:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class RecordingEngine:
    """The reference engine behind a recording view."""

    def __init__(self) -> None:
        self.reads: set[str] = set()
        self._inner = MujocoEngine()

    @property
    def backend(self) -> PhysicsBackend:
        return PhysicsBackend.mujoco

    def provenance(self) -> None:
        return None

    def unsupported(self, model: Any) -> list[UnsupportedFeature]:
        return []

    def open_episode(self, model: Any) -> Any:
        return _RecordingEpisode(self._inner.open_episode(model), self.reads)


@pytest.fixture(autouse=True)
def _c_calls_take_the_real_data(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    def unwrapping(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            return real(*(a.target if isinstance(a, RecordingView) else a for a in args))

        return call

    for name in ALLOWED_C_CALLS:
        monkeypatch.setattr(mj, name, unwrapping(getattr(mj, name)))


def _jobs(config: Pass1Config) -> list[EpisodeJob]:
    base = episode_jobs(config)[0]
    out: list[EpisodeJob] = []
    for robot in ("franka_panda", "ur5e_2f85"):
        for task in ("pick_and_place", "lift_and_hold_with_disturbance"):
            params = dict(base.params, robot_model=robot, task_type=task, duration_sec=4.0)
            out.append(EpisodeJob(len(out), base.episode_id, base.seed, params))
    return out


def _read_by(tmp_path: Path, jobs: slice = slice(None), **config: Any) -> set[str]:
    cfg = Pass1Config.model_validate({"n_episodes": 1, "run_seed": 2, **config})
    engine = RecordingEngine()
    for i, job in enumerate(_jobs(cfg)[jobs]):
        paths = LakePaths.from_settings(
            Settings(_env_file=None, data_dir=tmp_path / str(i))  # pyright: ignore[reportCallIssue]
        )
        episode_mod.run_episode(job, cfg, paths, run_id="view", engine=engine)
    return engine.reads


def test_the_shared_code_reads_only_the_listed_view_fields(tmp_path: Path) -> None:
    reads = _read_by(tmp_path)
    reads |= _read_by(tmp_path / "diverged", slice(0, 1), max_penetration_m=1e-6)
    assert reads - set(CONSUMED_VIEW_FIELDS) == set(), (
        "add these reads to sim.base.CONSUMED_VIEW_FIELDS and fill them in sim/_mjx/view.py"
    )
    # the recorder of reads is really in the path
    assert set(CONSUMED_VIEW_FIELDS) - reads <= NOT_READ_FROM_PYTHON


@pytest.mark.parametrize("reported", ["qfrc_bias", "contact.mu"])
def test_an_unlisted_read_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: str
) -> None:
    real = CanonicalRecorder.record

    def record(self: CanonicalRecorder, data: Any) -> None:
        value: Any = data
        for name in reported.split("."):
            value = getattr(value, name)
        real(self, data)

    monkeypatch.setattr(CanonicalRecorder, "record", record)
    reads = _read_by(tmp_path, slice(0, 1), max_steps=3)
    assert reads - set(CONSUMED_VIEW_FIELDS) == {reported}


def test_a_new_mujoco_call_on_the_view_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = CanonicalRecorder.record

    def record(self: CanonicalRecorder, data: Any) -> None:
        mj.mj_energyPos(None, data)
        real(self, data)

    monkeypatch.setattr(CanonicalRecorder, "record", record)
    with pytest.raises(TypeError):
        _read_by(tmp_path, slice(0, 1), max_steps=3)
