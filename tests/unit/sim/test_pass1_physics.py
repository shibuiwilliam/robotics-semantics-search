"""Unit tests for ``robosearch.sim.pass1_physics`` (P1-08): the physics-only generation pass.

Episodes are kept short (controller ``duration_sec`` = 4.0 s, the framework minimum, i.e. 2000
steps) and almost every run is inline (``workers=0``: same code path as a worker, no process
spawn). One test spawns a real 2-worker ``ProcessPoolExecutor`` and compares it with the inline
run (cross-process reproducibility). ``tmp_path`` data dirs only; nothing outside them is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import random  # noqa: TID251 - these tests inspect the global RNG state
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from robosearch.schemas import ULID_PATTERN
from robosearch.schemas.episode import PLATFORM_PATTERN, FailureMode
from robosearch.schemas.raw import C_CANON, CONTACT_SUMMARY_COLUMNS
from robosearch.schemas.search import RangeFilter
from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim._pass1.config import PASS1_LAYOUT_VERSION
from robosearch.sim._pass2.frames import plan_frames
from robosearch.sim.controllers import Controller, make_controller
from robosearch.sim.episode_ids import episode_id_for
from robosearch.sim.mjcf_builder import load_model
from robosearch.sim.pass1_physics import (
    EpisodeJob,
    Pass1Config,
    Pass1Progress,
    Pass1Summary,
    StepBuffers,
    load_pass1_config,
    plan_shards,
    run_episode,
    run_pass1,
    run_shard,
)
from robosearch.sim.sampler import sample
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import ConfigMismatchError, create_run, open_run
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry, read_window

mj: Any = import_mujoco()

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DR = REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml"
TASKS = ("pick_and_place", "lift_and_hold_with_disturbance")
DT = 0.002

type Factory = Callable[[str, str, Mapping[str, object]], Controller]


# ------------------------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def short_dr(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The default DR spec with a constant 4 s controller duration (the framework minimum)."""
    raw = yaml.safe_load(DEFAULT_DR.read_text(encoding="utf-8"))
    raw["params"]["duration_sec"] = {"kind": "constant", "value": 4.0}
    path = tmp_path_factory.mktemp("dr") / "short.yaml"
    path.write_text(json.dumps(raw), encoding="utf-8")  # JSON is valid YAML
    return path


def _settings(data_dir: Path) -> Settings:
    return Settings(_env_file=None, data_dir=data_dir)  # pyright: ignore[reportCallIssue]


def _config(dr: Path, **overrides: Any) -> Pass1Config:
    base: dict[str, Any] = {
        "n_episodes": 4,
        "run_seed": 7,
        "dr_spec": dr,
        "task_types": TASKS,
        "shard_size": 2,
        "workers": 0,
        "catalog_batch_size": 3,
    }
    base.update(overrides)
    return Pass1Config.model_validate(base)


class Counting:
    """Controller factory that counts constructions (= episodes actually simulated)."""

    def __init__(self, fail_for_mass: set[float] | None = None) -> None:
        self.calls = 0
        self.fail_for_mass = fail_for_mass or set()

    def __call__(
        self, robot_model: str, task_type: str, params: Mapping[str, object]
    ) -> Controller:
        mass = params.get("object_mass_kg")
        assert isinstance(mass, float)
        if mass in self.fail_for_mass:
            raise RuntimeError("injected controller failure")
        self.calls += 1
        return make_controller(robot_model, task_type, params)


def _normalized_rows(catalog: Catalog, lake_root: str) -> list[dict[str, Any]]:
    """Catalog rows with the lake root stripped from URIs (so two data dirs compare equal)."""
    rows: list[dict[str, Any]] = []
    for ep in catalog.query_episodes():
        row = ep.to_catalog_row()
        row["mjcf_uri"] = str(row["mjcf_uri"]).removeprefix(lake_root)
        rows.append(row)
    return rows


def _qpos(paths: LakePaths, episode_id: str) -> np.ndarray[Any, Any]:
    with open_telemetry(paths.telemetry_zarr(episode_id)) as reader:
        return np.asarray(reader.read_array("qpos"))


def _file_digests(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class _Boom(RuntimeError):
    """Injected fault (simulates the process dying between two shards)."""


# --------------------------------------------------------------------------------- the baseline
class Baseline:
    def __init__(self, data_dir: Path, dr: Path) -> None:
        self.settings = _settings(data_dir)
        self.config = _config(dr, n_episodes=10, run_seed=11)
        self.counter = Counting()
        self.summary: Pass1Summary = run_pass1(
            self.config,
            run_id="base",
            settings=self.settings,
            controller_factory=self.counter,
        )
        self.paths = LakePaths.from_settings(self.settings)
        self.catalog = Catalog(self.paths)
        self.rows = self.catalog.query_episodes()


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory, short_dr: Path) -> Baseline:
    return Baseline(tmp_path_factory.mktemp("baseline") / "data", short_dr)


# ============================================================================== config + ids
def test_config_defaults_and_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = Pass1Config()
    assert cfg.timestep_sec == 0.002
    assert cfg.workers is None
    assert cfg.shard_size >= 1
    path = tmp_path / "c.yaml"
    path.write_text(
        "n_episodes: 3\nrun_seed: 5\nrobot_models: [franka_panda]\n",
        encoding="utf-8",
    )
    loaded = load_pass1_config(path)
    assert loaded.n_episodes == 3
    assert loaded.robot_models == ("franka_panda",)


@pytest.mark.parametrize(
    "bad",
    [
        {"n_episodes": 0},
        {"shard_size": 0},
        {"workers": -1},
        {"timestep_sec": 0.0},
        {"unknown_field": 1},
        {"catalog_batch_size": 0},
        {"run_seed": -1},
    ],
)
def test_config_rejects_invalid_values(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Pass1Config.model_validate(bad)


def test_shipped_pass1_configs_load() -> None:
    for path in sorted((REPO_ROOT / "configs" / "sim" / "pass1").glob("*.yaml")):
        cfg = load_pass1_config(path)
        assert cfg.n_episodes >= 1


def test_config_identity_ignores_execution_knobs(short_dr: Path) -> None:
    a = _config(short_dr, workers=0, catalog_batch_size=1)
    b = _config(short_dr, workers=3, catalog_batch_size=50)
    assert a.identity() == b.identity()
    assert a.identity() != _config(short_dr, run_seed=8).identity()


# ===================================================================== end to end (>= 10 eps)
def test_end_to_end_ten_varied_episodes(baseline: Baseline) -> None:
    summary = baseline.summary
    assert summary.n_episodes == 10 and summary.episodes_done == 10
    assert summary.episodes_run == 10 and summary.episodes_recovered == 0
    assert summary.failed_shards == [] and summary.shards_done == 5
    assert sum(summary.failures_by_mode.values()) == 10
    assert summary.bytes_written > 0 and summary.wall_sec > 0
    assert summary.episodes_per_hour is not None and summary.episodes_per_hour > 0
    assert baseline.counter.calls == 10

    rows = baseline.rows
    assert len(rows) == 10 and baseline.catalog.count_episodes() == 10
    assert len({r.episode_id for r in rows}) == 10
    assert len({round(r.object_mass_kg, 6) for r in rows}) == 10  # varied parameters
    assert {r.task_type for r in rows} == set(TASKS)
    assert {r.robot_model for r in rows} == {"franka_panda", "ur5e_2f85"}
    assert len({r.controller_id for r in rows}) >= 2
    assert Counter(r.failure_mode for r in rows) == Counter(
        FailureMode(k) for k, v in summary.failures_by_mode.items() for _ in range(v)
    )


def test_episode_rows_follow_the_contract(baseline: Baseline) -> None:
    cfg = baseline.config
    sampled = sample(cfg.sampler_spec(), 10, cfg.run_seed)  # prefix-stable Sobol, seed-pinned
    ulid = re.compile(ULID_PATTERN)
    platform = re.compile(PLATFORM_PATTERN)
    for i, row in enumerate(baseline.rows):
        assert ulid.fullmatch(row.episode_id)
        assert row.episode_id == episode_id_for(cfg.run_seed, i, cfg.episode_epoch_ms)
        assert row.run_id == "base"
        assert row.random_seed == sampled[i].episode_seed
        assert row.mujoco_version == mj.__version__
        assert platform.fullmatch(row.platform)
        assert row.policy_checkpoint_uri is None and row.rendered is False
        assert row.object_mass_kg == pytest.approx(float(sampled[i].params["object_mass_kg"]))  # type: ignore[arg-type]
        assert row.robot_model == sampled[i].params["robot_model"]
        assert row.mjcf_uri == baseline.paths.mjcf(row.episode_id)
        assert 0.0 <= row.physics_stability_score <= 1.0
        assert row.total_energy_j >= 0.0
        assert row.task_success == (row.failure_mode is FailureMode.none)
        assert 3.0 < row.duration_sec <= 4.0 + 1e-9
        assert row.controller_params["controller_kp_scale"] == pytest.approx(
            float(sampled[i].params["controller_kp_scale"])  # type: ignore[arg-type]
        )
        # the stored model.xml is exactly what was hashed, and it compiles
        text = read_bytes(row.mjcf_uri).decode("utf-8")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == row.mjcf_sha256
        assert load_model(text).opt.timestep == pytest.approx(DT)


def test_catalog_rows_are_queryable(baseline: Baseline) -> None:
    masses = sorted(r.object_mass_kg for r in baseline.rows)
    mid = masses[len(masses) // 2]
    low = baseline.catalog.query_episodes([RangeFilter(field="params.object_mass_kg", lte=mid)])
    assert 1 <= len(low) < 10
    assert all(r.object_mass_kg <= mid for r in low)
    assert baseline.catalog.count_episodes(run_id="base") == 10
    assert baseline.catalog.count_episodes(run_id="other") == 0
    assert baseline.catalog.count_episodes(rendered=True) == 0
    first = baseline.rows[0]
    assert baseline.catalog.get_episode(first.episode_id) == first


def test_telemetry_layout_time_and_windows(baseline: Baseline) -> None:
    mj_nsensor = {r.robot_model: None for r in baseline.rows}
    assert mj_nsensor  # at least one robot
    for row in baseline.rows:
        uri = baseline.paths.telemetry_zarr(row.episode_id)
        with open_telemetry(uri) as reader:
            t = reader.time
            assert t.dtype == np.float64
            assert bool((np.diff(t) > 0.0).all())  # strictly monotonic data.time
            assert t[0] == 0.0  # row 0 is the initial state (Pass 2 frame 0 needs it)
            assert bool(np.allclose(np.diff(t), DT, atol=1e-9))
            n = reader.n_steps
            if row.failure_mode is not FailureMode.divergence:
                assert n == 2001  # initial state + 2000 physics steps
            for name in ("qpos", "qvel", "qacc", "ctrl", "act", "actuator_force", "sensordata"):
                arr = reader.read_array(name)
                assert arr.dtype == np.float32 and arr.shape[0] == n
            canon = reader.read_array("canonical")
            assert canon.shape == (n, C_CANON)
            assert reader.read_array("contact_summary").shape == (n, len(CONTACT_SUMMARY_COLUMNS))
            assert reader.read_array("canonical_50hz").shape == (n // 10, C_CANON)
            win = reader.read_window(1.0, 3.0)
            assert win.n_steps == 1000
            assert win.time[0] == pytest.approx(1.0)
            qpos = reader.read_array("qpos")
            assert bool(np.isfinite(qpos).all())
        w = read_window(uri, 0.5, 2.5, ["qpos", "ctrl"])
        assert w.arrays["qpos"].shape[0] == 1000
        # consecutive buffered steps are not all identical (a stored view would be)
        assert len({qpos[i].tobytes() for i in range(0, n)}) > n // 2


def test_ground_truth_json_is_small_deterministic_and_relocatable(baseline: Baseline) -> None:
    row = baseline.rows[0]
    uri = baseline.paths.ground_truth(row.episode_id)
    raw = read_bytes(uri)
    gt = json.loads(raw)
    assert gt["episode_id"] == row.episode_id and gt["run_id"] == "base"
    assert gt["outcome"]["failure_mode"] == row.failure_mode.value
    assert gt["outcome"]["n_steps"] >= 1
    assert gt["outcome"]["n_rows"] == gt["outcome"]["n_steps"] + 1
    assert gt["pass1_layout_version"] == PASS1_LAYOUT_VERSION
    assert gt["controller"]["controller_id"] == row.controller_id
    assert [s["name"] for s in gt["sensor_layout"]] and all(
        {"name", "kind", "adr", "dim"} <= set(s) for s in gt["sensor_layout"]
    )
    assert "applied_params" in gt and "sampled_params" in gt and "stability" in gt
    assert len(raw) < 64 * 1024
    assert "mjcf_uri" not in gt["episode"]


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in cast("Mapping[object, object]", value).items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list | tuple):
        for v in cast("Sequence[object]", value):
            yield from _strings(v)


def test_no_absolute_paths_persisted(baseline: Baseline) -> None:
    """Invariant 14: persisted records hold URIs / ids, never bare filesystem paths."""
    data_dir = baseline.settings.data_dir
    home = str(Path.home())

    def check(text: str, where: str) -> None:
        if text.startswith("file://") or "://" in text:
            return  # a URI is allowed
        assert not text.startswith(("/", "~")), f"absolute path in {where}: {text[:80]}"
        assert str(data_dir) not in text and home not in text, f"path leak in {where}"

    for row in baseline.rows:
        for k, v in row.to_catalog_row().items():
            for s in _strings(v):
                check(s, f"catalog.{k}")
        gt = json.loads(read_bytes(baseline.paths.ground_truth(row.episode_id)))
        for s in _strings(gt):
            check(s, "ground_truth")
    for event_file in (data_dir / "runs" / "base").glob("*"):
        if event_file.suffix == ".json":
            for s in _strings(json.loads(event_file.read_text(encoding="utf-8"))):
                check(s, event_file.name)
        elif event_file.suffix == ".jsonl":
            for line in event_file.read_text(encoding="utf-8").splitlines():
                for s in _strings(json.loads(line)):
                    check(s, event_file.name)


def test_stored_artifacts_are_under_the_lake(baseline: Baseline) -> None:
    lake = baseline.settings.lake_dir
    for row in baseline.rows:
        for uri in (
            baseline.paths.telemetry_zarr(row.episode_id),
            baseline.paths.mjcf(row.episode_id),
            baseline.paths.ground_truth(row.episode_id),
        ):
            assert local_path_from_uri(uri).is_relative_to(lake)
            assert local_path_from_uri(uri).exists()


# ====================================================================== buffers and `.copy()`
def test_step_buffers_copy_every_view() -> None:
    """The loop's buffers must survive in-place mutation of ``mjData`` (invariant 3)."""
    nq, nv, nu, na, ns = 3, 2, 2, 0, 4
    data = SimpleNamespace(
        time=0.0,
        qpos=np.zeros(nq),
        qvel=np.zeros(nv),
        qacc=np.zeros(nv),
        ctrl=np.zeros(nu),
        act=np.zeros(na),
        actuator_force=np.zeros(nu),
        sensordata=np.zeros(ns),
        solver_niter=np.zeros(20, dtype=np.int32),
        nisland=0,
    )
    bufs = StepBuffers(n_rows=5, nq=nq, nv=nv, nu=nu, na=na, nsensordata=ns, nmocap=0)
    for i in range(5):
        data.time = (i + 1) * DT
        for name in ("qpos", "qvel", "qacc", "ctrl", "actuator_force", "sensordata"):
            getattr(data, name)[:] = float(i + 1)  # in-place, exactly what mj_step does
        bufs.store(i, data)
    assert bufs.time.dtype == np.float64
    for name in ("qpos", "qvel", "qacc", "ctrl", "actuator_force", "sensordata"):
        arr = getattr(bufs, name)
        assert arr.dtype == np.float32
        assert arr[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0], name
    assert bufs.mocap_pos is None and bufs.mocap_quat is None


def test_step_buffers_record_mocap_when_present() -> None:
    data = SimpleNamespace(
        time=DT,
        qpos=np.zeros(1),
        qvel=np.zeros(1),
        qacc=np.zeros(1),
        ctrl=np.zeros(1),
        act=np.zeros(0),
        actuator_force=np.zeros(1),
        sensordata=np.zeros(1),
        solver_niter=np.zeros(20, dtype=np.int32),
        nisland=0,
        mocap_pos=np.zeros((2, 3)),
        mocap_quat=np.zeros((2, 4)),
    )
    bufs = StepBuffers(n_rows=3, nq=1, nv=1, nu=1, na=0, nsensordata=1, nmocap=2)
    for i in range(3):
        data.time = (i + 1) * DT
        data.mocap_pos[:] = i
        data.mocap_quat[:] = i + 10
        bufs.store(i, data)
    assert bufs.mocap_pos is not None and bufs.mocap_quat is not None
    assert bufs.mocap_pos[:, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert bufs.mocap_quat[:, 1, 3].tolist() == [10.0, 11.0, 12.0]


# =========================================================================== divergence
class Sabotage:
    """Test double for a controller that blows the simulation up at a given step."""

    def __init__(self, inner: Controller, at_step: int, mode: str) -> None:
        self._inner = inner
        self._at = at_step
        self._mode = mode
        self._n = 0

    @property
    def controller_id(self) -> str:
        return self._inner.controller_id

    @property
    def duration_sec(self) -> float:
        return self._inner.duration_sec

    @property
    def phase(self) -> str:
        return self._inner.phase

    @property
    def done(self) -> bool:
        return self._inner.done

    def reset(self, model: Any, data: Any, rng: np.random.Generator) -> None:
        self._inner.reset(model, data, rng)

    def control(self, model: Any, data: Any) -> None:
        self._inner.control(model, data)
        self._n += 1
        if self._n == self._at:
            if self._mode == "nan_qvel":
                data.qvel[:] = np.nan  # MuJoCo resets the state on its next step
            elif self._mode == "huge_qvel":
                data.qvel[:] = 1e12  # finite but absurd: also caught by the engine check
            else:
                raise AssertionError(self._mode)

    def outcome(self) -> Any:
        return self._inner.outcome()

    def controller_params(self) -> Any:
        return self._inner.controller_params()


def _sabotage_factory(at_step: int, mode: str) -> Factory:
    def factory(robot_model: str, task_type: str, params: Mapping[str, object]) -> Controller:
        return Sabotage(make_controller(robot_model, task_type, params), at_step, mode)

    return factory


@pytest.mark.parametrize("mode", ["nan_qvel", "huge_qvel"])
def test_divergence_is_recorded_as_failure_mode(tmp_path: Path, short_dr: Path, mode: str) -> None:
    settings = _settings(tmp_path / "data")
    cfg = _config(short_dr, n_episodes=2, robot_models=("franka_panda",), shard_size=1)
    summary = run_pass1(
        cfg, run_id="div", settings=settings, controller_factory=_sabotage_factory(300, mode)
    )
    assert summary.failures_by_mode == {"divergence": 2}
    paths = LakePaths.from_settings(settings)
    for row in Catalog(paths).query_episodes():
        assert row.failure_mode is FailureMode.divergence
        assert row.task_success is False
        assert row.physics_stability_score == 0.0
        assert 0.0 < row.duration_sec < 4.0
        with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
            t = reader.time
            assert bool((np.diff(t) > 0.0).all())  # time stays strictly monotonic
            assert 296 <= reader.n_steps <= 301  # partial episode: T = initial row + steps taken
            assert t[0] == 0.0
            assert reader.read_array("canonical").shape[0] == reader.n_steps
        gt = json.loads(read_bytes(paths.ground_truth(row.episode_id)))
        assert gt["outcome"]["diverged"] is True
        assert gt["outcome"]["divergence_reason"] in {"engine_reset", "nan", "penetration"}


def test_penetration_beyond_threshold_is_divergence(tmp_path: Path, short_dr: Path) -> None:
    """``controllers.diverged`` fires on penetration > 0.1 m even with finite state."""
    settings = _settings(tmp_path / "data")
    cfg = _config(short_dr, n_episodes=1, robot_models=("franka_panda",), shard_size=1)
    cfg = cfg.model_copy(update={"max_penetration_m": 1e-6})  # any resting contact is "too deep"
    run_pass1(cfg, run_id="pen", settings=settings)
    (row,) = Catalog(LakePaths.from_settings(settings)).query_episodes()
    assert row.failure_mode is FailureMode.divergence
    gt = json.loads(read_bytes(LakePaths.from_settings(settings).ground_truth(row.episode_id)))
    assert gt["outcome"]["divergence_reason"] == "penetration"


# ========================================================== initial state row (Pass 2 frame 0)
def test_every_episode_starts_at_time_zero_and_plans_frames(baseline: Baseline) -> None:
    """Regression: row 0 = initial state, so Pass 2 can place frame 0 (|ts - k/fps| <= dt/2)."""
    assert len(baseline.rows) >= 10
    assert {r.robot_model for r in baseline.rows} == {"franka_panda", "ur5e_2f85"}
    assert {r.task_type for r in baseline.rows} == set(TASKS)
    for row in baseline.rows:
        with open_telemetry(baseline.paths.telemetry_zarr(row.episode_id)) as reader:
            time = np.asarray(reader.time)
        assert time.dtype == np.float64 and time[0] == 0.0
        assert bool((np.diff(time) > 0.0).all())
        plan = plan_frames(time, 30.0, DT)
        assert plan.n_frames >= 100 and plan.n_dropped == 0
        assert plan.max_abs_error_sec <= 0.001
        assert bool(np.isin(plan.timestamps_sec, time).all())
        k = np.arange(plan.n_frames) / 30.0
        assert float(np.max(np.abs(plan.timestamps_sec - k))) <= 0.001


def test_row_zero_is_the_home_keyframe_and_arrays_are_aligned(baseline: Baseline) -> None:
    for row in baseline.rows:
        model = load_model(read_bytes(row.mjcf_uri).decode("utf-8"))
        key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, "home"))
        assert key >= 0
        with open_telemetry(baseline.paths.telemetry_zarr(row.episode_id)) as reader:
            n = reader.n_steps
            qpos = reader.read_array("qpos")
            qvel = reader.read_array("qvel")
            assert np.allclose(qpos[0], np.asarray(model.key_qpos[key]), atol=1e-6)
            assert not qvel[0].any()  # at rest
            assert reader.time[0] == 0.0
            names = ["qpos", "qvel", "qacc", "ctrl", "act", "actuator_force", "sensordata"]
            names += ["canonical", "contact_summary"]
            for name in names:
                assert reader.read_array(name).shape[0] == n, name
            assert reader.read_array("canonical_50hz").shape[0] == n // 10
            assert bool(np.isfinite(reader.read_array("canonical")).all())
            assert bool(np.isfinite(reader.read_array("contact_summary")).all())


def test_divergence_on_the_first_step_leaves_a_valid_partial_episode(
    tmp_path: Path, short_dr: Path
) -> None:
    settings = _settings(tmp_path / "data")
    cfg = _config(short_dr, n_episodes=1, robot_models=("franka_panda",), shard_size=1)
    summary = run_pass1(
        cfg, run_id="div1", settings=settings, controller_factory=_sabotage_factory(1, "nan_qvel")
    )
    assert summary.failures_by_mode == {"divergence": 1}
    paths = LakePaths.from_settings(settings)
    (row,) = Catalog(paths).query_episodes()
    assert row.failure_mode is FailureMode.divergence and row.physics_stability_score == 0.0
    with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
        assert reader.n_steps >= 1
        assert reader.time[0] == 0.0 and bool((np.diff(reader.time) > 0.0).all())
        assert reader.read_array("canonical").shape[0] == reader.n_steps
        assert reader.read_array("contact_summary").shape[0] == reader.n_steps
    assert row.duration_sec >= 0.0


def test_old_layout_commit_marker_is_resimulated_not_recovered(
    tmp_path: Path, short_dr: Path
) -> None:
    """Episodes written before the initial-state row existed must never be mixed in on resume."""
    cfg = _config(short_dr, n_episodes=4, run_seed=5)
    assert cfg.identity()["pass1_layout_version"] == PASS1_LAYOUT_VERSION
    settings = _settings(tmp_path / "data")
    create_run(settings.runs_dir, "pass1", cfg.identity(), run_id="old").close()
    (spec0, *_rest) = plan_shards(cfg, "old", settings)
    assert run_shard(spec0, controller_factory=Counting()).status == "ok"
    paths = LakePaths.from_settings(settings)
    assert Catalog(paths).count_episodes() == 0

    # control: intact markers are recovered
    from robosearch.sim._pass1.episode import load_committed

    assert all(load_committed(j, paths, run_id="old") is not None for j in spec0.jobs)

    # downgrade shard 0's markers to the previous layout (no version / version - 1)
    for n, job in enumerate(spec0.jobs):
        gt_path = local_path_from_uri(paths.ground_truth(job.episode_id))
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        if n == 0:
            del gt["pass1_layout_version"]
        else:
            gt["pass1_layout_version"] = PASS1_LAYOUT_VERSION - 1
        gt_path.write_text(json.dumps(gt), encoding="utf-8")
    assert all(load_committed(j, paths, run_id="old") is None for j in spec0.jobs)

    counter = Counting()
    summary = run_pass1(cfg, run_id="old", settings=settings, controller_factory=counter)
    assert counter.calls == 4 and summary.episodes_recovered == 0
    for row in Catalog(paths).query_episodes():
        with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
            assert reader.time[0] == 0.0


def test_layout_version_is_part_of_the_run_identity(short_dr: Path) -> None:
    assert _config(short_dr).identity()["pass1_layout_version"] == PASS1_LAYOUT_VERSION >= 2


def test_no_temp_files_are_left_behind(baseline: Baseline) -> None:
    leftovers = [
        p.name
        for p in baseline.settings.data_dir.rglob("*")
        if p.suffix in {".tmp", ".part"} or ".tmp" in p.name or p.name.startswith(".tmp")
    ]
    assert leftovers == []


# ============================================================================ stability unit
def _arrays(t: int) -> dict[str, Any]:
    return {
        "qpos": np.zeros((t, 3), dtype=np.float32),
        "qvel": np.zeros((t, 3), dtype=np.float32),
        "contact_summary": np.zeros((t, len(CONTACT_SUMMARY_COLUMNS)), dtype=np.float32),
        "solver_niter": np.full(t, 5, dtype=np.int32),
        "solver_iteration_limit": 100,
        "engine_reset": False,
        "diverged": False,
    }


def test_stability_clean_episode_scores_one() -> None:
    from robosearch.sim._pass1.stability import stability_breakdown

    assert stability_breakdown(**_arrays(100)).score == 1.0


def test_stability_penalties_are_monotone_and_bounded() -> None:
    from robosearch.sim._pass1.stability import stability_breakdown

    base = _arrays(100)
    shallow = _arrays(100)
    shallow["contact_summary"][:, 5] = 0.02
    deep = _arrays(100)
    deep["contact_summary"][:, 5] = 0.09
    scores = [stability_breakdown(**a).score for a in (base, shallow, deep)]
    assert scores[0] > scores[1] > scores[2] >= 0.0

    saturated = _arrays(100)
    saturated["solver_niter"][:20] = 100
    assert stability_breakdown(**saturated).score == pytest.approx(0.7)
    collide = _arrays(100)
    collide["contact_summary"][:30, 7] = 1.0
    assert stability_breakdown(**collide).score == pytest.approx(0.7)


def test_stability_nan_and_divergence() -> None:
    from robosearch.sim._pass1.stability import stability_breakdown

    nan = _arrays(50)
    nan["qvel"][10, 0] = np.nan
    assert stability_breakdown(**nan).score == 0.0
    assert stability_breakdown(**nan).nonfinite_steps == 1
    reset = _arrays(50)
    reset["engine_reset"] = True
    assert stability_breakdown(**reset).score == 0.0
    diverged = _arrays(50)
    diverged["diverged"] = True
    assert stability_breakdown(**diverged).score == 0.0


def test_total_energy_integrates_power() -> None:
    from robosearch.sim._pass1.stability import total_energy_j

    canonical = np.zeros((1000, C_CANON), dtype=np.float32)
    canonical[:, 14] = 3.0  # W
    assert total_energy_j(canonical, DT) == pytest.approx(3.0 * 1000 * DT)
    canonical[5, 14] = np.nan
    assert total_energy_j(canonical, DT) == pytest.approx(3.0 * 999 * DT)


# ================================================================ reproducibility + processes
def test_same_episode_twice_in_one_process_matches_qpos(tmp_path: Path, short_dr: Path) -> None:
    cfg = _config(short_dr, n_episodes=1, robot_models=("franka_panda",))
    settings = _settings(tmp_path / "data")
    paths = LakePaths.from_settings(settings)
    s = sample(cfg.sampler_spec(), 1, cfg.run_seed)[0]
    job = EpisodeJob(
        index=0,
        episode_id=episode_id_for(cfg.run_seed, 0, cfg.episode_epoch_ms),
        seed=s.episode_seed,
        params=dict(s.params),
    )
    first = run_episode(job, cfg, paths, run_id="r1")
    q1 = _qpos(paths, job.episode_id)
    second = run_episode(job, cfg, paths, run_id="r1")
    q2 = _qpos(paths, job.episode_id)
    assert q1.shape == q2.shape
    assert float(np.max(np.abs(q1 - q2))) <= 1e-6
    assert first.record == second.record


def test_cross_process_run_matches_inline_run(tmp_path: Path, short_dr: Path) -> None:
    """Spawned ``ProcessPoolExecutor`` workers reproduce the inline run: same ids, catalog, qpos."""
    cfg_inline = _config(short_dr, n_episodes=4)
    inline = _settings(tmp_path / "inline")
    run_pass1(cfg_inline, run_id="x", settings=inline)

    cfg_pool = _config(short_dr, n_episodes=4, workers=2)
    pool = _settings(tmp_path / "pool")
    summary = run_pass1(cfg_pool, run_id="x", settings=pool)
    assert summary.workers == 2 and summary.episodes_done == 4

    pi, pp = LakePaths.from_settings(inline), LakePaths.from_settings(pool)
    ri = _normalized_rows(Catalog(pi), pi.root)
    rp = _normalized_rows(Catalog(pp), pp.root)
    assert ri == rp
    for row in ri:
        a, b = _qpos(pi, row["episode_id"]), _qpos(pp, row["episode_id"])
        assert a.shape == b.shape
        assert float(np.max(np.abs(a - b))) <= 1e-6


# ================================================================================== resume
@pytest.fixture(scope="module")
def reference6(tmp_path_factory: pytest.TempPathFactory, short_dr: Path) -> tuple[Settings, str]:
    settings = _settings(tmp_path_factory.mktemp("ref6") / "data")
    cfg = _config(short_dr, n_episodes=6, run_seed=21)
    run_pass1(cfg, run_id="resume", settings=settings)
    return settings, LakePaths.from_settings(settings).root


def test_resume_after_interruption_skips_finished_shards(
    tmp_path: Path, short_dr: Path, reference6: tuple[Settings, str]
) -> None:
    cfg = _config(short_dr, n_episodes=6, run_seed=21)
    settings = _settings(tmp_path / "data")

    def interrupt(p: Pass1Progress) -> None:
        if p.shards_done >= 1:
            raise _Boom("simulated crash after the first shard")

    first = Counting()
    with pytest.raises(_Boom):
        run_pass1(
            cfg,
            run_id="resume",
            settings=settings,
            progress=interrupt,
            controller_factory=first,
        )
    assert first.calls == 2  # exactly one shard (2 episodes) was simulated before the crash

    second = Counting()
    summary = run_pass1(cfg, run_id="resume", settings=settings, controller_factory=second)
    assert second.calls == 4  # the completed shard is NOT redone
    assert summary.episodes_done == 6 and summary.shards_done == 3
    assert summary.episodes_run == 4

    ref_settings, ref_root = reference6
    paths = LakePaths.from_settings(settings)
    got = _normalized_rows(Catalog(paths), paths.root)
    want = _normalized_rows(Catalog(LakePaths.from_settings(ref_settings)), ref_root)
    assert len(got) == 6 and got == want
    ref_paths = LakePaths.from_settings(ref_settings)
    for row in got:
        eid = row["episode_id"]
        assert np.array_equal(_qpos(paths, eid), _qpos(ref_paths, eid))


def test_files_without_catalog_row_are_recovered_not_resimulated(
    tmp_path: Path, short_dr: Path, reference6: tuple[Settings, str]
) -> None:
    """Crash state: a worker finished shard 0 (files on disk) but the parent never appended it."""
    cfg = _config(short_dr, n_episodes=6, run_seed=21)
    settings = _settings(tmp_path / "data")
    create_run(settings.runs_dir, "pass1", cfg.identity(), run_id="resume").close()
    (spec0, *_rest) = plan_shards(cfg, "resume", settings)
    probe = Counting()
    result = run_shard(spec0, controller_factory=probe)
    assert result.status == "ok" and probe.calls == 2
    paths = LakePaths.from_settings(settings)
    assert Catalog(paths).count_episodes() == 0  # nothing appended, shard not marked done

    again = Counting()
    summary = run_pass1(cfg, run_id="resume", settings=settings, controller_factory=again)
    assert again.calls == 4  # shard 0's episodes were recovered from ground_truth.json
    assert summary.episodes_recovered == 2 and summary.episodes_run == 4
    assert summary.episodes_done == 6

    ref_settings, ref_root = reference6
    got = _normalized_rows(Catalog(paths), paths.root)
    want = _normalized_rows(Catalog(LakePaths.from_settings(ref_settings)), ref_root)
    assert got == want


def test_rerunning_a_finished_run_does_no_work_and_changes_no_bytes(
    tmp_path: Path, short_dr: Path
) -> None:
    cfg = _config(short_dr, n_episodes=2, shard_size=1)
    settings = _settings(tmp_path / "data")
    first = run_pass1(cfg, run_id="idem", settings=settings)
    before = _file_digests(settings.data_dir)
    counter = Counting()
    second = run_pass1(cfg, run_id="idem", settings=settings, controller_factory=counter)
    assert counter.calls == 0
    assert second.episodes_run == 0 and second.episodes_done == 2
    assert second.failures_by_mode == first.failures_by_mode
    assert _file_digests(settings.data_dir) == before


def test_latest_run_id_resumes_the_newest_run(tmp_path: Path, short_dr: Path) -> None:
    cfg = _config(short_dr, n_episodes=2, shard_size=1)
    settings = _settings(tmp_path / "data")
    run_pass1(cfg, run_id="first", settings=settings)
    again = run_pass1(cfg, run_id="latest", settings=settings, controller_factory=Counting())
    assert again.run_id == "first" and again.episodes_run == 0


def test_resuming_with_a_different_config_is_refused(tmp_path: Path, short_dr: Path) -> None:
    settings = _settings(tmp_path / "data")
    run_pass1(_config(short_dr, n_episodes=2, shard_size=1), run_id="cfg", settings=settings)
    with pytest.raises(ConfigMismatchError):
        run_pass1(
            _config(short_dr, n_episodes=2, shard_size=1, run_seed=99),
            run_id="cfg",
            settings=settings,
        )


def test_failed_shard_is_reported_and_other_shards_complete(tmp_path: Path, short_dr: Path) -> None:
    cfg = _config(short_dr, n_episodes=4, shard_size=1)
    victim = float(sample(cfg.sampler_spec(), 4, cfg.run_seed)[2].params["object_mass_kg"])  # type: ignore[arg-type]
    settings = _settings(tmp_path / "data")
    counter = Counting(fail_for_mass={victim})
    summary = run_pass1(cfg, run_id="fail", settings=settings, controller_factory=counter)
    assert summary.shards_done == 3 and len(summary.failed_shards) == 1
    assert summary.episodes_done == 3
    assert Catalog(LakePaths.from_settings(settings)).count_episodes() == 3
    manifest = open_run(settings.runs_dir / "fail")
    try:
        err = manifest.last_error(summary.failed_shards[0])
    finally:
        manifest.close()
    assert err is not None and "injected controller failure" in err
    # a retry (the fault is gone) completes the run
    retry = run_pass1(cfg, run_id="fail", settings=settings, controller_factory=Counting())
    assert retry.episodes_done == 4 and retry.failed_shards == []


# ============================================================================== hygiene
def test_no_global_random_state_and_environment_untouched(tmp_path: Path, short_dr: Path) -> None:
    repo_data = REPO_ROOT / "data"
    repo_before = sorted(p.name for p in repo_data.iterdir()) if repo_data.exists() else None
    cache = Path.home() / ".cache" / "robosearch"
    cache_before = sorted(p.name for p in cache.iterdir()) if cache.exists() else None
    env_before = dict(os.environ)
    np_state = np.random.get_state()  # noqa: NPY002
    py_state = random.getstate()

    cfg = _config(short_dr, n_episodes=2, shard_size=1, robot_models=("franka_panda",))
    run_pass1(cfg, run_id="hyg", settings=_settings(tmp_path / "data"))

    after = np.random.get_state()  # noqa: NPY002
    assert after[0] == np_state[0] and bool(np.array_equal(after[1], np_state[1]))
    assert after[2:] == np_state[2:]
    assert random.getstate() == py_state
    assert dict(os.environ) == env_before
    assert (sorted(p.name for p in repo_data.iterdir()) if repo_data.exists() else None) == (
        repo_before
    )
    assert (sorted(p.name for p in cache.iterdir()) if cache.exists() else None) == cache_before
