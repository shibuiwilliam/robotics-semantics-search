"""MJX Pass 1 backend on CPU JAX (ADR-0018, task P5-B1). Nothing here says anything about CUDA.

Marker ``mjx`` (excluded by default): minutes of runtime, run under the heavy-job lock::

    uv run --no-sync python scripts/heavy_lock.py -- \\
        uv run --no-sync pytest tests/sim_smoke/test_pass1_mjx.py -m mjx -q

Skipped as a whole without the ``mjx`` extra.

Comparison with CPU MuJoCo is statistical, never bit-wise. The ADR-0018 tolerances are asserted
at four fixed states chosen by a rule: home (no contact), approach, the first loaded grasp and
200 steps later. **The contact tolerances do not hold at every state**: CPU MuJoCo and MJX use
different collision code and build different contact manifolds for some poses (different contact
counts, positions and depths). ``test_sweep_*`` measures this over a whole rollout: the numbers
are printed by the passing test (``-rP``) and the violated tolerances are a strict ``xfail``,
never loosened.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas.errors import UnsupportedPhysicsError
from robosearch.schemas.physics import (
    MJX_EPISODE_EPOCH_OFFSET_MS,
    PhysicsBackend,
    PhysicsProvenance,
)
from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim._collision import CLS_FINGER, CLS_TARGET, unexpected_contact_force
from robosearch.sim._pass1 import episode as episode_mod
from robosearch.sim.base import (
    CONSUMED_VIEW_FIELDS,
    ENGINE_INPUT_FIELDS,
    EpisodeEngine,
    PhysicsEngine,
)
from robosearch.sim.controllers import Controller, load_controller_config, make_controller
from robosearch.sim.controllers.outcomes import HoldGoal, OutcomeMonitor
from robosearch.sim.mjcf_builder import BuiltScene, SceneParams, build_scene, load_model
from robosearch.sim.pass1_mjx import HOST_COMPUTED, MjxEngine
from robosearch.sim.pass1_physics import (
    Pass1Config,
    PhysicsBackendConflictError,
    episode_jobs,
    load_pass1_config,
    run_pass1,
)
from robosearch.sim.robot_descriptor import load_robot_descriptor
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry
from tests.sim_smoke.test_pass1_contract import assert_pass1_episode_contract

if importlib.util.find_spec("jax") is None or importlib.util.find_spec("mujoco.mjx") is None:
    pytest.skip("the mjx extra is not installed", allow_module_level=True)

mj: Any = import_mujoco()

pytestmark = [pytest.mark.mjx, pytest.mark.sim, pytest.mark.timeout(900)]

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "sim" / "pass1" / "mjx_franka_box.yaml"
DR_PATH = REPO_ROOT / "configs" / "sim" / "dr" / "mjx_franka_box.yaml"
MAX_STEPS = 200
RERUN_ATOL = 1e-6
# ADR-0018 comparison tolerances (fixed states)
KINEMATICS_ATOL = 1e-5
EFC_VEL_ATOL = 1e-5
NORMAL_FORCE_RTOL = 1e-3
FORCE_AND_SENSOR_ATOL = 1e-2
FREE_MOTION_QPOS_ATOL = 1e-4

DESC = load_robot_descriptor("franka_panda")
KINEMATIC_FIELDS = ("xpos", "xipos", "site_xpos", "site_xmat", "cvel", "cdof", "subtree_com")
CONTACT_SENSORS = ("accelerometer", "force", "torque", "touch")
"""Sensor kinds that depend on the contact solution (the others follow the state alone)."""
_SENTINEL_INT = -12345


def _settings(data_dir: Path) -> Settings:
    return Settings(_env_file=None, data_dir=data_dir)  # pyright: ignore[reportCallIssue]


def _digests(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _config(**update: Any) -> Pass1Config:
    """The shipped MJX config, capped to ``MAX_STEPS`` physics steps."""
    shipped = load_pass1_config(CONFIG_PATH).model_dump()
    return Pass1Config.model_validate({**shipped, "max_steps": MAX_STEPS, **update})


def _reference_config(**update: Any) -> Pass1Config:
    return _config(physics_backend="mujoco", **update)


# ------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module", autouse=True)
def _cpu_jax(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """CPU JAX, from a scratch cwd: MuJoCo appends its warnings (the bad-state tests raise some)
    to ``MUJOCO_LOG.TXT`` in the current directory."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("JAX_PLATFORMS", os.environ.get("JAX_PLATFORMS") or "cpu")
        patch.chdir(tmp_path_factory.mktemp("cwd"))
        yield


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return _settings(tmp_path_factory.mktemp("mjx") / "data")


@pytest.fixture(scope="module")
def engine(settings: Settings) -> MjxEngine:
    return MjxEngine(jax_cache_dir=settings.jax_cache_dir)


@dataclass
class Corpus:
    config: Pass1Config
    paths: LakePaths
    reference_files: dict[str, str]  # the reference episodes' files before the MJX run
    reference_ids: list[str]


@pytest.fixture(scope="module")
def corpus(settings: Settings) -> Corpus:
    """One lake holding 2 reference episodes and, written after them, 2 MJX episodes."""
    reference = _reference_config()
    first = run_pass1(reference, run_id="cpu", settings=settings)
    assert first.failed_shards == []
    episodes = settings.data_dir / "lake" / "episodes"
    before = _digests(episodes)
    config = _config()
    summary = run_pass1(config, run_id="mjx", settings=settings)
    assert summary.failed_shards == [], summary
    assert summary.episodes_done == 2 and summary.episodes_run == 2 and summary.workers == 0
    return Corpus(
        config,
        LakePaths.from_settings(settings),
        before,
        [j.episode_id for j in episode_jobs(reference)],
    )


@dataclass
class Scene:
    built: BuiltScene
    model: Any
    key: int
    states: dict[str, Any]  # name -> MjData copied from a CPU controller rollout


def _cpu_rollout(
    object_mass_kg: float, n_steps: int, on_step: Callable[[int, Any], None]
) -> tuple[BuiltScene, Any, int]:
    built = build_scene(
        "franka_panda", SceneParams(object_shape="box", object_mass_kg=object_mass_kg)
    )
    model = load_model(built)
    key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, DESC.home_keyframe))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, key)
    mj.mj_forward(model, data)
    controller = make_controller(
        "franka_panda",
        "pick_and_place",
        {"target_object": "box", "duration_sec": 8.0, "approach_speed_mps": 0.4},
    )
    controller.reset(model, data, np.random.default_rng(0))
    for i in range(n_steps):
        controller.control(model, data)
        mj.mj_step(model, data)
        on_step(i, data)
    return built, model, key


@pytest.fixture(scope="module")
def scene() -> Scene:
    states: dict[str, Any] = {}
    grasp_step: list[int] = []

    def keep(i: int, data: Any) -> None:
        loaded = float(np.min(data.sensordata[12:14])) > 1.0  # both finger touch sensors
        if i == 200:
            states["approach"] = copy.copy(data)
        if loaded and not grasp_step:
            grasp_step.append(i)
            states["grasp"] = copy.copy(data)
        if grasp_step and i == grasp_step[0] + 200:
            states["held"] = copy.copy(data)

    built, model, key = _cpu_rollout(0.2, 1800, keep)
    home = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, home, key)
    mj.mj_forward(model, home)
    states["home"] = home
    assert set(states) == {"home", "approach", "grasp", "held"}
    assert built.sensor_slice("touch_left") == slice(12, 13)
    return Scene(built, model, key, states)


@pytest.fixture(scope="module")
def mjx_episode(engine: MjxEngine, scene: Scene) -> Iterator[Any]:
    with engine.open_episode(scene.model) as episode:
        assert isinstance(episode, EpisodeEngine)
        yield episode


# ----------------------------------------------------------------------- run_pass1, contract
def test_two_mjx_episodes_satisfy_the_contract(corpus: Corpus, engine: MjxEngine) -> None:
    assert isinstance(engine, PhysicsEngine)
    provenance = engine.provenance()
    assert provenance.backend is PhysicsBackend.mjx
    assert provenance.device == "cpu" and provenance.precision == "float32"
    assert provenance.host_computed == HOST_COMPUTED
    assert provenance.engine_version.startswith("mujoco-mjx ")
    rows = Catalog(corpus.paths).query_episodes(run_id="mjx")
    assert [r.episode_id for r in rows] == [j.episode_id for j in episode_jobs(corpus.config)]
    for row in rows:
        assert_pass1_episode_contract(
            corpus.paths, row, run_id="mjx", n_steps=MAX_STEPS, provenance=provenance
        )
        truth = json.loads(read_bytes(corpus.paths.ground_truth(row.episode_id)))
        assert PhysicsProvenance.model_validate(truth["physics_backend"]) == provenance
        assert truth["outcome"]["divergence_reason"] is None
        with open_telemetry(corpus.paths.telemetry_zarr(row.episode_id)) as reader:
            ranges = reader.read_array("sensordata")[:, 54]
        assert bool((ranges > 0.01).all())  # MJX itself would store 0.0 here


def test_the_mjx_run_left_the_reference_episodes_untouched(
    corpus: Corpus, settings: Settings
) -> None:
    episodes = settings.data_dir / "lake" / "episodes"
    after = _digests(episodes)
    assert {k: after[k] for k in corpus.reference_files} == corpus.reference_files
    mjx_ids = {j.episode_id for j in episode_jobs(corpus.config)}
    assert not mjx_ids & set(corpus.reference_ids)
    rows = Catalog(corpus.paths).query_episodes()
    assert sorted(r.run_id for r in rows) == ["cpu", "cpu", "mjx", "mjx"]


def test_mjx_run_refuses_to_overwrite_a_reference_episode(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "data")
    config = _config()
    colliding = _reference_config(
        n_episodes=1,
        max_steps=20,
        episode_epoch_ms=config.episode_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS,
    )
    run_pass1(colliding, run_id="cpu", settings=settings)
    before = _digests(settings.data_dir)
    with pytest.raises(PhysicsBackendConflictError):
        run_pass1(config, run_id="mjx", settings=settings)
    assert _digests(settings.data_dir) == before


def test_row_zero_and_the_clock_agree_with_the_reference(corpus: Corpus) -> None:
    jobs = episode_jobs(corpus.config)
    for job, reference_id in zip(jobs, corpus.reference_ids, strict=True):
        model = episode_mod.compile_job_scene(job, corpus.config).model
        data = mj.MjData(model)
        key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, DESC.home_keyframe))
        mj.mj_resetDataKeyframe(model, data, key)
        mj.mj_forward(model, data)
        with open_telemetry(corpus.paths.telemetry_zarr(job.episode_id)) as mjx_reader:
            sensors = mjx_reader.read_array("sensordata")
            force = mjx_reader.read_array("actuator_force")
            qpos = mjx_reader.read_array("qpos")
            time = mjx_reader.time
        with open_telemetry(corpus.paths.telemetry_zarr(reference_id)) as cpu_reader:
            cpu_time = cpu_reader.time
            cpu_qpos = cpu_reader.read_array("qpos")
        assert np.array_equal(time, cpu_time)  # the same float64 accumulation, bit for bit
        assert np.allclose(qpos[0], data.qpos, rtol=0.0, atol=1e-6)
        assert np.allclose(sensors[0], data.sensordata, rtol=0.0, atol=FORCE_AND_SENSOR_ATOL)
        assert np.allclose(force[0], data.actuator_force, rtol=0.0, atol=FORCE_AND_SENSOR_ATOL)
        diff = np.abs(qpos.astype(np.float64) - cpu_qpos)
        print(
            f"[trajectory, not asserted] episode {job.index}: max |qpos mjx - cpu| over "
            f"{MAX_STEPS} closed-loop steps = {diff.max():.3g}"
        )


# ------------------------------------------------------------------------------ reproducibility
def _stored(paths: LakePaths, episode_id: str, name: str) -> Any:
    with open_telemetry(paths.telemetry_zarr(episode_id)) as reader:
        return reader.read_array(name)


def _report_rerun(label: str, corpus: Corpus, paths: LakePaths) -> None:
    job = episode_jobs(corpus.config)[0]
    worst: dict[str, float] = {}
    for name in ("qpos", "qvel", "sensordata", "canonical"):
        first = _stored(corpus.paths, job.episode_id, name).astype(np.float64)
        again = _stored(paths, job.episode_id, name).astype(np.float64)
        assert first.shape == again.shape
        worst[name] = float(np.max(np.abs(first - again)))
    print(f"[rerun {label}] max |difference|: {worst}")
    assert worst["qpos"] <= RERUN_ATOL, worst


def test_rerun_in_the_same_process_reproduces_qpos(corpus: Corpus, tmp_path: Path) -> None:
    settings = _settings(tmp_path / "data")
    summary = run_pass1(_config(n_episodes=1), run_id="again", settings=settings)
    assert summary.episodes_run == 1
    _report_rerun("same process", corpus, LakePaths.from_settings(settings))


def test_rerun_in_a_fresh_process_reproduces_qpos(
    corpus: Corpus, settings: Settings, tmp_path: Path
) -> None:
    """A new interpreter, loading the kernels from the persistent XLA cache of the first run."""
    cache = settings.jax_cache_dir
    cached = [p for p in cache.rglob("*") if p.is_file()]
    assert cached, "the persistent XLA cache was not written under the data directory"
    script = f"""
from pathlib import Path
from robosearch.settings import Settings
from robosearch.sim.pass1_physics import Pass1Config, load_pass1_config, run_pass1
shipped = load_pass1_config(Path({str(CONFIG_PATH)!r})).model_dump()
config = Pass1Config.model_validate({{**shipped, "max_steps": {MAX_STEPS}, "n_episodes": 1}})
settings = Settings(_env_file=None, data_dir=Path({str(tmp_path / "data")!r}))
summary = run_pass1(config, run_id="process", settings=settings)
assert summary.episodes_run == 1 and not summary.failed_shards, summary
"""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_COMPILATION_CACHE_DIR": str(cache)}
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    _report_rerun(
        "fresh process, cached kernels",
        corpus,
        LakePaths.from_settings(_settings(tmp_path / "data")),
    )


# ------------------------------------------------------------------------------ the host view
def _mjx_expectation(episode: Any) -> dict[str, Any]:
    """What the view must show, computed here from the raw ``mjx.Data`` (not by the writer)."""
    data = episode.state
    impl = data._impl
    dist = np.asarray(impl.contact.dist)
    active = np.flatnonzero(dist <= 0.0)
    jacobian = np.asarray(impl.efc_J, dtype=np.float64)
    first_contact_row = int(impl.ne) + int(impl.nf) + int(impl.nl)
    rows = [r for r in range(first_contact_row) if np.any(jacobian[r] != 0.0)]
    address = np.asarray(impl.contact.efc_address)
    dims = np.asarray(impl.contact.dim)
    for c in sorted(active.tolist(), key=lambda c: int(address[c])):
        rows.extend(range(int(address[c]), int(address[c]) + int(dims[c])))
    return {
        "data": data,
        "impl": impl,
        "active": active,
        "rows": np.asarray(rows, dtype=np.intp),
        "jacobian": jacobian,
        "force": np.asarray(impl.efc_force, dtype=np.float64),
        "address": address,
        "dims": dims,
    }


def _poison(view: Any, *, keep_inputs: bool) -> None:
    """Fill every consumed field of the view with NaN / a sentinel."""
    for name in CONSUMED_VIEW_FIELDS:
        if keep_inputs and name in ENGINE_INPUT_FIELDS:
            continue
        if name.startswith("contact."):
            array = getattr(view.contact, name.split(".", 1)[1])
        elif name in ("time", "ncon", "nisland"):
            continue
        elif name == "warning":
            for i in range(int(mj.mjtWarning.mjNWARNING)):
                view.warning[i].number = 7
            continue
        else:
            array = getattr(view, name)
        array[...] = np.nan if array.dtype.kind == "f" else _SENTINEL_INT
    view.time = float("nan")
    view.nisland = 3


def _cpu_forward(model: Any, qpos: Any, qvel: Any, ctrl: Any, xfrc: Any) -> Any:
    ref = mj.MjData(model)
    ref.qpos[:] = qpos
    ref.qvel[:] = qvel
    ref.ctrl[:] = ctrl
    ref.xfrc_applied[:] = xfrc
    mj.mj_forward(model, ref)
    return ref


def _check_view(scene: Scene, view: Any, expect: Mapping[str, Any], start: Any) -> None:
    """Every :data:`CONSUMED_VIEW_FIELDS` entry holds the engine's result or its host rule.

    ``start`` is ``(time, qpos, qvel)`` the view must correspond to: the expected clock, and the
    state at which the derived quantities were evaluated.
    """
    data, impl, active, rows = (expect[k] for k in ("data", "impl", "active", "rows"))
    time_sec, qpos_before, qvel_before = start
    ncon = active.size
    ref = _cpu_forward(scene.model, qpos_before, qvel_before, view.ctrl, view.xfrc_applied)
    ray = scene.built.sensor_slice("wrist_range")

    def engine(name: str) -> None:
        got = np.asarray(getattr(view, name), dtype=np.float64)
        want = np.asarray(getattr(data, name), dtype=np.float64).reshape(got.shape)
        assert np.array_equal(got, want), name

    def contact(name: str, columns: tuple[int, ...] | None = None) -> None:
        got = np.asarray(getattr(view.contact, name))
        want = np.asarray(getattr(impl.contact, name))[active].reshape(got.shape)
        assert got.shape[0] == ncon and np.array_equal(got, want.astype(got.dtype)), name

    def check_time() -> None:
        assert view.time == time_sec

    def check_sensors() -> None:
        got = np.array(view.sensordata)
        want = np.asarray(data.sensordata, dtype=np.float64)
        others = np.ones(got.size, dtype=bool)
        others[ray] = False
        assert np.array_equal(got[others], want[others])
        assert np.allclose(got[ray], ref.sensordata[ray], rtol=0.0, atol=KINEMATICS_ATOL)
        assert float(got[ray][0]) > 0.0

    def check_ncon() -> None:
        assert view.ncon == ncon and view.nefc == rows.size

    def check_geom(column: int) -> Callable[[], None]:
        def run() -> None:
            got = np.asarray(getattr(view.contact, f"geom{column + 1}"))
            assert np.array_equal(got, np.asarray(impl.contact.geom)[active, column])

        return run

    def check_address() -> None:
        address = np.asarray(view.contact.efc_address)
        assert address.shape == (ncon,) and bool((address >= 0).all())
        for i, c in enumerate(active.tolist()):
            dim = int(expect["dims"][c])
            first = int(expect["address"][c])
            assert np.array_equal(
                view.efc_force[address[i] : address[i] + dim],
                expect["force"][first : first + dim],
            )

    def check_efc_force() -> None:
        assert np.array_equal(view.efc_force, expect["force"][rows])

    def check_efc_vel() -> None:
        want = expect["jacobian"][rows] @ np.asarray(qvel_before, dtype=np.float64)
        assert np.allclose(view.efc_vel, want, rtol=0.0, atol=1e-12)

    def check_exclude() -> None:
        assert np.array_equal(view.contact.exclude, np.zeros(ncon, dtype=np.int32))

    def check_islands() -> None:
        assert view.nisland == 0

    def check_niter() -> None:
        assert view.solver_niter[0] == int(impl.solver_niter)
        assert not np.any(view.solver_niter[1:])

    def check_warnings() -> None:
        for i in range(int(mj.mjtWarning.mjNWARNING)):
            assert view.warning[i].number == 0

    checks: dict[str, Callable[[], None]] = {
        name: (lambda n=name: engine(n))
        for name in (
            "qpos",
            "qvel",
            "qacc",
            "act",
            "ctrl",
            "xfrc_applied",
            "mocap_pos",
            "mocap_quat",
            "actuator_force",
            "xpos",
            "xipos",
            "xmat",
            "site_xpos",
            "site_xmat",
            "cvel",
            "cdof",
            "subtree_com",
        )
    }
    checks.update(
        {
            "time": check_time,
            "sensordata": check_sensors,
            "ncon": check_ncon,
            "contact.geom": lambda: contact("geom"),
            "contact.geom1": check_geom(0),
            "contact.geom2": check_geom(1),
            "contact.dist": lambda: contact("dist"),
            "contact.dim": lambda: contact("dim"),
            "contact.frame": lambda: contact("frame"),
            "contact.exclude": check_exclude,
            "contact.efc_address": check_address,
            "efc_force": check_efc_force,
            "efc_vel": check_efc_vel,
            "nisland": check_islands,
            "solver_niter": check_niter,
            "warning": check_warnings,
        }
    )
    assert set(checks) == set(CONSUMED_VIEW_FIELDS), "a consumed field has no check"
    for name in CONSUMED_VIEW_FIELDS:
        checks[name]()


@pytest.mark.parametrize("new_arena", [False, True], ids=["same-arena", "new-arena"])
def test_every_consumed_field_after_a_forward(
    scene: Scene, mjx_episode: Any, new_arena: bool
) -> None:
    """``reset`` path on a contact-rich state, the view pre-filled with NaN / sentinels."""
    snap = scene.states["grasp"]
    mjx_episode.set_state(snap)  # sizes the arena
    view = mjx_episode.view
    assert view.ncon >= 30
    _poison(view, keep_inputs=False)
    if new_arena:
        view.ncon = 0
        view.nefc = 0
    mjx_episode.set_state(snap)
    assert mjx_episode.view is view
    expect = _mjx_expectation(mjx_episode)
    qvel = np.asarray(expect["data"].qvel, dtype=np.float64)  # a forward does not integrate
    _check_view(scene, view, expect, (snap.time, snap.qpos, qvel))


@pytest.mark.parametrize("new_arena", [False, True], ids=["same-arena", "new-arena"])
def test_every_consumed_field_after_a_step(scene: Scene, mjx_episode: Any, new_arena: bool) -> None:
    """``step`` path: inputs are the caller's, everything else starts as NaN / sentinels."""
    snap = scene.states["grasp"]
    mjx_episode.set_state(snap)
    view = mjx_episode.view
    box = int(scene.model.body(DESC.objects["box"].body).id)
    view.ctrl[:] = snap.ctrl
    view.xfrc_applied[box, :3] = (0.3, -0.2, 0.1)
    before = mjx_episode.state
    qpos, qvel = np.array(before.qpos, np.float64), np.array(before.qvel, np.float64)
    _poison(view, keep_inputs=True)
    if new_arena:
        view.ncon = 0
        view.nefc = 0
    mjx_episode.step()
    expect = _mjx_expectation(mjx_episode)
    dt = float(scene.model.opt.timestep)
    _check_view(scene, view, expect, (float(snap.time) + dt, qpos, qvel))
    assert view.xfrc_applied[box, 0] == np.float32(0.3)
    assert not np.array_equal(view.qpos, qpos)  # the state advanced


def test_only_the_engine_inputs_influence_a_step(scene: Scene, mjx_episode: Any) -> None:
    snap = scene.states["grasp"]
    results: list[Any] = []
    for poisoned in (False, True):
        mjx_episode.set_state(snap)
        view = mjx_episode.view
        view.ctrl[:] = snap.ctrl
        if poisoned:
            _poison(view, keep_inputs=True)
        mjx_episode.step()
        results.append(np.concatenate([view.qpos, view.qvel, view.sensordata, view.efc_force]))
    assert np.array_equal(results[0], results[1])
    mjx_episode.set_state(snap)
    mjx_episode.view.ctrl[:] = np.array(snap.ctrl) + 0.2
    mjx_episode.step()
    view = mjx_episode.view
    changed = np.concatenate([view.qpos, view.qvel, view.sensordata, view.efc_force])
    assert changed.shape != results[0].shape or not np.array_equal(changed, results[0])


def test_outcome_monitor_forces_equal_the_mjx_rows(scene: Scene, mjx_episode: Any) -> None:
    model = scene.model
    thresholds = load_controller_config("franka.yaml").outcome
    monitor = OutcomeMonitor(model, DESC, "box", HoldGoal(), thresholds)
    cls = monitor._cls  # pyright: ignore[reportPrivateUsage]
    inside_hand = copy.copy(scene.states["home"])
    adr = int(model.jnt_qposadr[model.joint(DESC.objects["box"].joint).id])
    inside_hand.qpos[adr : adr + 3] = inside_hand.xpos[int(model.body(DESC.hand_body).id)]
    seen_touching = seen_collision = False
    for source in (scene.states["grasp"], inside_hand):
        mjx_episode.set_state(source)
        view = mjx_episode.view
        expect = _mjx_expectation(mjx_episode)
        touching, collision = False, 0.0
        geoms = np.asarray(expect["impl"].contact.geom)
        frames = np.asarray(expect["impl"].contact.frame)
        buf = np.zeros(6)
        for i, c in enumerate(expect["active"].tolist()):
            force = float(expect["force"][int(expect["address"][c])])
            g1, g2 = (int(x) for x in geoms[c])
            c1, c2 = int(cls.geom_class[g1]), int(cls.geom_class[g2])
            assert view.efc_force[view.contact.efc_address[i]] == force
            mj.mj_contactForce(model, view, i, buf)
            assert buf[0] == force  # nothing uninitialised enters MuJoCo's own accessor
            collision = max(
                collision,
                float(
                    unexpected_contact_force(
                        c1,
                        c2,
                        int(cls.geom_body[g1]),
                        int(cls.geom_body[g2]),
                        force,
                        float(frames[c].reshape(9)[2]),
                        cls.unexpected,
                        cls.adjacent,
                        thresholds.top_contact_normal_z,
                    )
                ),
            )
            if {c1, c2} == {CLS_FINGER, CLS_TARGET}:
                touching = touching or force > thresholds.contact_force_min_n
        got = monitor._scan_contacts(view)  # pyright: ignore[reportPrivateUsage]
        assert got == (touching, collision)
        seen_touching |= touching
        seen_collision |= collision > 0.0
    assert seen_touching and seen_collision


# ----------------------------------------------------------------------- comparison with CPU
@dataclass
class Difference:
    """MJX host view against CPU ``mj_forward`` at one state."""

    ncon: tuple[int, int]
    kinematics: float
    actuator_force: float
    host_range: float
    state_sensors: float  # sensors that follow the state alone
    contact_sensors: dict[str, float]
    host_rule_efc_vel: float  # |efc_vel - J qvel| with the view's own Jacobian
    normal_force_rel: float
    normal_force_n: tuple[float, float]
    efc_vel: float  # per contact matched by geom pair and position: normal and tangential speed
    unmatched_contacts: int


type Contact = tuple[frozenset[int], NDArray[np.float64], float, float, float]
"""``(geom pair, position, normal force, normal velocity, tangential speed)``."""


def _contacts(data: Any) -> list[Contact]:
    out: list[Contact] = []
    for i in range(int(data.ncon)):
        a = int(data.contact.efc_address[i])
        if a < 0:
            continue
        velocity = data.efc_vel[a : a + 3]
        out.append(
            (
                frozenset(int(g) for g in data.contact.geom[i]),
                np.array(data.contact.pos[i], dtype=np.float64),
                float(data.efc_force[a]),
                float(velocity[0]),
                float(np.hypot(velocity[1], velocity[2])),
            )
        )
    return out


def _compare(scene: Scene, episode: Any, source: Any) -> Difference:
    model = scene.model
    ref = copy.copy(source)
    mj.mj_forward(model, ref)
    episode.set_state(source)
    view = episode.view

    def worst(name: str) -> float:
        return float(np.max(np.abs(getattr(view, name) - getattr(ref, name))))

    sensors: dict[str, float] = {}
    for spec in scene.built.sensor_layout:
        span = slice(spec.adr, spec.adr + spec.dim)
        diff = float(np.max(np.abs(view.sensordata[span] - ref.sensordata[span])))
        sensors[spec.kind] = max(diff, sensors.get(spec.kind, 0.0))
    mine, theirs = _contacts(view), _contacts(ref)
    used: set[int] = set()
    velocity = 0.0
    unmatched = 0
    for pair, pos, _force, normal, tangent in theirs:
        candidates = [
            (float(np.linalg.norm(pos - other[1])), j)
            for j, other in enumerate(mine)
            if other[0] == pair and j not in used
        ]
        if not candidates:
            unmatched += 1
            continue
        j = min(candidates)[1]
        used.add(j)
        velocity = max(velocity, abs(mine[j][3] - normal), abs(mine[j][4] - tangent))
    total = (sum(c[2] for c in mine), sum(c[2] for c in theirs))
    jacobian = view.efc_J.reshape(view.nefc, model.nv)
    engine_qvel = np.asarray(episode.state.qvel, dtype=np.float64)
    host_rule = np.abs(view.efc_vel - jacobian @ engine_qvel)
    return Difference(
        ncon=(int(view.ncon), int(ref.ncon)),
        kinematics=max(worst(name) for name in KINEMATIC_FIELDS),
        actuator_force=worst("actuator_force"),
        host_range=sensors["rangefinder"],
        state_sensors=max(
            d for k, d in sensors.items() if k not in (*CONTACT_SENSORS, "rangefinder")
        ),
        contact_sensors={k: sensors[k] for k in CONTACT_SENSORS},
        host_rule_efc_vel=float(host_rule.max()) if host_rule.size else 0.0,
        normal_force_rel=abs(total[0] - total[1]) / abs(total[1]) if total[1] else 0.0,
        normal_force_n=total,
        efc_vel=velocity,
        unmatched_contacts=unmatched + len(mine) - len(used),
    )


@pytest.mark.parametrize("name", ["home", "approach", "grasp", "held"])
def test_fixed_state_agrees_with_cpu_within_the_adr_tolerances(
    scene: Scene, mjx_episode: Any, name: str
) -> None:
    source = scene.states[name]
    diff = _compare(scene, mjx_episode, source)
    print(f"[fixed state {name}] {diff}")
    assert diff.ncon[0] == diff.ncon[1] and diff.unmatched_contacts == 0
    assert (diff.ncon[0] == 0) == (name == "home")  # the box rests a hair above the table
    assert diff.kinematics <= KINEMATICS_ATOL
    assert diff.host_range <= KINEMATICS_ATOL
    assert diff.host_rule_efc_vel <= 1e-12
    assert diff.efc_vel <= EFC_VEL_ATOL
    assert diff.normal_force_rel <= NORMAL_FORCE_RTOL
    assert diff.actuator_force <= FORCE_AND_SENSOR_ATOL
    assert diff.state_sensors <= FORCE_AND_SENSOR_ATOL
    assert max(diff.contact_sensors.values()) <= FORCE_AND_SENSOR_ATOL, diff.contact_sensors
    if name in ("grasp", "held"):
        # a LOADED touch sensor was compared, not two zeros
        assert float(np.min(mjx_episode.view.sensordata[12:14])) > 1.0
        assert diff.ncon[0] >= 30


@pytest.fixture(scope="module")
def sweep(scene: Scene, mjx_episode: Any) -> list[Difference]:
    """Every 20th state of the whole CPU pick-and-place rollout (the light box)."""
    states: list[Any] = []

    def keep(i: int, data: Any) -> None:
        if i % 20 == 0:
            states.append(copy.copy(data))

    _cpu_rollout(0.2, 4000, keep)
    return [_compare(scene, mjx_episode, s) for s in states]


@dataclass
class ContactDistribution:
    """How often, and by how much, the contact-dependent quantities exceed the tolerances."""

    states_with_contact: int
    contact_count_differs: int
    efc_vel_over_atol: int
    normal_force_over_rtol: int
    sensor_over_atol: dict[str, int]
    worst: dict[str, float]
    normal_force_rel_quantiles_50_90_99: list[float]


def _contact_distribution(sweep: list[Difference]) -> ContactDistribution:
    touching = [d for d in sweep if d.normal_force_n[1] > 0.0]
    forces = np.array([d.normal_force_rel for d in touching])
    return ContactDistribution(
        states_with_contact=len(touching),
        contact_count_differs=sum(d.ncon[0] != d.ncon[1] for d in sweep),
        efc_vel_over_atol=sum(d.efc_vel > EFC_VEL_ATOL for d in sweep),
        normal_force_over_rtol=sum(d.normal_force_rel > NORMAL_FORCE_RTOL for d in touching),
        sensor_over_atol={
            k: sum(d.contact_sensors[k] > FORCE_AND_SENSOR_ATOL for d in sweep)
            for k in CONTACT_SENSORS
        },
        worst={
            "efc_vel": max(d.efc_vel for d in sweep),
            "normal_force_rel": float(forces.max()),
            **{k: max(d.contact_sensors[k] for d in sweep) for k in CONTACT_SENSORS},
        },
        normal_force_rel_quantiles_50_90_99=np.quantile(forces, [0.5, 0.9, 0.99]).tolist(),
    )


def test_sweep_state_only_quantities_agree_everywhere(sweep: list[Difference]) -> None:
    """Quantities that follow the state alone are asserted at all 200 states; the distribution of
    the contact-dependent ones is reported (see the ``xfail`` below)."""
    worst = {
        name: max(getattr(d, name) for d in sweep)
        for name in (
            "kinematics",
            "actuator_force",
            "host_range",
            "state_sensors",
            "host_rule_efc_vel",
        )
    }
    print(f"[sweep {len(sweep)} states] worst state-only differences: {worst}")
    print(f"[sweep, reported not asserted] {_contact_distribution(sweep)}")
    assert len(sweep) == 200
    assert worst["kinematics"] <= KINEMATICS_ATOL
    assert worst["host_range"] <= KINEMATICS_ATOL
    assert worst["actuator_force"] <= FORCE_AND_SENSOR_ATOL
    assert worst["state_sensors"] <= FORCE_AND_SENSOR_ATOL
    assert worst["host_rule_efc_vel"] <= 1e-12


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="CPU MuJoCo and MJX build different contact manifolds at some poses: the ADR-0018 "
    "contact tolerances hold at the fixed states but not over a whole rollout",
)
def test_sweep_contact_quantities_agree_everywhere(sweep: list[Difference]) -> None:
    found = _contact_distribution(sweep)
    assert found.worst["efc_vel"] <= EFC_VEL_ATOL, found
    assert found.worst["normal_force_rel"] <= NORMAL_FORCE_RTOL, found
    assert max(found.worst[k] for k in CONTACT_SENSORS) <= FORCE_AND_SENSOR_ATOL, found


def test_free_motion_over_200_steps(scene: Scene, mjx_episode: Any) -> None:
    """No contact anywhere: the arm moves, the box flies under gravity and an applied force."""
    model = scene.model
    cpu = copy.copy(scene.states["home"])
    adr = int(model.jnt_qposadr[model.joint(DESC.objects["box"].joint).id])
    box = int(model.body(DESC.objects["box"].body).id)
    cpu.qpos[adr + 2] += 1.0
    mj.mj_forward(model, cpu)
    mjx_episode.set_state(cpu)
    view = mjx_episode.view
    start = np.array(cpu.qpos)
    target = np.array(cpu.ctrl)
    target[:7] += (0.15, -0.1, 0.1, 0.12, -0.1, 0.1, 0.15)
    base = np.array(cpu.ctrl)
    worst_qpos = worst_qvel = 0.0
    for i in range(200):
        ctrl = base + (target - base) * min(1.0, i / 100)
        push = (0.4, 0.0, 0.0) if 50 <= i < 150 else (0.0, 0.0, 0.0)
        for data in (cpu, view):
            data.ctrl[:] = ctrl
            data.xfrc_applied[box, :3] = push
        mj.mj_step(model, cpu)
        mjx_episode.step()
        assert cpu.ncon == 0 and view.ncon == 0
        assert view.time == cpu.time
        worst_qpos = max(worst_qpos, float(np.max(np.abs(view.qpos - cpu.qpos))))
        worst_qvel = max(worst_qvel, float(np.max(np.abs(view.qvel - cpu.qvel))))
    moved = float(np.max(np.abs(cpu.qpos - start)))
    print(f"[free motion 200 steps] max |qpos| diff {worst_qpos:.3g}, qvel {worst_qvel:.3g}")
    assert moved > 0.3
    assert worst_qpos <= FREE_MOTION_QPOS_ATOL


# -------------------------------------------------------------- bad states: MuJoCo's warnings
_WARNINGS = {
    "qpos": int(mj.mjtWarning.mjWARN_BADQPOS),
    "qvel": int(mj.mjtWarning.mjWARN_BADQVEL),
    "qacc": int(mj.mjtWarning.mjWARN_BADQACC),
}


def _flagged(data: Any) -> set[str]:
    return {name for name, index in _WARNINGS.items() if int(data.warning[index].number) > 0}


@pytest.mark.parametrize("bad", ["qpos", "qvel", "qacc"])
def test_a_bad_state_raises_the_warnings_mj_step_raises(
    scene: Scene, mjx_episode: Any, bad: str
) -> None:
    """A finite state outside ``mjMAXVAL``: MJX must report it like the reference does."""
    model = scene.model
    joint = model.joint(DESC.objects["box"].joint).id
    source = copy.copy(scene.states["home"])
    if bad == "qpos":
        source.qpos[int(model.jnt_qposadr[joint])] = 1e11
    elif bad == "qvel":
        source.qvel[int(model.jnt_dofadr[joint])] = 1e11
    else:
        source.xfrc_applied[int(model.body(DESC.objects["box"].body).id), 0] = 1e13
    cpu = copy.copy(source)
    mj.mj_step(model, cpu)
    assert _flagged(cpu) == {bad}
    mjx_episode.set_state(source)
    assert _flagged(mjx_episode.view) == set()  # a forward checks nothing
    mjx_episode.step()
    assert _flagged(mjx_episode.view) == {bad}


class _Shove:
    """Wraps a controller and applies a bad force to the object from ``at_step`` controls on."""

    def __init__(self, inner: Controller, body: int, at_step: int, force_n: float) -> None:
        self._inner, self._body, self._at, self._force = inner, body, at_step, force_n
        self._n = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def control(self, model: Any, data: Any) -> None:
        self._inner.control(model, data)
        self._n += 1
        if self._n >= self._at:
            data.xfrc_applied[self._body, 0] = self._force


@pytest.mark.parametrize("force_n", [1e13, float("nan")], ids=["absurd", "nan"])
def test_a_bad_force_diverges_the_same_way_on_both_backends(tmp_path: Path, force_n: float) -> None:
    """Same reason, same number of steps, and no bad row stored. (In float32 MJX the absurd
    finite force overflows to a NaN acceleration, where the reference sees a huge one.)"""
    outcomes: list[tuple[str, int, str]] = []
    for backend in ("mujoco", "mjx"):
        settings = _settings(tmp_path / backend)
        config = _config(n_episodes=1, max_steps=60, physics_backend=backend)

        def factory(
            robot: str, task: str, params: Mapping[str, object], config: Pass1Config = config
        ) -> Controller:
            model = episode_mod.compile_job_scene(episode_jobs(config)[0], config).model
            body = int(model.body(DESC.objects["box"].body).id)
            inner = make_controller(robot, task, params)
            return _Shove(inner, body, 20, force_n)  # type: ignore[return-value]

        summary = run_pass1(config, run_id="shove", settings=settings, controller_factory=factory)
        assert summary.failures_by_mode == {"divergence": 1}, (backend, summary)
        paths = LakePaths.from_settings(settings)
        (row,) = Catalog(paths).query_episodes()
        assert row.physics_stability_score == 0.0 and row.task_success is False
        truth = json.loads(read_bytes(paths.ground_truth(row.episode_id)))
        with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
            assert bool((np.diff(reader.time) > 0.0).all())
            qvel = reader.read_array("qvel")
            assert bool(np.isfinite(qvel).all()), backend
            assert float(np.abs(qvel).max()) < 1e3
        outcomes.append(
            (
                truth["outcome"]["divergence_reason"],
                truth["outcome"]["n_steps"],
                row.failure_mode.value,
            )
        )
    assert outcomes[0] == outcomes[1] == ("engine_reset", 19, "divergence"), outcomes


# ------------------------------------------------------------------------------------ refusals
def _dr_with(tmp_path: Path, **constants: str) -> Path:
    text = DR_PATH.read_text(encoding="utf-8")
    for name, value in constants.items():
        key = f"  {name}:\n    kind: constant\n    value: "
        assert key in text
        head, tail = text.split(key)
        text = head + key + value + "\n" + tail.split("\n", 1)[1]
    path = tmp_path / "dr.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _assert_refused(config: Pass1Config, data_dir: Path) -> tuple[str, ...]:
    with pytest.raises(UnsupportedPhysicsError) as caught:
        run_pass1(config, run_id="refused", settings=_settings(data_dir))
    assert not data_dir.exists() or not list(data_dir.rglob("*"))
    return caught.value.unsupported


@pytest.mark.parametrize(
    ("robot", "target"),
    [("ur5e_2f85", "box"), ("ur5e_2f85", "cylinder"), ("franka_panda", "cylinder")],
)
def test_unsupported_scenes_are_refused_before_any_file(
    tmp_path: Path, robot: str, target: str
) -> None:
    dr = _dr_with(tmp_path, robot_model=robot, target_object=target)
    reasons = _assert_refused(_config(dr_spec=dr), tmp_path / "data")
    assert reasons and all(r.startswith(f"{robot}/{target}: collision_pair: ") for r in reasons)
    assert any("cylinder" in r for r in reasons)


@pytest.mark.parametrize(
    ("find", "replace", "expected"),
    [
        (
            "<sensor>",
            f'<sensor><velocimeter name="extra_velocity" site="{DESC.ee_site}"/>',
            "sensor: extra_velocity: velocimeter",
        ),
        (
            "</mujoco>",
            '<custom><numeric name="max_contact_points" data="4"/></custom></mujoco>',
            "contact_limit: custom numeric max_contact_points=4",
        ),
        (
            "</mujoco>",
            '<custom><numeric name="max_geom_pairs" data="8"/></custom></mujoco>',
            "contact_limit: custom numeric max_geom_pairs=8",
        ),
    ],
    ids=["extra-sensor", "max-contact-points", "max-geom-pairs"],
)
def test_added_unsupported_features_are_refused_before_any_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, find: str, replace: str, expected: str
) -> None:
    real = episode_mod.load_model

    def patched(built: BuiltScene) -> Any:
        assert find in built.xml_text
        return real(built.xml_text.replace(find, replace, 1))

    monkeypatch.setattr(episode_mod, "load_model", patched)
    reasons = _assert_refused(_config(), tmp_path / "data")
    assert any(expected in r for r in reasons), reasons


def _set(field: str, value: float) -> Callable[[Any], None]:
    def mutate(model: Any) -> None:
        getattr(model, field)[0] = value

    return mutate


def _option(field: str, value: int) -> Callable[[Any], None]:
    def mutate(model: Any) -> None:
        setattr(model.opt, field, value)

    return mutate


@pytest.mark.parametrize(
    ("mutate", "code", "needle"),
    [
        (_set("geom_adhesion", 1.0), "model", "geom_adhesion"),
        (_set("geom_margin", 0.01), "model", "geom_margin"),
        (_set("actuator_actearly", 1), "model", "actuator_actearly"),
        (_set("dof_dampingpoly", 0.5), "model", "dof_dampingpoly"),
        (_set("sensor_delay", 0.01), "model", "sensor_delay"),
        (_option("noslip_iterations", 3), "option", "noslip"),
        (_option("cone", 0), "option", "elliptic"),
        (_option("enableflags", 1), "option", "enable flags"),
        (_option("integrator", int(mj.mjtIntegrator.mjINT_EULER)), "option", "integrator"),
        (_option("integrator", int(mj.mjtIntegrator.mjINT_RK4)), "option", "integrator"),
        (
            _option("disableflags", int(mj.mjtDisableBit.mjDSBL_MIDPHASE)),
            "option",
            "disable flags",
        ),
        (_option("disableactuator", 2), "option", "actuator groups"),
    ],
)
def test_features_mjx_would_drop_are_refused(
    engine: MjxEngine,
    mutate: Callable[[Any], None],
    code: str,
    needle: str,
) -> None:
    model = load_model(build_scene("franka_panda", SceneParams(object_shape="box")))
    assert list(engine.unsupported(model)) == []
    mutate(model)
    found = engine.unsupported(model)
    assert any(f.code == code and needle in f.detail for f in found), [str(f) for f in found]
    with pytest.raises(UnsupportedPhysicsError) as caught:
        engine.open_episode(model)
    assert caught.value.unsupported == tuple(str(f) for f in found)


def test_mjx_corpus_resumes_without_resimulating(corpus: Corpus, settings: Settings) -> None:
    again = run_pass1(corpus.config, run_id="mjx", settings=settings)
    assert again.episodes_run == 0 and again.episodes_done == 2
