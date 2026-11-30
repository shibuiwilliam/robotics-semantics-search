"""Pass 1 physics-engine seam (ADR-0018): reference engine, identity, provenance and refusals.

No ``jax`` here: the non-reference paths of Pass 1 are exercised with a stand-in engine that
declares itself ``mjx`` and delegates the physics to CPU MuJoCo, so only the plumbing is under
test. The real MJX engine is tested in ``tests/sim_smoke/test_pass1_mjx.py`` (marker ``mjx``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.schemas.errors import UnsupportedPhysicsError
from robosearch.schemas.physics import (
    MJX_EPISODE_EPOCH_OFFSET_MS,
    PHYSICS_BACKEND_KEY,
    PhysicsBackend,
    PhysicsProvenance,
    physics_provenance_of,
)
from robosearch.settings import Settings
from robosearch.sim import _engine, import_mujoco, pass1_mjx
from robosearch.sim._engine.reference import MujocoEngine
from robosearch.sim._pass1 import episode as episode_mod
from robosearch.sim.base import EpisodeEngine, PhysicsEngine, UnsupportedFeature
from robosearch.sim.episode_ids import episode_id_for
from robosearch.sim.mjcf_builder import SceneParams, build_scene, load_model
from robosearch.sim.pass1_physics import (
    Pass1Config,
    PhysicsBackendConflictError,
    episode_jobs,
    load_pass1_config,
    run_pass1,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry

mj: Any = import_mujoco()

REPO_ROOT = Path(__file__).resolve().parents[3]

LEGACY_IDENTITY_KEYS = {
    "stage",
    "pass1_layout_version",
    "robot_models",
    "task_types",
    "dr_spec_sha256",
    "n_episodes",
    "run_seed",
    "timestep_sec",
    "max_penetration_m",
    "shard_size",
    "cameras",
    "episode_epoch_ms",
    "input_digests",
}

FAKE_IDENTITY = {"engine_version": "stand-in 0", "device": "cpu", "precision": "float32"}
FAKE_PROVENANCE = PhysicsProvenance(
    backend=PhysicsBackend.mjx,
    engine_version="stand-in 0",
    device="cpu",
    precision="float32",
    host_computed=("time", "efc_vel", "sensor:wrist_range"),
)


class StandInEngine:
    """Declares itself ``mjx``; the physics is the reference engine's."""

    def __init__(self, reasons: Sequence[UnsupportedFeature] = ()) -> None:
        self.reasons = tuple(reasons)
        self.checked: list[tuple[int, int]] = []
        self.opened = 0
        self._inner = MujocoEngine()

    @property
    def backend(self) -> PhysicsBackend:
        return PhysicsBackend.mjx

    def provenance(self) -> PhysicsProvenance:
        return FAKE_PROVENANCE

    def unsupported(self, model: Any) -> Sequence[UnsupportedFeature]:
        self.checked.append((int(model.nq), int(model.ngeom)))
        return self.reasons

    def open_episode(self, model: Any) -> EpisodeEngine:
        if self.reasons:
            raise UnsupportedPhysicsError("refused", [str(r) for r in self.reasons])
        self.opened += 1
        return self._inner.open_episode(model)


def _install(monkeypatch: pytest.MonkeyPatch, engine: StandInEngine) -> None:
    real = _engine.create_engine

    def create(backend: PhysicsBackend, **kwargs: Any) -> PhysicsEngine:
        return engine if backend is PhysicsBackend.mjx else real(backend, **kwargs)

    monkeypatch.setattr(_engine, "create_engine", create)
    monkeypatch.setattr(pass1_mjx, "engine_identity", lambda: dict(FAKE_IDENTITY))


def _settings(data_dir: Path) -> Settings:
    return Settings(_env_file=None, data_dir=data_dir)  # pyright: ignore[reportCallIssue]


def _config(**overrides: Any) -> Pass1Config:
    base: dict[str, Any] = {
        "n_episodes": 2,
        "run_seed": 5,
        "robot_models": ("franka_panda",),
        "shard_size": 1,
        "workers": 0,
        "max_steps": 40,
    }
    base.update(overrides)
    return Pass1Config.model_validate(base)


def _digests(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _scene_model(shape: str = "box") -> tuple[Any, int]:
    model = load_model(build_scene("franka_panda", SceneParams(object_shape=shape)))  # type: ignore[arg-type]
    return model, int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, "home"))


# --------------------------------------------------------------------------- reference engine
def test_reference_engine_satisfies_the_protocols() -> None:
    engine = MujocoEngine()
    assert isinstance(engine, PhysicsEngine)
    assert engine.backend is PhysicsBackend.mujoco
    assert engine.provenance() is None
    model, _ = _scene_model("cylinder")
    assert list(engine.unsupported(model)) == []
    with engine.open_episode(model) as episode:
        assert isinstance(episode, EpisodeEngine)
        assert episode.view is episode.view
    episode.close()  # idempotent


def test_create_engine_returns_the_reference_for_the_default_backend() -> None:
    assert isinstance(_engine.create_engine(PhysicsBackend.mujoco), MujocoEngine)


@pytest.mark.parametrize("use_keyframe", [True, False])
def test_reference_engine_is_bitwise_the_raw_mujoco_loop(use_keyframe: bool) -> None:
    model, key = _scene_model()
    raw = mj.MjData(model)
    if use_keyframe:
        mj.mj_resetDataKeyframe(model, raw, key)
    else:
        mj.mj_resetData(model, raw)
    mj.mj_forward(model, raw)
    with MujocoEngine().open_episode(model) as episode:
        episode.reset(key if use_keyframe else None)
        view = episode.view
        for name in ("qpos", "qvel", "qacc", "sensordata", "actuator_force", "cvel"):
            assert np.array_equal(getattr(view, name), getattr(raw, name)), name
        times = [float(view.time)]
        for step in range(25):
            for data in (view, raw):
                data.ctrl[0] = 0.01 * step
            episode.step()
            mj.mj_step(model, raw)
            times.append(float(view.time))
            for name in ("qpos", "qvel", "qacc", "sensordata", "actuator_force"):
                assert np.array_equal(getattr(view, name), getattr(raw, name)), name
        assert episode.view is view
        assert np.allclose(np.diff(times), float(model.opt.timestep), rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------- config, identity
def test_identity_of_a_reference_run_is_unchanged() -> None:
    cfg = Pass1Config(n_episodes=2, robot_models=("franka_panda",))
    assert cfg.physics_backend is PhysicsBackend.mujoco and cfg.max_steps is None
    assert set(cfg.identity()) == LEGACY_IDENTITY_KEYS
    explicit = Pass1Config(
        n_episodes=2,
        robot_models=("franka_panda",),
        physics_backend=PhysicsBackend.mujoco,
        max_steps=None,
    )
    assert explicit.identity() == cfg.identity()


def test_identity_records_the_step_cap_only_when_set() -> None:
    capped = _config(max_steps=7).identity()
    assert capped["max_steps"] == 7
    assert set(capped) == LEGACY_IDENTITY_KEYS | {"max_steps"}


def test_identity_of_an_mjx_run_names_backend_engine_device_and_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, StandInEngine())
    identity = _config(physics_backend="mjx", max_steps=None).identity()
    assert identity["physics_backend"] == "mjx"
    assert identity["physics_engine"] == FAKE_IDENTITY
    assert set(identity) == LEGACY_IDENTITY_KEYS | {"physics_backend", "physics_engine"}


@pytest.mark.parametrize("bad", [{"max_steps": 0}, {"physics_backend": "warp"}])
def test_config_rejects_invalid_physics_fields(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _config(**bad)


def test_mjx_episode_ids_never_collide_with_reference_ids() -> None:
    reference = _config(n_episodes=4)
    mjx = _config(n_episodes=4, physics_backend="mjx")
    ids = [j.episode_id for j in episode_jobs(mjx)]
    assert ids == [
        episode_id_for(5, i, reference.episode_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS)
        for i in range(4)
    ]
    assert not set(ids) & {j.episode_id for j in episode_jobs(reference)}
    # the sampled parameters and seeds are the same: only the identity differs
    assert [(j.seed, j.params) for j in episode_jobs(mjx)] == [
        (j.seed, j.params) for j in episode_jobs(reference)
    ]


def test_shipped_mjx_config_is_franka_box_only_and_inline() -> None:
    cfg = load_pass1_config(REPO_ROOT / "configs" / "sim" / "pass1" / "mjx_franka_box.yaml")
    assert cfg.physics_backend is PhysicsBackend.mjx
    assert cfg.workers == 0
    jobs = episode_jobs(cfg.model_copy(update={"n_episodes": 64}))
    assert {j.params["robot_model"] for j in jobs} == {"franka_panda"}
    assert {j.params["target_object"] for j in jobs} == {"box"}


def test_unset_workers_means_inline_for_mjx_only(tmp_path: Path) -> None:
    from robosearch.sim import pass1_physics

    settings = Settings(_env_file=None, data_dir=tmp_path, workers=3)  # pyright: ignore[reportCallIssue]
    resolve = pass1_physics._resolve_workers  # pyright: ignore[reportPrivateUsage]
    assert resolve(_config(workers=None), settings) == 3
    assert resolve(_config(workers=None, physics_backend="mjx"), settings) == 0
    assert resolve(_config(workers=2, physics_backend="mjx"), settings) == 2


# ----------------------------------------------------------------------- step cap, provenance
def test_max_steps_truncates_and_a_reference_episode_records_no_provenance(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path / "data")
    summary = run_pass1(_config(max_steps=60), run_id="capped", settings=settings)
    assert summary.failed_shards == [] and summary.episodes_done == 2
    paths = LakePaths.from_settings(settings)
    for row in Catalog(paths).query_episodes():
        assert PHYSICS_BACKEND_KEY not in row.controller_params
        truth = json.loads(read_bytes(paths.ground_truth(row.episode_id)))
        assert PHYSICS_BACKEND_KEY not in truth
        assert truth["outcome"]["n_steps"] == 60 and truth["outcome"]["n_rows"] == 61
        # a truncated episode keeps the labels the outcome monitor gives it
        assert truth["outcome"]["diverged"] is False
        assert row.failure_mode.value == "timeout" and row.task_success is False
        with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
            assert reader.n_steps == 61
            assert PHYSICS_BACKEND_KEY not in reader.attrs
        assert row.duration_sec == pytest.approx(60 * 0.002, abs=1e-12)


def test_max_steps_above_the_program_length_changes_nothing(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "data")
    job = episode_jobs(_config())[0]
    params = dict(job.params, duration_sec=4.0)
    job = episode_mod.EpisodeJob(job.index, job.episode_id, job.seed, params)
    result = episode_mod.run_episode(
        job, _config(max_steps=100_000), LakePaths.from_settings(settings), run_id="long"
    )
    assert result.record.duration_sec == pytest.approx(4.0, abs=1e-9)


def test_non_reference_provenance_is_stored_in_catalog_marker_and_zarr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = StandInEngine()
    _install(monkeypatch, engine)
    settings = _settings(tmp_path / "data")
    cfg = _config(physics_backend="mjx")
    summary = run_pass1(cfg, run_id="stand", settings=settings)
    assert summary.failed_shards == [] and summary.episodes_done == 2 and engine.opened == 2
    assert engine.checked, "the parent preflight must ask the engine"
    paths = LakePaths.from_settings(settings)
    rows = Catalog(paths).query_episodes()
    assert [r.episode_id for r in rows] == [j.episode_id for j in episode_jobs(cfg)]
    expected = FAKE_PROVENANCE.to_json()
    for row in rows:
        assert physics_provenance_of(row.controller_params) == FAKE_PROVENANCE
        truth = json.loads(read_bytes(paths.ground_truth(row.episode_id)))
        assert truth[PHYSICS_BACKEND_KEY] == expected
        assert truth["episode"]["controller_params"][PHYSICS_BACKEND_KEY] == expected
        with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
            assert reader.attrs[PHYSICS_BACKEND_KEY] == expected
    # resuming a finished run simulates nothing
    again = run_pass1(cfg, run_id="stand", settings=settings)
    assert again.episodes_run == 0 and engine.opened == 2


# ------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("run_id", [None, "refused"])
def test_preflight_refuses_before_any_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_id: str | None
) -> None:
    reasons = (
        UnsupportedFeature("collision_pair", "cylinder vs mesh"),
        UnsupportedFeature("sensor", "velocimeter"),
    )
    _install(monkeypatch, StandInEngine(reasons))
    data_dir = tmp_path / "data"
    cfg = _config(physics_backend="mjx", n_episodes=12, robot_models=("franka_panda",))
    with pytest.raises(UnsupportedPhysicsError) as caught:
        run_pass1(cfg, run_id=run_id, settings=_settings(data_dir))
    lines = caught.value.unsupported
    # every refused scene kind is listed, with every reason; no episode is skipped
    for kind in ("franka_panda/box", "franka_panda/cylinder"):
        for reason in reasons:
            assert any(kind in line and str(reason) in line for line in lines), (kind, reason)
    assert not data_dir.exists() or not [p for p in data_dir.rglob("*")]


def test_mjx_run_never_overwrites_a_reference_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path / "data")
    mjx_cfg = _config(physics_backend="mjx")
    # reference episodes placed on exactly the ids the mjx run derives
    reference = _config(
        episode_epoch_ms=mjx_cfg.episode_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS, n_episodes=1
    )
    run_pass1(reference, run_id="ref", settings=settings)
    assert episode_jobs(reference)[0].episode_id == episode_jobs(mjx_cfg)[0].episode_id
    before = _digests(tmp_path / "data")
    engine = StandInEngine()
    _install(monkeypatch, engine)
    with pytest.raises(PhysicsBackendConflictError, match="mujoco"):
        run_pass1(mjx_cfg, run_id="mjx", settings=settings)
    assert _digests(tmp_path / "data") == before and engine.opened == 0

    # the same guard in the worker path, for callers that skip the parent
    with pytest.raises(PhysicsBackendConflictError):
        episode_mod.run_episode(
            episode_jobs(mjx_cfg)[0], mjx_cfg, LakePaths.from_settings(settings), run_id="ref"
        )
    assert _digests(tmp_path / "data") == before


def test_reference_run_never_overwrites_an_mjx_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, StandInEngine())
    settings = _settings(tmp_path / "data")
    mjx_cfg = _config(physics_backend="mjx", n_episodes=1)
    run_pass1(mjx_cfg, run_id="mjx", settings=settings)
    paths = LakePaths.from_settings(settings)
    episode_dir = tmp_path / "data" / "lake" / "episodes"
    before = _digests(episode_dir)
    reference = _config(
        n_episodes=1,
        episode_epoch_ms=mjx_cfg.episode_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS,
    )
    summary = run_pass1(reference, run_id="ref", settings=settings)
    assert summary.failed_shards == ["shard-000000"] and summary.episodes_done == 0
    assert _digests(episode_dir) == before
    rows = Catalog(paths).query_episodes()
    assert [r.run_id for r in rows] == ["mjx"]


def test_a_malformed_provenance_entry_is_never_read_as_reference(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "data")
    cfg = _config(n_episodes=1)
    run_pass1(cfg, run_id="ref", settings=settings)
    paths = LakePaths.from_settings(settings)
    job = episode_jobs(cfg)[0]
    marker = tmp_path / "data" / "lake" / "episodes" / job.episode_id / "ground_truth.json"
    truth = json.loads(marker.read_text(encoding="utf-8"))
    truth[PHYSICS_BACKEND_KEY] = {"backend": "something-else"}
    marker.write_text(json.dumps(truth), encoding="utf-8")
    assert episode_mod.load_committed(job, paths, run_id="ref") is None
    with pytest.raises(PhysicsBackendConflictError):
        episode_mod.run_episode(job, cfg, paths, run_id="ref")


def test_load_committed_requires_the_provenance_of_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, StandInEngine())
    settings = _settings(tmp_path / "data")
    cfg = _config(physics_backend="mjx", n_episodes=1)
    run_pass1(cfg, run_id="mjx", settings=settings)
    paths = LakePaths.from_settings(settings)
    job = episode_jobs(cfg)[0]
    load = episode_mod.load_committed
    assert load(job, paths, run_id="mjx", provenance=FAKE_PROVENANCE) is not None
    assert load(job, paths, run_id="mjx") is None  # the reference does not recover it
    other = FAKE_PROVENANCE.model_copy(update={"precision": "float64"})
    assert load(job, paths, run_id="mjx", provenance=other) is None


# --------------------------------------------------------------------------------- imports
def test_a_reference_run_never_imports_jax(tmp_path: Path) -> None:
    """In a fresh interpreter: a whole reference Pass 1 run leaves ``jax`` unimported."""
    script = f"""
import sys
from pathlib import Path
from robosearch.settings import Settings
from robosearch.sim.pass1_physics import Pass1Config, run_pass1
cfg = Pass1Config(n_episodes=1, robot_models=("franka_panda",), workers=0, max_steps=5)
summary = run_pass1(cfg, settings=Settings(_env_file=None, data_dir=Path({str(tmp_path)!r})))
assert summary.episodes_done == 1, summary
cfg.identity()
bad = sorted(m for m in sys.modules if m.split(".")[0] in ("jax", "jaxlib") or "mjx" in m)
print("LOADED", bad)
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    assert "LOADED []" in done.stdout, done.stdout


def test_mjx_without_the_extra_fails_clearly_and_writes_nothing(tmp_path: Path) -> None:
    """``jax`` made unimportable in a fresh interpreter: a clear ImportError, an empty lake."""
    script = f"""
import sys
sys.modules["jax"] = None
from pathlib import Path
from robosearch.settings import Settings
from robosearch.sim.pass1_physics import load_pass1_config, run_pass1
config = load_pass1_config(Path({str(REPO_ROOT / "configs/sim/pass1/mjx_franka_box.yaml")!r}))
data_dir = Path({str(tmp_path / "data")!r})
try:
    run_pass1(config, settings=Settings(_env_file=None, data_dir=data_dir))
except ImportError as exc:
    print("IMPORT-ERROR", exc)
print("WRITTEN", sorted(p.name for p in data_dir.rglob("*")))
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    assert "IMPORT-ERROR" in done.stdout and "mjx extra" in done.stdout, done.stdout
    assert "WRITTEN []" in done.stdout, done.stdout
