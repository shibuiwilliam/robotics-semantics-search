"""Commit-marker, flush-order and config-default tests for Pass 1 (RV-1 mutation gaps).

* ``load_committed`` must reject a ``ground_truth.json`` of another run / seed / parameter set and
  an episode without ``telemetry.zarr`` (F4/F5/F6/F7);
* the catalog append must precede ``mark_done`` (F9) and ``ground_truth.json`` is written last (F1);
* ``Pass1Config`` defaults (D8) and the controller-config digest recorded per episode (B-3).

Episodes are 4 s (the framework minimum), Franka only, inline (``workers=0``), ``tmp_path`` data.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings
from robosearch.sim._pass1 import episode as episode_mod
from robosearch.sim._pass1.config import Pass1Config, controller_configs_sha256
from robosearch.sim._pass1.episode import EpisodeJob, load_committed
from robosearch.sim.pass1_physics import plan_shards, run_pass1, run_shard
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import create_run, open_run
from robosearch.storage.uri import exists, read_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DR = REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml"


@pytest.fixture(scope="module")
def short_dr(tmp_path_factory: pytest.TempPathFactory) -> Path:
    raw = yaml.safe_load(DEFAULT_DR.read_text(encoding="utf-8"))
    raw["params"]["duration_sec"] = {"kind": "constant", "value": 4.0}
    path = tmp_path_factory.mktemp("dr") / "short.yaml"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _settings(data_dir: Path) -> Settings:
    return Settings(_env_file=None, data_dir=data_dir)  # pyright: ignore[reportCallIssue]


def _config(dr: Path, **overrides: Any) -> Pass1Config:
    base: dict[str, Any] = {
        "n_episodes": 2,
        "run_seed": 3,
        "dr_spec": dr,
        "robot_models": ("franka_panda",),
        "task_types": ("pick_and_place",),
        "shard_size": 1,
        "workers": 0,
        "catalog_batch_size": 1,
    }
    base.update(overrides)
    return Pass1Config.model_validate(base)


class Committed:
    """One finished (committed, not catalogued) episode written by ``run_shard``."""

    def __init__(self, root: Path, dr: Path) -> None:
        self.cfg = _config(dr)
        self.settings = _settings(root / "data")
        create_run(self.settings.runs_dir, "pass1", self.cfg.identity(), run_id="rec").close()
        (spec0, *_rest) = plan_shards(self.cfg, "rec", self.settings)
        assert run_shard(spec0).status == "ok"
        self.job: EpisodeJob = spec0.jobs[0]
        self.paths = LakePaths.from_settings(self.settings)
        self.gt_path = local_path_from_uri(self.paths.ground_truth(self.job.episode_id))

    @contextmanager
    def patched_truth(self, edit: Callable[[dict[str, Any]], None]) -> Generator[None]:
        original = self.gt_path.read_bytes()
        truth = json.loads(original)
        edit(truth)
        self.gt_path.write_text(json.dumps(truth), encoding="utf-8")
        try:
            yield
        finally:
            self.gt_path.write_bytes(original)


@pytest.fixture(scope="module")
def committed(tmp_path_factory: pytest.TempPathFactory, short_dr: Path) -> Committed:
    return Committed(tmp_path_factory.mktemp("committed"), short_dr)


# ---------------------------------------------------------------------------- load_committed
def test_load_committed_accepts_an_intact_marker(committed: Committed) -> None:
    result = load_committed(committed.job, committed.paths, run_id="rec")
    assert result is not None and result.recovered
    assert result.record.episode_id == committed.job.episode_id


def test_load_committed_rejects_marker_of_other_run(committed: Committed) -> None:
    assert load_committed(committed.job, committed.paths, run_id="other") is None
    with committed.patched_truth(lambda t: t["episode"].update(run_id="other")):
        assert load_committed(committed.job, committed.paths, run_id="rec") is None


def test_load_committed_rejects_marker_of_other_seed(committed: Committed) -> None:
    with committed.patched_truth(lambda t: t["episode"].update(random_seed=committed.job.seed + 1)):
        assert load_committed(committed.job, committed.paths, run_id="rec") is None


def test_load_committed_rejects_marker_of_other_params(committed: Committed) -> None:
    def edit(truth: dict[str, Any]) -> None:
        truth["sampled_params"]["object_mass_kg"] = (
            float(truth["sampled_params"]["object_mass_kg"]) + 0.125
        )

    with committed.patched_truth(edit):
        assert load_committed(committed.job, committed.paths, run_id="rec") is None


def test_load_committed_rejects_marker_of_other_episode(committed: Committed) -> None:
    with committed.patched_truth(lambda t: t["episode"].update(episode_id="0" * 26)):
        assert load_committed(committed.job, committed.paths, run_id="rec") is None


def test_load_committed_needs_telemetry(committed: Committed) -> None:
    import shutil

    zarr_dir = local_path_from_uri(committed.paths.telemetry_zarr(committed.job.episode_id))
    parked = zarr_dir.with_name("telemetry.parked")
    zarr_dir.rename(parked)
    try:
        assert not exists(committed.paths.telemetry_zarr(committed.job.episode_id))
        assert load_committed(committed.job, committed.paths, run_id="rec") is None
    finally:
        if zarr_dir.exists():
            shutil.rmtree(zarr_dir)
        parked.rename(zarr_dir)
    assert load_committed(committed.job, committed.paths, run_id="rec") is not None


def test_load_committed_needs_model_xml(committed: Committed) -> None:
    xml = local_path_from_uri(committed.paths.mjcf(committed.job.episode_id))
    data = xml.read_bytes()
    xml.unlink()
    try:
        assert load_committed(committed.job, committed.paths, run_id="rec") is None
    finally:
        xml.write_bytes(data)


def test_ground_truth_and_record_carry_the_controller_config_digest(committed: Committed) -> None:
    truth = json.loads(read_bytes(committed.paths.ground_truth(committed.job.episode_id)))
    digest = controller_configs_sha256()
    assert len(digest) == 64
    assert truth["controller"]["config_sha256"] == digest
    assert truth["episode"]["controller_params"]["controller_configs_sha256"] == digest


# ------------------------------------------------------------------------ flush / commit order
def test_flush_appends_catalog_rows_before_marking_the_shard_done(
    tmp_path: Path, short_dr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(short_dr, n_episodes=1)
    settings = _settings(tmp_path / "data")

    def boom(self: Catalog, episodes: Any) -> None:
        raise RuntimeError("catalog append failed")

    with monkeypatch.context() as patch:
        patch.setattr(Catalog, "append_episodes", boom)
        with pytest.raises(RuntimeError, match="catalog append failed"):
            run_pass1(cfg, run_id="order", settings=settings)
    manifest = open_run(settings.runs_dir / "order")
    try:
        assert not manifest.is_done("shard-000000")
    finally:
        manifest.close()
    assert Catalog(LakePaths.from_settings(settings)).count_episodes() == 0

    summary = run_pass1(cfg, run_id="order", settings=settings)  # the episode is recovered
    assert summary.episodes_recovered == 1 and summary.episodes_done == 1
    assert Catalog(LakePaths.from_settings(settings)).count_episodes() == 1


def test_ground_truth_is_written_last(
    tmp_path: Path, short_dr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(short_dr, n_episodes=1)
    settings = _settings(tmp_path / "data")
    order: list[str] = []
    real_bytes = episode_mod.write_bytes
    real_episode = episode_mod.write_episode

    def spy_bytes(uri: str, data: bytes) -> None:
        order.append(uri.rsplit("/", 1)[-1])
        real_bytes(uri, data)

    def spy_episode(uri: str, *args: Any, **kwargs: Any) -> Any:
        order.append("telemetry.zarr")
        return real_episode(uri, *args, **kwargs)

    monkeypatch.setattr(episode_mod, "write_bytes", spy_bytes)
    monkeypatch.setattr(episode_mod, "write_episode", spy_episode)
    run_pass1(cfg, run_id="last", settings=settings)
    assert order[-1] == "ground_truth.json"
    assert order.count("ground_truth.json") == 1 and "telemetry.zarr" in order[:-1]


def test_failed_telemetry_write_leaves_no_commit_marker(
    tmp_path: Path, short_dr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(short_dr, n_episodes=1)
    settings = _settings(tmp_path / "data")
    create_run(settings.runs_dir, "pass1", cfg.identity(), run_id="torn").close()
    (spec0, *_rest) = plan_shards(cfg, "torn", settings)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(episode_mod, "write_episode", boom)
    with pytest.raises(OSError, match="disk full"):
        episode_mod.run_episode(
            spec0.jobs[0], cfg, LakePaths.from_settings(settings), run_id="torn"
        )
    paths = LakePaths.from_settings(settings)
    assert not exists(paths.ground_truth(spec0.jobs[0].episode_id))
    assert load_committed(spec0.jobs[0], paths, run_id="torn") is None


# ------------------------------------------------------------------------------- defaults
def test_default_max_penetration_is_ten_centimetres() -> None:
    assert Pass1Config().max_penetration_m == 0.1
