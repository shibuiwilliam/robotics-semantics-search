"""A storage error while resuming is never read as "not committed" (ADR-0015, ADR-0018).

Only a missing object (``FileNotFoundError``) or an unreadable *content* (torn JSON) means that
an episode must be simulated again. A permission error, a server failure or a time-out must fail
the shard and leave the committed episode untouched: re-simulating would first delete its commit
markers. Hermetic: ``tmp_path`` for the local lake, an in-memory object store for ``s3://``.
"""

from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings, settings_override
from robosearch.sim._pass1 import episode as episode_mod
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim.controllers import Controller, make_controller
from robosearch.sim.pass1_physics import episode_jobs, run_pass1
from robosearch.storage.catalog import Catalog
from robosearch.storage.errors import StorageError
from robosearch.storage.lake_paths import LakePaths
from tests.unit.storage.remote_support import ROOT, FakeObjectStore, store

pytestmark = pytest.mark.unit

__all__ = ["store"]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DR = REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml"


def _config(tmp_path: Path) -> Pass1Config:
    raw = yaml.safe_load(DEFAULT_DR.read_text(encoding="utf-8"))
    raw["params"]["duration_sec"] = {"kind": "constant", "value": 4.0}
    dr = tmp_path / "short.yaml"
    dr.write_text(json.dumps(raw), encoding="utf-8")
    return Pass1Config.model_validate(
        {
            "n_episodes": 1,
            "run_seed": 13,
            "dr_spec": dr,
            "robot_models": ("franka_panda",),
            "workers": 0,
            "max_steps": 30,
        }
    )


class Counting:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(
        self, robot_model: str, task_type: str, params: Mapping[str, object]
    ) -> Controller:
        self.calls += 1
        return make_controller(robot_model, task_type, params)


def _commit_without_catalog_row(
    config: Pass1Config, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished episode whose shard is not done (the catalog append failed)."""

    def boom(self: Catalog, episodes: Any) -> None:
        raise RuntimeError("catalog append failed")

    with monkeypatch.context() as patch:
        patch.setattr(Catalog, "append_episodes", boom)
        with pytest.raises(RuntimeError, match="catalog append failed"):
            run_pass1(config, run_id="r", settings=settings)


def _tree(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@contextmanager
def _unreadable(path: Path) -> Generator[None]:
    """Remove every permission of ``path`` for the duration (a real ``PermissionError``)."""
    mode = path.stat().st_mode
    path.chmod(0)
    try:
        yield
    finally:
        path.chmod(mode)


needs_unprivileged = pytest.mark.skipif(
    os.geteuid() == 0, reason="permissions do not restrict the superuser"
)


# ------------------------------------------------------------------------------- local lake
@needs_unprivileged
@pytest.mark.parametrize("what", ["marker", "episode_dir", "telemetry_dir"])
def test_a_permission_error_fails_the_shard_and_resimulates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    config = _config(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")  # pyright: ignore[reportCallIssue]
    _commit_without_catalog_row(config, settings, monkeypatch)
    paths = LakePaths.from_settings(settings)
    job = episode_jobs(config)[0]
    episode_dir = local_path_from_uri(paths.episode_dir(job.episode_id))
    target = {
        "marker": local_path_from_uri(paths.ground_truth(job.episode_id)),
        "episode_dir": episode_dir,
        "telemetry_dir": local_path_from_uri(paths.telemetry_zarr(job.episode_id)),
    }[what]
    before = _tree(episode_dir)
    counter = Counting()
    with _unreadable(target):
        with pytest.raises(PermissionError):
            episode_mod.load_committed(job, paths, run_id="r")
        summary = run_pass1(config, run_id="r", settings=settings, controller_factory=counter)
    assert summary.failed_shards == ["shard-000000"] and summary.episodes_done == 0
    assert counter.calls == 0, "a committed episode was simulated again"
    assert _tree(episode_dir) == before
    again = run_pass1(config, run_id="r", settings=settings, controller_factory=counter)
    assert again.episodes_recovered == 1 and counter.calls == 0


@needs_unprivileged
def test_run_episode_does_not_take_an_unreadable_marker_for_no_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The overwrite guard: "cannot tell which backend wrote this" must not mean "nobody"."""
    config = _config(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")  # pyright: ignore[reportCallIssue]
    _commit_without_catalog_row(config, settings, monkeypatch)
    paths = LakePaths.from_settings(settings)
    job = episode_jobs(config)[0]
    counter = Counting()
    with _unreadable(local_path_from_uri(paths.episode_dir(job.episode_id))):
        with pytest.raises(PermissionError):
            episode_mod.committed_backend(paths, job.episode_id)
        with pytest.raises(PermissionError):
            episode_mod.run_episode(job, config, paths, run_id="r", controller_factory=counter)
    assert counter.calls == 0


@pytest.mark.parametrize("missing", ["ground_truth.json", "model.xml", "telemetry.zarr/zarr.json"])
def test_a_missing_object_still_means_not_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    config = _config(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")  # pyright: ignore[reportCallIssue]
    _commit_without_catalog_row(config, settings, monkeypatch)
    paths = LakePaths.from_settings(settings)
    job = episode_jobs(config)[0]
    assert episode_mod.load_committed(job, paths, run_id="r") is not None
    (local_path_from_uri(paths.episode_dir(job.episode_id)) / missing).unlink()
    assert episode_mod.load_committed(job, paths, run_id="r") is None


def test_a_torn_marker_still_means_not_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")  # pyright: ignore[reportCallIssue]
    _commit_without_catalog_row(config, settings, monkeypatch)
    paths = LakePaths.from_settings(settings)
    job = episode_jobs(config)[0]
    marker = local_path_from_uri(paths.ground_truth(job.episode_id))
    for torn in (marker.read_bytes()[:40], b"\xff\xfe not text"):
        marker.write_bytes(torn)
        assert episode_mod.load_committed(job, paths, run_id="r") is None
        assert episode_mod.committed_backend(paths, job.episode_id) is None


# -------------------------------------------------------------------------------- s3:// lake
def _server_error() -> Exception:
    return OSError(errno.EIO, "InternalError (500): please try again")


def _fail_once(
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeObjectStore,
    method: str,
    suffix: str,
    error: Callable[[], Exception],
) -> list[str]:
    """Make the first ``method`` call on an object ending in ``suffix`` raise ``error()``."""
    real = getattr(fake.fs, method)
    hit: list[str] = []

    def wrapped(path: str, *args: Any, **kwargs: Any) -> Any:
        if not hit and str(path).endswith(suffix):
            hit.append(str(path))
            raise error()
        return real(path, *args, **kwargs)

    monkeypatch.setattr(fake.fs, method, wrapped)
    return hit


@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("open", "ground_truth.json"),
        ("info", "model.xml"),
        ("info", "telemetry.zarr/zarr.json"),
    ],
)
@pytest.mark.parametrize(
    "error",
    [_server_error, lambda: PermissionError("Access Denied."), lambda: StorageError("boom")],
    ids=["server-500", "access-denied", "storage-error"],
)
def test_a_transient_s3_error_fails_the_shard_without_touching_the_store(
    store: FakeObjectStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    suffix: str,
    error: Callable[[], Exception],
) -> None:
    config = _config(tmp_path)
    with settings_override(
        data_dir=tmp_path / "data", lake_uri=ROOT, s3_endpoint_url="http://127.0.0.1:1"
    ) as settings:
        _commit_without_catalog_row(config, settings, monkeypatch)
        paths = LakePaths.from_settings(settings)
        job = episode_jobs(config)[0]
        committed = store.objects_below(paths.episode_dir(job.episode_id))
        assert any(k.endswith("ground_truth.json") for k in committed)
        before_ops = list(store.ops)
        counter = Counting()
        with monkeypatch.context() as patch:
            hit = _fail_once(patch, store, method, suffix, error)
            summary = run_pass1(config, run_id="r", settings=settings, controller_factory=counter)
        assert hit, "the injected fault was never reached: the test exercises nothing"
        assert summary.failed_shards == ["shard-000000"] and summary.episodes_done == 0
        assert counter.calls == 0
        assert store.ops == before_ops, "the committed episode was modified"
        assert store.objects_below(paths.episode_dir(job.episode_id)) == committed
        again = run_pass1(config, run_id="r", settings=settings, controller_factory=counter)
        assert again.episodes_recovered == 1 and counter.calls == 0
