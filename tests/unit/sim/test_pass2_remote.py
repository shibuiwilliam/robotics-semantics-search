"""Pass 2 on a remote (``s3://``) lake and the lake binding of its ledger (ADR-0015).

Hermetic: an in-memory object store, a fake MuJoCo module and a fake worker target. The real
renderer against a real server is covered by ``tests/integration/test_s3_pipeline.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.settings import Settings, settings_override
from robosearch.sim.pass2_render import run_pass2
from robosearch.storage import run_manifest as rm
from robosearch.storage import zarr_store as zs
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from tests.unit.sim import _fake_shard_workers as fw
from tests.unit.sim.test_pass2_render import (
    CAMS,
    FakeMujoco,
    _config,  # pyright: ignore[reportPrivateUsage]
    _seed_catalog,  # pyright: ignore[reportPrivateUsage]
    make_episode_files,
    run_fake,
)
from tests.unit.storage.remote_support import (
    ROOT,
    FakeObjectStore,
    InjectedFault,
    local_tree,
    store,
)

pytestmark = pytest.mark.unit

__all__ = ["store"]


def _remote_episode(tmp_path: Path) -> tuple[LakePaths, LakePaths, str]:
    """The same synthetic Pass 1 episode in a local and in the remote lake."""
    local, episode_id, arrays = make_episode_files(tmp_path)
    remote = LakePaths(root=ROOT)
    zs.write_episode(remote.telemetry_zarr(episode_id), arrays, episode_id=episode_id)
    write_bytes(remote.mjcf(episode_id), b"<mujoco/>")
    return local, remote, episode_id


def test_render_on_a_remote_lake_stores_the_same_bytes_as_local(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    local, remote, episode_id = _remote_episode(tmp_path)
    here = run_fake(local, episode_id, FakeMujoco())
    there = run_fake(remote, episode_id, FakeMujoco())
    assert store.objects_below(remote.episode_dir(episode_id)) == local_tree(
        local_path_from_uri(local.episode_dir(episode_id))
    )
    for name in ("n_frames", "mp4_bytes", "depth_bytes", "seg_bytes", "max_ts_error_sec"):
        assert getattr(there, name) == getattr(here, name), name
    assert there.depth_bytes > 0 and there.seg_bytes > 0 and there.mp4_bytes > 0


@pytest.mark.parametrize("failing", ["_depth.zarr/c/0/0/0", "_seg.zarr/zarr.json", ".mp4"])
def test_a_failed_upload_leaves_the_episode_unfinished_and_a_retry_completes_it(
    store: FakeObjectStore, tmp_path: Path, failing: str
) -> None:
    local, remote, episode_id = _remote_episode(tmp_path)
    store.fail_put = lambda key: key.endswith(failing)
    with pytest.raises(InjectedFault):
        run_fake(remote, episode_id, FakeMujoco())
    with zs.open_telemetry(remote.telemetry_zarr(episode_id)) as reader:
        assert reader.camera_names() == ()  # the sync stamps come last: not "rendered"
    committed = store.objects_below(remote.episode_dir(episode_id))
    assert not any(k.endswith(failing) for k in committed)
    store.fail_put = lambda key: False
    run_fake(local, episode_id, FakeMujoco())
    run_fake(remote, episode_id, FakeMujoco())
    assert store.objects_below(remote.episode_dir(episode_id)) == local_tree(
        local_path_from_uri(local.episode_dir(episode_id))
    )


def test_run_pass2_on_a_remote_lake_is_resumable_and_writes_nothing_locally(
    store: FakeObjectStore, tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    with settings_override(
        data_dir=tmp_path / "data", lake_uri=ROOT, s3_endpoint_url="http://127.0.0.1:1", workers=2
    ) as settings:
        catalog = Catalog(LakePaths.from_settings(settings))
        ids = _seed_catalog(catalog, fixture_episodes[0], "ABC")
        first = run_pass2(_config(), run_id="run-fake", shard_target=fw.fake_render_shard)
        assert sorted(first.rendered) == sorted(ids) and not first.failed
        assert catalog.count_episodes(rendered=True) == 3
        before = list(store.ops)
        again = run_pass2(_config(), run_id="run-fake", shard_target=fw.fake_render_shard)
        assert again.rendered == () and again.n_shards == 0
        assert store.ops == before  # a second call writes no object
        assert not settings.lake_dir.exists()


def test_the_pass2_ledger_belongs_to_the_lake_of_the_given_settings(
    tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    """Explicit ``settings`` (not the process-wide ones) decide the ledger's lake."""
    data = tmp_path / "data"
    other = Settings(data_dir=data, lake_uri=uri_from_local_path(tmp_path / "other"), workers=2)
    default = Settings(data_dir=data, workers=2)
    for settings in (other, default):
        _seed_catalog(Catalog(LakePaths.from_settings(settings)), fixture_episodes[0], "AB")
    run_pass2(
        _config(),
        run_id="run-fake",
        settings=other,
        max_render=1,
        shard_target=fw.fake_render_shard,
    )
    assert rm.read_run_summary(data / "runs" / "pass2-run-fake").meta.lake_sha256 is not None
    with pytest.raises(rm.ConfigMismatchError, match="lake"):
        run_pass2(_config(), run_id="run-fake", settings=default, shard_target=fw.fake_render_shard)
    assert Catalog(LakePaths.from_settings(default)).count_episodes(rendered=True) == 0


def test_cameras_are_the_two_of_the_fake_scene() -> None:
    assert len(CAMS) == 2
