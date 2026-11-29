"""``GET /v1/media/episodes/{id}/telemetry``: slices by ``time``, allow-list, caps, containment."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from robosearch.api.config import ApiConfig
from robosearch.api.routes_media import TELEMETRY_ARRAYS
from robosearch.schemas.raw import C_CANON
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage import zarr_store as zs
from robosearch.storage.uri import join
from tests.unit.api.support import (
    CANARY_TEXT,
    EPISODE_A,
    EPISODE_B,
    episode_dir,
    lake_root,
    media_client,
    write_telemetry,
)
from tests.unit.storage.test_zarr_store import make_arrays

pytestmark = pytest.mark.unit

STEPS = 2500  # 5.0 s at 500 Hz, time[k] = k * 0.002


@pytest.fixture
def lake(tmp_path: Path) -> Path:
    return lake_root(tmp_path)


@pytest.fixture
def arrays(lake: Path) -> zs.EpisodeArrays:
    return write_telemetry(lake, EPISODE_A, steps=STEPS)


@pytest.fixture
def client(tmp_path: Path, lake: Path, arrays: zs.EpisodeArrays) -> Iterator[TestClient]:
    del arrays
    with media_client(tmp_path, lake) as c:
        yield c


def get(client: TestClient, names: str, t0: float, t1: float, episode: str = EPISODE_A) -> Response:
    return client.get(
        f"/v1/media/episodes/{episode}/telemetry",
        params={"arrays": names, "start_sec": t0, "end_sec": t1},
    )


def test_slice_equals_the_zarr_contents_by_time(
    client: TestClient, arrays: zs.EpisodeArrays
) -> None:
    r = get(client, "qpos,canonical_50hz,ctrl", 1.0, 2.0)
    assert r.status_code == 200, r.text
    body = r.json()
    t = np.array(body["time"]["500hz"], dtype=np.float64)
    lo, hi = np.searchsorted(arrays.time, [1.0, 2.0], side="left")
    np.testing.assert_array_equal(t, arrays.time[lo:hi])  # exact: float64 round-trips in JSON
    assert body["arrays"]["qpos"]["axis"] == "500hz"
    qpos = np.array(body["arrays"]["qpos"]["values"], dtype=np.float32)
    np.testing.assert_array_equal(qpos, arrays.qpos[lo:hi])
    np.testing.assert_array_equal(
        np.array(body["arrays"]["ctrl"]["values"], dtype=np.float32), arrays.ctrl[lo:hi]
    )
    assert body["arrays"]["qpos"]["shape"] == [hi - lo, arrays.qpos.shape[1]]

    # the 50 Hz canonical array on ITS OWN time axis (labels time[10 i]); not index arithmetic
    labels = zs.downsampled_time(arrays.time)
    lo50, hi50 = np.searchsorted(labels, [1.0, 2.0], side="left")
    t50 = np.array(body["time"]["50hz"], dtype=np.float64)
    np.testing.assert_array_equal(t50, labels[lo50:hi50])
    canon50 = np.array(body["arrays"]["canonical_50hz"]["values"], dtype=np.float32)
    assert canon50.shape == (hi50 - lo50, C_CANON)
    np.testing.assert_array_equal(canon50, zs.block_mean_downsample(arrays.canonical)[lo50:hi50])
    assert body["episode_id"] == EPISODE_A


def test_time_is_strictly_inside_the_half_open_window(
    client: TestClient, arrays: zs.EpisodeArrays
) -> None:
    for t0, t1 in ((1.0003, 2.0007), (0.0, 0.1), (4.5, 99.0)):
        body = get(client, "qpos", t0, t1).json()
        t = np.array(body["time"]["500hz"])
        assert len(t) > 0
        assert (t >= t0 - 1e-9).all() and (t < t1).all(), (t0, t1)
        # nothing is skipped: the slice is exactly every stored step inside the window
        expected = arrays.time[(arrays.time >= t0 - 1e-9) & (arrays.time < t1 - 1e-9)]
        np.testing.assert_array_equal(t, expected)
    # boundary values are stored times: start is INCLUDED, end is EXCLUDED
    body = get(client, "qpos", 1.0, 1.01).json()
    t = body["time"]["500hz"]
    assert t[0] == float(arrays.time[500]) and t[-1] < 1.01 and len(t) == 5
    assert float(arrays.time[505]) not in t


def test_a_window_without_samples_is_an_empty_slice(client: TestClient) -> None:
    body = get(client, "qpos,canonical_50hz", 100.0, 101.0).json()
    assert body["time"]["500hz"] == [] and body["arrays"]["qpos"]["values"] == []
    assert body["time"]["50hz"] == []


def test_default_array_is_canonical_50hz(client: TestClient) -> None:
    r = client.get(
        f"/v1/media/episodes/{EPISODE_A}/telemetry", params={"start_sec": 0, "end_sec": 1}
    )
    assert r.status_code == 200 and list(r.json()["arrays"]) == ["canonical_50hz"]
    assert "500hz" not in r.json()["time"]


def test_array_allow_list(client: TestClient) -> None:
    documented = {"qpos", "qvel", "qacc", "ctrl", "act", "actuator_force", "sensordata"}
    documented |= {"canonical", "canonical_50hz", "contact_summary", "mocap_pos", "mocap_quat"}
    assert set(TELEMETRY_ARRAYS) == documented
    for name in sorted(set(TELEMETRY_ARRAYS) - {"mocap_pos", "mocap_quat"}):
        assert get(client, name, 0.0, 0.02).status_code == 200, name
    for bad in (
        "time",
        "frame_timestamps_sec",
        "../qpos",
        "zarr.json",
        "qpos,evil",
        "QPOS",
        "/etc/passwd",
    ):
        r = get(client, bad, 0.0, 1.0)
        assert r.status_code == 422, bad
        assert r.json()["code"] == "unknown_array", bad
    assert get(client, " , ", 0.0, 1.0).json()["code"] == "invalid_arrays"


def test_a_telemetry_path_that_is_a_file_not_a_store_is_404(tmp_path: Path, lake: Path) -> None:
    (episode_dir(lake, EPISODE_B) / "telemetry.zarr").write_bytes(CANARY_TEXT)
    with media_client(tmp_path, lake) as c:
        r = get(c, "canonical_50hz", 0.0, 1.0, EPISODE_B)
        assert r.status_code == 404 and r.json()["code"] == "media_not_found"
        assert CANARY_TEXT not in r.content


def test_optional_arrays_that_the_episode_lacks_are_404(client: TestClient) -> None:
    r = get(client, "mocap_pos", 0.0, 1.0)  # allowed name, but this scene has no mocap bodies
    assert r.status_code == 404 and r.json()["code"] == "array_not_found"


def test_row_cap_is_enforced_before_reading(tmp_path: Path, lake: Path) -> None:
    write_telemetry(lake, EPISODE_A, steps=STEPS)
    config = ApiConfig(telemetry_max_rows=300, telemetry_max_values=10_000_000)
    with media_client(tmp_path, lake, config=config) as c:
        assert get(c, "qpos", 0.0, 0.5).status_code == 200  # 250 rows
        big = get(c, "qpos", 0.0, 1.0)  # 500 rows
        assert big.status_code == 413 and big.json()["code"] == "window_too_large"
        assert get(c, "canonical_50hz", 0.0, 5.0).status_code == 200  # 250 rows at 50 Hz
        assert get(c, "canonical_50hz,qpos", 0.0, 5.0).status_code == 413


def test_row_cap_is_inclusive_at_the_boundary(tmp_path: Path, lake: Path) -> None:
    write_telemetry(lake, EPISODE_A, steps=STEPS)
    config = ApiConfig(telemetry_max_rows=250, telemetry_max_values=10_000_000)
    with media_client(tmp_path, lake, config=config) as c:
        assert get(c, "qpos", 0.0, 0.5).status_code == 200  # exactly 250 rows
        assert get(c, "qpos", 0.0, 0.502).status_code == 413  # 251 rows


def test_the_50hz_row_cap_applies_when_only_50hz_arrays_are_asked_for(
    tmp_path: Path, lake: Path
) -> None:
    """500 steps (1 s) hold 51 rows at 50 Hz: over a cap of 20, refused BEFORE the read."""
    write_telemetry(lake, EPISODE_A, steps=STEPS)
    config = ApiConfig(telemetry_max_rows=20, telemetry_max_values=10_000_000)
    with media_client(tmp_path, lake, config=config) as c:
        r = get(c, "canonical_50hz", 0.0, 1.0)
        assert r.status_code == 413 and r.json()["code"] == "window_too_large"
        assert get(c, "canonical_50hz", 0.0, 0.3).status_code == 200  # 150 steps -> 16 rows


def test_value_cap_is_inclusive_at_the_boundary(tmp_path: Path, lake: Path) -> None:
    write_telemetry(lake, EPISODE_A, steps=STEPS)
    with media_client(
        tmp_path, lake, config=ApiConfig(telemetry_max_rows=5000, telemetry_max_values=4500)
    ) as c:
        assert get(c, "qpos", 0.0, 1.0).status_code == 200  # 500 x 9 == 4500 values
    with media_client(
        tmp_path, lake, config=ApiConfig(telemetry_max_rows=5000, telemetry_max_values=4499)
    ) as c:
        assert get(c, "qpos", 0.0, 1.0).status_code == 413


def test_value_cap_is_enforced(tmp_path: Path, lake: Path) -> None:
    write_telemetry(lake, EPISODE_A, steps=STEPS)
    config = ApiConfig(telemetry_max_rows=5000, telemetry_max_values=1000)
    with media_client(tmp_path, lake, config=config) as c:
        assert get(c, "act", 0.0, 1.0).status_code == 200  # zero columns: no values at all
        r = get(c, "qpos", 0.0, 1.0)  # 500 x 9 values
        assert r.status_code == 413 and r.json()["code"] == "window_too_large"


def test_default_caps_serve_two_seconds_of_every_array(client: TestClient) -> None:
    names = ",".join(sorted(set(TELEMETRY_ARRAYS) - {"mocap_pos", "mocap_quat"}))
    assert get(client, names, 0.0, 2.0).status_code == 200


@pytest.mark.parametrize(
    ("t0", "t1"), [(2.0, 1.0), (1.0, 1.0), ("nan", 1.0), (0.0, "inf"), ("abc", 1.0)]
)
def test_invalid_windows_are_422(client: TestClient, t0: object, t1: object) -> None:
    r = client.get(
        f"/v1/media/episodes/{EPISODE_A}/telemetry",
        params={"arrays": "qpos", "start_sec": str(t0), "end_sec": str(t1)},
    )
    assert r.status_code == 422
    assert r.json()["code"] in {"invalid_window", "invalid_request"}


def test_missing_window_parameters_are_422(client: TestClient) -> None:
    r = client.get(f"/v1/media/episodes/{EPISODE_A}/telemetry", params={"arrays": "qpos"})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"


def test_unknown_episode_and_bad_ids(client: TestClient) -> None:
    assert get(client, "qpos", 0, 1, episode=EPISODE_B).status_code == 404
    assert get(client, "qpos", 0, 1, episode="not-a-ulid").status_code == 422
    assert get(client, "qpos", 0, 1, episode="%2e%2e").status_code in (404, 422)


def test_non_finite_values_become_null(tmp_path: Path, lake: Path) -> None:
    # a diverged rollout legitimately stores NaN / inf: rewrite the episode with some
    base = make_arrays(100)
    qpos = base.qpos.copy()
    qpos[3, 1] = np.nan
    qpos[4, 2] = np.inf
    broken = zs.EpisodeArrays.from_buffers(
        time=base.time,
        qpos=qpos,
        qvel=base.qvel,
        qacc=base.qacc,
        ctrl=base.ctrl,
        act=base.act,
        actuator_force=base.actuator_force,
        sensordata=base.sensordata,
        canonical=base.canonical,
        contact_summary=base.contact_summary,
    )
    ep = episode_dir(lake, EPISODE_A)
    zs.write_episode(join(uri_from_local_path(ep), "telemetry.zarr"), broken, episode_id=EPISODE_A)
    with media_client(tmp_path, lake) as c:
        r = get(c, "qpos", 0.0, 0.2)
        assert r.status_code == 200  # strict JSON: no NaN literal
        values = r.json()["arrays"]["qpos"]["values"]
        assert values[3][1] is None and values[4][2] is None
        assert values[3][0] == pytest.approx(float(qpos[3, 0]))
        assert r.json()["nonfinite"] == "null"


# ------------------------------------------------------------------------------ containment
def test_traversal_and_absolute_episode_ids_never_read_outside_the_lake(
    tmp_path: Path, lake: Path, arrays: zs.EpisodeArrays
) -> None:
    del arrays
    outside = tmp_path / "outside" / "telemetry.zarr"
    outside.mkdir(parents=True)
    (outside / "zarr.json").write_bytes(CANARY_TEXT)
    with media_client(tmp_path, lake) as c:
        for episode in (
            "..%2f..%2foutside",
            "%2e%2e",
            "..",
            str(tmp_path / "outside").replace("/", "%2F"),
            f"{EPISODE_A}%00",
            f"{EPISODE_A}/../../outside",
        ):
            r = c.get(
                f"/v1/media/episodes/{episode}/telemetry",
                params={"arrays": "qpos", "start_sec": 0, "end_sec": 1},
            )
            assert 400 <= r.status_code < 500, (episode, r.status_code)
            assert CANARY_TEXT not in r.content
            assert str(tmp_path) not in r.text


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_a_telemetry_store_symlinked_outside_the_lake_is_refused(
    tmp_path: Path, lake: Path
) -> None:
    secret = tmp_path / "secret_episode"
    zs.write_episode(
        uri_from_local_path(secret / "telemetry.zarr"),
        write_arrays(),
        episode_id=EPISODE_B,
    )
    (secret / "telemetry.zarr" / "CANARY.txt").write_bytes(CANARY_TEXT)
    ep = episode_dir(lake, EPISODE_B)
    os.symlink(secret / "telemetry.zarr", ep / "telemetry.zarr")
    with media_client(tmp_path, lake) as c:
        r = get(c, "qpos", 0.0, 1.0, episode=EPISODE_B)
        assert r.status_code == 404 and r.json()["code"] == "media_not_found"
        assert CANARY_TEXT not in r.content and "secret" not in r.text


def write_arrays() -> zs.EpisodeArrays:
    return make_arrays(200)
