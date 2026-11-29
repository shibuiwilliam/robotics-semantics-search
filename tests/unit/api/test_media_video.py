"""``GET|HEAD /v1/media/episodes/{id}/video/{camera}``: ranges, HEAD, streaming, containment."""

from __future__ import annotations

import os
import shutil
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
from fastapi.testclient import TestClient

from robosearch.api import routes_media
from robosearch.api.config import ApiConfig
from robosearch.storage.uri import open_read
from tests.unit.api.support import (
    CANARY_TEXT,
    EPISODE_A,
    EPISODE_B,
    episode_dir,
    lake_root,
    media_client,
    write_tiny_mp4,
)

pytestmark = pytest.mark.unit

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


@pytest.fixture
def lake(tmp_path: Path) -> Path:
    return lake_root(tmp_path)


@pytest.fixture
def mp4_bytes(lake: Path) -> bytes:
    """A REAL tiny mp4 as ``wrist_cam.mp4`` of episode A."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    return write_tiny_mp4(episode_dir(lake, EPISODE_A) / "wrist_cam.mp4")


@pytest.fixture
def client(tmp_path: Path, lake: Path) -> Iterator[TestClient]:
    with media_client(tmp_path, lake) as c:
        yield c


def url(episode: str = EPISODE_A, camera: str = "wrist_cam") -> str:
    return f"/v1/media/episodes/{episode}/video/{camera}"


# ------------------------------------------------------------------------------ whole file
@needs_ffmpeg
def test_full_file_200_with_range_support_advertised(client: TestClient, mp4_bytes: bytes) -> None:
    r = client.get(url())
    assert r.status_code == 200
    assert r.content == mp4_bytes
    assert r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-type"] == "video/mp4"
    assert int(r.headers["content-length"]) == len(mp4_bytes)
    assert mp4_bytes[4:8] == b"ftyp"  # it really is an mp4


# ------------------------------------------------------------------------------ ranges
@needs_ffmpeg
def test_range_returns_206_with_the_exact_bytes(client: TestClient, mp4_bytes: bytes) -> None:
    n = len(mp4_bytes)
    assert n > 600
    r = client.get(url(), headers={"Range": "bytes=100-299"})
    assert r.status_code == 206
    assert r.content == mp4_bytes[100:300]
    assert r.headers["content-range"] == f"bytes 100-299/{n}"
    assert r.headers["content-length"] == "200"
    assert r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-type"] == "video/mp4"


@needs_ffmpeg
def test_suffix_and_open_ended_and_clamped_ranges(client: TestClient, mp4_bytes: bytes) -> None:
    n = len(mp4_bytes)
    suffix = client.get(url(), headers={"Range": "bytes=-50"})
    assert suffix.status_code == 206
    assert suffix.content == mp4_bytes[-50:]
    assert suffix.headers["content-range"] == f"bytes {n - 50}-{n - 1}/{n}"

    open_ended = client.get(url(), headers={"Range": f"bytes={n - 7}-"})
    assert open_ended.status_code == 206 and open_ended.content == mp4_bytes[-7:]

    clamped = client.get(url(), headers={"Range": f"bytes={n - 3}-{n + 9999}"})
    assert clamped.status_code == 206 and clamped.content == mp4_bytes[-3:]
    assert clamped.headers["content-range"] == f"bytes {n - 3}-{n - 1}/{n}"

    first = client.get(url(), headers={"Range": "bytes=0-0"})
    assert first.status_code == 206 and first.content == mp4_bytes[:1]

    whole = client.get(url(), headers={"Range": "bytes=0-"})
    assert whole.status_code == 206 and whole.content == mp4_bytes


@needs_ffmpeg
@pytest.mark.parametrize(
    "header", ["bytes=999999-", "bytes=999999-9999999", "bytes=5-2", "bytes=-0", "bytes=x-y"]
)
def test_unsatisfiable_ranges_416_with_content_range_and_typed_error(
    client: TestClient, mp4_bytes: bytes, header: str
) -> None:
    r = client.get(url(), headers={"Range": header})
    assert r.status_code == 416
    assert r.headers["content-range"] == f"bytes */{len(mp4_bytes)}"
    assert r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["code"] == "range_not_satisfiable"


@needs_ffmpeg
@pytest.mark.parametrize("header", ["items=0-5", "bytes=0-1,5-6"])
def test_unknown_unit_and_multi_range_are_ignored(
    client: TestClient, mp4_bytes: bytes, header: str
) -> None:
    r = client.get(url(), headers={"Range": header})
    assert r.status_code == 200 and r.content == mp4_bytes


@needs_ffmpeg
def test_head_has_the_headers_and_no_body(client: TestClient, mp4_bytes: bytes) -> None:
    n = len(mp4_bytes)
    head = client.head(url())
    assert head.status_code == 200 and head.content == b""
    assert head.headers["content-length"] == str(n)
    assert head.headers["accept-ranges"] == "bytes"
    assert head.headers["content-type"] == "video/mp4"

    ranged = client.head(url(), headers={"Range": "bytes=10-19"})
    assert ranged.status_code == 206 and ranged.content == b""
    assert ranged.headers["content-length"] == "10"
    assert ranged.headers["content-range"] == f"bytes 10-19/{n}"

    bad = client.head(url(), headers={"Range": "bytes=999999-"})
    assert bad.status_code == 416


# ------------------------------------------------------------------------------ streaming
class _Spy:
    """Wraps the file handle of ``open_read`` and records every read size."""

    def __init__(self) -> None:
        self.reads: list[int] = []

    @contextmanager
    def open_read(self, uri: str) -> Generator[BinaryIO]:
        with open_read(uri) as handle:
            spy = self

            class Wrapper:
                def seek(self, pos: int) -> int:
                    return handle.seek(pos)

                def read(self, n: int = -1) -> bytes:
                    spy.reads.append(n)
                    return handle.read(n)

            yield Wrapper()  # type: ignore[misc]


def test_a_big_file_is_streamed_in_bounded_chunks(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = np.random.default_rng(0).bytes(1_000_000)
    (episode_dir(lake, EPISODE_B) / "third_person_cam.mp4").write_bytes(payload)
    spy = _Spy()
    monkeypatch.setattr(routes_media, "open_read", spy.open_read)
    config = ApiConfig(stream_chunk_bytes=4096)
    with media_client(tmp_path, lake, config=config) as c:
        r = c.get(url(EPISODE_B, "third_person_cam"))
        assert r.status_code == 200 and r.content == payload
        assert spy.reads and all(0 < n <= 4096 for n in spy.reads), set(spy.reads)
        assert len(spy.reads) >= len(payload) // 4096

        spy.reads.clear()
        part = c.get(url(EPISODE_B, "third_person_cam"), headers={"Range": "bytes=123456-654321"})
        assert part.status_code == 206 and part.content == payload[123456:654322]
        assert all(0 < n <= 4096 for n in spy.reads)
        assert sum(spy.reads) == 654322 - 123456


def test_an_empty_file_is_200_and_any_range_is_416(tmp_path: Path, lake: Path) -> None:
    (episode_dir(lake, EPISODE_B) / "wrist_cam.mp4").write_bytes(b"")
    with media_client(tmp_path, lake) as c:
        assert c.get(url(EPISODE_B)).status_code == 200
        assert c.get(url(EPISODE_B), headers={"Range": "bytes=0-"}).status_code == 416


# ------------------------------------------------------------------------------ not found
def test_missing_episode_unknown_camera_and_missing_file_are_404(
    client: TestClient, lake: Path
) -> None:
    episode_dir(lake, EPISODE_B)  # exists, but has no video
    for target in (url(EPISODE_B), url(EPISODE_A), url(camera="no_such_cam")):
        r = client.get(target)
        assert r.status_code == 404, target
        assert r.json()["code"] == "media_not_found"


def test_an_unlisted_camera_is_404_even_when_its_file_exists(tmp_path: Path, lake: Path) -> None:
    (episode_dir(lake, EPISODE_A) / "side_cam.mp4").write_bytes(CANARY_TEXT)
    (episode_dir(lake, EPISODE_A) / "wrist_cam.mp4").write_bytes(b"listed")
    with media_client(tmp_path, lake) as c:
        r = c.get(url(camera="side_cam"))
        assert r.status_code == 404 and r.json()["code"] == "media_not_found"
        assert CANARY_TEXT not in r.content
        assert c.get(url(camera="wrist_cam")).content == b"listed"


def test_a_directory_in_place_of_the_video_file_is_404(tmp_path: Path, lake: Path) -> None:
    (episode_dir(lake, EPISODE_A) / "wrist_cam.mp4").mkdir()
    with media_client(tmp_path, lake) as c:
        r = c.get(url())
        assert r.status_code == 404 and r.json()["code"] == "media_not_found"


def test_invalid_ids_and_cameras_are_422_typed_problems(client: TestClient) -> None:
    for target in (
        url(episode="not-a-ulid"),
        url(episode="%2e%2e"),
        url(camera="Wrist_Cam"),
        url(camera="a%2Fb"),
        url(camera="%2e%2e"),
        url(camera="wrist_cam.mp4"),
    ):
        r = client.get(target)
        assert r.status_code in (404, 422), target
        assert r.json()["code"] in {"invalid_request", "not_found", "media_not_found"}


# ------------------------------------------------------------------------------ containment
def test_traversal_attempts_never_read_a_file_outside_the_lake(tmp_path: Path, lake: Path) -> None:
    secret_dir = tmp_path / "outside"
    secret_dir.mkdir()
    (secret_dir / "wrist_cam.mp4").write_bytes(CANARY_TEXT)
    (tmp_path / "wrist_cam.mp4").write_bytes(CANARY_TEXT)
    attempts = [
        "/v1/media/episodes/../../../outside/video/wrist_cam",
        "/v1/media/episodes/%2e%2e%2f%2e%2e/video/wrist_cam",
        f"/v1/media/episodes/{EPISODE_A}/video/..%2f..%2foutside%2fwrist_cam",
        f"/v1/media/episodes/{EPISODE_A}/video/%2e%2e",
        f"/v1/media/episodes/{secret_dir}/video/wrist_cam",
        f"/v1/media/episodes/{EPISODE_A}/video/{secret_dir / 'wrist_cam'}",
        "/v1/media/episodes/..%5c..%5coutside/video/wrist_cam",
        f"/v1/media/episodes/{EPISODE_A}%00/video/wrist_cam",
    ]
    with media_client(tmp_path, lake) as c:
        for target in attempts:
            r = c.get(target)
            assert 400 <= r.status_code < 500, (target, r.status_code)
            assert CANARY_TEXT not in r.content, target
            assert str(tmp_path) not in r.text, target


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_a_symlink_that_escapes_the_lake_is_refused_like_a_missing_file(
    tmp_path: Path, lake: Path
) -> None:
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(CANARY_TEXT)
    ep = episode_dir(lake, EPISODE_A)
    os.symlink(outside, ep / "wrist_cam.mp4")
    # a directory symlink too: the whole episode dir points outside the lake
    outside_dir = tmp_path / "outside_episode"
    outside_dir.mkdir()
    (outside_dir / "third_person_cam.mp4").write_bytes(CANARY_TEXT)
    os.symlink(outside_dir, lake / "episodes" / EPISODE_B)
    with media_client(tmp_path, lake) as c:
        for target, headers in (
            (url(EPISODE_A), {}),
            (url(EPISODE_A), {"Range": "bytes=0-9"}),
            (url(EPISODE_B, "third_person_cam"), {}),
        ):
            r = c.get(target, headers=headers)
            assert r.status_code == 404, target
            assert r.json()["code"] == "media_not_found"
            assert CANARY_TEXT not in r.content
            assert "outside" not in r.text


@needs_ffmpeg
@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_a_symlink_that_stays_inside_the_lake_is_served(
    tmp_path: Path, lake: Path, mp4_bytes: bytes
) -> None:
    link = episode_dir(lake, EPISODE_B) / "wrist_cam.mp4"
    os.symlink(episode_dir(lake, EPISODE_A) / "wrist_cam.mp4", link)
    with media_client(tmp_path, lake) as c:
        r = c.get(url(EPISODE_B))
        assert r.status_code == 200 and r.content == mp4_bytes


def test_the_second_media_root_is_searched(tmp_path: Path, lake: Path) -> None:
    shared = tmp_path / "shared_lake"
    (shared / "episodes").mkdir(parents=True)
    payload = b"shared-root-bytes" * 10
    (episode_dir(shared, EPISODE_B) / "wrist_cam.mp4").write_bytes(payload)
    from fastapi.testclient import TestClient as TC

    from robosearch.api.app import create_app
    from robosearch.settings import Settings

    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[lake, shared])
    with TC(app) as c:
        assert c.get(url(EPISODE_B)).content == payload
