"""Frames of an ER agent attempt in the lake (``robosearch.sim._attempt.frames_io``; A-21).

The tree is published with ``meta.json`` as the commit marker; a reader sees all of it or none
of it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import JsonValue

from robosearch.schemas.uri import local_path_from_uri
from robosearch.sim._attempt.frames_io import (
    FramesIOError,
    StoredFrame,
    frames_committed,
    read_attempt_frames,
    write_attempt_frames,
)
from robosearch.sim._attempt.spec import rgb_sha256
from robosearch.sim.er_keyframes import decode_png_rgb8, encode_png_rgb8
from robosearch.storage.lake_paths import LakePaths

pytestmark = pytest.mark.unit

KEY = "fc0d2e706a0962f8f978a8d7c7f8a24f711089f381be31334197cb407c9a4fbc"
W, H = 32, 24


def _frames(n: int = 4, shift: int = 0) -> list[StoredFrame]:
    out: list[StoredFrame] = []
    for j in range(n):
        image = np.full((H, W, 3), (30 * j + shift) % 256, dtype=np.uint8)
        out.append(StoredFrame(encode_png_rgb8(image), 0.5 * j, rgb_sha256(image)))
    return out


@pytest.fixture
def lake(tmp_path: Path) -> LakePaths:
    return LakePaths(root=(tmp_path / "lake").as_uri())


def _dir(lake: LakePaths) -> Path:
    return local_path_from_uri(lake.agent_attempt_frames(KEY, W, H))


def test_round_trip(lake: LakePaths) -> None:
    assert not frames_committed(lake, KEY, W, H)
    assert read_attempt_frames(lake, KEY, W, H) is None
    write_attempt_frames(
        lake, KEY, _frames(), camera="third_person_cam", width=W, height=H,
        provenance={"gl_backend": "glfw", "mujoco_version": "3.3.0"},
    )  # fmt: skip
    assert frames_committed(lake, KEY, W, H)
    stored = read_attempt_frames(lake, KEY, W, H)
    assert stored is not None and stored.camera == "third_person_cam"
    assert [f.t_sec for f in stored.frames] == [0.0, 0.5, 1.0, 1.5]
    assert stored.provenance == {"gl_backend": "glfw", "mujoco_version": "3.3.0"}
    for frame in stored.frames:
        assert rgb_sha256(decode_png_rgb8(frame.png)) == frame.rgb_sha256
    assert sorted(p.name for p in _dir(lake).iterdir()) == [
        "frame_0.png",
        "frame_1.png",
        "frame_2.png",
        "frame_3.png",
        "meta.json",
    ]
    # the meta file names nothing about an outcome and no absolute path
    meta = (_dir(lake) / "meta.json").read_text()
    assert str(lake.root) not in meta
    for word in ("outcome", "task_success", "failure_mode", "duration"):
        assert word not in meta


def test_a_size_is_its_own_directory(lake: LakePaths) -> None:
    write_attempt_frames(lake, KEY, _frames(), camera="third_person_cam", width=W, height=H)
    assert read_attempt_frames(lake, KEY, 2 * W, 2 * H) is None
    assert not frames_committed(lake, KEY, 2 * W, 2 * H)


def test_republishing_replaces_the_set_atomically(lake: LakePaths) -> None:
    write_attempt_frames(lake, KEY, _frames(4, 0), camera="third_person_cam", width=W, height=H)
    write_attempt_frames(lake, KEY, _frames(2, 7), camera="third_person_cam", width=W, height=H)
    stored = read_attempt_frames(lake, KEY, W, H)
    assert stored is not None and len(stored.frames) == 2
    assert not (_dir(lake) / "frame_3.png").exists()  # nothing of the old set survives
    leftovers = [p for p in _dir(lake).parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_a_directory_without_the_marker_is_not_a_committed_set(lake: LakePaths) -> None:
    write_attempt_frames(lake, KEY, _frames(), camera="third_person_cam", width=W, height=H)
    (_dir(lake) / "meta.json").unlink()  # what a torn publish would look like
    assert not frames_committed(lake, KEY, W, H)
    assert read_attempt_frames(lake, KEY, W, H) is None


def test_inconsistent_sets_are_errors_never_defaults(lake: LakePaths) -> None:
    write_attempt_frames(lake, KEY, _frames(), camera="third_person_cam", width=W, height=H)
    directory = _dir(lake)
    meta = json.loads((directory / "meta.json").read_text())

    (directory / "frame_2.png").unlink()
    with pytest.raises(FramesIOError, match="missing"):
        read_attempt_frames(lake, KEY, W, H)

    bad_entry = {"file": "../x.png", "t_sec": 0.0, "rgb_sha256": "a" * 64}
    changes: list[dict[str, object]] = [
        {"attempt_key": "0" * 64},
        {"format": "other"},
        {"width": 99},
        {"frames": [bad_entry]},
    ]
    for change in changes:
        (directory / "meta.json").write_text(json.dumps({**meta, **change}))
        with pytest.raises(FramesIOError, match="inconsistent"):
            read_attempt_frames(lake, KEY, W, H)
    (directory / "meta.json").write_text("[1]")
    with pytest.raises(FramesIOError, match="inconsistent"):
        read_attempt_frames(lake, KEY, W, H)
    (directory / "meta.json").write_text(json.dumps({**meta, "frames": []}))
    with pytest.raises(FramesIOError, match="no frame"):
        read_attempt_frames(lake, KEY, W, H)


def _write(
    lake: LakePaths,
    frames: list[StoredFrame],
    key: str = KEY,
    provenance: dict[str, JsonValue] | None = None,
) -> None:
    write_attempt_frames(
        lake, key, frames, camera="third_person_cam", width=W, height=H, provenance=provenance
    )


def test_bad_frame_lists_are_refused_before_anything_is_written(lake: LakePaths) -> None:
    good = _frames()
    first = good[0]
    with pytest.raises(ValueError, match="frames"):
        _write(lake, [])
    with pytest.raises(ValueError, match="frames"):
        _write(lake, _frames(1) * 65)
    with pytest.raises(ValueError, match="times"):
        _write(lake, [good[1], good[0]])
    with pytest.raises(ValueError, match="times"):
        _write(lake, [StoredFrame(first.png, float("nan"), first.rgb_sha256)])
    with pytest.raises(ValueError, match="times"):
        _write(lake, [StoredFrame(first.png, -1.0, first.rgb_sha256)])
    with pytest.raises(ValueError, match="rgb_sha256"):
        _write(lake, [StoredFrame(first.png, 0.0, "xyz")])
    with pytest.raises(FramesIOError, match="absolute path"):
        _write(lake, good, provenance={"model": "/Users/someone/model.xml"})
    with pytest.raises(ValueError, match="attempt_key"):
        _write(lake, good, key="short")
    assert not (local_path_from_uri(lake.root) / "agent_attempts").exists()
    # equal times are fine (a very short attempt renders the same row twice)
    _write(lake, [first, first])


def test_initial_frames_live_in_their_own_store(lake: LakePaths) -> None:
    write_attempt_frames(
        lake, KEY, _frames(1), camera="third_person_cam", width=W, height=H, initial=True
    )
    assert frames_committed(lake, KEY, W, H, initial=True)
    assert not frames_committed(lake, KEY, W, H)  # the attempt store of the same key is untouched
    assert read_attempt_frames(lake, KEY, W, H) is None
    stored = read_attempt_frames(lake, KEY, W, H, initial=True)
    assert stored is not None and len(stored.frames) == 1 and stored.frames[0].t_sec == 0.0
    assert local_path_from_uri(lake.agent_initial_frames(KEY, W, H)).is_dir()
