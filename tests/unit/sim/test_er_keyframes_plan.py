"""P7-S1 unit tests of the renderer-free parts of the keyframe renderer (``sim.er_keyframes``).

Target resolution (stored-time rule), the lake layout and the PNG container. The renderer itself
is covered by ``tests/sim_smoke/test_er_keyframes.py`` (real GL, heavy lock).
"""

from __future__ import annotations

import importlib
from typing import Any, cast

import numpy as np
import pytest

from robosearch.sim.er_keyframes import (
    FORMAT,
    KeyframeRequest,
    decode_png_rgb8,
    encode_png_rgb8,
    er_frames_uri,
    resolve_steps,
)
from robosearch.storage.lake_paths import LakePaths

EPISODE = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"


def test_resolve_steps_from_times_uses_the_nearest_stored_step() -> None:
    time_sec = np.arange(501, dtype=np.float64) * 0.002
    steps = resolve_steps(time_sec, times_sec=(0.0, 0.5, 0.2501, 0.0))
    # sorted, unique; 0.2501 -> step 125 (0.250), 0.5 -> step 250
    assert steps.tolist() == [0, 125, 250]
    assert steps.dtype == np.int64


def test_resolve_steps_from_steps_validates_range_and_dedupes() -> None:
    time_sec = np.arange(11, dtype=np.float64) * 0.002
    assert resolve_steps(time_sec, steps=(10, 3, 3)).tolist() == [3, 10]
    with pytest.raises(ValueError, match="step"):
        resolve_steps(time_sec, steps=(11,))
    with pytest.raises(ValueError, match="step"):
        resolve_steps(time_sec, steps=(-1,))


def test_resolve_steps_needs_exactly_one_of_times_or_steps() -> None:
    time_sec = np.arange(11, dtype=np.float64) * 0.002
    with pytest.raises(ValueError, match="exactly one"):
        resolve_steps(time_sec)
    with pytest.raises(ValueError, match="exactly one"):
        resolve_steps(time_sec, times_sec=(0.0,), steps=(0,))
    with pytest.raises(ValueError, match="empty"):
        resolve_steps(time_sec, times_sec=())
    with pytest.raises(ValueError, match="outside"):
        resolve_steps(time_sec, times_sec=(5.0,))
    with pytest.raises(ValueError, match="finite"):
        resolve_steps(time_sec, times_sec=(float("nan"),))


def test_er_frames_uri_layout_and_validation(tmp_path: object) -> None:
    paths = LakePaths(root="file:///lake")
    uri = er_frames_uri(paths, EPISODE, "third_person_cam", 640, 480)
    assert uri == f"file:///lake/episodes/{EPISODE}/er_frames/third_person_cam_640x480"
    with pytest.raises(ValueError, match="camera"):
        er_frames_uri(paths, EPISODE, "../evil", 320, 240)
    with pytest.raises(ValueError, match="size"):
        er_frames_uri(paths, EPISODE, "third_person_cam", 0, 240)
    with pytest.raises(ValueError, match="ULID"):
        er_frames_uri(paths, "not-an-id", "third_person_cam", 320, 240)


def test_request_validates_its_fields() -> None:
    KeyframeRequest(EPISODE, times_sec=(0.0,))
    with pytest.raises(ValueError, match="exactly one"):
        KeyframeRequest(EPISODE)
    with pytest.raises(ValueError, match="camera"):
        KeyframeRequest(EPISODE, camera="Bad Cam", steps=(0,))
    with pytest.raises(ValueError, match="size"):
        KeyframeRequest(EPISODE, width=1, steps=(0,))


def test_png_round_trip_is_lossless_and_readable_by_imageio() -> None:
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    data = encode_png_rgb8(rgb)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert encode_png_rgb8(rgb) == data  # deterministic bytes
    np.testing.assert_array_equal(decode_png_rgb8(data), rgb)
    iio: Any = importlib.import_module("imageio.v3")
    np.testing.assert_array_equal(np.asarray(iio.imread(data, extension=".png")), rgb)


def test_png_codec_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="uint8"):
        encode_png_rgb8(cast("Any", np.zeros((4, 4, 3), dtype=np.float32)))
    with pytest.raises(ValueError, match="shape"):
        encode_png_rgb8(np.zeros((4, 4), dtype=np.uint8))
    good = encode_png_rgb8(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="PNG"):
        decode_png_rgb8(b"nope" + good)
    corrupt = bytearray(good)
    corrupt[-20] ^= 0xFF  # inside the IDAT payload or its CRC
    with pytest.raises(ValueError, match=r"CRC|corrupt|decompress"):
        decode_png_rgb8(bytes(corrupt))


def test_format_tag_is_versioned() -> None:
    assert FORMAT == "er-keyframes-v1"
