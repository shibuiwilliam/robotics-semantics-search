"""The frames of an ER agent attempt in the lake (no ``mujoco``; ADR-0023 A-21).

Layout (``LakePaths.agent_attempt_frames``)::

    agent_attempts/<attempt_key>/frames_<W>x<H>/
        frame_<j>.png     RGB uint8 (H, W, 3), the ``er-keyframes-v1`` PNG encoding
        meta.json         commit marker, written last: format, attempt key, camera, size, per
                          frame its file, time and pixel digest, and the provenance of the render

The directory is published as one tree (``storage.uri.publish_tree``, marker last): a reader sees
the old set or the new one, never a partial one. These files are what the model sees, so they hold
nothing derived from the physics outcome (no duration, step count or divergence flag); the sealed
outcome lives in ``agent_sealed/`` (``storage.agent_store``), which this module never touches.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from pydantic import JsonValue

from robosearch.schemas.er import canonical_json_bytes
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists, join, publish_tree, read_bytes

__all__ = [
    "FRAMES_FORMAT",
    "FramesIOError",
    "StoredFrame",
    "StoredFrames",
    "frames_committed",
    "read_attempt_frames",
    "write_attempt_frames",
]

FRAMES_FORMAT: Final[str] = "er-attempt-frames-v1"
_META_FILE: Final[str] = "meta.json"
_FRAME_NAME: Final[str] = "frame_{j}.png"
_FRAME_FILE: Final[re.Pattern[str]] = re.compile(r"^frame_[0-9]{1,3}\.png$")
_SHA256: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_MAX_FRAMES: Final[int] = 64
_PATH_LIKE: Final[re.Pattern[str]] = re.compile(r"(^|[\s'\"=])(/|~/|[A-Za-z]:[\\/])\S")


class FramesIOError(RuntimeError):
    """The frames of an attempt are inconsistent or must not be persisted (no paths in messages)."""


@dataclass(frozen=True, slots=True)
class StoredFrame:
    """One stored frame: PNG bytes, its time (a stored ``time`` value, invariant 2) and the digest
    of the decoded pixels (:func:`~robosearch.sim._attempt.spec.rgb_sha256`)."""

    png: bytes
    t_sec: float
    rgb_sha256: str


@dataclass(frozen=True, slots=True)
class StoredFrames:
    """The committed frames of one attempt, in order, with the provenance recorded at write."""

    attempt_key: str
    camera: str
    width: int
    height: int
    frames: tuple[StoredFrame, ...]
    provenance: Mapping[str, JsonValue]


def _uri(lake: LakePaths, attempt_key: str, width: int, height: int, initial: bool = False) -> str:
    if initial:  # ``attempt_key`` is then the initial-frame key of a scene
        return lake.agent_initial_frames(attempt_key, width, height)
    return lake.agent_attempt_frames(attempt_key, width, height)


def frames_committed(
    lake: LakePaths,
    attempt_key: str,
    width: int,
    height: int,
    *,
    initial: bool = False,
    camera: str | None = None,
) -> bool:
    """Whether the frames of ``attempt_key`` at this size are committed (``meta.json`` present).

    ``initial`` selects the initial-frame store of a scene (``agent_initial/``). The camera is in
    neither the attempt key nor the path: with ``camera`` given, a set stored for another camera
    is not committed for this one (see :func:`read_attempt_frames`).
    """
    meta_uri = join(_uri(lake, attempt_key, width, height, initial), _META_FILE)
    if camera is None:
        return exists(meta_uri)
    try:
        parsed: object = json.loads(read_bytes(meta_uri).decode("utf-8"))
    except FileNotFoundError:
        return False
    except ValueError:
        return True  # committed but unreadable: the reader reports it
    if not isinstance(parsed, dict):
        return True
    return cast("dict[str, object]", parsed).get("camera") == camera


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for key, item in cast("dict[object, object]", value).items():
            out += _strings(key) + _strings(item)
        return out
    if isinstance(value, (list, tuple)):
        return [t for item in cast("Sequence[object]", value) for t in _strings(item)]
    return []


def write_attempt_frames(
    lake: LakePaths,
    attempt_key: str,
    frames: Sequence[StoredFrame],
    *,
    camera: str,
    width: int,
    height: int,
    provenance: Mapping[str, JsonValue] | None = None,
    initial: bool = False,
) -> None:
    """Publish the frames of an attempt as one tree (PNG files, then ``meta.json``).

    Replaces an earlier set of the same key and size (the frames are deterministic).
    ``provenance`` must hold no absolute path (invariant 14).

    Raises:
        ValueError: no frame, too many, a bad time (not finite, negative or decreasing) or digest.
        FramesIOError: ``provenance`` holds a path-like string.
    """
    if not 1 <= len(frames) <= _MAX_FRAMES:
        raise ValueError(f"an attempt has 1 to {_MAX_FRAMES} frames, got {len(frames)}")
    times = [f.t_sec for f in frames]
    if any(not math.isfinite(t) or t < 0.0 for t in times) or any(
        b < a for a, b in itertools.pairwise(times)
    ):
        raise ValueError("frame times must be finite, non-negative and not decreasing")
    if any(_SHA256.fullmatch(f.rgb_sha256) is None for f in frames):
        raise ValueError("rgb_sha256 must be 64 lower-case hex digits")
    extra: dict[str, JsonValue] = dict(provenance or {})
    if any(_PATH_LIKE.search(text) is not None for text in _strings(extra)):
        raise FramesIOError("frame provenance holds an absolute path (invariant 14)")
    meta: dict[str, JsonValue] = {
        "format": FRAMES_FORMAT,
        "attempt_key": attempt_key,
        "camera": camera,
        "width": width,
        "height": height,
        "frames": [
            {"file": _FRAME_NAME.format(j=j), "t_sec": f.t_sec, "rgb_sha256": f.rgb_sha256}
            for j, f in enumerate(frames)
        ],
        "provenance": extra,
    }
    uri = _uri(lake, attempt_key, width, height, initial)
    with tempfile.TemporaryDirectory(prefix="robosearch-attempt-") as scratch:
        stage = Path(scratch) / "set"
        stage.mkdir()
        for j, frame in enumerate(frames):
            (stage / _FRAME_NAME.format(j=j)).write_bytes(frame.png)
        (stage / _META_FILE).write_bytes(canonical_json_bytes(meta) + b"\n")
        publish_tree(stage, uri, commit_marker=_META_FILE)


def read_attempt_frames(
    lake: LakePaths,
    attempt_key: str,
    width: int,
    height: int,
    *,
    initial: bool = False,
    camera: str | None = None,
) -> StoredFrames | None:
    """The committed frames of ``attempt_key``; ``None`` when not committed.

    The camera is part of neither the attempt key nor the path, so a set holds the frames of
    whichever camera wrote it last. With ``camera`` given, a set that was rendered by another
    camera counts as **not committed** (``None``): the caller renders it again and the new set
    replaces the old one (the frames and the sealed outcome are deterministic per key).

    Raises:
        FramesIOError: the set is committed but inconsistent (wrong key or size in ``meta.json``,
            unknown format, a missing or malformed frame entry).
    """
    uri = _uri(lake, attempt_key, width, height, initial)
    try:
        raw = read_bytes(join(uri, _META_FILE))
    except FileNotFoundError:
        return None
    try:
        parsed: object = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("meta is not an object")
        meta = cast("dict[str, Any]", parsed)
        if (
            meta.get("format") != FRAMES_FORMAT
            or meta.get("attempt_key") != attempt_key
            or meta.get("width") != width
            or meta.get("height") != height
        ):
            raise ValueError("meta does not describe this attempt")
        entries = cast("list[dict[str, Any]]", meta["frames"])
        frames: list[StoredFrame] = []
        for entry in entries:
            name = str(entry["file"])
            if _FRAME_FILE.fullmatch(name) is None:
                raise ValueError("bad frame file name")
            frames.append(
                StoredFrame(
                    png=read_bytes(join(uri, name)),
                    t_sec=float(entry["t_sec"]),
                    rgb_sha256=str(entry["rgb_sha256"]),
                )
            )
        raw_provenance = cast("dict[str, JsonValue]", meta.get("provenance") or {})
        provenance: Mapping[str, JsonValue] = dict(raw_provenance)
        stored_camera = str(meta["camera"])
    except (ValueError, KeyError, TypeError) as exc:
        raise FramesIOError(
            f"attempt frames of {attempt_key[:12]} are inconsistent ({type(exc).__name__})"
        ) from None
    except FileNotFoundError:
        raise FramesIOError(
            f"attempt frames of {attempt_key[:12]} are committed but a frame file is missing"
        ) from None
    if not frames:
        raise FramesIOError(f"attempt frames of {attempt_key[:12]} hold no frame")
    if camera is not None and camera != stored_camera:
        return None
    return StoredFrames(
        attempt_key=attempt_key,
        camera=stored_camera,
        width=width,
        height=height,
        frames=tuple(frames),
        provenance=provenance,
    )
