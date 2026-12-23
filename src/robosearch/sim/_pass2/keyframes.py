"""Selective keyframe renderer (Phase 7, ADR-0023 D-2, spec 4.8.7): a few stored steps, any size.

L2 (``sim``): imports ``schemas``, ``storage`` and ``sim`` siblings only; MuJoCo only through
:func:`robosearch.sim.import_mujoco` (invariant 4, ``MUJOCO_GL`` from
``sim.configure_mujoco_gl()`` as everywhere else). The public names are re-exported by
:mod:`robosearch.sim.er_keyframes`; this module is the implementation.

What it is for: the ER pipeline needs frames Pass 2 did not render (the t = 0 frame of family
members that were not selected for Pass 2, a 640 x 480 re-render for the resolution ablation).
Given an episode and stored-time targets it replays exactly those steps and writes RGB, the
segmentation ids and the depth for them.

Flow (one :func:`render_keyframes` call)::

    parent:  read the stored time axis -> targets -> nearest stored step (searchsorted, ties to the
             lowest index) -> union with an already published set of the same camera and size;
             if that set already covers the request nothing is spawned (resumable, idempotent)
    worker:  one spawned ``multiprocessing.Process`` (``_pass2.shards``, ADR-0007; never the
             caller, never a thread, invariant 10) per bounded shard of episodes
             with mujoco.Renderer(...):                       # a ``with`` block (invariant 10)
                 per step: restore qpos / qvel / act / ctrl / mocap, data.time = time[step]
                           mj_forward -> update_scene -> render rgb, depth, segmentation
             stage everything in a local temp dir, then publish the whole directory atomically

Replay is the same procedure as Pass 2 (same restore, same ``mj_forward`` before every
``update_scene``, same render calls and the same encodings below), so at the SAME camera and size
the segmentation and depth of a keyframe are bit-identical to the stored ones at the same step
(tested in ``tests/sim_smoke/test_er_keyframes.py``). Invariant 2: a frame's persisted time is the
exact ``time`` of its stored step (never ``k / fps``); invariant 5: ``mj_forward`` precedes every
render.

On-disk format ``er-keyframes-v1`` (decision: PNG + Zarr + JSON, no video container). A keyframe
set is a *directory*, because (a) ER requests are PNG-encoded frames (ADR-0023 D-1), so PNG needs no
re-encode and is lossless; (b) a handful of frames per set makes a GOP-based MP4 pointless and
costs a decode; (c) the segmentation and depth reuse the lake's lossless Zarr image stores
(``storage.video_io``), so readers of Pass 2 data read these the same way::

    episodes/<episode_id>/er_frames/<camera>_<W>x<H>/
        meta.json                  commit marker, written last (format, ids, size, provenance)
        frame_timestamps_sec.json  {"frame_timestamps_sec": [...], "step_index": [...]}: strictly
                                   increasing exact stored ``time`` values (float64) and the index
                                   of each frame's step in the stored time axis
        rgb_0000.png ...           RGB uint8 (H, W, 3), 8-bit truecolor PNG, frame j = rgb_<j:04d>
        seg.zarr                   int32 (F, H, W): geom id; -1 background; -2 non-geom object
        depth.zarr                 uint16 (F, H, W): millimetres, 0 = background / no measurement

The ``frame_timestamps_sec`` file is this set's own timestamp record (the lake's
``frame_timestamps_sec/<camera>`` array in ``telemetry.zarr`` belongs to the Pass 2 video and is
never touched). Frame ``j`` of every file is the same step. Atomic publish: the directory is
built in a local scratch directory and moved into place with ``storage.uri.publish_tree`` (local:
copy + rename with the old set moved aside; remote: the commit marker ``meta.json`` last), so a
reader sees the old set or the new one, never a partial one; a killed worker leaves nothing
visible (stale ``.<8 hex>.tmp`` entries are swept before the next render). Concurrent renders of
one episode are not supported (stages run sequentially, CLAUDE.md 2.1).

Sets grow by union: asking for steps the published set does not hold re-renders the union of the
old and the new steps (deterministic, so the old frames come out identical) and replaces the set
atomically. Different cameras and sizes are different directories.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import threading
import zlib
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.uri import uri_from_local_path
from robosearch.sim import import_mujoco
from robosearch.sim._pass2.shards import ShardJob, ShardReport, run_shards
from robosearch.sim.camera import read_telemetry_state, restore_step, step_for_time
from robosearch.sim.mjcf_builder import load_model
from robosearch.sim.pass2_render import SEG_BACKGROUND, SEG_OTHER_OBJECT
from robosearch.storage.lake_paths import CAMERA_PATTERN, LakePaths
from robosearch.storage.uri import exists, join, publish_tree, read_bytes
from robosearch.storage.video_io import (
    DepthWriter,
    SegWriter,
    depth_m_to_mm,
    read_depth_mm,
    read_seg_ids,
)
from robosearch.storage.zarr_store import open_telemetry, sweep_temp_entries

__all__ = [
    "ER_FRAMES_DIR",
    "FORMAT",
    "KeyframeBatch",
    "KeyframeError",
    "KeyframeRequest",
    "KeyframeResult",
    "KeyframeSet",
    "decode_png_rgb8",
    "encode_png_rgb8",
    "er_frames_uri",
    "read_keyframes",
    "render_keyframe_set",
    "render_keyframes",
    "render_keyframes_batch",
    "render_t0",
    "resolve_steps",
]

FORMAT: Final[str] = "er-keyframes-v1"
ER_FRAMES_DIR: Final[str] = "er_frames"
META_FILE: Final[str] = "meta.json"
TIMESTAMPS_FILE: Final[str] = "frame_timestamps_sec.json"
SEG_STORE: Final[str] = "seg.zarr"
DEPTH_STORE: Final[str] = "depth.zarr"
DEFAULT_CAMERA: Final[str] = "third_person_cam"
MIN_SIZE: Final[int] = 2
_FAR_PLANE_TOL: Final[float] = 1e-4  # relative: depth >= far * (1 - tol) is background (Pass 2)
_WRITE_BATCH_FRAMES: Final[int] = 8
_PNG_SIGNATURE: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_CAMERA_RE: Final[re.Pattern[str]] = re.compile(CAMERA_PATTERN)

U8 = NDArray[np.uint8]
F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
I64 = NDArray[np.int64]
U16 = NDArray[np.uint16]


class KeyframeError(RuntimeError):
    """A keyframe request could not be completed (message carries the per-request reason)."""


# --------------------------------------------------------------------------------- PNG container
def _chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def encode_png_rgb8(rgb: U8) -> bytes:
    """Encode ``(H, W, 3)`` uint8 as an 8-bit truecolor, non-interlaced PNG (deterministic bytes).

    Plain filter-0 rows and ``zlib`` level 6: no extra dependency, byte-identical on every
    platform, lossless. Any PNG reader (PIL, imageio, a browser) opens it.
    """
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        raise ValueError(f"RGB frame must be uint8, got {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"RGB frame must have shape (H, W, 3), got {arr.shape}")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    rows = np.zeros((height, 1 + width * 3), dtype=np.uint8)  # leading 0 = filter "None"
    rows[:, 1:] = np.ascontiguousarray(arr).reshape(height, width * 3)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def decode_png_rgb8(data: bytes) -> U8:
    """Decode a PNG written by :func:`encode_png_rgb8` (8-bit truecolor, filter 0 only).

    For arbitrary PNGs use ``imageio`` / PIL. Raises ``ValueError`` on a bad signature, CRC,
    unsupported layout or truncated data.
    """
    if data[:8] != _PNG_SIGNATURE:
        raise ValueError("not a PNG (bad signature)")
    pos = 8
    header: tuple[int, ...] | None = None
    idat = bytearray()
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        crc_bytes = data[pos + 8 + length : pos + 12 + length]
        if len(payload) != length or len(crc_bytes) != 4:
            raise ValueError("truncated PNG chunk")
        if struct.unpack(">I", crc_bytes)[0] != (zlib.crc32(kind + payload) & 0xFFFFFFFF):
            raise ValueError(f"PNG chunk {kind!r} has a bad CRC (corrupt data)")
        pos += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            break
    if header is None:
        raise ValueError("PNG has no IHDR chunk")
    width, height, depth, colour, _, _, interlace = header
    if (depth, colour, interlace) != (8, 2, 0):
        raise ValueError("only 8-bit truecolor non-interlaced PNGs are supported by this decoder")
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error as exc:
        raise ValueError(f"PNG data could not be decompressed: {exc}") from exc
    stride = 1 + width * 3
    if len(raw) != height * stride:
        raise ValueError("PNG pixel data has the wrong length")
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    if bool((rows[:, 0] != 0).any()):
        raise ValueError("PNG uses scanline filters; this decoder reads filter-0 files only")
    return np.ascontiguousarray(rows[:, 1:].reshape(height, width, 3))


# ---------------------------------------------------------------------------------- layout, plan
def _check_camera(camera: str) -> None:
    if not _CAMERA_RE.fullmatch(camera):
        raise ValueError(f"camera must match {CAMERA_PATTERN}, got {camera!r}")


def _check_size(width: int, height: int) -> None:
    if width < MIN_SIZE or height < MIN_SIZE:
        raise ValueError(f"size must be at least {MIN_SIZE}x{MIN_SIZE}, got {width}x{height}")


def er_frames_uri(
    lake_paths: LakePaths, episode_id: str, camera: str, width: int, height: int
) -> str:
    """``episodes/<episode_id>/er_frames/<camera>_<W>x<H>`` as a storage URI."""
    _check_camera(camera)
    _check_size(width, height)
    return join(lake_paths.episode_dir(episode_id), ER_FRAMES_DIR, f"{camera}_{width}x{height}")


def resolve_steps(
    time_sec: F64,
    *,
    times_sec: Sequence[float] | None = None,
    steps: Sequence[int] | None = None,
) -> I64:
    """Targets -> sorted unique stored step indices (``int64``).

    Exactly one of ``times_sec`` (each mapped to the nearest stored step, ties to the lowest
    index, :func:`robosearch.sim.camera.step_for_time`) or ``steps`` (validated indices).

    Raises:
        ValueError: both or neither given, an empty list, a non-finite or out-of-axis time, a
            step outside the stored axis.
    """
    if (times_sec is None) == (steps is None):
        raise ValueError("pass exactly one of times_sec or steps")
    axis = np.asarray(time_sec, dtype=np.float64)
    if times_sec is not None:
        if len(times_sec) == 0:
            raise ValueError("times_sec is empty")
        picked = [step_for_time(axis, float(t)) for t in times_sec]
    else:
        assert steps is not None
        if len(steps) == 0:
            raise ValueError("steps is empty")
        picked = [int(s) for s in steps]
        bad = [s for s in picked if not 0 <= s < axis.shape[0]]
        if bad:
            raise ValueError(f"step {bad[0]} is outside 0..{axis.shape[0] - 1}")
    return np.unique(np.asarray(picked, dtype=np.int64))


@dataclass(frozen=True)
class KeyframeRequest:
    """One keyframe set to produce: an episode, a camera, a size and targets (times or steps)."""

    episode_id: str
    camera: str = DEFAULT_CAMERA
    width: int = 320
    height: int = 240
    times_sec: tuple[float, ...] | None = None
    steps: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _check_camera(self.camera)
        _check_size(self.width, self.height)
        if (self.times_sec is None) == (self.steps is None):
            raise ValueError("pass exactly one of times_sec or steps")

    @property
    def key(self) -> str:
        return f"{self.episode_id}/{self.camera}_{self.width}x{self.height}"


# ------------------------------------------------------------------------------------- a stored set
@dataclass(frozen=True)
class KeyframeSet:
    """A published keyframe directory (lazy: arrays are read on access)."""

    uri: str
    episode_id: str
    camera: str
    width: int
    height: int
    step_index: I64  # shape: (F,), index into the stored time axis, strictly increasing
    frame_timestamps_sec: F64  # shape: (F,), exactly time[step_index]

    @property
    def n_frames(self) -> int:
        return int(self.step_index.shape[0])

    def index_of_step(self, step: int) -> int:
        """Frame index ``j`` of stored step ``step`` (``ValueError`` if the set lacks it)."""
        pos = int(np.searchsorted(self.step_index, int(step)))
        if pos >= self.n_frames or int(self.step_index[pos]) != int(step):
            raise ValueError(f"step {step} is not in this keyframe set")
        return pos

    def rgb(self, j: int) -> U8:
        """RGB frame ``j`` as ``(H, W, 3)`` uint8 (decoded from its PNG)."""
        if not 0 <= j < self.n_frames:
            raise ValueError(f"frame {j} is outside 0..{self.n_frames - 1}")
        return decode_png_rgb8(read_bytes(join(self.uri, _rgb_name(j))))

    def rgb_png(self, j: int) -> bytes:
        """The stored PNG bytes of frame ``j`` (what an ER request sends)."""
        if not 0 <= j < self.n_frames:
            raise ValueError(f"frame {j} is outside 0..{self.n_frames - 1}")
        return read_bytes(join(self.uri, _rgb_name(j)))

    def seg(self) -> I32:
        """Segmentation ids ``int32 (F, H, W)`` (-1 background, -2 non-geom object)."""
        return read_seg_ids(join(self.uri, SEG_STORE))

    def depth_mm(self) -> U16:
        """Depth ``uint16 (F, H, W)`` in millimetres (0 = background / no measurement)."""
        return read_depth_mm(join(self.uri, DEPTH_STORE))


def _rgb_name(j: int) -> str:
    return f"rgb_{j:04d}.png"


def read_keyframes(uri: str) -> KeyframeSet:
    """Open a published keyframe directory (checks the commit marker and the timestamp record).

    Raises:
        FileNotFoundError: no committed set at ``uri``.
        ValueError: unknown format or an inconsistent record.
    """
    meta_uri = join(uri, META_FILE)
    if not exists(meta_uri):
        raise FileNotFoundError(f"no committed keyframe set at {uri}")
    meta = cast("dict[str, Any]", json.loads(read_bytes(meta_uri)))
    if meta.get("format") != FORMAT:
        raise ValueError(f"unsupported keyframe format {meta.get('format')!r}")
    record = cast("dict[str, Any]", json.loads(read_bytes(join(uri, TIMESTAMPS_FILE))))
    stamps = np.asarray(record["frame_timestamps_sec"], dtype=np.float64)
    steps = np.asarray(record["step_index"], dtype=np.int64)
    n = int(meta["n_frames"])
    if stamps.shape != (n,) or steps.shape != (n,):
        raise ValueError("keyframe record lengths disagree with meta.json")
    if n > 1 and not bool((np.diff(steps) > 0).all() and (np.diff(stamps) > 0).all()):
        raise ValueError("keyframe steps and timestamps must be strictly increasing")
    return KeyframeSet(
        uri=uri,
        episode_id=str(meta["episode_id"]),
        camera=str(meta["camera"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        step_index=steps,
        frame_timestamps_sec=stamps,
    )


# ------------------------------------------------------------------------------ worker: render
@contextlib.contextmanager
def _scratch_cwd() -> Generator[None]:
    """Run with the system temp dir as cwd (MuJoCo appends ``MUJOCO_LOG.TXT`` to the cwd)."""
    previous = Path.cwd()
    os.chdir(tempfile.gettempdir())
    try:
        yield
    finally:
        os.chdir(previous)


def _segmentation_ids(seg2: NDArray[np.integer[Any]], geom_type: int) -> I32:
    """``(H, W, 2)`` (id, objtype) -> ``(H, W)`` int32 as Pass 2 stores it."""
    obj_id = seg2[..., 0]
    obj_type = seg2[..., 1]
    ids = np.where(
        obj_type == geom_type, obj_id, np.where(obj_id < 0, SEG_BACKGROUND, SEG_OTHER_OBJECT)
    )
    return ids.astype(np.int32)


def _depth_mm(depth_m: NDArray[np.floating[Any]], ids: I32, far_m: float) -> U16:
    """Float metres -> uint16 mm with background (far plane / segmentation background) = 0."""
    depth = np.array(depth_m, dtype=np.float32, copy=True)
    background = (ids == SEG_BACKGROUND) | (depth >= np.float32(far_m * (1.0 - _FAR_PLANE_TOL)))
    depth[background] = 0.0
    return depth_m_to_mm(depth)


def _json_bytes(obj: Mapping[str, Any]) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def render_keyframe_set(
    episode_id: str,
    lake_paths: LakePaths,
    *,
    steps: Sequence[int],
    camera: str = DEFAULT_CAMERA,
    width: int = 320,
    height: int = 240,
    menagerie_root: Path | None = None,
    mujoco_module: Any | None = None,
    model_loader: Callable[[str], Any] | None = None,
) -> KeyframeSet:
    """Replay ``steps`` of ``episode_id``, render them and publish the set (worker side).

    Renders **exactly** ``steps`` (sorted, unique) and replaces any published set of the same
    camera and size atomically; :func:`render_keyframes` is the entry that plans the union and
    spawns the worker. Must run on the main thread of a render worker process (GL contexts are
    thread-bound, ADR-0007); the ``Renderer`` lives in a ``with`` block (invariant 10).

    Raises:
        RuntimeError: called from a non-main thread.
        ValueError: bad size / camera name, steps outside the stored axis, unknown camera in the
            stored MJCF, telemetry that does not match the MJCF, non-finite telemetry.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("render_keyframe_set must run on the main thread of a render worker")
    _check_camera(camera)
    _check_size(width, height)
    uri = er_frames_uri(lake_paths, episode_id, camera, width, height)
    step_list = sorted({int(s) for s in steps})
    if not step_list:
        raise ValueError("steps is empty")

    state = read_telemetry_state(lake_paths.telemetry_zarr(episode_id))
    if step_list[0] < 0 or step_list[-1] >= state.n_steps:
        raise ValueError(
            f"steps must lie in 0..{state.n_steps - 1}, got {step_list[0]}..{step_list[-1]}"
        )
    mj: Any = import_mujoco() if mujoco_module is None else mujoco_module
    xml_text = read_bytes(lake_paths.mjcf(episode_id)).decode("utf-8")
    model: Any = (
        model_loader(xml_text) if model_loader is not None else load_model(xml_text, menagerie_root)
    )
    if int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera)) < 0:
        raise ValueError(f"episode {episode_id}: camera {camera!r} is not defined in model.xml")
    glob = model.vis.global_
    glob.offwidth = max(int(glob.offwidth), width)
    glob.offheight = max(int(glob.offheight), height)
    far = float(model.vis.map.zfar) * float(model.stat.extent)
    geom_type = int(mj.mjtObj.mjOBJ_GEOM)
    data: Any = mj.MjData(model)

    sweep_temp_entries(lake_paths.episode_dir(episode_id))  # leftovers of a killed worker
    with tempfile.TemporaryDirectory(prefix="robosearch-erframes-") as scratch:
        stage = Path(scratch) / "set"
        stage.mkdir()
        with ExitStack() as stack:
            seg_writer = stack.enter_context(
                SegWriter(uri_from_local_path(stage / SEG_STORE), height=height, width=width)
            )
            depth_writer = stack.enter_context(
                DepthWriter(uri_from_local_path(stage / DEPTH_STORE), height=height, width=width)
            )
            seg_buf: list[I32] = []
            depth_buf: list[U16] = []
            with _scratch_cwd(), mj.Renderer(model, height=height, width=width) as renderer:
                for j, step in enumerate(step_list):
                    restore_step(model, data, state, step, mujoco_module=mj)  # mj_forward inside
                    renderer.update_scene(data, camera=camera)
                    rgb = renderer.render()
                    renderer.enable_depth_rendering()
                    depth = renderer.render()
                    renderer.disable_depth_rendering()
                    renderer.enable_segmentation_rendering()
                    seg2 = renderer.render()
                    renderer.disable_segmentation_rendering()
                    ids = _segmentation_ids(np.asarray(cast("NDArray[np.int32]", seg2)), geom_type)
                    (stage / _rgb_name(j)).write_bytes(
                        encode_png_rgb8(np.ascontiguousarray(rgb, dtype=np.uint8))
                    )
                    depth_buf.append(
                        _depth_mm(np.asarray(cast("NDArray[np.float32]", depth)), ids, far)
                    )
                    seg_buf.append(ids)
                    if len(seg_buf) >= _WRITE_BATCH_FRAMES:
                        _flush(depth_writer, seg_writer, depth_buf, seg_buf)
            _flush(depth_writer, seg_writer, depth_buf, seg_buf)
        steps_arr = np.asarray(step_list, dtype=np.int64)
        stamps = np.array(state.time_sec[steps_arr], dtype=np.float64, copy=True)
        (stage / TIMESTAMPS_FILE).write_bytes(
            _json_bytes(
                {
                    "frame_timestamps_sec": [float(t) for t in stamps],
                    "step_index": [int(s) for s in steps_arr],
                }
            )
        )
        meta: dict[str, Any] = {
            "format": FORMAT,
            "episode_id": episode_id,
            "camera": camera,
            "width": width,
            "height": height,
            "n_frames": len(step_list),
            "rgb": {"container": "png", "dtype": "uint8", "files": "rgb_<j:04d>.png"},
            "segmentation": {
                "store": SEG_STORE,
                "dtype": "int32",
                "background": SEG_BACKGROUND,
                "other_object": SEG_OTHER_OBJECT,
            },
            "depth": {"store": DEPTH_STORE, "dtype": "uint16", "unit": "mm", "background": 0},
            "model_xml_sha256": hashlib.sha256(xml_text.encode("utf-8")).hexdigest(),
            "mujoco_version": str(getattr(mj, "__version__", "unknown")),
            "gl_backend": os.environ.get("MUJOCO_GL", ""),
        }
        (stage / META_FILE).write_bytes(_json_bytes(meta))  # the commit marker
        publish_tree(stage, uri, commit_marker=META_FILE)
    return KeyframeSet(
        uri=uri,
        episode_id=episode_id,
        camera=camera,
        width=width,
        height=height,
        step_index=steps_arr,
        frame_timestamps_sec=stamps,
    )


def _flush(
    depth_writer: DepthWriter, seg_writer: SegWriter, depth_buf: list[U16], seg_buf: list[I32]
) -> None:
    if not seg_buf:
        return
    depth_writer.append(np.stack(depth_buf))
    seg_writer.append(np.stack(seg_buf))
    depth_buf.clear()
    seg_buf.clear()


# ------------------------------------------------------------------------------- worker process
@dataclass(frozen=True)
class _Item:
    key: str
    episode_id: str
    camera: str
    width: int
    height: int
    steps: tuple[int, ...]


@dataclass(frozen=True)
class _ShardPayload:
    """Everything a spawned worker needs (picklable; no parent state is assumed)."""

    lake_root: str
    items: tuple[_Item, ...]
    menagerie_root: str | None
    parent_pid: int


def render_keyframe_shard(payload: _ShardPayload, send: Callable[[object], None]) -> None:
    """Worker target (spawned process, main thread): render the shard's items one by one.

    Messages: ``("start", key)``, ``("ok", key, n_frames)``, ``("error", key, text)``.
    """
    paths = LakePaths(root=payload.lake_root)
    root = None if payload.menagerie_root is None else Path(payload.menagerie_root)
    for item in payload.items:
        if os.getppid() != payload.parent_pid:  # the parent died: stop instead of orphan-rendering
            return
        send(("start", item.key))
        try:
            frames = render_keyframe_set(
                item.episode_id,
                paths,
                steps=item.steps,
                camera=item.camera,
                width=item.width,
                height=item.height,
                menagerie_root=root,
            )
        except Exception as exc:
            send(("error", item.key, f"{type(exc).__name__}: {exc}"))
        else:
            send(("ok", item.key, frames.n_frames))


# ------------------------------------------------------------------------------------ parent side
@dataclass(frozen=True)
class KeyframeResult:
    """Outcome of one request."""

    keyframes: KeyframeSet
    requested_steps: I64  # the steps the request resolved to (a subset of the set's steps)
    rendered: bool  # False: an existing set already covered the request, nothing was spawned
    n_rendered: int  # frames rendered by this call (the union size, 0 when covered)
    worker_pid: int | None  # pid of the render worker (never the caller's), None when covered


@dataclass(frozen=True)
class KeyframeBatch:
    """Results (request order) and per-request failure reasons keyed by ``KeyframeRequest.key``."""

    results: tuple[KeyframeResult, ...]
    failures: Mapping[str, str]
    reports: tuple[ShardReport, ...]


@dataclass(frozen=True)
class _Plan:
    request: KeyframeRequest
    requested: I64
    target: I64  # steps the worker renders (union with the published set)
    covered: KeyframeSet | None  # the published set, when it already covers ``requested``


def _read_time_axis(lake_paths: LakePaths, episode_id: str) -> F64:
    with open_telemetry(lake_paths.telemetry_zarr(episode_id)) as reader:
        return np.array(reader.time, dtype=np.float64, copy=True)


def _published(uri: str, request: KeyframeRequest, time_sec: F64) -> KeyframeSet | None:
    """The valid published set at ``uri`` or ``None`` (absent, foreign or stale: re-render)."""
    try:
        existing = read_keyframes(uri)
    except (FileNotFoundError, ValueError, KeyError, OSError):
        return None
    same = (existing.episode_id, existing.camera, existing.width, existing.height) == (
        request.episode_id,
        request.camera,
        request.width,
        request.height,
    )
    in_axis = bool(
        existing.n_frames
        and int(existing.step_index[-1]) < time_sec.shape[0]
        and np.array_equal(time_sec[existing.step_index], existing.frame_timestamps_sec)
    )
    return existing if same and in_axis else None


def _plan(request: KeyframeRequest, lake_paths: LakePaths) -> _Plan:
    time_sec = _read_time_axis(lake_paths, request.episode_id)
    requested = resolve_steps(time_sec, times_sec=request.times_sec, steps=request.steps)
    uri = er_frames_uri(
        lake_paths, request.episode_id, request.camera, request.width, request.height
    )
    existing = _published(uri, request, time_sec)
    if existing is None:
        return _Plan(request, requested, requested, None)
    if bool(np.isin(requested, existing.step_index).all()):
        return _Plan(request, requested, existing.step_index, existing)
    return _Plan(request, requested, np.union1d(existing.step_index, requested), None)


def render_keyframes_batch(
    requests: Sequence[KeyframeRequest],
    lake_paths: LakePaths,
    *,
    menagerie_root: Path | None = None,
    max_workers: int = 1,
    shard_episodes: int = 40,
    deadline_base_sec: float = 120.0,
    per_frame_sec: float = 2.0,
    stall_sec: float | None = None,
) -> KeyframeBatch:
    """Render the keyframe sets of ``requests`` in spawned render workers (heavy lock!).

    Requests already covered by a published set cost nothing (no process is started). The rest
    run in shards of at most ``shard_episodes`` requests, at most ``max_workers`` shards at a
    time; a shard's deadline is ``deadline_base_sec + per_frame_sec * frames`` (the parent kills
    and joins it when exceeded, ADR-0007). A request that fails (bad input, unknown camera, killed
    worker) is reported in ``failures`` and never blocks the others; its previous set, if any, is
    untouched. Request keys must be unique.

    Raises:
        ValueError: duplicate request keys or invalid shard parameters.
    """
    if max_workers < 1 or shard_episodes < 1:
        raise ValueError("max_workers and shard_episodes must be >= 1")
    if deadline_base_sec <= 0.0 or per_frame_sec < 0.0 or not math.isfinite(per_frame_sec):
        raise ValueError("deadline_base_sec must be > 0 and per_frame_sec >= 0")
    keys = [r.key for r in requests]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate keyframe requests (same episode, camera and size)")

    failures: dict[str, str] = {}
    plans: dict[str, _Plan] = {}
    for request in requests:
        try:
            plans[request.key] = _plan(request, lake_paths)
        except (ValueError, FileNotFoundError, KeyError, OSError) as exc:
            failures[request.key] = f"{type(exc).__name__}: {exc}"

    todo = [p for p in plans.values() if p.covered is None]
    jobs: list[ShardJob] = []
    for i in range(0, len(todo), shard_episodes):
        chunk = todo[i : i + shard_episodes]
        items = tuple(
            _Item(
                key=p.request.key,
                episode_id=p.request.episode_id,
                camera=p.request.camera,
                width=p.request.width,
                height=p.request.height,
                steps=tuple(int(s) for s in p.target),
            )
            for p in chunk
        )
        n_frames = sum(len(it.steps) for it in items)
        payload = _ShardPayload(
            lake_root=str(lake_paths.root),
            items=items,
            menagerie_root=None if menagerie_root is None else str(menagerie_root),
            parent_pid=os.getpid(),
        )
        jobs.append(
            ShardJob(
                shard_id=f"er-keyframes-{len(jobs):04d}",
                payload=payload,
                deadline_sec=deadline_base_sec + per_frame_sec * n_frames,
            )
        )

    done: set[str] = set()
    errors: dict[str, str] = {}

    def on_message(_shard_id: str, message: object) -> None:
        if not isinstance(message, tuple):
            return
        parts = cast("tuple[Any, ...]", message)
        if parts[0] == "ok":
            done.add(str(parts[1]))
        elif parts[0] == "error":
            errors[str(parts[1])] = str(parts[2])

    reports: list[ShardReport] = []
    if jobs:
        reports = run_shards(
            jobs,
            render_keyframe_shard,
            max_workers=max_workers,
            on_message=on_message,
            stall_sec=stall_sec,
        )
    by_shard = {r.shard_id: r for r in reports}
    pid_of: dict[str, int | None] = {}
    for job in jobs:
        report = by_shard.get(job.shard_id)
        payload = cast("_ShardPayload", job.payload)
        for item in payload.items:
            pid_of[item.key] = None if report is None else report.pid
            if item.key in done:
                continue
            if item.key in errors:
                failures[item.key] = errors[item.key]
            elif report is None:
                failures[item.key] = "shard did not run"
            else:
                detail = report.error or "worker ended without a result"
                failures[item.key] = f"{report.status.value}: {detail}"
    results: list[KeyframeResult] = []
    for request in requests:
        key = request.key
        if key in failures:
            continue
        plan = plans[key]
        uri = er_frames_uri(
            lake_paths, request.episode_id, request.camera, request.width, request.height
        )
        if plan.covered is not None:
            results.append(KeyframeResult(plan.covered, plan.requested, False, 0, None))
            continue
        try:
            published = read_keyframes(uri)
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            failures[key] = f"worker reported success but the set is unreadable: {exc}"
            continue
        results.append(
            KeyframeResult(
                published, plan.requested, True, int(plan.target.shape[0]), pid_of.get(key)
            )
        )
    return KeyframeBatch(results=tuple(results), failures=dict(failures), reports=tuple(reports))


def render_keyframes(
    episode_id: str,
    lake_paths: LakePaths,
    *,
    times_sec: Sequence[float] | None = None,
    steps: Sequence[int] | None = None,
    camera: str = DEFAULT_CAMERA,
    width: int = 320,
    height: int = 240,
    menagerie_root: Path | None = None,
    deadline_base_sec: float = 120.0,
    per_frame_sec: float = 2.0,
) -> KeyframeResult:
    """Render one keyframe set in a spawned render worker (hold the heavy lock).

    ``times_sec`` are stored-time targets (each maps to the nearest stored step; the persisted
    timestamp is that step's exact ``time``), or give ``steps`` directly. The set lands in
    ``episodes/<episode_id>/er_frames/<camera>_<W>x<H>/`` (module docs); an existing set that
    already covers the request is returned without rendering. ``times_sec=[0.0]`` is the t = 0
    frame (:func:`render_t0`).

    Raises:
        KeyframeError: the request failed (message has the reason); nothing partial is published.
        ValueError: both or neither of ``times_sec`` / ``steps``, bad camera name or size.
    """
    request = KeyframeRequest(
        episode_id=episode_id,
        camera=camera,
        width=width,
        height=height,
        times_sec=None if times_sec is None else tuple(float(t) for t in times_sec),
        steps=None if steps is None else tuple(int(s) for s in steps),
    )
    batch = render_keyframes_batch(
        [request],
        lake_paths,
        menagerie_root=menagerie_root,
        deadline_base_sec=deadline_base_sec,
        per_frame_sec=per_frame_sec,
    )
    if request.key in batch.failures:
        raise KeyframeError(f"{request.key}: {batch.failures[request.key]}")
    return batch.results[0]


def render_t0(
    episode_id: str,
    lake_paths: LakePaths,
    *,
    camera: str = DEFAULT_CAMERA,
    width: int = 320,
    height: int = 240,
    menagerie_root: Path | None = None,
) -> KeyframeResult:
    """The first stored step (t = 0) only: the frame of members Pass 2 did not render."""
    return render_keyframes(
        episode_id,
        lake_paths,
        steps=[0],
        camera=camera,
        width=width,
        height=height,
        menagerie_root=menagerie_root,
    )
