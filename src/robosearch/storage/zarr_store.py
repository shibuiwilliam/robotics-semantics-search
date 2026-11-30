"""Raw Stream (Tier 3) Zarr store: layout writer and time-slice reader (CLAUDE.md 4.1).

L2: imports ``schemas``, other ``storage`` modules and third-party ``zarr`` /
``numpy`` only. A thin typed wrapper so ``pyright --strict`` stays meaningful; callers never
touch ``zarr`` objects.

Layout of ``episodes/<episode_id>/telemetry.zarr`` (Zarr v3, names/columns come from
``schemas.raw``; this module never redeclares them)::

    time              float64 (T,)        strictly increasing ``data.time``  -- THE sync key
    qpos qvel qacc    float32 (T, n*)     500 Hz, chunk (1000, n*), Blosc(zstd, 3, BITSHUFFLE)
    ctrl act          float32 (T, n*)     (``act`` may have zero columns)
    actuator_force    float32 (T, nu)
    sensordata        float32 (T, ns)
    mocap_pos/quat    float32 (T, nm, 3|4) optional, only if the scene has mocap bodies
    canonical         float32 (T, 16)
    contact_summary   float32 (T, 8)
    canonical_50hz    float32 (floor(T/10), 16)  chunk (100, 16); DERIVED, never caller-supplied
    frame_timestamps_sec/<cam>  float64 (F,)   written by Pass 2 via :func:`write_frame_timestamps`

``canonical_50hz[i]`` is the mean of ``canonical[10 i : 10 i + 10]`` (the trailing partial
block is dropped) and is labelled by ``time[10 i]``, the time of its first step.

Invariants honoured here:

* 2 (``data.time`` is the sync key): windows are located with ``np.searchsorted`` on the stored
  ``time`` array, never with ``t / dt`` index arithmetic across rates.
* 3 (``.copy()`` buffered views): :meth:`EpisodeArrays.from_buffers` copies every caller buffer;
  the writer streams into Zarr and keeps no reference to caller memory.
* 10 (resource safety): :class:`TelemetryReader` is a context manager.
* 14 (storage via ``StorageURI``): every entry point takes a URI. ``file://`` and ``s3://`` are
  implemented; other schemes raise :class:`~robosearch.storage.uri.StorageError`.

Atomicity: an episode is written into a hidden sibling directory ``.<8 hex>.tmp`` (the same
naming ``storage.uri.list_dir`` hides) and published with ``os.rename``; an overwrite first moves
the old store aside and restores it if publishing fails. A reader therefore sees either the
previous complete episode or the new complete episode, never a partial one. A process killed with
SIGKILL cannot clean up and leaves an invisible ``.<8 hex>.tmp`` directory (harmless; delete it).
Re-writing an episode replaces everything, including ``frame_timestamps_sec`` (the old video no
longer matches the new telemetry).

Object stores (ADR-0015) have no rename. The store is written locally by the same writer (so the
stored bytes equal the local ones) and published with ``storage.uri.publish_tree``: the root
``zarr.json`` is the commit marker, deleted first and uploaded last, so a killed writer leaves
objects that read as "no such episode" and an overwrite goes old, absent, new. One camera of
``frame_timestamps_sec`` is committed the same way by its own ``zarr.json``. Readers go through
``storage._remote_zarr``: a reader sees exactly the object versions that existed when it was
opened, and an object replaced or deleted under it raises ``StorageError`` (never a mix of old
and new data, never zeros for a vanished chunk).

NaN policy: ``time`` must be finite and strictly increasing. The other arrays are stored as
given (a diverged rollout legitimately contains non-finite values); the 50 Hz block mean of
finite input is always finite (float64 accumulation, no float32 overflow), and a NaN stays
confined to its own block.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import math
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self, cast

import numpy as np
import zarr
from numpy.typing import NDArray
from pydantic import JsonValue
from zarr.codecs import BloscCodec
from zarr.core.array import AsyncArray
from zarr.core.group import AsyncGroup
from zarr.core.sync import sync
from zarr.storage import FsspecStore, LocalStore

from robosearch.schemas.episode import ULID_PATTERN
from robosearch.schemas.raw import (
    C_CANON,
    CANONICAL_CHANNELS,
    CANONICAL_DOWNSAMPLE_FACTOR,
    CONTACT_SUMMARY_COLUMNS,
    TIMESTEP_SEC_DEFAULT,
    ZARR_FRAME_TIMESTAMPS_GROUP,
    ZARR_OPTIONAL_ARRAY_NAMES,
)
from robosearch.storage import _s3
from robosearch.storage._remote_zarr import RemoteTree
from robosearch.storage.lake_paths import CAMERA_PATTERN
from robosearch.storage.uri import exists, join, local_store_path, publish_tree, upload

__all__ = [
    "CANONICAL_50HZ_CHUNK",
    "LAYOUT_VERSION",
    "STEPS_PER_CHUNK",
    "EpisodeArrays",
    "TelemetryReader",
    "Window",
    "block_mean_downsample",
    "downsampled_time",
    "open_telemetry",
    "read_window",
    "read_window_50hz",
    "write_episode",
    "write_frame_timestamps",
]

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

# zarr's ``open_group`` / ``create_array`` signatures mention ``upath.UPath`` (an optional
# dependency without types), which makes them "partially unknown" under pyright strict. They are
# reached through ``Any`` here and re-typed by the three thin wrappers below (the same pattern
# as ``storage.uri._filesystem`` for fsspec); nothing else in this module calls them.
_ZARR: Any = importlib.import_module("zarr")
_ZARR_ASYNC: Any = importlib.import_module("zarr.api.asynchronous")


def _open_group(store: LocalStore, mode: str, *, zarr_format: int | None = None) -> zarr.Group:
    return cast("zarr.Group", _ZARR.open_group(store=store, mode=mode, zarr_format=zarr_format))


async def _open_group_async(store: LocalStore | FsspecStore) -> AsyncGroup:
    return cast("AsyncGroup", await _ZARR_ASYNC.open_group(store=store, mode="r"))


def _create_array(
    store: LocalStore, *, shape: tuple[int, ...], chunks: tuple[int, ...], dtype: str
) -> zarr.Array[Any]:
    """A standalone array at the root of ``store`` with the layout codec."""
    return cast(
        "zarr.Array[Any]",
        _ZARR.create_array(
            store=store,
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            compressors=_codec(),
            zarr_format=3,
        ),
    )


LAYOUT_VERSION: Final[str] = "robosearch-telemetry-v1"
"""Value of the root attribute ``layout``; the reader refuses anything else."""

STEPS_PER_CHUNK: Final[int] = 1000
"""500 Hz arrays chunk along time = 2.0 s (CLAUDE.md 4.1)."""

CANONICAL_50HZ_CHUNK: Final[int] = 100
"""``canonical_50hz`` chunk = 100 samples = 2.0 s."""

DEFAULT_WINDOW_ATOL_SEC: Final[float] = 1e-9
"""Boundaries within this of a stored time count as on the boundary (``data.time`` accumulates
``dt`` and is not exactly ``k * dt``)."""

_STANDARD_500HZ: Final[tuple[str, ...]] = (
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "actuator_force",
    "sensordata",
    "canonical",
    "contact_summary",
)
_CANONICAL_50HZ: Final[str] = "canonical_50hz"
_RESERVED_ATTRS: Final[frozenset[str]] = frozenset(
    {"layout", "episode_id", "timestep_sec", "canonical_channels", "contact_summary_columns"}
)
_ULID: Final[re.Pattern[str]] = re.compile(ULID_PATTERN)
_CAMERA: Final[re.Pattern[str]] = re.compile(CAMERA_PATTERN)
_FPS_BOUND_EPS: Final[float] = 1e-12


# ------------------------------------------------------------------------------ downsampling
def block_mean_downsample(x: NDArray[Any], factor: int = CANONICAL_DOWNSAMPLE_FACTOR) -> F32:
    """Block mean over ``factor`` consecutive rows (anti-aliased decimation), as ``float32``.

    Sample ``i`` is the mean over rows ``[factor*i, factor*(i+1))``; a trailing partial block is
    dropped, so the output has ``len(x) // factor`` rows (zero rows if ``len(x) < factor``).
    ``x`` is ``(T, ...)`` of any numeric dtype; the mean is accumulated in ``float64`` (no
    float32 overflow, finite input gives finite output) and rounded once to ``float32``. A
    non-finite input value propagates only into its own block. ``x`` is never modified.
    Label sample ``i`` with ``time[factor * i]`` (see :func:`downsampled_time`).
    """
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"factor must be an integer >= 1, got {factor!r}")
    arr = np.asarray(x)
    if arr.ndim < 1:
        raise ValueError("x must have ndim >= 1 (time on axis 0)")
    blocks = arr.shape[0] // factor
    if blocks == 0:
        return np.zeros((0, *arr.shape[1:]), dtype=np.float32)
    grouped = arr[: blocks * factor].reshape(blocks, factor, *arr.shape[1:])
    return grouped.mean(axis=1, dtype=np.float64).astype(np.float32)


def downsampled_time(time: F64, factor: int = CANONICAL_DOWNSAMPLE_FACTOR) -> F64:
    """Time label of block-mean sample ``i``: ``time[factor * i]``, ``i < len(time) // factor``."""
    blocks = time.shape[0] // factor
    return time[::factor][:blocks].astype(np.float64, copy=True)


# ----------------------------------------------------------------------------- the container
@dataclass(frozen=True, eq=False)
class EpisodeArrays:
    """The arrays of one episode, validated against the Raw Stream layout.

    Direct construction validates only (dtype ``float32``, shapes, ``time`` finite and strictly
    increasing) and keeps the references it is given. Use :meth:`from_buffers` to hand over
    live simulator buffers: it copies and casts, so a caller that keeps stepping cannot corrupt
    the episode (invariant 3). ``canonical_50hz`` is normally ``None`` (derived on write); a
    caller-supplied array must equal ``block_mean_downsample(canonical)``.
    """

    time: F64  # shape: (T,) seconds, strictly increasing
    qpos: F32  # shape: (T, nq)
    qvel: F32  # shape: (T, nv)
    qacc: F32  # shape: (T, nv)
    ctrl: F32  # shape: (T, nu)
    act: F32  # shape: (T, na), na may be 0
    actuator_force: F32  # shape: (T, nu)
    sensordata: F32  # shape: (T, ns)
    canonical: F32  # shape: (T, 16)
    contact_summary: F32  # shape: (T, 8)
    mocap_pos: F32 | None = None  # shape: (T, nmocap, 3)
    mocap_quat: F32 | None = None  # shape: (T, nmocap, 4)
    canonical_50hz: F32 | None = None  # shape: (T // 10, 16), normally derived

    def __post_init__(self) -> None:
        _require_dtype("time", self.time, np.float64)
        if self.time.ndim != 1:
            raise ValueError(f"time must be 1-D (T,), got shape {self.time.shape}")
        if self.time.shape[0] < 1:
            raise ValueError("an episode needs at least one step (time is empty)")
        if not bool(np.isfinite(self.time).all()):
            raise ValueError("time must be finite")
        if self.time.shape[0] > 1 and not bool((np.diff(self.time) > 0.0).all()):
            raise ValueError("time must be strictly increasing (data.time is the sync key)")
        steps = self.time.shape[0]
        for name in _STANDARD_500HZ:
            arr: F32 = getattr(self, name)
            _check_rows(name, arr, steps, min_ndim=2)
        _check_columns("canonical", self.canonical, C_CANON)
        _check_columns("contact_summary", self.contact_summary, len(CONTACT_SUMMARY_COLUMNS))
        if (self.mocap_pos is None) != (self.mocap_quat is None):
            raise ValueError("mocap_pos and mocap_quat must be given together")
        if self.mocap_pos is not None and self.mocap_quat is not None:
            _check_rows("mocap_pos", self.mocap_pos, steps, min_ndim=2)
            _check_rows("mocap_quat", self.mocap_quat, steps, min_ndim=2)
            if self.mocap_pos.shape[-1] != 3 or self.mocap_quat.shape[-1] != 4:
                raise ValueError("mocap_pos must end in 3 values and mocap_quat in 4")
        if self.canonical_50hz is not None:
            derived = block_mean_downsample(self.canonical)
            given = self.canonical_50hz
            _require_dtype(_CANONICAL_50HZ, given, np.float32)
            if given.shape != derived.shape:
                raise ValueError(
                    f"canonical_50hz has shape {given.shape}, expected {derived.shape} "
                    f"(floor(T/{CANONICAL_DOWNSAMPLE_FACTOR}), {C_CANON})"
                )
            if not bool(np.allclose(given, derived, rtol=1e-5, atol=1e-6, equal_nan=True)):
                raise ValueError(
                    "canonical_50hz is inconsistent with block_mean_downsample(canonical); "
                    "omit it and let the writer derive it"
                )

    @property
    def n_steps(self) -> int:
        return int(self.time.shape[0])

    @classmethod
    def from_buffers(
        cls,
        *,
        time: NDArray[np.floating[Any]],
        qpos: NDArray[np.floating[Any]],
        qvel: NDArray[np.floating[Any]],
        qacc: NDArray[np.floating[Any]],
        ctrl: NDArray[np.floating[Any]],
        act: NDArray[np.floating[Any]],
        actuator_force: NDArray[np.floating[Any]],
        sensordata: NDArray[np.floating[Any]],
        canonical: NDArray[np.floating[Any]],
        contact_summary: NDArray[np.floating[Any]],
        mocap_pos: NDArray[np.floating[Any]] | None = None,
        mocap_quat: NDArray[np.floating[Any]] | None = None,
    ) -> EpisodeArrays:
        """Copy (and cast to the layout dtypes) caller buffers, then validate."""

        def f32(a: NDArray[np.floating[Any]]) -> F32:
            return np.array(a, dtype=np.float32, copy=True, order="C")

        return cls(
            time=np.array(time, dtype=np.float64, copy=True, order="C"),
            qpos=f32(qpos),
            qvel=f32(qvel),
            qacc=f32(qacc),
            ctrl=f32(ctrl),
            act=f32(act),
            actuator_force=f32(actuator_force),
            sensordata=f32(sensordata),
            canonical=f32(canonical),
            contact_summary=f32(contact_summary),
            mocap_pos=None if mocap_pos is None else f32(mocap_pos),
            mocap_quat=None if mocap_quat is None else f32(mocap_quat),
        )


def _require_dtype(name: str, arr: NDArray[Any], dtype: type[np.generic]) -> None:
    if arr.dtype != np.dtype(dtype):
        raise ValueError(f"{name} must be {np.dtype(dtype).name}, got {arr.dtype}")


def _check_rows(name: str, arr: NDArray[Any], steps: int, *, min_ndim: int) -> None:
    _require_dtype(name, arr, np.float32)
    if arr.ndim < min_ndim:
        raise ValueError(f"{name} must have at least {min_ndim} dims, got shape {arr.shape}")
    if arr.shape[0] != steps:
        raise ValueError(f"{name} has {arr.shape[0]} rows but time has T={steps}")


def _check_columns(name: str, arr: NDArray[Any], columns: int) -> None:
    if arr.ndim != 2 or arr.shape[1] != columns:
        raise ValueError(f"{name} must have shape (T, {columns}), got {arr.shape}")


# ------------------------------------------------------------------------------------ paths
def _temp_sibling(target: Path) -> Path:
    return target.parent / f".{secrets.token_hex(4)}.tmp"


def publish_dir(tmp: Path, target: Path) -> None:
    """Move the complete directory ``tmp`` to ``target``, replacing an existing one.

    The old target is moved aside first and restored if the final rename fails, so ``target``
    is never observable half-written. A kill between the two renames leaves ``target`` absent
    with both complete directories under hidden ``.<8 hex>.tmp`` names; a later
    :func:`sweep_temp_entries` removes them and the owning stage simply redoes that artifact.
    ``tmp`` must be a sibling of ``target`` (same filesystem).
    """
    if not target.exists():
        os.rename(tmp, target)
        return
    trash = _temp_sibling(target)
    os.rename(target, trash)
    try:
        os.rename(tmp, target)
    except BaseException:
        os.rename(trash, target)
        raise
    shutil.rmtree(trash, ignore_errors=True)


_TEMP_ENTRY: Final[re.Pattern[str]] = re.compile(r"\.[0-9a-f]{8}\.tmp")


def is_temp_name(name: str) -> bool:
    """True for a leftover atomic-write temp/aside name (``.<8 hex>.tmp``, file or directory)."""
    return _TEMP_ENTRY.fullmatch(name) is not None


def sweep_temp_entries(episode_dir_uri: str) -> int:
    """Remove stale ``.<8 hex>.tmp`` files and directories anywhere below one episode directory.

    Killed workers leave these behind (see the module docs); they are invisible to readers but
    would otherwise accumulate and, if hashed, make a resumed build differ from a clean one.
    Call it only while no writer is active for this episode (an in-flight temp would be
    destroyed). Returns the number of top-level entries removed; a missing directory is not an
    error (returns 0). Real data never matches the pattern and is left untouched. An object
    store has no temp entries (writers stage locally): returns 0.
    """
    base = local_store_path(episode_dir_uri)
    if base is None or not base.is_dir():
        return 0
    removed = 0
    for root, dirs, files in os.walk(base):
        keep: list[str] = []
        for name in dirs:
            if is_temp_name(name):
                shutil.rmtree(Path(root) / name, ignore_errors=True)
                removed += 1
            else:
                keep.append(name)
        dirs[:] = keep  # never descend into what was just removed
        for name in files:
            if is_temp_name(name):
                (Path(root) / name).unlink(missing_ok=True)
                removed += 1
    return removed


def _codec() -> BloscCodec:
    return BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")


# ------------------------------------------------------------------------------------ writer
def _write_array(
    group: zarr.Group, name: str, data: NDArray[Any], *, chunk_rows: int, dtype: str
) -> None:
    """Create ``name`` in ``group`` with the layout chunking (rows x full trailing dims)."""
    chunks = (chunk_rows, *(max(1, int(d)) for d in data.shape[1:]))
    array = group.create_array(
        name, shape=data.shape, chunks=chunks, dtype=dtype, compressors=_codec()
    )
    if data.size:  # zero-width arrays (na = 0) have nothing to write
        array[...] = data


def write_episode(
    uri: str,
    arrays: EpisodeArrays,
    *,
    episode_id: str,
    timestep_sec: float = TIMESTEP_SEC_DEFAULT,
    extra_attrs: Mapping[str, JsonValue] | None = None,
) -> None:
    """Write ``telemetry.zarr`` at ``uri`` atomically; idempotent (replaces the whole store).

    ``canonical_50hz`` is derived here from ``arrays.canonical`` (a caller-supplied value was
    already checked for consistency by :class:`EpisodeArrays`). ``extra_attrs`` (JSON values)
    are stored as root attributes; the layout's own keys are reserved. Nothing is created at
    ``uri`` unless the whole episode was written (remote: see the module docstring).
    """
    target = local_store_path(uri)
    if not _ULID.fullmatch(episode_id):
        raise ValueError(f"episode_id is not a valid ULID: {episode_id!r}")
    if not math.isfinite(timestep_sec) or timestep_sec <= 0.0:
        raise ValueError(f"timestep_sec must be finite and > 0, got {timestep_sec!r}")
    extra = dict(extra_attrs or {})
    reserved = sorted(_RESERVED_ATTRS & extra.keys())
    if reserved:
        raise ValueError(f"extra_attrs uses reserved keys: {reserved}")
    attrs: dict[str, JsonValue] = {
        "layout": LAYOUT_VERSION,
        "episode_id": episode_id,
        "timestep_sec": timestep_sec,
        "canonical_channels": list(CANONICAL_CHANNELS),
        "contact_summary_columns": list(CONTACT_SUMMARY_COLUMNS),
        **extra,
    }
    if target is None:
        with tempfile.TemporaryDirectory(prefix="robosearch-zarr-") as scratch:
            staged = Path(scratch) / "telemetry.zarr"
            _write_store(staged, arrays, attrs)
            publish_tree(staged, uri)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(target)
    try:
        _write_store(tmp, arrays, attrs)
        publish_dir(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _write_store(path: Path, arrays: EpisodeArrays, attrs: Mapping[str, JsonValue]) -> None:
    """Write the complete telemetry store into the new local directory ``path``."""
    canonical_50hz = block_mean_downsample(arrays.canonical)
    with LocalStore(path) as store:
        root = _open_group(store, "w", zarr_format=3)
        root.attrs.update(attrs)
        _write_array(root, "time", arrays.time, chunk_rows=STEPS_PER_CHUNK, dtype="float64")
        for name in _STANDARD_500HZ:
            data: F32 = getattr(arrays, name)
            _write_array(root, name, data, chunk_rows=STEPS_PER_CHUNK, dtype="float32")
        optional: dict[str, F32 | None] = {
            "mocap_pos": arrays.mocap_pos,
            "mocap_quat": arrays.mocap_quat,
        }
        assert set(optional) == set(ZARR_OPTIONAL_ARRAY_NAMES)
        for name, mocap in optional.items():
            if mocap is not None:
                _write_array(root, name, mocap, chunk_rows=STEPS_PER_CHUNK, dtype="float32")
        _write_array(
            root,
            _CANONICAL_50HZ,
            canonical_50hz,
            chunk_rows=CANONICAL_50HZ_CHUNK,
            dtype="float32",
        )


def write_frame_timestamps(
    uri: str,
    camera: str,
    timestamps_sec: F64,
    *,
    fps: float | None = None,
) -> None:
    """Persist ``frame_timestamps_sec/<camera>`` (float64 ``(F,)``) into an existing episode.

    Guards the video-physics sync SLA at write time: every value must be exactly a stored
    ``time`` value (membership, not tolerance), values must be non-decreasing, and when ``fps``
    is given ``abs(ts[k] - k / fps) <= timestep / 2``. Replaces an existing camera atomically
    (idempotent). ``FileNotFoundError`` if the episode does not exist.
    """
    store_dir = local_store_path(uri)
    if not _CAMERA.fullmatch(camera):
        raise ValueError(f"camera must match {CAMERA_PATTERN}, got {camera!r}")
    _require_dtype("timestamps_sec", timestamps_sec, np.float64)
    if timestamps_sec.ndim != 1 or timestamps_sec.shape[0] < 1:
        raise ValueError("timestamps_sec must be 1-D with at least one frame")
    if not bool(np.isfinite(timestamps_sec).all()):
        raise ValueError("timestamps_sec must be finite")
    if not bool((np.diff(timestamps_sec) >= 0.0).all()):
        raise ValueError("timestamps_sec must be non-decreasing")
    stamps = np.array(timestamps_sec, dtype=np.float64, copy=True)

    with open_telemetry(uri) as reader:
        stored = reader.time
        pos = np.searchsorted(stored, stamps, side="left")
        inside = pos < stored.shape[0]
        member = np.zeros(stamps.shape, dtype=bool)
        member[inside] = stored[pos[inside]] == stamps[inside]
        if not bool(member.all()):
            bad = int(np.flatnonzero(~member)[0])
            raise ValueError(
                f"timestamps_sec[{bad}]={stamps[bad]!r} is not a member of the stored time array"
            )
        if fps is not None:
            if not math.isfinite(fps) or fps <= 0.0:
                raise ValueError(f"fps must be finite and > 0, got {fps!r}")
            timestep = float(reader.attrs.get("timestep_sec", TIMESTEP_SEC_DEFAULT))  # pyright: ignore[reportArgumentType]
            ideal = np.arange(stamps.shape[0], dtype=np.float64) / fps
            err = np.abs(stamps - ideal)
            if not bool((err <= timestep / 2.0 + _FPS_BOUND_EPS).all()):
                bad = int(np.argmax(err))
                raise ValueError(
                    f"frame {bad}: |ts - k/fps| = {err[bad]:.6g} s exceeds timestep/2 = "
                    f"{timestep / 2.0:.6g} s"
                )

    if store_dir is None:
        _publish_remote_timestamps(uri, camera, stamps)
        return
    with LocalStore(store_dir) as store:
        root = _open_group(store, "r+")
        root.require_group(ZARR_FRAME_TIMESTAMPS_GROUP)
    group_dir = store_dir / ZARR_FRAME_TIMESTAMPS_GROUP
    tmp = _temp_sibling(store_dir)
    try:
        _write_timestamps_array(tmp, stamps)
        publish_dir(tmp, group_dir / camera)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _write_timestamps_array(path: Path, stamps: F64) -> None:
    """The one-chunk array of one camera as a standalone store in the new directory ``path``."""
    with LocalStore(path) as store:
        array = _create_array(store, shape=stamps.shape, chunks=(stamps.shape[0],), dtype="float64")
        array[...] = stamps


def _publish_remote_timestamps(uri: str, camera: str, stamps: F64) -> None:
    """Remote twin of the local publish: the group metadata is created if absent, then the camera
    array is published as a tree (old ``zarr.json`` removed first, chunk before ``zarr.json``)."""
    group = join(uri, ZARR_FRAME_TIMESTAMPS_GROUP)
    group_marker = join(group, "zarr.json")
    with tempfile.TemporaryDirectory(prefix="robosearch-zarr-") as scratch:
        if not exists(group_marker):
            parent_dir = Path(scratch) / "parent"
            with LocalStore(parent_dir) as store:
                root = _open_group(store, "w", zarr_format=3)
                root.require_group(ZARR_FRAME_TIMESTAMPS_GROUP)
            upload(parent_dir / ZARR_FRAME_TIMESTAMPS_GROUP / "zarr.json", group_marker)
        staged = Path(scratch) / camera
        _write_timestamps_array(staged, stamps)
        publish_tree(staged, join(group, camera))


# ------------------------------------------------------------------------------------ reader
@dataclass(frozen=True, eq=False)
class Window:
    """A half-open time slice ``[t0, t1)`` of an episode; every array is a private copy.

    ``index_start:index_stop`` is the slice of the *stored* axis (500 Hz steps for
    :meth:`TelemetryReader.read_window`, 50 Hz samples for ``read_window_50hz``);
    ``time`` holds the matching float64 time labels.
    """

    index_start: int
    index_stop: int
    time: F64  # shape: (n,)
    arrays: dict[str, F32]  # name -> shape: (n, ...)

    @property
    def n_steps(self) -> int:
        return self.index_stop - self.index_start


class TelemetryReader:
    """Read handle on one ``telemetry.zarr`` (context manager; reads only the chunks needed).

    The ``time`` array is read once on open and cached (read-only); array handles are cached
    lazily, and a window read fetches all requested arrays concurrently in a single hop onto
    zarr's I/O loop (sequential sync calls cost ~1 ms of fixed overhead each, which would eat
    the 10 ms budget of a 2 s window over ~10 arrays). Uses ``zarr``'s public async API plus
    ``zarr.core.sync.sync`` (zarr is pinned ``>=3,<4``).
    """

    def __init__(self, uri: str) -> None:
        path = local_store_path(uri)
        self._uri = uri
        self._remote: RemoteTree | None = None
        self._store: LocalStore | FsspecStore | None
        if path is None:
            self._remote = RemoteTree(uri)  # FileNotFoundError unless committed
            self._store = self._remote.store
        elif not (path / "zarr.json").is_file():
            raise FileNotFoundError(f"no telemetry.zarr at {uri}")
        else:
            self._store = LocalStore(path, read_only=True)
        try:
            with self._errors():
                self._group: AsyncGroup = sync(_open_group_async(self._store))
            layout = self._group.attrs.get("layout")
            if layout != LAYOUT_VERSION:
                raise ValueError(
                    f"{uri}: unsupported Zarr layout {layout!r}, expected {LAYOUT_VERSION!r}"
                )
            self._arrays: dict[str, AsyncArray[Any]] = {}
            time_array = self._array("time")
            with self._errors():
                time = np.array(sync(time_array.getitem(slice(None))), dtype=np.float64)
            if time.ndim != 1 or (time.shape[0] > 1 and not bool((np.diff(time) > 0.0).all())):
                raise ValueError(f"{uri}: stored time is not 1-D strictly increasing")
            time.flags.writeable = False
            self._time: F64 = time
            self._time_50hz: F64 | None = None
        except BaseException:
            self.close()
            raise

    def _errors(self) -> contextlib.AbstractContextManager[None]:
        """Scrub endpoint and credentials from the errors of a remote store."""
        return contextlib.nullcontext() if self._remote is None else _s3.scrubbed_errors()

    # -- lifecycle
    def close(self) -> None:
        """Release the store handle (idempotent)."""
        store, self._store = self._store, None
        remote, self._remote = self._remote, None
        if remote is not None:
            remote.close()
        elif store is not None:
            store.close()
        self._arrays = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._store is None:
            raise ValueError(f"TelemetryReader for {self._uri} is closed")

    def _array(self, name: str) -> AsyncArray[Any]:
        self._ensure_open()
        cached = self._arrays.get(name)
        if cached is not None:
            return cached
        try:
            with self._errors():
                node = sync(self._group.getitem(name))
        except KeyError:
            raise KeyError(f"array {name!r} is not in {self._uri}") from None
        if not isinstance(node, AsyncArray):
            raise KeyError(f"{name!r} is a group, not an array")
        self._arrays[name] = node
        return node

    # -- metadata
    @property
    def time(self) -> F64:
        """The stored ``time`` array (float64, read-only, shared: do not keep slices of it)."""
        self._ensure_open()
        return self._time

    @property
    def n_steps(self) -> int:
        return int(self._time.shape[0])

    @property
    def attrs(self) -> dict[str, object]:
        self._ensure_open()
        return dict(self._group.attrs)

    def has_array(self, name: str) -> bool:
        self._ensure_open()
        with self._errors():
            return bool(sync(self._group.contains(name)))

    def camera_names(self) -> tuple[str, ...]:
        """Cameras that have ``frame_timestamps_sec`` (sorted)."""
        self._ensure_open()
        if not self.has_array(ZARR_FRAME_TIMESTAMPS_GROUP):
            return ()
        with self._errors():
            node = sync(self._group.getitem(ZARR_FRAME_TIMESTAMPS_GROUP))
        if not isinstance(node, AsyncGroup):
            return ()

        async def keys() -> list[str]:
            return [key async for key in node.array_keys()]

        with self._errors():
            return tuple(sorted(sync(keys())))

    # -- reads
    def read_array(self, name: str) -> NDArray[Any]:
        """Read one whole array (``time`` and ``canonical_50hz`` included)."""
        array = self._array(name)
        with self._errors():
            return np.array(sync(array.getitem(slice(None))), copy=True)

    def read_frame_timestamps(self, camera: str) -> F64:
        """``frame_timestamps_sec/<camera>`` as float64 ``(F,)``; ``KeyError`` if absent."""
        self._ensure_open()
        if camera not in self.camera_names():
            raise KeyError(f"no frame_timestamps_sec for camera {camera!r} in {self._uri}")
        with self._errors():
            node = cast("AsyncGroup", sync(self._group.getitem(ZARR_FRAME_TIMESTAMPS_GROUP)))
            array = cast("AsyncArray[Any]", sync(node.getitem(camera)))
            return np.array(sync(array.getitem(slice(None))), dtype=np.float64)

    def index_range(
        self, t0_sec: float, t1_sec: float, *, atol_sec: float = DEFAULT_WINDOW_ATOL_SEC
    ) -> tuple[int, int]:
        """500 Hz index range ``[lo, hi)`` of the steps with ``t0 <= time < t1`` (searchsorted)."""
        self._ensure_open()
        return _locate(self._time, t0_sec, t1_sec, atol_sec)

    def _default_arrays(self) -> tuple[str, ...]:
        optional = tuple(n for n in ZARR_OPTIONAL_ARRAY_NAMES if self.has_array(n))
        return (*_STANDARD_500HZ, *optional)

    def read_window(
        self,
        t0_sec: float,
        t1_sec: float,
        arrays: Sequence[str] | None = None,
        *,
        atol_sec: float = DEFAULT_WINDOW_ATOL_SEC,
    ) -> Window:
        """Read the 500 Hz steps with ``t0 <= time < t1`` (half-open) of the named arrays.

        ``arrays=None`` reads every standard 500 Hz array plus the mocap arrays if present.
        The window is located with ``searchsorted`` on the stored ``time`` (invariant 2) and
        only the overlapping chunks are read. An empty window returns zero-row arrays.
        """
        names = self._default_arrays() if arrays is None else tuple(arrays)
        allowed = set(self._default_arrays())
        for name in names:
            if name not in allowed:
                raise KeyError(
                    f"unknown 500 Hz array {name!r}; available: {sorted(allowed)} "
                    f"(use read_window_50hz for {_CANONICAL_50HZ!r})"
                )
        lo, hi = self.index_range(t0_sec, t1_sec, atol_sec=atol_sec)
        data = self._read_rows(names, lo, hi)
        return Window(lo, hi, self._time[lo:hi].copy(), data)

    def read_window_50hz(
        self, t0_sec: float, t1_sec: float, *, atol_sec: float = DEFAULT_WINDOW_ATOL_SEC
    ) -> Window:
        """``canonical_50hz`` samples whose label ``time[10 i]`` lies in ``[t0, t1)``.

        ``Window.index_*`` index the 50 Hz axis; ``Window.time`` holds the labels. One tiny read
        (a 2 s window is 100 rows x 16 columns = one chunk, at most two).
        """
        self._ensure_open()
        array = self._array(_CANONICAL_50HZ)
        labels = self._time_50hz
        if labels is None:
            labels = downsampled_time(self._time)
            if labels.shape[0] != array.shape[0]:
                raise ValueError(
                    f"{self._uri}: canonical_50hz has {array.shape[0]} rows, expected "
                    f"{labels.shape[0]} for T={self._time.shape[0]}"
                )
            self._time_50hz = labels
        lo, hi = _locate(labels, t0_sec, t1_sec, atol_sec)
        rows = self._read_rows((_CANONICAL_50HZ,), lo, hi)
        return Window(lo, hi, labels[lo:hi].copy(), rows)

    def _read_rows(self, names: Sequence[str], lo: int, hi: int) -> dict[str, F32]:
        """Rows ``[lo, hi)`` of each array, fetched concurrently (empty range: no I/O)."""
        handles = {name: self._array(name) for name in names}
        if hi <= lo:
            return {
                name: np.zeros((0, *arr.shape[1:]), dtype=np.float32)
                for name, arr in handles.items()
            }

        def fetch(arr: AsyncArray[Any]) -> Coroutine[Any, Any, Any]:
            return arr.getitem(slice(lo, hi))

        async def gather() -> list[Any]:
            return await asyncio.gather(*(fetch(arr) for arr in handles.values()))

        with self._errors():
            blocks = sync(gather())
        return {
            name: np.array(block, dtype=np.float32, copy=True)
            for name, block in zip(handles, blocks, strict=True)
        }


def _locate(axis: F64, t0_sec: float, t1_sec: float, atol_sec: float) -> tuple[int, int]:
    if not (math.isfinite(t0_sec) and math.isfinite(t1_sec)):
        raise ValueError(f"window bounds must be finite, got [{t0_sec}, {t1_sec})")
    if t1_sec < t0_sec:
        raise ValueError(f"t1_sec ({t1_sec}) must be >= t0_sec ({t0_sec})")
    lo = int(np.searchsorted(axis, t0_sec - atol_sec, side="left"))
    hi = int(np.searchsorted(axis, t1_sec - atol_sec, side="left"))
    return lo, max(lo, hi)


def open_telemetry(uri: str) -> TelemetryReader:
    """Open a read handle (use as ``with open_telemetry(uri) as reader:``)."""
    return TelemetryReader(uri)


def read_window(
    uri: str, t0_sec: float, t1_sec: float, arrays: Sequence[str] | None = None
) -> Window:
    """One-shot 500 Hz window read (opens and closes a handle; keep a handle for many reads)."""
    with open_telemetry(uri) as reader:
        return reader.read_window(t0_sec, t1_sec, arrays)


def read_window_50hz(uri: str, t0_sec: float, t1_sec: float) -> Window:
    """One-shot ``canonical_50hz`` window read (opens and closes a handle)."""
    with open_telemetry(uri) as reader:
        return reader.read_window_50hz(t0_sec, t1_sec)
