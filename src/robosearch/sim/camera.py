"""Camera geometry of stored episodes: intrinsics, pose at a stored step, project / lift, entities.

L2 (``sim``), Phase 7 (ADR-0023 D-2, spec 4.8.7). No renderer and no GL context: everything here
runs on a compiled ``MjModel`` plus ``mj_forward`` and is safe in any process. MuJoCo is reached
only through :func:`robosearch.sim.import_mujoco` (invariant 4); ``model`` / ``data`` arguments
are typed ``Any`` like in the rest of ``sim``.

Conventions (pinned by ``tests/unit/sim/test_camera.py`` against MuJoCo rays):

* **Camera frame.** MuJoCo cameras look along their own ``-z`` with ``y`` up and ``x`` to the image
  right. A point at camera coordinates ``(X, Y, Z)`` is in front of the camera iff ``Z < 0``; its
  *depth* is ``d = -Z`` (metres, along the optical axis, i.e. the quantity a depth buffer stores,
  not the Euclidean range).
* **Intrinsics.** ``f = (H / 2) / tan(fovy / 2)`` in pixels (same ``f`` for x and y: square pixels),
  principal point ``(W / 2, H / 2)``. ``W`` and ``H`` are the render size: the ``resolution`` of the
  stored ``model.xml`` camera unless the caller passes the size actually rendered (the keyframe
  renderer and Pass 2 both render at an explicit size; ``fovy`` is vertical, so ``f`` scales with
  ``H``). Cameras with explicit ``sensorsize`` intrinsics or an orthographic projection are
  refused.
* **Pixels.** Continuous image coordinates with the origin at the top-left *corner*: ``u`` is the
  column coordinate, ``v`` the row coordinate, pixel ``(row, col)`` covers
  ``[col, col + 1) x [row, row + 1)``. The ER convention ``[y, x]`` in ``0..1000`` maps to
  ``u = x / 1000 * W``, ``v = y / 1000 * H`` (:func:`normalized_to_pixel`);
  :func:`pixel_to_index` rounds down (and puts the far edge ``1000`` on the last pixel).
* **Projection.** ``X = (u - W/2) d / f``, ``Y = -(v - H/2) d / f``, ``Z = -d`` and
  ``world = cam_xpos + cam_xmat @ [X, Y, Z]`` (:func:`lift`); :func:`project` is the inverse.
* **Guards (no silent NaN, CLAUDE.md 9.1).** A depth that is zero, negative, NaN or infinite lifts
  to NaN (a stored depth of 0 mm is Pass 2's "no measurement"; :func:`depth_mm_to_m` maps it, and
  the saturated 65535, to NaN); a point at or behind the camera plane projects to ``u = v = NaN``
  (its signed ``d`` is still returned). Out-of-range normalized or pixel coordinates raise.

Stored steps (invariants 2, 3, 5). :func:`restore_step` copies one stored step of the telemetry
(``qpos, qvel, act, ctrl`` and mocap) into ``MjData``, sets ``data.time`` to that step's exact
stored ``time`` and runs ``mj_forward`` so poses and contacts are valid; every value handed back
(:class:`CameraPose`, :class:`ContactPoints`) is a copy that never aliases ``mjData``.
:func:`step_for_time` is the nearest-stored-step rule (``searchsorted`` on the stored axis, ties
to the lowest index, never ``round(t / dt)``); :func:`exact_step_for_time` is the exact lookup of
a persisted frame timestamp.

Entities (ADR-0023 D-2): :func:`build_geom_entity_map` maps every geom id of the stored model to
an entity name, so a stored segmentation frame becomes an entity image. Rule, in order: a geom
whose body (or an ancestor) is named ``object_*`` or fully matches one of the environment patterns
(``bin``, ``shelf_board``, ``obstacle_<n>``, ``distractor_<n>``, ``stack_base_<n>``) is that body's
name; a geom of a kinematic tree that contains any joint (the arm) is ``robot``; everything else
(floor, table) is the geom's own name (``floor``, ``table_top``). The patterns mirror
``configs/pipeline/annotator.yaml`` (``sim`` never imports ``pipeline``; pass the list when it
differs).
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.raw import TIMESTEP_SEC_DEFAULT
from robosearch.sim import import_mujoco
from robosearch.sim._collision import (
    CLS_FINGER,
    CLS_HAND,
    CLS_TARGET,
    GeomClassification,
    classify_geoms,
)
from robosearch.sim.mjcf_builder import load_model
from robosearch.sim.robot_descriptor import (
    OBJECT_SHAPES,
    ObjectShape,
    ObjectSpec,
    RobotDescriptor,
    load_robot_descriptor,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry

__all__ = [
    "DEFAULT_ENVIRONMENT_BODY_PATTERNS",
    "DEFAULT_OBJECT_BODY_PREFIX",
    "CameraIntrinsics",
    "CameraPose",
    "CameraView",
    "ContactPoints",
    "GeomEntityMap",
    "TelemetryState",
    "build_geom_entity_map",
    "camera_intrinsics",
    "camera_pose",
    "camera_view",
    "classify_for_episode",
    "contact_points",
    "contact_points_at_step",
    "depth_mm_to_m",
    "exact_step_for_time",
    "lift",
    "load_episode_model",
    "normalized_to_pixel",
    "pixel_to_index",
    "pixel_to_normalized",
    "project",
    "read_telemetry_state",
    "restore_step",
    "step_for_time",
]

F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
I64 = NDArray[np.int64]
U16 = NDArray[np.uint16]

DEFAULT_OBJECT_BODY_PREFIX: Final[str] = "object_"
DEFAULT_ENVIRONMENT_BODY_PATTERNS: Final[tuple[str, ...]] = (
    "bin",
    "shelf_board",
    "obstacle_[0-9]+",
    "distractor_[0-9]+",
    "stack_base_[0-9]+",
)
"""Same list as ``configs/pipeline/annotator.yaml`` ``environment_body_patterns``."""

ROBOT_ENTITY: Final[str] = "robot"
NORMALIZED_MAX: Final[float] = 1000.0
MIN_DEPTH_M: Final[float] = 1e-9
"""Depths at or below this are "not in front of the camera" (guard against division by ~0)."""
DEPTH_MM_SATURATED: Final[int] = 65535
_STEP_SLACK_SEC: Final[float] = 1e-12
_STATE_NAMES: Final[tuple[str, ...]] = ("qpos", "qvel", "ctrl", "act")


# ------------------------------------------------------------------------------------ intrinsics
@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics of a MuJoCo camera at a render size (module docs for the formulas)."""

    width: int
    height: int
    fovy_deg: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"size must be positive, got {self.width}x{self.height}")
        if not (math.isfinite(self.fovy_deg) and 0.0 < self.fovy_deg < 180.0):
            raise ValueError(f"fovy must be finite and in (0, 180) degrees, got {self.fovy_deg!r}")

    @classmethod
    def from_fovy(cls, fovy_deg: float, *, width: int, height: int) -> CameraIntrinsics:
        return cls(width=int(width), height=int(height), fovy_deg=float(fovy_deg))

    @property
    def focal_px(self) -> float:
        """``f = (H / 2) / tan(fovy / 2)`` in pixels (``x`` and ``y``)."""
        return (self.height / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0


def _camera_id(model: Any, camera: str) -> int:
    try:
        return int(model.camera(camera).id)
    except KeyError:
        raise ValueError(f"no camera {camera!r} in the model") from None


def camera_intrinsics(
    model: Any, camera: str, *, width: int | None = None, height: int | None = None
) -> CameraIntrinsics:
    """Intrinsics of ``camera`` at ``width`` x ``height`` (default: the MJCF ``resolution``).

    Raises:
        ValueError: unknown camera, only one of ``width`` / ``height``, an MJCF camera without a
            resolution and no explicit size, ``sensorsize`` intrinsics or an orthographic camera.
    """
    cid = _camera_id(model, camera)
    if hasattr(model, "cam_sensorsize") and bool(np.any(np.asarray(model.cam_sensorsize[cid]))):
        raise ValueError(f"camera {camera!r} uses sensorsize intrinsics; only fovy is supported")
    if hasattr(model, "cam_projection") and int(model.cam_projection[cid]) != 0:
        raise ValueError(f"camera {camera!r} is not a perspective camera")
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")
    if width is None or height is None:
        res = np.asarray(model.cam_resolution[cid], dtype=np.int64)
        if int(res[0]) <= 1 or int(res[1]) <= 1:
            raise ValueError(f"camera {camera!r} has no stored resolution; pass width and height")
        width, height = int(res[0]), int(res[1])
    return CameraIntrinsics.from_fovy(float(model.cam_fovy[cid]), width=width, height=height)


# ----------------------------------------------------------------------------------------- pose
@dataclass(frozen=True)
class CameraPose:
    """``cam_xpos`` (3,) and ``cam_xmat`` (3, 3) in world axes; owns read-only copies."""

    position: F64  # shape: (3,), world frame, metres
    rotation: F64  # shape: (3, 3), columns = camera x, y, z axes in world axes

    def __post_init__(self) -> None:
        position = np.array(self.position, dtype=np.float64, copy=True)
        rotation = np.array(self.rotation, dtype=np.float64, copy=True)
        if position.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError(
                f"pose needs position (3,) and rotation (3, 3), got {position.shape}, "
                f"{rotation.shape}"
            )
        position.flags.writeable = False
        rotation.flags.writeable = False
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "rotation", rotation)


def camera_pose(model: Any, data: Any, camera: str) -> CameraPose:
    """The pose of ``camera`` in ``data`` (call after ``mj_forward``; the result is a copy)."""
    cid = _camera_id(model, camera)
    return CameraPose(
        position=np.array(data.cam_xpos[cid], dtype=np.float64, copy=True),
        rotation=np.array(data.cam_xmat[cid], dtype=np.float64, copy=True).reshape(3, 3),
    )


# ------------------------------------------------------------------------------- project / lift
def project(
    world_xyz: NDArray[np.floating[Any]], pose: CameraPose, intrinsics: CameraIntrinsics
) -> tuple[F64, F64, F64]:
    """World points ``(..., 3)`` -> pixel ``(u, v)`` and depth ``d = -Z_cam`` (each ``(...)``).

    ``u`` and ``v`` are NaN where the point is not strictly in front of the camera
    (``d <= MIN_DEPTH_M``) or any input is non-finite; ``d`` is returned signed (negative = behind
    the camera) and NaN for a non-finite point.
    """
    world = np.asarray(world_xyz, dtype=np.float64)
    if world.shape[-1:] != (3,):
        raise ValueError(f"world_xyz must have a last axis of 3, got shape {world.shape}")
    cam = (world - pose.position) @ pose.rotation  # == R.T @ (w - p), row-wise
    depth = -cam[..., 2]
    in_front = np.isfinite(cam).all(axis=-1) & (depth > MIN_DEPTH_M)
    safe = np.where(in_front, depth, 1.0)
    f = intrinsics.focal_px
    u = np.where(in_front, intrinsics.cx + f * cam[..., 0] / safe, np.nan)
    v = np.where(in_front, intrinsics.cy - f * cam[..., 1] / safe, np.nan)
    return np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64), depth


def lift(
    u: NDArray[np.floating[Any]] | float,
    v: NDArray[np.floating[Any]] | float,
    depth_m: NDArray[np.floating[Any]] | float,
    pose: CameraPose,
    intrinsics: CameraIntrinsics,
) -> F64:
    """Pixel coordinates plus depth ``d`` (metres) -> world points ``(..., 3)``.

    ``u``, ``v`` and ``depth_m`` broadcast. A depth that is not finite and strictly positive
    (0 = no measurement) yields a NaN row, never a point on the camera plane.
    """
    uu, vv, dd = np.broadcast_arrays(
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
        np.asarray(depth_m, dtype=np.float64),
    )
    valid = np.isfinite(dd) & (dd > MIN_DEPTH_M) & np.isfinite(uu) & np.isfinite(vv)
    d = np.where(valid, dd, 0.0)
    f = intrinsics.focal_px
    cam = np.stack(
        [
            (np.where(valid, uu, 0.0) - intrinsics.cx) * d / f,
            -(np.where(valid, vv, 0.0) - intrinsics.cy) * d / f,
            -d,
        ],
        axis=-1,
    )
    world = pose.position + cam @ pose.rotation.T  # == p + R @ c, row-wise
    return np.asarray(np.where(valid[..., None], world, np.nan), dtype=np.float64)


@dataclass(frozen=True)
class CameraView:
    """A camera at one state: name, intrinsics at a render size and pose (all owned copies)."""

    name: str
    intrinsics: CameraIntrinsics
    pose: CameraPose

    def project(self, world_xyz: NDArray[np.floating[Any]]) -> tuple[F64, F64, F64]:
        """See :func:`project`."""
        return project(world_xyz, self.pose, self.intrinsics)

    def lift(
        self,
        u: NDArray[np.floating[Any]] | float,
        v: NDArray[np.floating[Any]] | float,
        depth_m: NDArray[np.floating[Any]] | float,
    ) -> F64:
        """See :func:`lift`."""
        return lift(u, v, depth_m, self.pose, self.intrinsics)

    def in_image(self, u: NDArray[np.floating[Any]], v: NDArray[np.floating[Any]]) -> NDArray[Any]:
        """True where ``(u, v)`` lies inside the image (NaN is outside)."""
        uu = np.asarray(u, dtype=np.float64)
        vv = np.asarray(v, dtype=np.float64)
        w, h = self.intrinsics.width, self.intrinsics.height
        return (uu >= 0.0) & (uu < w) & (vv >= 0.0) & (vv < h)


def camera_view(
    model: Any, data: Any, camera: str, *, width: int | None = None, height: int | None = None
) -> CameraView:
    """:class:`CameraView` of ``camera`` in the current (forwarded) ``data``."""
    return CameraView(
        name=camera,
        intrinsics=camera_intrinsics(model, camera, width=width, height=height),
        pose=camera_pose(model, data, camera),
    )


def depth_mm_to_m(depth_mm: NDArray[np.uint16]) -> F64:
    """Stored ``uint16`` mm -> float64 metres; 0 (background) and 65535 (saturated) -> NaN."""
    mm = np.asarray(depth_mm)
    out = mm.astype(np.float64) / 1000.0
    return np.asarray(
        np.where((mm == 0) | (mm == DEPTH_MM_SATURATED), np.nan, out), dtype=np.float64
    )


# ------------------------------------------------------------------------- 0..1000 ER convention
def _check_size(height: int, width: int) -> None:
    if height <= 0 or width <= 0:
        raise ValueError(f"size must be positive, got {width}x{height}")


def _check_normalized(name: str, value: float) -> float:
    out = float(value)
    if not (math.isfinite(out) and 0.0 <= out <= NORMALIZED_MAX):
        raise ValueError(f"{name} must be finite and in 0..1000, got {value!r}")
    return out


def normalized_to_pixel(y: float, x: float, height: int, width: int) -> tuple[float, float]:
    """ER ``[y, x]`` in 0..1000 -> pixel ``(u, v)``: ``u = x / 1000 * W``, ``v = y / 1000 * H``."""
    _check_size(height, width)
    yy = _check_normalized("y", y)
    xx = _check_normalized("x", x)
    return xx / NORMALIZED_MAX * width, yy / NORMALIZED_MAX * height


def pixel_to_normalized(u: float, v: float, height: int, width: int) -> tuple[float, float]:
    """Inverse of :func:`normalized_to_pixel`: ``(u, v)`` -> ``(y, x)`` in 0..1000."""
    _check_size(height, width)
    uu, vv = _check_pixel(u, v, height, width)
    return vv / height * NORMALIZED_MAX, uu / width * NORMALIZED_MAX


def _check_pixel(u: float, v: float, height: int, width: int) -> tuple[float, float]:
    uu, vv = float(u), float(v)
    if not (math.isfinite(uu) and math.isfinite(vv)):
        raise ValueError(f"pixel coordinates must be finite, got ({u!r}, {v!r})")
    if not (0.0 <= uu <= width and 0.0 <= vv <= height):
        raise ValueError(f"pixel ({uu}, {vv}) is outside the {width}x{height} image")
    return uu, vv


def pixel_to_index(u: float, v: float, height: int, width: int) -> tuple[int, int]:
    """Pixel ``(u, v)`` -> ``(row, col)``, rounded down; the far edge maps to the last pixel."""
    _check_size(height, width)
    uu, vv = _check_pixel(u, v, height, width)
    return min(math.floor(vv), height - 1), min(math.floor(uu), width - 1)


# ------------------------------------------------------------------------------ entity map
@dataclass(frozen=True)
class GeomEntityMap:
    """Geom id -> entity name for one compiled model (module docs for the rule)."""

    entity_names: tuple[str, ...]
    geom_entity: I32 = field(repr=False)  # shape: (ngeom,), index into entity_names

    def entity_of_geom(self, geom_id: int) -> str:
        return self.entity_names[int(self.geom_entity[int(geom_id)])]

    def entity_id(self, name: str) -> int:
        """Index of ``name`` in ``entity_names`` (``-1`` if the model has no such entity)."""
        try:
            return self.entity_names.index(name)
        except ValueError:
            return -1

    def geoms_of(self, name: str) -> I32:
        """Geom ids of entity ``name`` (empty for an unknown entity)."""
        idx = self.entity_id(name)
        if idx < 0:
            return np.zeros(0, dtype=np.int32)
        return np.flatnonzero(self.geom_entity == idx).astype(np.int32)

    def entity_index_image(self, seg_ids: NDArray[np.integer[Any]]) -> I32:
        """Stored segmentation ids (any shape) -> entity indices; ``-1`` where there is none.

        ``seg_ids < 0`` (background ``-1``, non-geom object ``-2``) and ids outside the model are
        ``-1``: never an ``IndexError``, never a wrap-around lookup.
        """
        ids = np.asarray(seg_ids)
        ngeom = int(self.geom_entity.shape[0])
        ok = (ids >= 0) & (ids < ngeom)
        looked = self.geom_entity[np.where(ok, ids, 0)]
        return np.asarray(np.where(ok, looked, -1), dtype=np.int32)

    def entity_mask(self, seg_ids: NDArray[np.integer[Any]], name: str) -> NDArray[np.bool_]:
        """Boolean mask of the pixels whose geom belongs to entity ``name``."""
        idx = self.entity_id(name)
        if idx < 0:
            return np.zeros(np.asarray(seg_ids).shape, dtype=np.bool_)
        return self.entity_index_image(seg_ids) == idx


def _body_names(model: Any) -> list[str]:
    return [str(model.body(b).name) for b in range(int(model.nbody))]


def build_geom_entity_map(
    model: Any,
    *,
    object_prefix: str = DEFAULT_OBJECT_BODY_PREFIX,
    environment_body_patterns: Sequence[str] = DEFAULT_ENVIRONMENT_BODY_PATTERNS,
) -> GeomEntityMap:
    """Entity of every geom of ``model`` (module docs); ``entity_names`` is in first-seen order."""
    env = (
        re.compile("|".join(f"(?:{p})" for p in environment_body_patterns))
        if environment_body_patterns
        else None
    )
    names = _body_names(model)
    parent = np.asarray(model.body_parentid, dtype=np.int64)
    rootid = np.asarray(model.body_rootid, dtype=np.int64)
    geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)
    jnt_root = {int(rootid[int(b)]) for b in np.asarray(model.jnt_bodyid, dtype=np.int64)}

    def entity_body(body: int) -> str | None:
        node = body
        while node > 0:
            name = names[node]
            if name and (name.startswith(object_prefix) or (env and env.fullmatch(name))):
                return name
            node = int(parent[node])
        return None

    ordered: list[str] = []
    index: dict[str, int] = {}
    geom_entity = np.zeros(int(model.ngeom), dtype=np.int32)
    for g in range(int(model.ngeom)):
        body = int(geom_body[g])
        entity = entity_body(body) if body > 0 else None
        if entity is None:
            if body > 0 and int(rootid[body]) in jnt_root:
                entity = ROBOT_ENTITY
            else:
                entity = str(model.geom(g).name) or names[body] or f"geom_{g}"
        if entity not in index:
            index[entity] = len(ordered)
            ordered.append(entity)
        geom_entity[g] = index[entity]
    return GeomEntityMap(entity_names=tuple(ordered), geom_entity=geom_entity)


# ------------------------------------------------------------------------------- stored steps
@dataclass(frozen=True)
class TelemetryState:
    """The replay arrays of one episode (what Pass 2 reads), float32 as stored."""

    time_sec: F64  # shape: (T,) float64, the sync key
    qpos: NDArray[np.floating[Any]]  # shape: (T, nq)
    qvel: NDArray[np.floating[Any]]  # shape: (T, nv)
    ctrl: NDArray[np.floating[Any]]  # shape: (T, nu)
    act: NDArray[np.floating[Any]]  # shape: (T, na)
    mocap_pos: NDArray[np.floating[Any]] | None  # shape: (T, nmocap, 3)
    mocap_quat: NDArray[np.floating[Any]] | None  # shape: (T, nmocap, 4)
    timestep_sec: float

    def __post_init__(self) -> None:
        time = np.asarray(self.time_sec, dtype=np.float64)
        if time.ndim != 1 or time.shape[0] < 1 or not bool(np.isfinite(time).all()):
            raise ValueError("time must be 1-D, non-empty and finite")
        if time.shape[0] > 1 and not bool((np.diff(time) > 0.0).all()):
            raise ValueError("time must be strictly increasing")
        steps = int(time.shape[0])
        arrays: dict[str, NDArray[np.floating[Any]] | None] = {
            "qpos": self.qpos,
            "qvel": self.qvel,
            "ctrl": self.ctrl,
            "act": self.act,
            "mocap_pos": self.mocap_pos,
            "mocap_quat": self.mocap_quat,
        }
        for name, arr in arrays.items():
            if arr is not None and int(np.asarray(arr).shape[0]) != steps:
                raise ValueError(f"{name} has {np.asarray(arr).shape[0]} rows, time has {steps}")
        if not (math.isfinite(self.timestep_sec) and self.timestep_sec > 0.0):
            raise ValueError(f"timestep_sec must be finite and > 0, got {self.timestep_sec!r}")

    @classmethod
    def from_arrays(
        cls,
        time_sec: F64,
        *,
        qpos: NDArray[np.floating[Any]],
        qvel: NDArray[np.floating[Any]],
        ctrl: NDArray[np.floating[Any]],
        act: NDArray[np.floating[Any]],
        mocap_pos: NDArray[np.floating[Any]] | None = None,
        mocap_quat: NDArray[np.floating[Any]] | None = None,
        timestep_sec: float = TIMESTEP_SEC_DEFAULT,
    ) -> TelemetryState:
        return cls(
            time_sec=np.asarray(time_sec, dtype=np.float64),
            qpos=qpos,
            qvel=qvel,
            ctrl=ctrl,
            act=act,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
            timestep_sec=float(timestep_sec),
        )

    @property
    def n_steps(self) -> int:
        return int(self.time_sec.shape[0])


def read_telemetry_state(telemetry_uri: str) -> TelemetryState:
    """Read the replay arrays of ``telemetry.zarr`` (whole arrays; a few MB per 10 s episode).

    Raises:
        ValueError: a non-finite value in ``qpos`` / ``qvel`` / ``ctrl`` / ``act`` (a diverged
            episode cannot be restored meaningfully).
    """
    with open_telemetry(telemetry_uri) as reader:
        time_sec = np.array(reader.time, dtype=np.float64, copy=True)
        timestep = float(reader.attrs.get("timestep_sec", TIMESTEP_SEC_DEFAULT))  # pyright: ignore[reportArgumentType]
        arrays = {n: np.asarray(reader.read_array(n)) for n in _STATE_NAMES}
        mocap_pos = reader.read_array("mocap_pos") if reader.has_array("mocap_pos") else None
        mocap_quat = reader.read_array("mocap_quat") if reader.has_array("mocap_quat") else None
    for name, arr in arrays.items():
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f"{telemetry_uri}: non-finite {name} in telemetry")
    return TelemetryState(
        time_sec=time_sec,
        qpos=arrays["qpos"],
        qvel=arrays["qvel"],
        ctrl=arrays["ctrl"],
        act=arrays["act"],
        mocap_pos=None if mocap_pos is None else np.asarray(mocap_pos),
        mocap_quat=None if mocap_quat is None else np.asarray(mocap_quat),
        timestep_sec=timestep,
    )


def step_for_time(time_sec: F64, t_sec: float) -> int:
    """Index of the stored step nearest to ``t_sec`` (ties: the lowest index).

    Raises:
        ValueError: ``t_sec`` is not finite or lies more than half the largest stored gap outside
            ``[time[0], time[-1]]`` (a request beyond the episode must not silently clamp).
    """
    t = float(t_sec)
    if not math.isfinite(t):
        raise ValueError(f"t_sec must be finite, got {t_sec!r}")
    axis = np.asarray(time_sec, dtype=np.float64)
    margin = float(np.max(np.diff(axis))) / 2.0 if axis.shape[0] > 1 else 0.0
    if (
        t < float(axis[0]) - margin - _STEP_SLACK_SEC
        or t > float(axis[-1]) + margin + _STEP_SLACK_SEC
    ):
        raise ValueError(
            f"t = {t:.6f} s is outside the stored time axis [{axis[0]:.6f}, {axis[-1]:.6f}] s"
        )
    pos = int(np.searchsorted(axis, t, side="left"))
    hi = min(pos, axis.shape[0] - 1)
    lo = max(pos - 1, 0)
    return lo if abs(float(axis[lo]) - t) <= abs(float(axis[hi]) - t) else hi


def exact_step_for_time(time_sec: F64, t_sec: float) -> int:
    """Index of the stored step whose ``time`` equals ``t_sec`` exactly (persisted timestamps)."""
    t = float(t_sec)
    axis = np.asarray(time_sec, dtype=np.float64)
    pos = int(np.searchsorted(axis, t, side="left"))
    if not math.isfinite(t) or pos >= axis.shape[0] or float(axis[pos]) != t:
        raise ValueError(f"t = {t_sec!r} s is not a stored time value")
    return pos


def restore_step(
    model: Any, data: Any, state: TelemetryState, step: int, *, mujoco_module: Any | None = None
) -> None:
    """Copy stored step ``step`` into ``data`` and run ``mj_forward`` (invariants 3 and 5).

    ``data.time`` becomes the step's exact stored time. Nothing is returned: read poses and
    contacts from ``data`` afterwards and copy them (:func:`camera_pose`, :func:`contact_points`
    do).

    ``mujoco_module`` is a test seam (a spy around the real module).

    Raises:
        ValueError: ``step`` out of range, or the telemetry does not match the compiled model.
    """
    idx = int(step)
    if not 0 <= idx < state.n_steps:
        raise ValueError(f"step {step} is outside 0..{state.n_steps - 1}")
    expected = {"qpos": model.nq, "qvel": model.nv, "ctrl": model.nu, "act": model.na}
    for name, dim in expected.items():
        got = int(np.asarray(getattr(state, name)).shape[1])
        if got != int(dim):
            raise ValueError(f"telemetry {name} has {got} columns but the model has {int(dim)}")
    nmocap = int(model.nmocap)
    stored = 0 if state.mocap_pos is None else int(np.asarray(state.mocap_pos).shape[1])
    if stored != nmocap:
        raise ValueError(f"telemetry has {stored} mocap bodies, the model has {nmocap}")
    data.time = float(state.time_sec[idx])
    data.qpos[:] = state.qpos[idx]
    data.qvel[:] = state.qvel[idx]
    if int(model.nu):
        data.ctrl[:] = state.ctrl[idx]
    if int(model.na):
        data.act[:] = state.act[idx]
    if state.mocap_pos is not None and state.mocap_quat is not None and nmocap:
        data.mocap_pos[:] = state.mocap_pos[idx]
        data.mocap_quat[:] = state.mocap_quat[idx]
    mj: Any = import_mujoco() if mujoco_module is None else mujoco_module
    mj.mj_forward(model, data)  # invariant 5


# ---------------------------------------------------------------------------------- contacts
@dataclass(frozen=True)
class ContactPoints:
    """Gripper-target contacts of one state (copies; ``n`` may be 0)."""

    world_xyz: F64  # shape: (n, 3), world frame, metres (MuJoCo contact position)
    geom_pairs: I32  # shape: (n, 2): (gripper geom id, target geom id)
    dist_m: F64  # shape: (n,), penetration depth is negative

    @property
    def n(self) -> int:
        return int(self.world_xyz.shape[0])

    def mean_world_xyz(self) -> F64:
        """Mean contact position; NaN ``(3,)`` when there is no contact (never 0)."""
        if self.n == 0:
            return np.full(3, np.nan, dtype=np.float64)
        return np.asarray(self.world_xyz.mean(axis=0), dtype=np.float64)


def contact_points(
    model: Any,
    data: Any,
    classification: GeomClassification,
    *,
    gripper_classes: Collection[int] = (CLS_FINGER, CLS_HAND),
    target_classes: Collection[int] = (CLS_TARGET,),
) -> ContactPoints:
    """Active contacts between a gripper geom and a target geom in the forwarded ``data``.

    Active means ``contact.exclude == 0``, the definition of ``sim.canonical``.

    ``classification`` comes from ``sim._collision.classify_geoms`` (:func:`classify_for_episode`);
    by default finger and hand geoms count as the gripper. No force threshold (ADR-0023 D-2).
    Positions are world-frame copies; pairs are ordered ``(gripper geom, target geom)``.
    """
    n = int(data.ncon)
    if n == 0:
        return _no_contacts()
    g1 = np.array(data.contact.geom1[:n], dtype=np.int64, copy=True)
    g2 = np.array(data.contact.geom2[:n], dtype=np.int64, copy=True)
    pos = np.array(data.contact.pos[:n], dtype=np.float64, copy=True)
    dist = np.array(data.contact.dist[:n], dtype=np.float64, copy=True)
    active = np.array(data.contact.exclude[:n], copy=True) == 0  # canonical.py "active contacts"
    cls = classification.geom_class
    gripper = np.fromiter(gripper_classes, dtype=np.int64)
    target = np.fromiter(target_classes, dtype=np.int64)
    forward = np.isin(cls[g1], gripper) & np.isin(cls[g2], target)
    backward = np.isin(cls[g2], gripper) & np.isin(cls[g1], target)
    keep = (forward | backward) & active
    if not bool(keep.any()):
        return _no_contacts()
    first = np.where(forward, g1, g2)[keep]
    second = np.where(forward, g2, g1)[keep]
    return ContactPoints(
        world_xyz=pos[keep],
        geom_pairs=np.stack([first, second], axis=1).astype(np.int32),
        dist_m=dist[keep],
    )


def _no_contacts() -> ContactPoints:
    return ContactPoints(
        world_xyz=np.zeros((0, 3), dtype=np.float64),
        geom_pairs=np.zeros((0, 2), dtype=np.int32),
        dist_m=np.zeros(0, dtype=np.float64),
    )


def contact_points_at_step(
    model: Any,
    data: Any,
    state: TelemetryState,
    step: int,
    classification: GeomClassification,
    *,
    gripper_classes: Collection[int] = (CLS_FINGER, CLS_HAND),
    target_classes: Collection[int] = (CLS_TARGET,),
) -> ContactPoints:
    """Restore stored step ``step`` (:func:`restore_step`) and return its :func:`contact_points`."""
    restore_step(model, data, state, step)
    return contact_points(
        model,
        data,
        classification,
        gripper_classes=gripper_classes,
        target_classes=target_classes,
    )


def _model_target_descriptor(model: Any, desc: RobotDescriptor) -> RobotDescriptor | None:
    """``desc`` with ``objects`` = the one ``object_<shape>`` body the stored model contains.

    A scenario scene (ADR-0021 D-3) renames its single target ``object_<shape>`` for any of the
    five shapes, while the loaded descriptor lists only the legacy ``box`` / ``cylinder`` slots.
    This is the same descriptor Pass 1 classified with (``scenario_descriptor``: key = shape,
    body / joint / geom named after the shape), recovered from the model instead of the layout
    so a stored episode needs nothing but its ``model.xml``. ``None`` when the model does not
    contain exactly one such body (legacy scenes keep the descriptor as loaded).
    """
    names = set(_body_names(model))
    found = [shape for shape in OBJECT_SHAPES if f"object_{shape}" in names]
    if len(found) != 1:
        return None
    shape = cast("ObjectShape", found[0])
    body = f"object_{shape}"
    pos = np.asarray(model.body(body).pos, dtype=np.float64)
    spec = ObjectSpec(
        body=body,
        joint=f"{body}_joint",
        geom=f"{body}_geom",
        shape=shape,
        home_pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
    )
    return desc.model_copy(update={"objects": {shape: spec}})


def classify_for_episode(
    model: Any,
    robot_model: str,
    target_object: str,
    *,
    environment_body_patterns: Sequence[str] = DEFAULT_ENVIRONMENT_BODY_PATTERNS,
) -> GeomClassification:
    """``sim._collision`` classification of a stored episode's model.

    ``robot_model`` / ``target_object`` are the catalog values (``franka_panda``; a shape key such
    as ``cylinder``); the environment bodies of the scenario (``bin``, ``obstacle_<n>``, ...) found
    in the model become ``OTHER_OBJECT`` exactly as in Pass 1.

    When the model holds exactly one ``object_<shape>`` body (every scenario scene, whatever the
    shape or template slot) that body is the target, as ``scenario_descriptor`` made it in
    Pass 1: ``target_object`` (a shape or the template slot name) is then not consulted. Models
    with no or several object bodies use the loaded robot descriptor and ``target_object``
    as before.
    """
    desc = load_robot_descriptor(robot_model)
    scenario_desc = _model_target_descriptor(model, desc)
    if scenario_desc is not None:
        desc = scenario_desc
        target_object = next(iter(desc.objects))
    env = (
        re.compile("|".join(f"(?:{p})" for p in environment_body_patterns))
        if (environment_body_patterns)
        else None
    )
    bodies = [n for n in _body_names(model) if env is not None and n and env.fullmatch(n)]
    return classify_geoms(model, desc, target_object, other_object_bodies=bodies)


def load_episode_model(
    lake_paths: LakePaths, episode_id: str, menagerie_root: Path | None = None
) -> Any:
    """Compile the stored ``episodes/<episode_id>/model.xml`` (no renderer, no GL context)."""
    xml_text = read_bytes(lake_paths.mjcf(episode_id)).decode("utf-8")
    return load_model(xml_text, menagerie_root)
