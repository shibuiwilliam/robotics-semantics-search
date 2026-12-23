"""Image-space ground truth of ER-Sim-Bench: masks, boxes, hits, matching, lift, trajectories.

L3 (``pipeline``), ADR-0023 D-2 and D-3. Pure functions on arrays: no lake, no renderer, no GL
context. The camera model itself (intrinsics, ``project`` / ``lift``, the 0..1000 convention) is
:mod:`robosearch.sim.camera`; this module wraps it for the scorers.

Conventions (all pixel quantities):

* **Continuous pixel coordinates** ``(u, v)`` have the origin at the top-left *corner*; pixel
  ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)``. ER ``[y, x]`` in ``0..1000`` maps to
  ``u = x / 1000 * W``, ``v = y / 1000 * H`` (:func:`normalized_to_pixel`).
* **Index space.** A point is tested at its pixel ``(floor(v), floor(u))`` ("pixel centre rounding
  down", D-3); dilation and distances are measured between pixel indices.
* **Boxes** are continuous: a mask spanning columns 3..8 has ``u0 = 3`` and ``u1 = 9``; ER boxes
  convert with :func:`box_to_pixel`.
* **Guards** (no silent NaN, CLAUDE.md 9.1): empty masks, non-finite points and points outside
  the image never hit and never raise; zero-area boxes have IoU 0; precision, recall and mean IoU
  are ``None`` where their denominator is empty (the scorer decides what that means); a depth
  of 0 mm (no measurement) or 65535 (saturated) lifts to NaN.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import (  # pyright: ignore[reportMissingTypeStubs]
    linear_sum_assignment,  # pyright: ignore[reportUnknownVariableType]
)

from robosearch.pipeline._er.config import GeometryConfig
from robosearch.schemas.er import ERBox
from robosearch.sim.camera import (
    CameraView,
    depth_mm_to_m,
    normalized_to_pixel,
    pixel_to_normalized,
)

__all__ = [
    "BoxMatchResult",
    "BoxPair",
    "EntityObservation",
    "PixelBox",
    "ProjectedPixel",
    "ReturnedBox",
    "TrajectoryChecks",
    "TruthBox",
    "assign_by_iou",
    "box_iou",
    "box_to_pixel",
    "check_trajectory_2d",
    "dilate_mask",
    "distance_to_mask",
    "entity_kind",
    "label_family",
    "lift_pixel",
    "mask_box",
    "match_boxes",
    "normalized_to_pixel",
    "observe_entities",
    "pixel_to_normalized",
    "point_hit",
    "project_point",
    "scaled_hit_dilation_px",
    "scaled_min_visible_px",
]

BoolArr = NDArray[np.bool_]
F64 = NDArray[np.float64]
I32 = NDArray[np.int32]

_DISK_EPS: Final[float] = 1e-9
_KIND_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("distractor", re.compile(r"distractor_[0-9]+")),
    ("obstacle", re.compile(r"obstacle_[0-9]+")),
    ("stack_base", re.compile(r"stack_base_[0-9]+")),
)
_FIXED_KINDS: Final[dict[str, str]] = {
    "bin": "bin",
    "shelf_board": "shelf_board",
    "table_top": "table_top",
    "robot": "robot",
    "floor": "floor",
}
_OBJECT_PREFIX: Final[str] = "object_"
_WORD: Final[re.Pattern[str]] = re.compile(r"[a-z]+")


# --------------------------------------------------------------------------------- size scaling
def scaled_min_visible_px(cfg: GeometryConfig, width: int, height: int) -> int:
    """``ceil(min_visible_px * W * H / (W_ref * H_ref))``, at least 1 (120 at 640 x 480)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive, got {width}x{height}")
    area = width * height / (cfg.reference_width_px * cfg.reference_height_px)
    return max(1, math.ceil(cfg.min_visible_px * area - 1e-9))


def scaled_hit_dilation_px(cfg: GeometryConfig, width: int) -> float:
    """``hit_dilation_px * W / W_ref`` (4 px at 640 wide)."""
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    return float(cfg.hit_dilation_px) * width / cfg.reference_width_px


# ------------------------------------------------------------------------------------ boxes
@dataclass(frozen=True)
class PixelBox:
    """Axis-aligned box in continuous pixel coordinates (``u`` columns, ``v`` rows)."""

    u0: float
    v0: float
    u1: float
    v1: float

    @property
    def width(self) -> float:
        return max(0.0, self.u1 - self.u0)

    @property
    def height(self) -> float:
        return max(0.0, self.v1 - self.v0)

    @property
    def area(self) -> float:
        return self.width * self.height


def mask_box(mask: BoolArr) -> PixelBox | None:
    """Tight box of the ``True`` pixels, ``None`` for an empty mask."""
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 2 or not bool(arr.any()):
        return None
    rows = np.flatnonzero(arr.any(axis=1))
    cols = np.flatnonzero(arr.any(axis=0))
    return PixelBox(
        u0=float(cols[0]), v0=float(rows[0]), u1=float(cols[-1]) + 1.0, v1=float(rows[-1]) + 1.0
    )


def box_iou(a: PixelBox, b: PixelBox) -> float:
    """Intersection over union; 0 when either box has no area (a legal ER output)."""
    if a.area <= 0.0 or b.area <= 0.0:
        return 0.0
    iw = min(a.u1, b.u1) - max(a.u0, b.u0)
    ih = min(a.v1, b.v1) - max(a.v0, b.v0)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def box_to_pixel(box: ERBox, width: int, height: int) -> PixelBox:
    """An ER box (``y, x, y2, x2`` in 0..1000) in pixels of a ``width`` x ``height`` image."""
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive, got {width}x{height}")
    u0, v0, u1, v1 = box.to_pixel_box(width, height)
    return PixelBox(u0=u0, v0=v0, u1=u1, v1=v1)


# ------------------------------------------------------------------------ names and families
def entity_kind(name: str) -> str:
    """Kind of an entity name: object (``object_<shape>``), distractor, obstacle, stack_base,
    bin, shelf_board, table_top, robot, floor, or ``other``."""
    if name.startswith(_OBJECT_PREFIX) and len(name) > len(_OBJECT_PREFIX):
        return "object"
    for kind, pattern in _KIND_PATTERNS:
        if pattern.fullmatch(name):
            return kind
    return _FIXED_KINDS.get(name, "other")


def _word_forms(word: str) -> tuple[str, ...]:
    forms = [word]
    if word.endswith("es") and len(word) > 3:
        forms.append(word[:-2])
    if word.endswith("s") and len(word) > 2:
        forms.append(word[:-1])
    return tuple(forms)


def label_family(label: str, cfg: GeometryConfig) -> str | None:
    """The first configured family with a word equal to a lower-case word token of ``label``.

    Tokens are maximal runs of ``a-z`` in the lower-cased label; a trailing plural ``s`` / ``es``
    is also tried. ``None`` for a label without any known word (or an empty label).
    """
    forms = {f for token in _WORD.findall(label.lower()) for f in _word_forms(token)}
    if not forms:
        return None
    for family in cfg.label_families:
        if forms.intersection(family.words):
            return family.family
    return None


# ------------------------------------------------------------------------ entity observations
@dataclass(frozen=True, eq=False)
class EntityObservation:
    """One entity of a frame: its pixels, box and visibility (``mask`` is ``(H, W)`` bool)."""

    name: str
    kind: str
    family: str | None
    n_px: int
    box: PixelBox | None
    visible: bool
    mask: BoolArr


def observe_entities(
    entity_image: NDArray[np.integer[Any]],
    entity_names: Sequence[str],
    *,
    min_visible_px: int,
    family_of: Callable[[str], str | None],
) -> tuple[EntityObservation, ...]:
    """Observation of every named entity in an entity-index image (``-1`` = no entity).

    ``entity_image`` is a stored segmentation frame mapped through the model's geom-to-entity
    table (:meth:`robosearch.sim.camera.GeomEntityMap.entity_index_image`). One observation per
    name, in the order of ``entity_names``, also for an entity with no pixel (``n_px == 0``,
    ``box None``, not visible). ``visible`` iff ``n_px >= min_visible_px``; indices outside
    ``0 .. len(entity_names) - 1`` are ignored.
    """
    img = np.asarray(entity_image)
    if img.ndim != 2:
        raise ValueError(f"entity_image must be 2-D (H, W), got shape {img.shape}")
    if min_visible_px < 1:
        raise ValueError(f"min_visible_px must be >= 1, got {min_visible_px}")
    out: list[EntityObservation] = []
    for idx, name in enumerate(entity_names):
        mask = np.asarray(img == idx, dtype=np.bool_)
        n_px = int(mask.sum())
        out.append(
            EntityObservation(
                name=name,
                kind=entity_kind(name),
                family=family_of(name),
                n_px=n_px,
                box=mask_box(mask),
                visible=n_px >= min_visible_px,
                mask=mask,
            )
        )
    return tuple(out)


# ----------------------------------------------------------------------------- hit and distance
def _pixel_index(
    u: float, v: float, height: int | None = None, width: int | None = None
) -> tuple[int, int] | None:
    """``(row, col)`` of a finite point (floor), ``None`` for a non-finite one.

    The rule of ``sim.camera.pixel_to_index``: a point exactly on the far edge (``u == width`` or
    ``v == height``, what ``normalized_to_pixel`` gives for 1000) maps to the last pixel; without
    the image size no edge rule applies (``lift_pixel`` keeps its strict reading).
    """
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    row, col = math.floor(v), math.floor(u)
    if height is not None and v == height:
        row = height - 1
    if width is not None and u == width:
        col = width - 1
    return row, col


def point_hit(mask: BoolArr, u: float, v: float, dilation_px: float) -> bool:
    """Whether the point lies in ``mask`` dilated by a disk of radius ``dilation_px``.

    The point is tested at its pixel (rounded down); the disk is closed (a mask pixel exactly
    ``dilation_px`` away counts). A point on the far edge (``u == W`` or ``v == H``, i.e. a
    normalized coordinate of 1000) is tested at the last pixel. A point outside the image, a
    non-finite point and an empty mask never hit.
    """
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 2:
        return False
    height, width = arr.shape
    idx = _pixel_index(u, v, height, width)
    if idx is None:
        return False
    row, col = idx
    if not (0 <= row < height and 0 <= col < width):
        return False
    if dilation_px <= 0.0:
        return bool(arr[row, col])
    reach = math.ceil(dilation_px)
    r0, r1 = max(0, row - reach), min(height, row + reach + 1)
    c0, c1 = max(0, col - reach), min(width, col + reach + 1)
    window = arr[r0:r1, c0:c1]
    if not bool(window.any()):
        return False
    rr, cc = np.nonzero(window)
    d2 = (rr + r0 - row) ** 2 + (cc + c0 - col) ** 2
    return bool((d2 <= dilation_px * dilation_px + _DISK_EPS).any())


def distance_to_mask(mask: BoolArr, u: float, v: float) -> float | None:
    """Pixel distance (index space) from the point's pixel to the nearest mask pixel.

    ``0.0`` inside the mask; ``None`` for an empty mask or a non-finite point. The point may lie
    outside the image (its distance to the mask is still defined).
    """
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 2:
        return None
    idx = _pixel_index(u, v, arr.shape[0], arr.shape[1])
    if idx is None or not bool(arr.any()):
        return None
    rr, cc = np.nonzero(arr)
    d2 = (rr - idx[0]).astype(np.float64) ** 2 + (cc - idx[1]).astype(np.float64) ** 2
    return float(math.sqrt(float(d2.min())))


def dilate_mask(mask: BoolArr, radius_px: float) -> BoolArr:
    """``mask`` dilated by a closed disk of ``radius_px`` (index space); ``0`` copies the mask."""
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    out = arr.copy()
    if radius_px <= 0.0 or not bool(arr.any()):
        return out
    reach = math.ceil(radius_px)
    limit = radius_px * radius_px + _DISK_EPS
    height, width = arr.shape
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if (dy == 0 and dx == 0) or dy * dy + dx * dx > limit:
                continue
            src_r = slice(max(0, -dy), height - max(0, dy))
            dst_r = slice(max(0, dy), height - max(0, -dy))
            src_c = slice(max(0, -dx), width - max(0, dx))
            dst_c = slice(max(0, dx), width - max(0, -dx))
            out[dst_r, dst_c] |= arr[src_r, src_c]
    return out


# ------------------------------------------------------------------------------ box matching
@dataclass(frozen=True)
class ReturnedBox:
    """A box ER returned: pixel box and its label."""

    box: PixelBox
    label: str


@dataclass(frozen=True)
class TruthBox:
    """A ground-truth entity box: pixel box, label family (``None`` = none) and entity name."""

    box: PixelBox
    family: str | None
    name: str


@dataclass(frozen=True)
class BoxPair:
    """A matched pair: index into the returned list, index into the truth list, IoU."""

    returned: int
    truth: int
    iou: float


@dataclass(frozen=True)
class BoxMatchResult:
    """Outcome of :func:`match_boxes` (``None`` where a denominator is empty)."""

    pairs: tuple[BoxPair, ...]
    n_returned: int
    n_truth: int
    precision: float | None
    recall: float | None
    mean_iou: float | None

    @property
    def matched(self) -> int:
        return len(self.pairs)


def assign_by_iou(iou: NDArray[np.floating[Any]], threshold: float) -> list[tuple[int, int, float]]:
    """Hungarian assignment (maximum total IoU) over ``iou`` ``(R, T)``; pairs below ``threshold``
    are dropped.

    IoU values under the threshold are zeroed *before* the assignment so that a sub-threshold
    pair can never displace a valid one. Returns ``(returned, truth, iou)`` sorted by returned
    index; a pair counts iff its IoU is ``>= threshold``.
    """
    arr = np.asarray(iou, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"iou must be 2-D (R, T), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return []
    valid = np.where(np.isfinite(arr) & (arr >= threshold), arr, 0.0)
    assigned = linear_sum_assignment(-valid)  # pyright: ignore[reportUnknownVariableType]
    rows: NDArray[np.int64] = np.asarray(assigned[0], dtype=np.int64)  # pyright: ignore
    cols: NDArray[np.int64] = np.asarray(assigned[1], dtype=np.int64)  # pyright: ignore
    out: list[tuple[int, int, float]] = []
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        if valid[r, c] > 0.0:
            out.append((r, c, float(valid[r, c])))
    return sorted(out)


def match_boxes(
    returned: Sequence[ReturnedBox], truth: Sequence[TruthBox], cfg: GeometryConfig
) -> BoxMatchResult:
    """Hungarian matching on IoU, only between boxes of the same label family (D-3).

    A returned label whose family is unknown, or a truth box without a family, matches nothing.
    Duplicates of one object count once (the extra box is a false positive). Precision is
    ``matched / returned``, recall ``matched / truth``, mean IoU over the matched pairs.
    """
    n_ret, n_truth = len(returned), len(truth)
    iou = np.zeros((n_ret, n_truth), dtype=np.float64)
    families = [label_family(r.label, cfg) for r in returned]
    for i, ret in enumerate(returned):
        fam = families[i]
        if fam is None:
            continue
        for j, tru in enumerate(truth):
            if tru.family == fam:
                iou[i, j] = box_iou(ret.box, tru.box)
    pairs = tuple(
        BoxPair(returned=r, truth=t, iou=v) for r, t, v in assign_by_iou(iou, cfg.box_iou_threshold)
    )
    matched = len(pairs)
    return BoxMatchResult(
        pairs=pairs,
        n_returned=n_ret,
        n_truth=n_truth,
        precision=matched / n_ret if n_ret else None,
        recall=matched / n_truth if n_truth else None,
        mean_iou=float(np.mean([p.iou for p in pairs])) if pairs else None,
    )


# ----------------------------------------------------------------------- 3D lift and project
def lift_pixel(depth_mm: NDArray[np.uint16], u: float, v: float, view: CameraView) -> F64:
    """World point (3,) of pixel ``(u, v)`` through the stored depth, NaN where there is none.

    The depth is read at the point's pixel (rounded down); a stored 0 (no measurement), 65535
    (saturated), a non-finite point and a point outside the image give a NaN row.
    """
    depth = np.asarray(depth_mm)
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2-D (H, W), got shape {depth.shape}")
    nan = np.full(3, np.nan, dtype=np.float64)
    idx = _pixel_index(u, v)
    if idx is None:
        return nan
    row, col = idx
    height, width = depth.shape
    if not (0 <= row < height and 0 <= col < width):
        return nan
    metres = float(depth_mm_to_m(depth[row : row + 1, col : col + 1])[0, 0])
    return np.asarray(view.lift(float(u), float(v), metres), dtype=np.float64).reshape(3)


@dataclass(frozen=True)
class ProjectedPixel:
    """A world point seen by a camera: pixel, depth (m) and whether it lies in the image."""

    u: float
    v: float
    depth_m: float
    in_image: bool


def project_point(world_xyz: NDArray[np.floating[Any]], view: CameraView) -> ProjectedPixel | None:
    """Pixel of one world point; ``None`` when it is not in front of the camera or not finite."""
    point = np.asarray(world_xyz, dtype=np.float64).reshape(3)
    u, v, d = view.project(point)
    uu, vv = float(u), float(v)
    if not (math.isfinite(uu) and math.isfinite(vv)):
        return None
    inside = bool(view.in_image(np.asarray(uu), np.asarray(vv)))
    return ProjectedPixel(u=uu, v=vv, depth_m=float(d), in_image=inside)


# ------------------------------------------------------------------------------ trajectories
@dataclass(frozen=True)
class TrajectoryChecks:
    """The 2D validity tests of a trajectory (ADR-0023 D-3).

    ``end_in_region`` is ``None`` when the task has no end target (``cluttered_pick``).
    """

    start_on_object: bool
    end_in_region: bool | None
    clear_of_obstacles: bool
    n_points: int

    @property
    def valid(self) -> bool:
        """Every applicable test holds."""
        return self.start_on_object and self.end_in_region is not False and self.clear_of_obstacles


def check_trajectory_2d(
    points_uv: NDArray[np.floating[Any]],
    *,
    start_mask: BoolArr,
    end_mask: BoolArr | None,
    blocker_mask: BoolArr,
    dilation_px: float,
    sample_px: float,
) -> TrajectoryChecks:
    """Start on the object, end in the region, polyline clear of obstacles.

    ``points_uv`` is ``(n, 2)`` pixel waypoints ``(u, v)`` in order. ``start_mask`` is the target
    object, ``end_mask`` the target region (``None`` = no end test), ``blocker_mask`` the union of
    obstacle and distractor pixels. Start and end are tested against their masks dilated by
    ``dilation_px``; the polyline between consecutive waypoints is sampled every ``sample_px``
    and must not touch a blocker pixel (samples outside the image are ignored). An empty
    trajectory or a non-finite waypoint fails every test.
    """
    pts = np.asarray(points_uv, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_uv must have shape (n, 2), got {pts.shape}")
    n = int(pts.shape[0])
    end_unknown: bool | None = None if end_mask is None else False
    if n == 0 or not bool(np.isfinite(pts).all()):
        return TrajectoryChecks(False, end_unknown, False, n)
    start_ok = point_hit(start_mask, float(pts[0, 0]), float(pts[0, 1]), dilation_px)
    end_ok = (
        None
        if end_mask is None
        else point_hit(end_mask, float(pts[-1, 0]), float(pts[-1, 1]), dilation_px)
    )
    return TrajectoryChecks(
        start_on_object=start_ok,
        end_in_region=end_ok,
        clear_of_obstacles=_polyline_clear(pts, blocker_mask, sample_px),
        n_points=n,
    )


def _polyline_clear(pts: F64, blocker: BoolArr, sample_px: float) -> bool:
    arr = np.asarray(blocker, dtype=np.bool_)
    if arr.ndim != 2:
        raise ValueError(f"blocker_mask must be 2-D, got shape {arr.shape}")
    if not bool(arr.any()):
        return True
    pieces: list[F64] = [pts[:1]]
    for a, b in pairwise(pts):
        length = float(np.hypot(*(b - a)))
        count = max(2, math.ceil(length / sample_px) + 1)
        t = np.linspace(0.0, 1.0, count)[1:, None]
        pieces.append(a + (b - a) * t)
    samples = np.concatenate(pieces, axis=0)
    cols = np.floor(samples[:, 0]).astype(np.int64)
    rows = np.floor(samples[:, 1]).astype(np.int64)
    height, width = arr.shape
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return not bool(arr[rows[inside], cols[inside]].any())
