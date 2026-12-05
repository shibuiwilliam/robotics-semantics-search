"""Object and environment library of the Phase 6 scenario scenes (ADR-0021 D-3).

L2 (``sim``), pure: no MuJoCo import, no file writes. Three things live here:

1. **The library** (``configs/sim/library/objects.yaml`` and ``environment.yaml``): the five
   target shapes (``object_<shape>``; :data:`~robosearch.sim.robot_descriptor.OBJECT_SHAPES`)
   with their fixed sizes and template slot, and the environment parts ``bin``, ``shelf_board``,
   ``obstacle_<n>``, ``distractor_<n>``, ``stack_base_<n>`` with their geometry, friction and
   placement rules. Every item is a MuJoCo primitive written inline into ``model.xml``, so
   ``mjcf_sha256`` covers it and ``asset_manifest_sha256`` is unchanged (no file, no download).
2. **:class:`ScenarioLayout`**, the frozen interface between scenario resolution / Pass 1 (P6-A3)
   and the builder: the target's shape, size and start pose, every part's name, kind, primitive,
   size, pose, friction, density and colour, and the place point / height of the task. It is
   self-contained (the builder reads no library file) and its ``model_dump(mode="json")`` is what
   the ``scenario`` block of ``ground_truth.json`` records about the scene.
3. **:func:`plan_layout`**, the placement: a pure function of the resolved scenario parameters and
   the layout generator :func:`layout_rng` (``SeedSequence(episode_seed, spawn_key=(LAYOUT_TAG,))``,
   a stream separate from the controller's ``rng``). Footprints never overlap each other, the
   target, the robot keep-out or the table edge; obstacles also stay clear of the base-to-target
   corridor and of the transport region; distractors of the transport region (configurable).

:func:`scenario_descriptor` returns the robot descriptor whose ``objects`` holds exactly the
layout's target (in memory only), which is what the controllers, the outcome monitor and the
canonical recorder look objects up in. The XML surgery itself is in ``_mjcf.apply``.

Frames and units: world frame (z up, table top at ``RobotDescriptor.table_top_z_m``), metres,
radians, kg/m^3. A part's ``pos_m`` is its body position: the geom centre, except the bin whose
body origin is the centre of its floor's bottom face (on the table top).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    model_validator,
)

from robosearch.sim.robot_descriptor import (
    OBJECT_SHAPES,
    ObjectShape,
    ObjectSpec,
    RobotDescriptor,
    load_robot_descriptor,
    repo_root,
)

from .xmlutil import fmt_float, fmt_vec

__all__ = [
    "ENVIRONMENT_LIBRARY_PATH",
    "LAYOUT_TAG",
    "LEGACY_SHAPES",
    "LIBRARY_DIR",
    "MAX_DISTRACTORS",
    "MAX_OBSTACLES",
    "MAX_STACK_BASES",
    "OBJECTS_LIBRARY_PATH",
    "PART_KINDS",
    "PLACE_TARGETS",
    "EnvironmentLibrary",
    "LayoutError",
    "ObjectLibrary",
    "PartKind",
    "PartPlacement",
    "PlaceTarget",
    "PrimitiveShape",
    "ScenarioLayout",
    "ShapeDef",
    "TargetPlacement",
    "free_part_qpos",
    "geom_half_height_m",
    "geom_horizontal_radius_m",
    "geom_volume_m3",
    "layout_rng",
    "load_environment_library",
    "load_object_library",
    "part_body_element",
    "plan_layout",
    "scenario_descriptor",
    "shape_mass_kg",
    "shape_volume_m3",
    "upright_geom_quat",
]

type LegacyShape = Literal["box", "cylinder"]
type UprightAxis = Literal["x", "y", "z"]
type PrimitiveShape = Literal["box", "cylinder", "sphere"]
type PartKind = Literal["bin", "shelf", "obstacle", "distractor", "stack_base"]
type PlaceTarget = Literal["table", "bin", "shelf", "stack", "none"]
type Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
type PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
type NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
type _Unit = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
type Rgba = tuple[_Unit, _Unit, _Unit, _Unit]

LEGACY_SHAPES: Final[tuple[str, ...]] = ("box", "cylinder")
"""Shapes that have a template body in the base scenes (the slots)."""
PART_KINDS: Final[tuple[str, ...]] = ("bin", "shelf", "obstacle", "distractor", "stack_base")
PLACE_TARGETS: Final[tuple[str, ...]] = ("table", "bin", "shelf", "stack", "none")
MAX_DISTRACTORS: Final[int] = 5
MAX_OBSTACLES: Final[int] = 2
MAX_STACK_BASES: Final[int] = 2

LAYOUT_TAG: Final[int] = 0x4C41_594F  # "LAYO"
"""``spawn_key`` of the layout stream: ``SeedSequence(episode_seed, spawn_key=(LAYOUT_TAG,))``."""

LIBRARY_DIR: Final[Path] = repo_root() / "configs" / "sim" / "library"
OBJECTS_LIBRARY_PATH: Final[Path] = LIBRARY_DIR / "objects.yaml"
ENVIRONMENT_LIBRARY_PATH: Final[Path] = LIBRARY_DIR / "environment.yaml"

_SIZE_LEN: Final[dict[str, int]] = {
    "box": 3,
    "cylinder": 2,
    "sphere": 1,
    "capsule": 2,
    "ellipsoid": 3,
}
_BIN_SIZE_LEN: Final[int] = 5  # inner_half_x, inner_half_y, wall_height, wall_thickness, floor
_NUMBERED_KINDS: Final[dict[str, int]] = {
    "obstacle": MAX_OBSTACLES,
    "distractor": MAX_DISTRACTORS,
    "stack_base": MAX_STACK_BASES,
}
_FREE_KINDS: Final[frozenset[str]] = frozenset({"distractor", "stack_base"})
_FIXED_NAMES: Final[dict[str, str]] = {"bin": "bin", "shelf": "shelf_board"}
_ROBOT_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QUAT_IDENTITY: Final[tuple[float, float, float, float]] = (1.0, 0.0, 0.0, 0.0)
_AXES: Final[dict[str, int]] = {"x": 0, "y": 1, "z": 2}
_HALF_SQRT2: Final[float] = math.sqrt(0.5)
_UPRIGHT_QUAT: Final[dict[str, tuple[float, float, float, float] | None]] = {
    "z": None,
    "y": (_HALF_SQRT2, _HALF_SQRT2, 0.0, 0.0),  # +90 deg about x: local y -> world z
    "x": (_HALF_SQRT2, 0.0, -_HALF_SQRT2, 0.0),  # -90 deg about y: local x -> world z
}


class LayoutError(ValueError):
    """The resolved scenario parameters admit no valid layout (overlap, off the table, ...)."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ----------------------------------------------------------------------------- geometry
def _check_size(geom_type: str, size: Sequence[float]) -> None:
    want = _SIZE_LEN.get(geom_type)
    if want is None:
        raise ValueError(f"unsupported primitive {geom_type!r}")
    if len(size) != want:
        raise ValueError(f"{geom_type} needs {want} size values, got {len(size)}")


def _axes(geom_type: str, size: Sequence[float], upright_axis: str) -> tuple[float, float, float]:
    """(vertical half extent, horizontal half extent 1, horizontal half extent 2) of a box or an
    ellipsoid whose local ``upright_axis`` points along world z."""
    if upright_axis not in _AXES:
        raise ValueError(f"upright_axis must be one of {tuple(_AXES)}, got {upright_axis!r}")
    if geom_type not in ("box", "ellipsoid"):
        if upright_axis != "z":
            raise ValueError(f"{geom_type} is axisymmetric about z; upright_axis must be 'z'")
        return (0.0, 0.0, 0.0)  # unused for axisymmetric primitives
    a = _AXES[upright_axis]
    h1, h2 = (float(size[i]) for i in range(3) if i != a)
    return float(size[a]), h1, h2


def geom_half_height_m(geom_type: str, size: Sequence[float], upright_axis: str = "z") -> float:
    """Half of the vertical extent of an upright primitive (``upright_axis`` along world z)."""
    _check_size(geom_type, size)
    if geom_type in ("box", "ellipsoid"):
        return _axes(geom_type, size, upright_axis)[0]
    _axes(geom_type, size, upright_axis)  # validates the axis
    if geom_type == "cylinder":
        return float(size[1])
    if geom_type == "capsule":
        return float(size[0] + size[1])
    return float(size[0])  # sphere


def geom_horizontal_radius_m(
    geom_type: str, size: Sequence[float], upright_axis: str = "z"
) -> float:
    """Radius of the smallest world-z-aligned circle holding the footprint at any yaw."""
    _check_size(geom_type, size)
    if geom_type in ("box", "ellipsoid"):
        _, h1, h2 = _axes(geom_type, size, upright_axis)
        return float(math.hypot(h1, h2)) if geom_type == "box" else max(h1, h2)
    _axes(geom_type, size, upright_axis)
    return float(size[0])  # cylinder, sphere, capsule


def _horizontal_width_m(geom_type: str, size: Sequence[float], upright_axis: str) -> float:
    """Widest extent along a principal horizontal axis (the finger closing axis at yaw 0)."""
    if geom_type in ("box", "ellipsoid"):
        _, h1, h2 = _axes(geom_type, size, upright_axis)
        return 2.0 * max(h1, h2)
    return 2.0 * float(size[0])


def upright_geom_quat(upright_axis: str) -> tuple[float, float, float, float] | None:
    """Geom-frame quaternion (wxyz, in the body frame) turning local ``upright_axis`` onto +z;
    ``None`` for ``z`` (no rotation)."""
    if upright_axis not in _AXES:
        raise ValueError(f"upright_axis must be one of {tuple(_AXES)}, got {upright_axis!r}")
    return _UPRIGHT_QUAT[upright_axis]


def geom_volume_m3(geom_type: str, size: Sequence[float]) -> float:
    """Volume of a primitive with MuJoCo ``size`` semantics."""
    _check_size(geom_type, size)
    if geom_type == "box":
        return 8.0 * float(size[0] * size[1] * size[2])
    if geom_type == "cylinder":
        return math.pi * float(size[0]) ** 2 * 2.0 * float(size[1])
    if geom_type == "sphere":
        return 4.0 / 3.0 * math.pi * float(size[0]) ** 3
    if geom_type == "capsule":
        r, h = float(size[0]), float(size[1])
        return math.pi * r * r * 2.0 * h + 4.0 / 3.0 * math.pi * r**3
    return 4.0 / 3.0 * math.pi * float(size[0] * size[1] * size[2])  # ellipsoid


# ------------------------------------------------------------------------------ library
class ShapeDef(_Frozen):
    """One target shape of ``objects.yaml``."""

    geom_type: ObjectShape
    size_m: tuple[PositiveFloat, ...]
    upright_axis: UprightAxis = "z"
    slot: LegacyShape
    rgba: Rgba

    @model_validator(mode="after")
    def _sizes(self) -> ShapeDef:
        _check_size(self.geom_type, self.size_m)
        geom_half_height_m(self.geom_type, self.size_m, self.upright_axis)
        return self


class ObjectLibrary(_Frozen):
    """``configs/sim/library/objects.yaml``."""

    version: Literal[1]
    rest_clearance_m: NonNegativeFloat
    max_closing_width_m: PositiveFloat
    shapes: dict[ObjectShape, ShapeDef]

    @model_validator(mode="after")
    def _complete(self) -> ObjectLibrary:
        if tuple(sorted(self.shapes)) != tuple(sorted(OBJECT_SHAPES)):
            raise ValueError(f"objects.yaml must define exactly the shapes {OBJECT_SHAPES}")
        for name, shape in self.shapes.items():
            if shape.geom_type != name:
                raise ValueError(f"shape {name!r}: geom_type {shape.geom_type!r} != its key")
            width = _horizontal_width_m(shape.geom_type, shape.size_m, shape.upright_axis)
            if width > self.max_closing_width_m + 1e-12:
                raise ValueError(
                    f"shape {name!r}: width {width} m exceeds max_closing_width_m "
                    f"{self.max_closing_width_m}"
                )
        return self

    def volume_m3(self, shape: ObjectShape) -> float:
        s = self.shapes[shape]
        return geom_volume_m3(s.geom_type, s.size_m)


class RobotKeepout(_Frozen):
    base_xy_m: tuple[FiniteFloat, FiniteFloat]
    keepout_radius_m: PositiveFloat


class TablePlaceRegion(_Frozen):
    offset_max_m: PositiveFloat
    direction_x: FiniteFloat
    direction_y: FiniteFloat
    spread_rad: NonNegativeFloat = Field(lt=math.pi / 2)


class BinDef(_Frozen):
    inner_half_m: tuple[PositiveFloat, PositiveFloat]
    wall_height_m: PositiveFloat
    wall_thickness_m: PositiveFloat
    floor_thickness_m: PositiveFloat
    friction: NonNegativeFloat
    rgba: Rgba


class ShelfDef(_Frozen):
    half_size_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    friction: NonNegativeFloat
    rgba: Rgba


def _ordered(pair: tuple[float, float], what: str) -> None:
    if pair[0] > pair[1]:
        raise ValueError(f"{what}: low {pair[0]} > high {pair[1]}")


class ObstacleDef(_Frozen):
    shapes: tuple[Literal["box", "cylinder"], ...] = Field(min_length=1)
    half_width_m: tuple[PositiveFloat, PositiveFloat]
    height_m: tuple[PositiveFloat, PositiveFloat]
    ring_m: tuple[PositiveFloat, PositiveFloat]
    path_clearance_m: NonNegativeFloat
    friction: NonNegativeFloat
    rgba: Rgba

    @model_validator(mode="after")
    def _ranges(self) -> ObstacleDef:
        _ordered(self.half_width_m, "obstacle.half_width_m")
        _ordered(self.height_m, "obstacle.height_m")
        _ordered(self.ring_m, "obstacle.ring_m")
        return self


class DistractorDef(_Frozen):
    shapes: tuple[PrimitiveShape, ...] = Field(min_length=1)
    half_size_m: tuple[PositiveFloat, PositiveFloat]
    ring_m: tuple[PositiveFloat, PositiveFloat]
    avoid_place_region: bool
    place_clearance_m: NonNegativeFloat
    density_kg_m3: PositiveFloat
    friction: NonNegativeFloat
    rgba: Rgba

    @model_validator(mode="after")
    def _ranges(self) -> DistractorDef:
        _ordered(self.half_size_m, "distractor.half_size_m")
        _ordered(self.ring_m, "distractor.ring_m")
        return self


class StackBaseDef(_Frozen):
    half_size_m: PositiveFloat
    density_kg_m3: PositiveFloat
    friction: NonNegativeFloat
    rgba: Rgba


class EnvironmentLibrary(_Frozen):
    """``configs/sim/library/environment.yaml``."""

    version: Literal[1]
    table_xy_bounds_m: tuple[tuple[FiniteFloat, FiniteFloat], tuple[FiniteFloat, FiniteFloat]]
    table_margin_m: NonNegativeFloat
    clearance_m: NonNegativeFloat
    rest_clearance_m: NonNegativeFloat
    max_tries: PositiveInt
    robot: RobotKeepout
    table_place_region: TablePlaceRegion
    bin: BinDef
    shelf: ShelfDef
    obstacle: ObstacleDef
    distractor: DistractorDef
    stack_base: StackBaseDef


@cache
def _load_objects(path: str) -> ObjectLibrary:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ObjectLibrary.model_validate(raw)


@cache
def _load_environment(path: str) -> EnvironmentLibrary:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return EnvironmentLibrary.model_validate(raw)


def load_object_library(path: Path | None = None) -> ObjectLibrary:
    """Validated ``objects.yaml`` (default :data:`OBJECTS_LIBRARY_PATH`; memoized per path)."""
    return _load_objects(str(OBJECTS_LIBRARY_PATH if path is None else path))


def load_environment_library(path: Path | None = None) -> EnvironmentLibrary:
    """Validated ``environment.yaml`` (default :data:`ENVIRONMENT_LIBRARY_PATH`; memoized)."""
    return _load_environment(str(ENVIRONMENT_LIBRARY_PATH if path is None else path))


def shape_volume_m3(shape: ObjectShape, library: ObjectLibrary | None = None) -> float:
    """Volume of a target shape at its library size (for mass = density x volume, D-3)."""
    lib = load_object_library() if library is None else library
    return lib.volume_m3(shape)


def shape_mass_kg(
    shape: ObjectShape, density_kg_m3: float, library: ObjectLibrary | None = None
) -> float:
    """``density x volume`` of a target shape (ADR-0021 D-3 ``object_mass_kg``)."""
    if not (math.isfinite(density_kg_m3) and density_kg_m3 > 0.0):
        raise ValueError(f"density must be finite and > 0, got {density_kg_m3!r}")
    return density_kg_m3 * shape_volume_m3(shape, library)


# ------------------------------------------------------------------------------- layout
class TargetPlacement(_Frozen):
    """The single ``object_<shape>`` body of a scenario scene (free joint)."""

    shape: ObjectShape
    size_m: tuple[PositiveFloat, ...]
    upright_axis: UprightAxis = "z"  # geom-local axis along world z (body frame stays identity)
    slot: LegacyShape  # template body it replaces (and whose keyframe qpos slot it takes)
    pos_m: Vec3  # start pose (identity orientation), resting on the table
    rgba: Rgba

    @model_validator(mode="after")
    def _sizes(self) -> TargetPlacement:
        _check_size(self.shape, self.size_m)
        geom_half_height_m(self.shape, self.size_m, self.upright_axis)
        return self

    @property
    def body(self) -> str:
        return f"object_{self.shape}"

    @property
    def joint(self) -> str:
        return f"object_{self.shape}_joint"

    @property
    def geom(self) -> str:
        return f"object_{self.shape}_geom"

    @property
    def material(self) -> str:
        return f"object_{self.shape}_mat"


class PartPlacement(_Frozen):
    """One environment part (a body named after its entity).

    ``size_m`` is the MuJoCo ``size`` of the part's (main) geom: box half-extents, cylinder
    (radius, half-height), sphere (radius); for the bin ``(inner_half_x, inner_half_y,
    wall_height, wall_thickness, floor_thickness)``. ``yaw_rad`` turns the body about world z.
    Free parts (distractors, stack bases) carry a free joint ``<name>_joint`` and a density; the
    others are static (welded to the world).
    """

    name: str = Field(pattern=r"^[a-z_]+(_[1-9][0-9]*)?$")
    kind: PartKind
    shape: PrimitiveShape
    size_m: tuple[PositiveFloat, ...]
    pos_m: Vec3
    yaw_rad: FiniteFloat = 0.0
    free: bool
    density_kg_m3: PositiveFloat | None = None
    friction: NonNegativeFloat
    rgba: Rgba

    @model_validator(mode="after")
    def _consistent(self) -> PartPlacement:
        fixed = _FIXED_NAMES.get(self.kind)
        if fixed is not None:
            if self.name != fixed:
                raise ValueError(f"a {self.kind} part is named {fixed!r}, got {self.name!r}")
        elif not (
            self.name.startswith(f"{self.kind}_") and self.name[len(self.kind) + 1 :].isdigit()
        ):
            raise ValueError(f"a {self.kind} part is named {self.kind}_<n>, got {self.name!r}")
        if self.free != (self.kind in _FREE_KINDS):
            raise ValueError(f"{self.name}: free must be {self.kind in _FREE_KINDS}")
        if (self.density_kg_m3 is not None) != self.free:
            raise ValueError(f"{self.name}: density_kg_m3 is required for free parts only")
        if self.kind == "bin":
            if self.shape != "box" or len(self.size_m) != _BIN_SIZE_LEN:
                raise ValueError("bin: shape box and 5 size values")
        else:
            _check_size(self.shape, self.size_m)
        if self.kind in ("shelf", "stack_base") and self.shape != "box":
            raise ValueError(f"{self.name}: a {self.kind} is a box")
        if self.kind == "obstacle" and self.shape == "sphere":
            raise ValueError(f"{self.name}: an obstacle is a box or a cylinder")
        return self

    @property
    def number(self) -> int | None:
        """``n`` of ``<kind>_<n>`` (``None`` for ``bin`` and ``shelf_board``)."""
        return None if self.kind in _FIXED_NAMES else int(self.name.rsplit("_", 1)[1])


class ScenarioLayout(_Frozen):
    """Frozen scene description of one scenario episode (ADR-0021 D-3).

    ``place_xy_m`` is the place point of a scene-place task (bin, shelf, stack centre) or an
    explicit table place point; ``None`` when the program draws it (``pick_and_place`` and
    ``cluttered_pick``) or there is none. ``place_height_m`` is the world z of the surface the
    target must rest on (bin floor top, shelf board top, top stack base top), ``None`` for
    ``table`` / ``none``.
    """

    target: TargetPlacement
    parts: tuple[PartPlacement, ...] = ()
    place_target: PlaceTarget
    place_xy_m: tuple[FiniteFloat, FiniteFloat] | None = None
    place_height_m: FiniteFloat | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ScenarioLayout:
        names = [p.name for p in self.parts]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate part names: {names}")
        for kind in PART_KINDS:
            mine = [p for p in self.parts if p.kind == kind]
            if kind in _FIXED_NAMES:
                if len(mine) > 1:
                    raise ValueError(f"at most one {kind}")
                continue
            numbers = [p.number for p in mine]
            if numbers != list(range(1, len(mine) + 1)):
                raise ValueError(f"{kind} parts must be numbered 1..n in order, got {names}")
            if len(mine) > _NUMBERED_KINDS[kind]:
                raise ValueError(f"at most {_NUMBERED_KINDS[kind]} {kind} parts")
        counts = {k: self.count(k) for k in PART_KINDS}
        needs = {"bin": "bin", "shelf": "shelf", "stack": "stack_base"}
        for target, kind in needs.items():
            if (self.place_target == target) != (counts[kind] > 0):
                raise ValueError(f"a {kind} part exists iff place_target is {target!r}")
        scene_place = self.place_target in needs
        if scene_place and (self.place_xy_m is None or self.place_height_m is None):
            raise ValueError(f"place_target {self.place_target!r} needs place_xy_m and height")
        if not scene_place and self.place_height_m is not None:
            raise ValueError("place_height_m is only for bin, shelf and stack")
        if self.place_target == "none" and self.place_xy_m is not None:
            raise ValueError("place_target 'none' has no place point")
        return self

    def count(self, kind: str) -> int:
        """Number of parts of ``kind``."""
        return sum(1 for p in self.parts if p.kind == kind)

    @property
    def part_bodies(self) -> tuple[str, ...]:
        """Body names of every part: classify them ``OTHER_OBJECT`` (``classify_geoms``)."""
        return tuple(p.name for p in self.parts)

    @property
    def entity_names(self) -> tuple[str, ...]:
        """Target body, then the part bodies, in scene (document) order."""
        return (self.target.body, *self.part_bodies)

    @property
    def free_parts(self) -> tuple[PartPlacement, ...]:
        """Free parts in qpos order (after the target's free joint)."""
        return tuple(p for p in self.parts if p.free)


def scenario_descriptor(desc: RobotDescriptor, layout: ScenarioLayout) -> RobotDescriptor:
    """``desc`` whose ``objects`` holds exactly the layout's target (in memory, not validated
    against the YAML); the key is the target shape, the value names ``object_<shape>``."""
    t = layout.target
    spec = ObjectSpec(body=t.body, joint=t.joint, geom=t.geom, shape=t.shape, home_pos_m=t.pos_m)
    return desc.model_copy(update={"objects": {t.shape: spec}})


# ---------------------------------------------------------------------------- placement
def layout_rng(episode_seed: int) -> np.random.Generator:
    """The layout stream of an episode (independent of the controller's ``default_rng(seed)``)."""
    return np.random.default_rng(np.random.SeedSequence(episode_seed, spawn_key=(LAYOUT_TAG,)))


@dataclass(frozen=True)
class _Footprint:
    """A circle (``half is None``) or an axis-aligned rectangle in the table plane."""

    x: float
    y: float
    radius: float = 0.0
    half: tuple[float, float] | None = None


def _gap(a: _Footprint, b: _Footprint) -> float:
    """Separation of two footprints (negative or zero = touching / overlapping)."""
    if a.half is None and b.half is None:
        return math.hypot(a.x - b.x, a.y - b.y) - a.radius - b.radius
    if a.half is not None and b.half is not None:
        return max(abs(a.x - b.x) - a.half[0] - b.half[0], abs(a.y - b.y) - a.half[1] - b.half[1])
    rect, circ = (a, b) if a.half is not None else (b, a)
    assert rect.half is not None
    dx = max(abs(circ.x - rect.x) - rect.half[0], 0.0)
    dy = max(abs(circ.y - rect.y) - rect.half[1], 0.0)
    if dx == 0.0 and dy == 0.0:
        return -circ.radius
    return math.hypot(dx, dy) - circ.radius


def _seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    den = vx * vx + vy * vy
    t = 0.0 if den == 0.0 else min(1.0, max(0.0, ((px - ax) * vx + (py - ay) * vy) / den))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


@dataclass(frozen=True)
class _Sector:
    """Circular sector (apex, centre direction, half-angle < pi/2, radius) in the table plane."""

    ax: float
    ay: float
    angle: float
    half_angle: float
    radius: float

    def distance(self, px: float, py: float) -> float:
        dx, dy = px - self.ax, py - self.ay
        r = math.hypot(dx, dy)
        if r == 0.0:
            return 0.0
        phi = (math.atan2(dy, dx) - self.angle + math.pi) % (2.0 * math.pi) - math.pi
        if abs(phi) <= self.half_angle:
            return max(0.0, r - self.radius)
        return min(
            _seg_dist(
                px,
                py,
                self.ax,
                self.ay,
                self.ax + self.radius * math.cos(self.angle + s * self.half_angle),
                self.ay + self.radius * math.sin(self.angle + s * self.half_angle),
            )
            for s in (-1.0, 1.0)
        )


class _Placer:
    """Footprint bookkeeping of one layout (all checks of the module docstring)."""

    def __init__(self, env: EnvironmentLibrary, robot_base: tuple[float, float]) -> None:
        self.env = env
        (x0, x1), (y0, y1) = env.table_xy_bounds_m
        m = env.table_margin_m
        self.bounds = (x0 + m, x1 - m, y0 + m, y1 - m)
        self.robot = _Footprint(robot_base[0], robot_base[1], env.robot.keepout_radius_m)
        self.taken: list[tuple[str, _Footprint]] = []

    def on_table(self, fp: _Footprint) -> bool:
        hx, hy = (fp.radius, fp.radius) if fp.half is None else fp.half
        x0, x1, y0, y1 = self.bounds
        return x0 <= fp.x - hx and fp.x + hx <= x1 and y0 <= fp.y - hy and fp.y + hy <= y1

    def conflict(self, fp: _Footprint) -> str | None:
        """Why ``fp`` cannot be placed, or ``None``."""
        if not self.on_table(fp):
            return "off the table"
        if _gap(fp, self.robot) < 0.0:
            return "inside the robot keep-out"
        for name, other in self.taken:
            if _gap(fp, other) < self.env.clearance_m:
                return f"overlaps {name}"
        return None

    def take(self, name: str, fp: _Footprint) -> None:
        self.taken.append((name, fp))


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def _ring_candidates(
    rng: np.random.Generator, cx: float, cy: float, ring: tuple[float, float], tries: int
) -> Iterator[tuple[float, float]]:
    lo2, hi2 = ring[0] ** 2, ring[1] ** 2
    for _ in range(tries):
        r = math.sqrt(float(rng.uniform(lo2, hi2)))  # area-uniform in the ring
        theta = float(rng.uniform(-math.pi, math.pi))
        yield cx + r * math.cos(theta), cy + r * math.sin(theta)


def _target_placement(
    desc: RobotDescriptor, shape: ObjectShape, lib: ObjectLibrary
) -> TargetPlacement:
    sdef = lib.shapes[shape]
    home = desc.objects[sdef.slot].home_pos_m
    z = desc.table_top_z_m + geom_half_height_m(sdef.geom_type, sdef.size_m, sdef.upright_axis)
    return TargetPlacement(
        shape=shape,
        size_m=sdef.size_m,
        upright_axis=sdef.upright_axis,
        slot=sdef.slot,
        pos_m=(float(home[0]), float(home[1]), z + lib.rest_clearance_m),
        rgba=sdef.rgba,
    )


def _transport_region(
    env: EnvironmentLibrary,
    target: TargetPlacement,
    place_target: str,
    place_xy: tuple[float, float] | None,
) -> _Sector | None:
    tx, ty = target.pos_m[0], target.pos_m[1]
    if place_xy is not None:  # a straight transport segment to the known place point
        dx, dy = place_xy[0] - tx, place_xy[1] - ty
        return _Sector(tx, ty, math.atan2(dy, dx), 0.0, math.hypot(dx, dy))
    if place_target != "table":
        return None
    reg = env.table_place_region
    side = 1.0 if ty >= 0.0 else -1.0  # as sim/controllers/pick_place.py
    angle = math.atan2(side * reg.direction_y, reg.direction_x)
    return _Sector(tx, ty, angle, reg.spread_rad, reg.offset_max_m)


def _place_parts(
    placer: _Placer,
    env: EnvironmentLibrary,
    table_z: float,
    place_target: str,
    place_xy: tuple[float, float] | None,
    shelf_height_m: float | None,
    n_stack_base: int,
) -> tuple[list[PartPlacement], float | None]:
    """The bin / shelf / stack bases at the place point and the place height."""
    if place_target in ("table", "none"):
        return [], None
    assert place_xy is not None
    px, py = place_xy
    parts: list[PartPlacement] = []
    if place_target == "bin":
        b = env.bin
        hx = b.inner_half_m[0] + b.wall_thickness_m
        hy = b.inner_half_m[1] + b.wall_thickness_m
        fp = _Footprint(px, py, half=(hx, hy))
        size = (*b.inner_half_m, b.wall_height_m, b.wall_thickness_m, b.floor_thickness_m)
        parts.append(
            PartPlacement(
                name="bin",
                kind="bin",
                shape="box",
                size_m=size,
                pos_m=(px, py, table_z),
                free=False,
                friction=b.friction,
                rgba=b.rgba,
            )
        )
        height = table_z + b.floor_thickness_m
        fps = [("bin", fp)]
    elif place_target == "shelf":
        s = env.shelf
        if shelf_height_m is None or not shelf_height_m > s.half_size_m[2]:
            raise LayoutError(f"shelf_height_m must exceed the board thickness: {shelf_height_m}")
        fp = _Footprint(px, py, half=(s.half_size_m[0], s.half_size_m[1]))
        parts.append(
            PartPlacement(
                name="shelf_board",
                kind="shelf",
                shape="box",
                size_m=s.half_size_m,
                pos_m=(px, py, table_z + shelf_height_m - s.half_size_m[2]),
                free=False,
                friction=s.friction,
                rgba=s.rgba,
            )
        )
        height = table_z + shelf_height_m
        fps = [("shelf_board", fp)]
    else:  # stack
        sb = env.stack_base
        h = sb.half_size_m
        fp = _Footprint(px, py, radius=math.hypot(h, h))
        fps = []
        for i in range(1, n_stack_base + 1):
            z = table_z + (2 * i - 1) * h + i * env.rest_clearance_m
            parts.append(
                PartPlacement(
                    name=f"stack_base_{i}",
                    kind="stack_base",
                    shape="box",
                    size_m=(h, h, h),
                    pos_m=(px, py, z),
                    free=True,
                    density_kg_m3=sb.density_kg_m3,
                    friction=sb.friction,
                    rgba=sb.rgba,
                )
            )
        height = table_z + 2.0 * n_stack_base * h
        fps = [("stack_base", fp)]
    for name, f in fps:
        why = placer.conflict(f)
        if why is not None:
            raise LayoutError(f"{name} at the place point {place_xy}: {why}")
        placer.take(name, f)
    return parts, height


def _distractor_spot(
    rng: np.random.Generator,
    placer: _Placer,
    env: EnvironmentLibrary,
    transport: _Sector | None,
    target_xy: tuple[float, float],
    radius: float,
) -> tuple[float, float] | None:
    """Ring spot of one distractor: first ``max_tries`` candidates that also keep the transport
    region free (``avoid_place_region``); if none fits (crowded ring, about 1 % of the 5 + 2 part
    layouts), a second pass of ``max_tries`` without that preference. Deterministic per stream;
    the per-part decision keeps fewer-distractor layouts a prefix of larger ones."""
    di = env.distractor
    passes = (True, False) if di.avoid_place_region and transport is not None else (False,)
    for avoid in passes:
        for cx, cy in _ring_candidates(rng, target_xy[0], target_xy[1], di.ring_m, env.max_tries):
            if placer.conflict(_Footprint(cx, cy, radius)) is not None:
                continue
            if (
                avoid
                and transport is not None
                and transport.distance(cx, cy) < radius + di.place_clearance_m
            ):
                continue
            return cx, cy
    return None


def plan_layout(
    robot_model: str,
    *,
    target_shape: ObjectShape,
    episode_seed: int,
    place_target: PlaceTarget = "table",
    place_offset_m: float | None = None,
    place_direction_rad: float | None = None,
    shelf_height_m: float | None = None,
    n_stack_base: int = 0,
    n_distractors: int = 0,
    n_obstacles: int = 0,
    objects: ObjectLibrary | None = None,
    environment: EnvironmentLibrary | None = None,
) -> ScenarioLayout:
    """Place the target and the environment parts of one scenario episode (pure, deterministic).

    The target starts at its shape's template slot, resting on the table. The place point (bin,
    shelf, stack centre; optional for ``table``) is ``target xy + place_offset_m * (cos, sin)
    (place_direction_rad)``. Obstacles are drawn first, then distractors, each from
    :func:`layout_rng` by rejection sampling, so a layout with fewer distractors is a prefix of
    one with more (same seed and other parameters).

    Raises:
        ValueError: inconsistent arguments (a place point for ``none``, a missing shelf height,
            counts out of range, unknown robot).
        LayoutError: the parameters admit no layout (a fixed part overlaps the target, the robot
            keep-out or the table edge; a ring part found no free spot in ``max_tries``).
    """
    lib = load_object_library() if objects is None else objects
    env = load_environment_library() if environment is None else environment
    if target_shape not in lib.shapes:
        raise ValueError(f"unknown target shape {target_shape!r}; known {OBJECT_SHAPES}")
    if place_target not in PLACE_TARGETS:
        raise ValueError(f"unknown place_target {place_target!r}; known {PLACE_TARGETS}")
    if not 0 <= n_distractors <= MAX_DISTRACTORS:
        raise ValueError(f"n_distractors must be in 0..{MAX_DISTRACTORS}, got {n_distractors}")
    if not 0 <= n_obstacles <= MAX_OBSTACLES:
        raise ValueError(f"n_obstacles must be in 0..{MAX_OBSTACLES}, got {n_obstacles}")
    if (place_target == "stack") != (n_stack_base > 0) or n_stack_base > MAX_STACK_BASES:
        raise ValueError(
            f"n_stack_base must be 1..{MAX_STACK_BASES} for stack and 0 otherwise, "
            f"got {n_stack_base} for {place_target!r}"
        )
    if (place_target == "shelf") != (shelf_height_m is not None):
        raise ValueError("shelf_height_m is given iff place_target is 'shelf'")
    if (place_offset_m is None) != (place_direction_rad is None):
        raise ValueError("place_offset_m and place_direction_rad come together")
    has_point = place_offset_m is not None
    if place_target in ("bin", "shelf", "stack") and not has_point:
        raise ValueError(f"place_target {place_target!r} needs place_offset_m and direction")
    if place_target == "none" and has_point:
        raise ValueError("place_target 'none' takes no place point")

    if not _ROBOT_NAME_RE.match(robot_model):
        raise ValueError(f"unknown robot_model {robot_model!r}")
    try:
        desc = load_robot_descriptor(robot_model)
    except FileNotFoundError:
        raise ValueError(f"unknown robot_model {robot_model!r}") from None
    table_z = float(desc.table_top_z_m)
    target = _target_placement(desc, target_shape, lib)
    tx, ty = target.pos_m[0], target.pos_m[1]
    place_xy: tuple[float, float] | None = None
    if place_offset_m is not None and place_direction_rad is not None:
        if not (math.isfinite(place_offset_m) and place_offset_m > 0.0):
            raise ValueError(f"place_offset_m must be finite and > 0, got {place_offset_m}")
        if not math.isfinite(place_direction_rad):
            raise ValueError("place_direction_rad must be finite")
        place_xy = (
            tx + place_offset_m * math.cos(place_direction_rad),
            ty + place_offset_m * math.sin(place_direction_rad),
        )

    placer = _Placer(env, env.robot.base_xy_m)
    tdef = lib.shapes[target_shape]
    target_fp = _Footprint(
        tx, ty, geom_horizontal_radius_m(tdef.geom_type, tdef.size_m, tdef.upright_axis)
    )
    why = placer.conflict(target_fp)
    if why is not None:
        raise LayoutError(f"target {target.body}: {why}")
    placer.take(target.body, target_fp)
    parts, place_height = _place_parts(
        placer, env, table_z, place_target, place_xy, shelf_height_m, n_stack_base
    )

    rng = layout_rng(episode_seed)
    transport = _transport_region(env, target, place_target, place_xy)
    base_x, base_y = env.robot.base_xy_m

    ob = env.obstacle
    for i in range(1, n_obstacles + 1):
        shape = ob.shapes[int(rng.integers(len(ob.shapes)))]
        hw = float(rng.uniform(*ob.half_width_m))
        height = float(rng.uniform(*ob.height_m))
        yaw = float(rng.uniform(-math.pi, math.pi))
        size = (hw, hw, height / 2.0) if shape == "box" else (hw, height / 2.0)
        radius = geom_horizontal_radius_m(shape, size)
        name = f"obstacle_{i}"
        for cx, cy in _ring_candidates(rng, tx, ty, ob.ring_m, env.max_tries):
            fp = _Footprint(cx, cy, radius)
            if placer.conflict(fp) is not None:
                continue
            if _seg_dist(cx, cy, base_x, base_y, tx, ty) < radius + ob.path_clearance_m:
                continue
            if transport is not None and transport.distance(cx, cy) < radius + ob.path_clearance_m:
                continue
            placer.take(name, fp)
            parts.append(
                PartPlacement(
                    name=name,
                    kind="obstacle",
                    shape=shape,
                    size_m=size,
                    pos_m=(cx, cy, table_z + height / 2.0),
                    yaw_rad=yaw,
                    free=False,
                    friction=ob.friction,
                    rgba=ob.rgba,
                )
            )
            break
        else:
            raise LayoutError(f"{name}: no free spot after {env.max_tries} tries")

    di = env.distractor
    for i in range(1, n_distractors + 1):
        shape = di.shapes[int(rng.integers(len(di.shapes)))]
        s = float(rng.uniform(*di.half_size_m))
        yaw = float(rng.uniform(-math.pi, math.pi))
        size = {"box": (s, s, s), "cylinder": (s, s), "sphere": (s,)}[shape]
        radius = geom_horizontal_radius_m(shape, size)
        name = f"distractor_{i}"
        spot = _distractor_spot(rng, placer, env, transport, (tx, ty), radius)
        if spot is None:
            raise LayoutError(f"{name}: no free spot after 2 x {env.max_tries} tries")
        cx, cy = spot
        placer.take(name, _Footprint(cx, cy, radius))
        z = table_z + geom_half_height_m(shape, size) + env.rest_clearance_m
        parts.append(
            PartPlacement(
                name=name,
                kind="distractor",
                shape=shape,
                size_m=size,
                pos_m=(cx, cy, z),
                yaw_rad=yaw,
                free=True,
                density_kg_m3=di.density_kg_m3,
                friction=di.friction,
                rgba=di.rgba,
            )
        )

    return ScenarioLayout(
        target=target,
        parts=tuple(parts),
        place_target=place_target,
        place_xy_m=place_xy,
        place_height_m=place_height,
    )


# ----------------------------------------------------------------------------- MJCF text
def _sliding_friction(mu: float) -> str:
    return f"{fmt_float(mu)} 0.005 0.0001"  # torsional / rolling as the base scenes


def part_body_element(part: PartPlacement) -> ET.Element:
    """The ``<body>`` of one part (geoms named ``<name>_geom``; the bin ``bin_floor``,
    ``bin_wall_1..4``; free parts get the free joint ``<name>_joint``)."""
    attrs = {"name": part.name, "pos": fmt_vec(part.pos_m)}
    if part.yaw_rad != 0.0:
        attrs["quat"] = fmt_vec(_yaw_quat(part.yaw_rad))
    body = ET.Element("body", attrs)
    if part.free:
        ET.SubElement(body, "joint", {"name": f"{part.name}_joint", "type": "free"})
    common = {"friction": _sliding_friction(part.friction), "rgba": fmt_vec(part.rgba)}
    if part.density_kg_m3 is not None:
        common["density"] = fmt_float(part.density_kg_m3)
    if part.kind != "bin":
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{part.name}_geom",
                "type": part.shape,
                "size": fmt_vec(part.size_m),
                **common,
            },
        )
        return body
    ihx, ihy, wall_h, wall_t, floor_t = part.size_m
    ox, oy = ihx + wall_t, ihy + wall_t
    boxes: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
        ("bin_floor", (ox, oy, floor_t / 2.0), (0.0, 0.0, floor_t / 2.0)),
    ]
    zc = floor_t + wall_h / 2.0
    for k, sx in enumerate((1.0, -1.0), start=1):  # walls normal to x span the outer y extent
        boxes.append(
            (
                f"bin_wall_{k}",
                (wall_t / 2.0, oy, wall_h / 2.0),
                (sx * (ihx + wall_t / 2.0), 0.0, zc),
            )
        )
    for k, sy in enumerate((1.0, -1.0), start=3):  # walls normal to y span the inner x extent
        boxes.append(
            (
                f"bin_wall_{k}",
                (ihx, wall_t / 2.0, wall_h / 2.0),
                (0.0, sy * (ihy + wall_t / 2.0), zc),
            )
        )
    for name, size, pos in boxes:
        ET.SubElement(
            body,
            "geom",
            {"name": name, "type": "box", "size": fmt_vec(size), "pos": fmt_vec(pos), **common},
        )
    return body


def free_part_qpos(part: PartPlacement) -> list[str]:
    """The 7 keyframe ``qpos`` tokens (xyz, wxyz) of a free part at its start pose."""
    if not part.free:
        raise ValueError(f"{part.name} is static")
    quat = _QUAT_IDENTITY if part.yaw_rad == 0.0 else _yaw_quat(part.yaw_rad)
    return [fmt_float(v) for v in (*part.pos_m, *quat)]
