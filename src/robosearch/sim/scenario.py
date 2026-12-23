"""Phase 6 scenario layer: specs, library, resolution, variation families, job planning.

L2 (``sim``), ADR-0021 D-3 to D-7. Pure functions and data; nothing here steps physics or builds
an MJCF. ``sim/_pass1/episode.py`` (P6-A3) wires the result into a rollout.

**Scenario spec** (``configs/sim/scenarios/<task_type>.yaml``): a plain
:class:`~robosearch.sim.sampler.SamplerSpec` with a constant ``task_type`` (one of
:data:`SCENARIO_TASK_TYPES`). The keys in :data:`RESERVED_KEYS` are consumed by
:func:`resolve_scenario` and never reach ``ControllerParams`` / ``SceneParams``; the keys in
:data:`DERIVED_KEYS` must not be declared (the resolver computes them). :func:`load_scenario_spec`
refuses an invalid spec with a ``ValueError`` naming the reason.

**Library** (``configs/sim/library/``): material classes (``materials.yaml``) and controller
styles (``styles.yaml``), both owned here; ``objects.yaml``, ``environment.yaml`` (P6-A2) and
``tasks.yaml`` (P6-A3) live in the same directory and enter :func:`scenario_library_sha256` and
:func:`scenario_config_sha256` (every ``*.yaml`` of the directory is hashed).

**Resolution** (:func:`resolve_scenario`, D-5): ``(sampled row, library) -> ResolvedScenario``,
deterministic and free of randomness. Friction and density are linear in the material class
ranges from ``u_friction`` / ``u_density``; ``object_mass_kg = density * shape volume``; the
style knobs follow from the ``u_*`` coordinates. A family member's added ``surface_friction`` /
``object_mass_kg`` overrides the resolved value (D-6); ``material_class`` is recorded only if the
final friction and density lie in the sampled class's ranges (D-3).

**Families and planning** (D-6): mix entry ``i`` is sampled (Sobol) from the integer seed of
``SeedSequence(run_seed, spawn_key=(SCENARIO_TAG, i))``, family entry ``j`` its bases from
``SeedSequence(run_seed, spawn_key=(FAMILY_TAG, j))``; a member is the base row with exactly one
key replaced or added plus the three ``variation_*`` keys, and keeps the base's episode seed.
Global order: mix entries, then family entries, then ``(base, member)``; episode ids are
``episode_id_for(run_seed, global_index, epoch)``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal

import numpy as np
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from robosearch.sim._mjcf.params import RUNTIME_PARAM_KEYS, SceneParams
from robosearch.sim.controllers.base import ControllerParams
from robosearch.sim.episode_ids import episode_id_for
from robosearch.sim.robot_descriptor import repo_root
from robosearch.sim.sampler import (
    CategoricalParam,
    ConstantParam,
    ContinuousParam,
    IntegerParam,
    ParamValue,
    SampledEpisode,
    SamplerSpec,
    load_sampler_spec,
    sample,
)

if TYPE_CHECKING:
    from robosearch.sim._pass1.config import Pass1Config

__all__ = [
    "CONTROLLER_STYLES",
    "DERIVED_KEYS",
    "FAMILY_KEYS",
    "FAMILY_TAG",
    "LIBRARY_DIR",
    "MATERIAL_CLASSES",
    "NOMINAL_SHAPE_VOLUMES_M3",
    "PLACE_TARGETS",
    "RESERVED_KEYS",
    "SCENARIO_DIR",
    "SCENARIO_SHAPES",
    "SCENARIO_TAG",
    "SCENARIO_TASK_TYPES",
    "STYLE_KNOBS",
    "SWEEP_AXES",
    "ControllerStyle",
    "FamilyEntry",
    "KnobRange",
    "MaterialClass",
    "PlaceTarget",
    "PlannedEpisode",
    "ResolvedScenario",
    "ScenarioContext",
    "ScenarioLibrary",
    "ScenarioMixEntry",
    "ScenarioSpec",
    "SweepFamily",
    "TwinFamily",
    "entry_seed",
    "expand_family",
    "family_id",
    "load_scenario_context",
    "load_scenario_library",
    "load_scenario_spec",
    "plan_scenario_episodes",
    "resolve_scenario",
    "scenario_config_sha256",
    "scenario_library_sha256",
]

SCENARIO_DIR: Final[Path] = repo_root() / "configs" / "sim" / "scenarios"
"""Where a family's ``scenario`` name is resolved: ``<dir>/<scenario>.yaml``."""

LIBRARY_DIR: Final[Path] = repo_root() / "configs" / "sim" / "library"
"""Scenario library files (materials, styles, objects, environment, tasks)."""

SCENARIO_TASK_TYPES: Final[tuple[str, ...]] = (
    "pick_and_place",
    "lift_and_hold_with_disturbance",
    "cluttered_pick",
    "bin_place",
    "shelf_place",
    "stack",
    "push_slide",
)
"""The seven scenario ``task_type`` values (D-2)."""

SCENARIO_SHAPES: Final[tuple[str, ...]] = ("box", "cylinder", "sphere", "capsule", "ellipsoid")
"""Target shapes (``target_object`` values, entity ``object_<shape>``; D-3)."""

_STACK_SHAPES: Final[frozenset[str]] = frozenset({"box", "cylinder"})

MATERIAL_CLASSES: Final[tuple[str, ...]] = ("wood", "plastic", "metal", "rubber")
CONTROLLER_STYLES: Final[tuple[str, ...]] = ("cautious", "nominal", "aggressive")

type PlaceTarget = Literal["table", "bin", "shelf", "stack", "none"]

PLACE_TARGETS: Final[Mapping[str, PlaceTarget]] = {
    "pick_and_place": "table",
    "lift_and_hold_with_disturbance": "none",
    "cluttered_pick": "table",
    "bin_place": "bin",
    "shelf_place": "shelf",
    "stack": "stack",
    "push_slide": "table",
}
"""``controller_params.place_target`` per scenario (D-4)."""

STYLE_KNOBS: Final[Mapping[str, str]] = {
    "approach_speed_mps": "u_approach_speed",
    "lift_speed_mps": "u_lift_speed",
    "ik_gain_per_sec": "u_ik_gain",
    "controller_kp_scale": "u_kp_scale",
    "controller_kd_scale": "u_kd_scale",
}
"""Style knob -> the unit coordinate that selects its value inside the style's range (D-5)."""

_UNIT_KEYS: Final[tuple[str, ...]] = ("u_friction", "u_density", *STYLE_KNOBS.values())

RESERVED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "material_class",
        "u_friction",
        "u_density",
        "controller_style",
        "u_approach_speed",
        "u_lift_speed",
        "u_ik_gain",
        "u_kp_scale",
        "u_kd_scale",
        "n_distractors",
        "n_obstacles",
        "place_offset_m",
        "place_direction_rad",
        "shelf_height_m",
        "n_stack_base",
        "push_direction_rad",
        "push_distance_m",
    }
)
"""Keys the resolver consumes; removed before ``ControllerParams`` / ``SceneParams`` (D-5)."""

DERIVED_KEYS: Final[frozenset[str]] = frozenset(
    {"surface_friction", "object_mass_kg", *STYLE_KNOBS}
)
"""Keys a scenario spec must not declare: the resolver derives them (D-5)."""

FAMILY_KEYS: Final[frozenset[str]] = frozenset(
    {"variation_family_id", "variation_axis", "variation_member"}
)
"""Keys a family member's job parameters carry in addition to the axis key (D-6)."""

SWEEP_AXES: Final[tuple[str, ...]] = (
    "surface_friction",
    "object_mass_kg",
    "disturbance_force_n",
    "target_object",
    "controller_style",
    "n_distractors",
)
"""Allowed ``sweep`` axes (D-6); a ``twin`` family's axis is ``robot_model``."""

_REQUIRED_RESERVED: Final[tuple[str, ...]] = ("material_class", "controller_style", *_UNIT_KEYS)
_TASK_KEYS: Final[Mapping[str, tuple[str, ...]]] = {
    "pick_and_place": (),
    "lift_and_hold_with_disturbance": (),
    "cluttered_pick": ("n_distractors", "n_obstacles"),
    "bin_place": ("place_offset_m", "place_direction_rad"),
    "shelf_place": ("place_offset_m", "place_direction_rad", "shelf_height_m"),
    "stack": ("place_offset_m", "place_direction_rad", "n_stack_base"),
    "push_slide": ("push_direction_rad", "push_distance_m"),
}
"""Task-specific reserved keys: required in, and allowed only in, the scenario's spec."""

_INT_BOUNDS: Final[Mapping[str, tuple[int, int]]] = {
    "n_distractors": (0, 5),  # distractor_1 .. distractor_5 (D-3)
    "n_obstacles": (0, 2),  # obstacle_1, obstacle_2
    "n_stack_base": (1, 2),  # stack_base_1, stack_base_2
}
_POSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {"place_offset_m", "shelf_height_m", "push_distance_m"}
)
_ANGLE_KEYS: Final[frozenset[str]] = frozenset({"place_direction_rad", "push_direction_rad"})
_ANGLE_LIMIT: Final[float] = 2.0 * math.pi

_NOMINAL_HALF: Final[float] = 0.03
NOMINAL_SHAPE_VOLUMES_M3: Final[Mapping[str, float]] = {
    "box": (2.0 * _NOMINAL_HALF) ** 3,  # half-extents 0.03 0.03 0.03
    "cylinder": math.pi * 0.03**2 * (2.0 * 0.04),  # radius 0.03, half-height 0.04
    "sphere": 4.0 / 3.0 * math.pi * 0.03**3,  # radius 0.03
    # radius 0.025, half-length 0.03: cylinder of length 0.06 plus two hemispheres
    "capsule": math.pi * 0.025**2 * (2.0 * 0.03) + 4.0 / 3.0 * math.pi * 0.025**3,
    "ellipsoid": 4.0 / 3.0 * math.pi * 0.035 * 0.028 * 0.03,  # semi-axes 0.035 0.028 0.03
}
"""Target volumes (m^3) of the D-3 nominal shape sizes (fixed per shape, no size DR)."""

SCENARIO_TAG: Final[int] = 6001
"""``spawn_key`` tag of the scenario-mix sampling streams (D-6); frozen."""
FAMILY_TAG: Final[int] = 6002
"""``spawn_key`` tag of the family-base sampling streams (D-6); frozen."""

_SEED_SHIFT: Final[int] = 1  # 64-bit state word -> 63-bit non-negative integer seed
_ScenarioName = Literal[
    "pick_and_place",
    "lift_and_hold_with_disturbance",
    "cluttered_pick",
    "bin_place",
    "shelf_place",
    "stack",
    "push_slide",
]
_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ------------------------------------------------------------------------------- the library
class MaterialClass(_Frozen):
    """One material class (D-3): inclusive friction and density ranges plus caption words."""

    friction: tuple[FiniteFloat, FiniteFloat]
    density_kg_m3: tuple[FiniteFloat, FiniteFloat]
    caption_en: _NonEmptyStr
    caption_ja: _NonEmptyStr

    @model_validator(mode="after")
    def _ordered(self) -> MaterialClass:
        f_lo, f_hi = self.friction
        d_lo, d_hi = self.density_kg_m3
        if not 0.0 <= f_lo < f_hi:
            raise ValueError(f"friction range must satisfy 0 <= low < high, got {self.friction}")
        if not 0.0 < d_lo < d_hi:
            raise ValueError(f"density range must satisfy 0 < low < high, got {self.density_kg_m3}")
        return self

    def contains(self, friction: float, density_kg_m3: float) -> bool:
        """Whether ``(friction, density)`` lies in both ranges (inclusive)."""
        f_lo, f_hi = self.friction
        d_lo, d_hi = self.density_kg_m3
        return f_lo <= friction <= f_hi and d_lo <= density_kg_m3 <= d_hi


class KnobRange(_Frozen):
    """A style knob's range; ``log`` interpolates log-uniformly."""

    low: FiniteFloat = Field(gt=0.0)
    high: FiniteFloat = Field(gt=0.0)
    scale: Literal["linear", "log"] = "linear"

    @model_validator(mode="after")
    def _ordered(self) -> KnobRange:
        if not self.low < self.high:
            raise ValueError(f"require low < high, got low={self.low} high={self.high}")
        return self

    def at(self, u: float) -> float:
        """The knob value at unit coordinate ``u`` in ``[0, 1]`` (clipped to the range)."""
        if self.scale == "log":
            lo, hi = math.log(self.low), math.log(self.high)
            value = math.exp(lo + u * (hi - lo))
        else:
            value = self.low + u * (self.high - self.low)
        return min(max(value, self.low), self.high)


class ControllerStyle(_Frozen):
    """A controller style (D-5): one :class:`KnobRange` per knob of :data:`STYLE_KNOBS`."""

    approach_speed_mps: KnobRange
    lift_speed_mps: KnobRange
    ik_gain_per_sec: KnobRange
    controller_kp_scale: KnobRange
    controller_kd_scale: KnobRange

    def knob(self, name: str) -> KnobRange:
        value: object = getattr(self, name)
        if not isinstance(value, KnobRange):
            raise KeyError(name)
        return value


class ScenarioLibrary(_Frozen):
    """Materials, styles and shape volumes the resolver reads (a pure value)."""

    materials: dict[str, MaterialClass]
    styles: dict[str, ControllerStyle]
    shape_volumes_m3: dict[str, FiniteFloat] = Field(
        default_factory=lambda: dict(NOMINAL_SHAPE_VOLUMES_M3)
    )

    @model_validator(mode="after")
    def _complete(self) -> ScenarioLibrary:
        if set(self.materials) != set(MATERIAL_CLASSES):
            raise ValueError(
                f"materials must define exactly {list(MATERIAL_CLASSES)}, "
                f"got {sorted(self.materials)}"
            )
        if set(self.styles) != set(CONTROLLER_STYLES):
            raise ValueError(
                f"styles must define exactly {list(CONTROLLER_STYLES)}, got {sorted(self.styles)}"
            )
        missing = sorted(set(SCENARIO_SHAPES) - set(self.shape_volumes_m3))
        if missing:
            raise ValueError(f"shape_volumes_m3 lacks {missing}")
        if any(v <= 0.0 for v in self.shape_volumes_m3.values()):
            raise ValueError("shape volumes must be > 0")
        return self

    def friction_span(self) -> tuple[float, float]:
        """Smallest and largest friction of any material class (the friction sweep range)."""
        return (
            min(m.friction[0] for m in self.materials.values()),
            max(m.friction[1] for m in self.materials.values()),
        )

    def mass_span_kg(self) -> tuple[float, float]:
        """Smallest and largest mass any class and shape can resolve to (the mass sweep range)."""
        vols = [self.shape_volumes_m3[s] for s in SCENARIO_SHAPES]
        return (
            min(m.density_kg_m3[0] for m in self.materials.values()) * min(vols),
            max(m.density_kg_m3[1] for m in self.materials.values()) * max(vols),
        )


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top level must be a mapping, got {type(data).__name__}")
    return dict[str, Any](data)  # pyright: ignore[reportUnknownArgumentType]


def load_scenario_library(
    directory: Path = LIBRARY_DIR,
    *,
    shape_volumes_m3: Mapping[str, float] | None = None,
) -> ScenarioLibrary:
    """Load ``materials.yaml`` and ``styles.yaml`` from ``directory``.

    ``shape_volumes_m3`` defaults to :data:`NOMINAL_SHAPE_VOLUMES_M3` (the D-3 sizes); pass the
    volumes of the object library to resolve masses against it. Raises ``FileNotFoundError`` for a
    missing file and ``ValueError`` (incl. ``pydantic.ValidationError``) for invalid content.
    """
    materials = _read_yaml_mapping(directory / "materials.yaml")
    styles = _read_yaml_mapping(directory / "styles.yaml")
    payload: dict[str, Any] = {
        "materials": materials.get("materials"),
        "styles": styles.get("styles"),
    }
    if shape_volumes_m3 is not None:
        payload["shape_volumes_m3"] = dict(shape_volumes_m3)
    return ScenarioLibrary.model_validate(payload)


# ------------------------------------------------------------------------------------ hashing
def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    """Repo-relative POSIX path, or the bare file name outside the repo (no absolute paths)."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        return resolved.name


def _digest_lines(paths: Sequence[Path]) -> str:
    entries = sorted((_display_path(p), _file_sha256(p)) for p in paths)
    text = "".join(f"{rel}  {sha}\n" for rel, sha in entries)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _library_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*.yaml") if p.is_file())


def scenario_library_sha256(directory: Path = LIBRARY_DIR) -> str:
    """sha256 over the sorted ``(relative path, file sha256)`` lines of ``<directory>/*.yaml``."""
    return _digest_lines(_library_files(directory))


def scenario_config_sha256(spec_path: Path, library_dir: Path = LIBRARY_DIR) -> str:
    """``controller_params.scenario_config_sha256`` (D-4): the library files plus the spec."""
    return _digest_lines([*_library_files(library_dir), spec_path])


# ------------------------------------------------------------------------------- scenario spec
class ScenarioSpec(_Frozen):
    """A validated scenario spec: its task type, sampler spec and file identity."""

    task_type: str
    sampler: SamplerSpec
    path: str  # repo-relative POSIX path (or the file name outside the repo)
    sha256: str

    def domain(self, key: str) -> ContinuousParam | IntegerParam | CategoricalParam | ConstantParam:
        """The declared parameter ``key`` (``KeyError`` if absent)."""
        return self.sampler.params[key]


_PLAN_CARRIER_KEYS: Final[frozenset[str]] = frozenset({"er_plan", "er_plan_sha256"})
"""``ControllerParams`` fields that carry an ER plan (ADR-0023 A-22): data of a stored episode,
never a sampled parameter, so a spec may not declare them."""


def _known_dr_keys() -> frozenset[str]:
    scene = set(SceneParams.model_fields) - {"object_shape"}
    return frozenset(
        (set(ControllerParams.model_fields) | scene | RUNTIME_PARAM_KEYS | {"ctrl_mode"})
        - DERIVED_KEYS
        - _PLAN_CARRIER_KEYS
    )


def _str_choices(param: object, key: str) -> tuple[str, ...]:
    if isinstance(param, CategoricalParam):
        return param.choices
    if isinstance(param, ConstantParam) and isinstance(param.value, str):
        return (param.value,)
    raise ValueError(f"{key} must be categorical or a string constant")


def _int_domain(param: object, key: str) -> tuple[int, int]:
    if isinstance(param, IntegerParam):
        return param.low, param.high
    if isinstance(param, ConstantParam) and isinstance(param.value, int):
        return param.value, param.value
    raise ValueError(f"{key} must be an integer parameter or an integer constant")


def _float_domain(param: object, key: str) -> tuple[float, float]:
    if isinstance(param, ContinuousParam):
        return param.low, param.high
    if isinstance(param, ConstantParam) and not isinstance(param.value, str):
        return float(param.value), float(param.value)
    raise ValueError(f"{key} must be continuous or a numeric constant")


def _check_unit(param: object, key: str) -> None:
    ok = (
        isinstance(param, ContinuousParam)
        and param.low == 0.0
        and param.high == 1.0
        and param.scale == "linear"
    )
    if not ok:
        raise ValueError(f"{key} must be {{kind: continuous, low: 0.0, high: 1.0}} (D-5)")


def _validate_spec(spec: SamplerSpec, library: ScenarioLibrary) -> str:
    """The spec's task type; ``ValueError`` naming the first violated rule."""
    params = spec.params
    task = params.get("task_type")
    if not (isinstance(task, ConstantParam) and isinstance(task.value, str)):
        raise ValueError("task_type must be a string constant")
    task_type = task.value
    if task_type not in SCENARIO_TASK_TYPES:
        raise ValueError(f"unknown scenario task_type {task_type!r}; known {SCENARIO_TASK_TYPES}")
    derived = sorted(set(params) & DERIVED_KEYS)
    if derived:
        raise ValueError(f"derived keys must not be declared (D-5): {derived}")
    if "object_shape" in params:
        raise ValueError("object_shape is derived from target_object; remove it")
    missing = [k for k in (*_REQUIRED_RESERVED, *_TASK_KEYS[task_type]) if k not in params]
    if "target_object" not in params:
        missing.append("target_object")
    if missing:
        raise ValueError(f"missing required keys for {task_type}: {missing}")
    other = {k for keys in _TASK_KEYS.values() for k in keys} - set(_TASK_KEYS[task_type])
    foreign = sorted(set(params) & other)
    if foreign:
        raise ValueError(f"reserved keys not used by {task_type}: {foreign}")
    unknown = sorted(set(params) - RESERVED_KEYS - _known_dr_keys())
    if unknown:
        raise ValueError(f"unknown parameter(s): {unknown}")
    for key in _UNIT_KEYS:
        _check_unit(params[key], key)
    bad = sorted(
        set(_str_choices(params["material_class"], "material_class")) - set(library.materials)
    )
    if bad:
        raise ValueError(f"material_class choices not in the library: {bad}")
    bad = sorted(
        set(_str_choices(params["controller_style"], "controller_style")) - set(library.styles)
    )
    if bad:
        raise ValueError(f"controller_style choices not in the library: {bad}")
    shapes = _str_choices(params["target_object"], "target_object")
    allowed = _STACK_SHAPES if task_type == "stack" else frozenset(SCENARIO_SHAPES)
    bad = sorted(set(shapes) - allowed)
    if bad:
        raise ValueError(f"target_object choices {bad} not allowed for {task_type}")
    for key in _TASK_KEYS[task_type]:
        if key in _INT_BOUNDS:
            lo, hi = _int_domain(params[key], key)
            b_lo, b_hi = _INT_BOUNDS[key]
            if lo < b_lo or hi > b_hi:
                raise ValueError(f"{key} range {lo}..{hi} outside {b_lo}..{b_hi}")
        elif key in _POSITIVE_KEYS:
            lo, _hi = _float_domain(params[key], key)
            if lo <= 0.0:
                raise ValueError(f"{key} must be > 0, got low={lo}")
        else:  # angles
            lo, hi = _float_domain(params[key], key)
            if lo < -_ANGLE_LIMIT or hi > _ANGLE_LIMIT:
                raise ValueError(f"{key} must lie in [-2 pi, 2 pi], got {lo}..{hi}")
    return task_type


def load_scenario_spec(path: Path, library: ScenarioLibrary) -> ScenarioSpec:
    """Load and validate a scenario spec (relative paths are anchored at the repo root).

    Raises ``FileNotFoundError`` if absent and ``ValueError`` naming the reason otherwise (unknown
    task type, a declared derived key, a missing or misplaced reserved key, a ``u_*`` key that is
    not ``continuous`` on ``[0, 1)``, an unknown material / style / shape, an out-of-range count).
    """
    resolved = path if path.is_absolute() else repo_root() / path
    sampler = load_sampler_spec(resolved)
    try:
        task_type = _validate_spec(sampler, library)
    except ValueError as exc:
        raise ValueError(f"scenario spec {resolved.name}: {exc}") from None
    return ScenarioSpec(
        task_type=task_type,
        sampler=sampler,
        path=_display_path(resolved),
        sha256=_file_sha256(resolved),
    )


# ---------------------------------------------------------------------------------- resolution
class ResolvedScenario(_Frozen):
    """One scenario episode's inputs after resolution (D-4, D-5).

    ``params`` is the row ``sim/_pass1/episode.py`` hands to ``ControllerParams.from_sampled`` /
    ``SceneParams.from_sampled`` and to the servo scales: reserved and family keys removed, derived
    keys (``surface_friction``, ``object_mass_kg`` and the five style knobs) set.
    """

    task_type: str
    robot_model: str
    target_object: str
    place_target: PlaceTarget
    material_class: str  # the sampled class (always)
    material_label: str | None  # the class iff friction and density lie in it (D-3)
    controller_style: str
    surface_friction: float
    density_kg_m3: float
    object_mass_kg: float
    n_distractors: int
    n_obstacles: int
    place_offset_m: float | None
    place_direction_rad: float | None
    shelf_height_m: float | None
    n_stack_base: int | None
    push_direction_rad: float | None
    push_distance_m: float | None
    variation_family_id: str | None
    variation_axis: str | None
    variation_member: int | None
    scenario_config_sha256: str
    params: dict[str, ParamValue]

    def controller_params(self) -> dict[str, JsonValue]:
        """The D-4 ``controller_params`` keys of this episode (sorted keys).

        ``place_height_m`` (bin, shelf, stack) is not included: it is the world z of the layout's
        support surface and is added by the episode wiring from the ``ScenarioLayout``.
        """
        out: dict[str, JsonValue] = {
            "scenario_config_sha256": self.scenario_config_sha256,
            "controller_style": self.controller_style,
            "n_distractors": self.n_distractors,
            "n_obstacles": self.n_obstacles,
            "place_target": self.place_target,
        }
        if self.material_label is not None:
            out["material_class"] = self.material_label
        if self.task_type == "shelf_place":
            out["shelf_height_m"] = self.shelf_height_m
        if self.task_type == "stack":
            out["n_stack_base"] = self.n_stack_base
        if self.task_type == "push_slide":
            out["push_direction_rad"] = self.push_direction_rad
            out["push_distance_m"] = self.push_distance_m
        if self.variation_family_id is not None:
            out["variation_family_id"] = self.variation_family_id
            out["variation_axis"] = self.variation_axis
            out["variation_member"] = self.variation_member
        return dict(sorted(out.items()))


def _get(params: Mapping[str, ParamValue], key: str) -> ParamValue:
    if key not in params:
        raise ValueError(f"scenario row lacks {key!r}")
    return params[key]


def _as_float(params: Mapping[str, ParamValue], key: str) -> float:
    value = _get(params, key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def _as_int(params: Mapping[str, ParamValue], key: str) -> int:
    value = _get(params, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value


def _as_str(params: Mapping[str, ParamValue], key: str) -> str:
    value = _get(params, key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string, got {value!r}")
    return value


def _unit(params: Mapping[str, ParamValue], key: str) -> float:
    u = _as_float(params, key)
    if not 0.0 <= u <= 1.0:
        raise ValueError(f"{key} must lie in [0, 1], got {u}")
    return u


def _opt_float(params: Mapping[str, ParamValue], key: str, task_type: str) -> float | None:
    return _as_float(params, key) if key in _TASK_KEYS[task_type] else None


def resolve_scenario(
    params: Mapping[str, ParamValue],
    library: ScenarioLibrary,
    *,
    scenario_config_sha256: str,
) -> ResolvedScenario:
    """Resolve a scenario row (sampled, possibly a family member) into the episode's inputs.

    Pure and deterministic (D-5). Raises ``ValueError`` for an unknown task type, material,
    style or shape, a missing reserved key, or a value of the wrong type or range.
    """
    task_type = _as_str(params, "task_type")
    if task_type not in SCENARIO_TASK_TYPES:
        raise ValueError(f"unknown scenario task_type {task_type!r}")
    shape = _as_str(params, "target_object")
    allowed = _STACK_SHAPES if task_type == "stack" else frozenset(SCENARIO_SHAPES)
    if shape not in allowed:
        raise ValueError(f"target_object {shape!r} not allowed for {task_type}")
    cls_name = _as_str(params, "material_class")
    material = library.materials.get(cls_name)
    if material is None:
        raise ValueError(f"unknown material_class {cls_name!r}")
    style_name = _as_str(params, "controller_style")
    style = library.styles.get(style_name)
    if style is None:
        raise ValueError(f"unknown controller_style {style_name!r}")

    f_lo, f_hi = material.friction
    d_lo, d_hi = material.density_kg_m3
    friction = f_lo + _unit(params, "u_friction") * (f_hi - f_lo)
    density = d_lo + _unit(params, "u_density") * (d_hi - d_lo)
    volume = library.shape_volumes_m3[shape]
    mass = density * volume
    if "surface_friction" in params:  # a friction-sweep member (D-6)
        friction = _as_float(params, "surface_friction")
    if "object_mass_kg" in params:  # a mass-sweep member: the density follows the mass
        mass = _as_float(params, "object_mass_kg")
        density = mass / volume
    if friction < 0.0 or mass <= 0.0:
        raise ValueError(f"resolved friction {friction} / mass {mass} out of range")
    label = cls_name if material.contains(friction, density) else None

    knobs = {k: style.knob(k).at(_unit(params, u)) for k, u in STYLE_KNOBS.items()}
    counts = {k: _as_int(params, k) if k in _TASK_KEYS[task_type] else 0 for k in _INT_BOUNDS}
    for key in _TASK_KEYS[task_type]:
        if key in _INT_BOUNDS:
            b_lo, b_hi = _INT_BOUNDS[key]
            if not b_lo <= counts[key] <= b_hi:
                raise ValueError(f"{key}={counts[key]} outside {b_lo}..{b_hi}")

    family_id = params.get("variation_family_id")
    if family_id is not None:
        family = (
            _as_str(params, "variation_family_id"),
            _as_str(params, "variation_axis"),
            _as_int(params, "variation_member"),
        )
    else:
        stray = sorted(k for k in FAMILY_KEYS if k in params)
        if stray:
            raise ValueError(f"family keys without variation_family_id: {stray}")
        family = (None, None, None)

    drop = RESERVED_KEYS | FAMILY_KEYS | DERIVED_KEYS
    out: dict[str, ParamValue] = {k: v for k, v in params.items() if k not in drop}
    out["surface_friction"] = friction
    out["object_mass_kg"] = mass
    out.update(knobs)

    return ResolvedScenario(
        task_type=task_type,
        robot_model=_as_str(params, "robot_model"),
        target_object=shape,
        place_target=PLACE_TARGETS[task_type],
        material_class=cls_name,
        material_label=label,
        controller_style=style_name,
        surface_friction=friction,
        density_kg_m3=density,
        object_mass_kg=mass,
        n_distractors=counts["n_distractors"],
        n_obstacles=counts["n_obstacles"],
        place_offset_m=_opt_float(params, "place_offset_m", task_type),
        place_direction_rad=_opt_float(params, "place_direction_rad", task_type),
        shelf_height_m=_opt_float(params, "shelf_height_m", task_type),
        n_stack_base=counts["n_stack_base"] if task_type == "stack" else None,
        push_direction_rad=_opt_float(params, "push_direction_rad", task_type),
        push_distance_m=_opt_float(params, "push_distance_m", task_type),
        variation_family_id=family[0],
        variation_axis=family[1],
        variation_member=family[2],
        scenario_config_sha256=scenario_config_sha256,
        params=out,
    )


# ------------------------------------------------------------------------- corpus syntax (D-6)
class ScenarioMixEntry(_Frozen):
    """``{spec: <path>, n_episodes: <n>}``: independent Sobol samples of one scenario spec."""

    spec: Path
    n_episodes: int = Field(ge=1, le=10_000_000)

    def spec_path(self) -> Path:
        return self.spec if self.spec.is_absolute() else repo_root() / self.spec


class TwinFamily(_Frozen):
    """Cross-robot twins: one member per ``robot_models`` entry (axis ``robot_model``)."""

    kind: Literal["twin"]
    scenario: _ScenarioName
    n_bases: int = Field(ge=1, le=1_000_000)

    @property
    def axis(self) -> str:
        return "robot_model"


_SweepValue = StrictInt | StrictFloat | StrictStr
_NUMERIC_AXES: Final[frozenset[str]] = frozenset(
    {"surface_friction", "object_mass_kg", "disturbance_force_n"}
)


class SweepFamily(_Frozen):
    """One-factor sweep: the base row with ``axis`` set to each of ``values`` (D-6)."""

    kind: Literal["sweep"]
    scenario: _ScenarioName
    axis: Literal[
        "surface_friction",
        "object_mass_kg",
        "disturbance_force_n",
        "target_object",
        "controller_style",
        "n_distractors",
    ]
    values: tuple[_SweepValue, ...] = Field(min_length=2)
    n_bases: int = Field(ge=1, le=1_000_000)

    @model_validator(mode="before")
    @classmethod
    def _coerce_numeric(cls, data: object) -> object:
        """Integers on a real-valued axis become floats (``[1, 2]`` == ``[1.0, 2.0]``)."""
        if isinstance(data, Mapping):
            raw = dict[str, Any](data)  # pyright: ignore[reportUnknownArgumentType]
            values: object = raw.get("values")
            if raw.get("axis") in _NUMERIC_AXES and isinstance(values, list | tuple):
                items = list[Any](values)  # pyright: ignore[reportUnknownArgumentType]
                raw["values"] = [
                    float(v) if isinstance(v, int) and not isinstance(v, bool) else v for v in items
                ]
            return raw
        return data

    @field_validator("values")
    @classmethod
    def _unique_finite(cls, v: tuple[_SweepValue, ...]) -> tuple[_SweepValue, ...]:
        if len(set(v)) != len(v):
            raise ValueError(f"values must be unique, got {list(v)}")
        if any(isinstance(x, float) and not math.isfinite(x) for x in v):
            raise ValueError("values must be finite")
        return v

    @model_validator(mode="after")
    def _typed(self) -> SweepFamily:
        if self.axis in _NUMERIC_AXES:
            ok = all(isinstance(v, float) for v in self.values)
            expected = "numbers"
        elif self.axis == "n_distractors":
            ok = all(isinstance(v, int) for v in self.values)
            expected = "integers"
        else:
            ok = all(isinstance(v, str) for v in self.values)
            expected = "strings"
        if not ok:
            raise ValueError(
                f"sweep values on {self.axis} must be {expected}, got {list(self.values)}"
            )
        return self


type FamilyEntry = Annotated[TwinFamily | SweepFamily, Field(discriminator="kind")]


def family_id(run_seed: int, entry: int, base: int) -> str:
    """``variation_family_id`` (D-6): ``vf{run_seed}-{entry:02d}-{base:04d}``."""
    return f"vf{run_seed}-{entry:02d}-{base:04d}"


def entry_seed(run_seed: int, tag: int, index: int) -> int:
    """The integer seed of ``SeedSequence(run_seed, spawn_key=(tag, index))`` (63-bit, >= 0)."""
    seq = np.random.SeedSequence(run_seed, spawn_key=(tag, index))
    return int(seq.generate_state(1, dtype=np.uint64)[0]) >> _SEED_SHIFT


def _with_robots(spec: ScenarioSpec, robot_models: Sequence[str] | None) -> SamplerSpec:
    """The spec's sampler with ``robot_model`` replaced by ``robot_models`` (when given)."""
    if robot_models is None:
        if "robot_model" not in spec.sampler.params:
            raise ValueError(f"{spec.path}: robot_model is not declared and robot_models unset")
        return spec.sampler
    params: dict[str, Any] = dict(spec.sampler.params)
    params["robot_model"] = CategoricalParam(kind="categorical", choices=tuple(robot_models))
    return SamplerSpec(description=spec.sampler.description, params=params)


def _twin_values(spec: ScenarioSpec, robot_models: Sequence[str] | None) -> tuple[str, ...]:
    if robot_models is not None:
        values = tuple(robot_models)
    else:
        values = _str_choices(spec.domain("robot_model"), "robot_model")
    if len(values) < 2:
        raise ValueError(f"a twin family needs at least two robot models, got {list(values)}")
    return values


def _check_sweep(family: SweepFamily, spec: ScenarioSpec, library: ScenarioLibrary) -> None:
    """``ValueError`` unless every sweep value lies in the axis's range or vocabulary (D-6)."""
    axis = family.axis
    if axis in ("surface_friction", "object_mass_kg"):
        lo, hi = library.friction_span() if axis == "surface_friction" else library.mass_span_kg()
        bad = [v for v in family.values if not lo <= float(v) <= hi]
        if bad:
            raise ValueError(f"{axis} values {bad} outside the library span [{lo:.6g}, {hi:.6g}]")
        return
    if axis not in spec.sampler.params:
        raise ValueError(f"sweep axis {axis!r} is not declared by {spec.path}")
    param = spec.domain(axis)
    if isinstance(param, ConstantParam):
        raise ValueError(f"sweep axis {axis!r} is a constant in {spec.path}")
    if axis in ("target_object", "controller_style"):
        allowed = set(_str_choices(param, axis))
        bad_s = [v for v in family.values if v not in allowed]
        if bad_s:
            raise ValueError(f"{axis} values {bad_s} not in {spec.path} choices {sorted(allowed)}")
        return
    if axis == "n_distractors":
        i_lo, i_hi = _int_domain(param, axis)
        bad_i = [v for v in family.values if not (isinstance(v, int) and i_lo <= v <= i_hi)]
        if bad_i:
            raise ValueError(f"{axis} values {bad_i} outside {i_lo}..{i_hi} of {spec.path}")
        return
    f_lo, f_hi = _float_domain(param, axis)  # disturbance_force_n
    bad_f = [v for v in family.values if not f_lo <= float(v) <= f_hi]
    if bad_f:
        raise ValueError(f"{axis} values {bad_f} outside [{f_lo}, {f_hi}] of {spec.path}")


def expand_family(
    family: TwinFamily | SweepFamily,
    entry: int,
    bases: Sequence[SampledEpisode],
    *,
    run_seed: int,
    robot_models: Sequence[str],
) -> list[tuple[int, dict[str, ParamValue]]]:
    """Members of a family in ``(base, member)`` order as ``(episode_seed, job params)``.

    Each member is its base's row with exactly the axis key replaced or added plus
    ``variation_family_id`` / ``variation_axis`` / ``variation_member``; the episode seed is the
    base's (D-6). ``robot_models`` gives a twin family's values (ignored by a sweep).
    """
    values: tuple[ParamValue, ...]
    if isinstance(family, TwinFamily):
        values = tuple(robot_models)
        if len(values) < 2:
            raise ValueError("a twin family needs at least two robot models")
    else:
        values = family.values
    out: list[tuple[int, dict[str, ParamValue]]] = []
    for b, base in enumerate(bases):
        fid = family_id(run_seed, entry, b)
        for m, value in enumerate(values):
            params = dict(base.params)
            params[family.axis] = value
            params["variation_family_id"] = fid
            params["variation_axis"] = family.axis
            params["variation_member"] = m
            out.append((base.episode_seed, params))
    return out


# ------------------------------------------------------------------------------------ planning
class PlannedEpisode(_Frozen):
    """One planned scenario episode (``pass1_physics.episode_jobs`` turns it into an
    ``EpisodeJob``)."""

    index: int = Field(ge=0)
    episode_id: str
    seed: int = Field(ge=0)
    params: dict[str, ParamValue]


class ScenarioContext(_Frozen):
    """Everything a scenario corpus needs at plan and run time, validated (D-6).

    ``specs`` maps each task type of the corpus to its spec; ``config_sha256`` to the episode's
    ``scenario_config_sha256``. Build it with :func:`load_scenario_context`.
    """

    library: ScenarioLibrary
    specs: dict[str, ScenarioSpec]
    config_sha256: dict[str, str]
    library_sha256: str
    mix_task_types: tuple[str, ...]  # task type of each scenario_mix entry, in order

    def spec_for(self, task_type: str) -> ScenarioSpec:
        spec = self.specs.get(task_type)
        if spec is None:
            raise KeyError(f"no scenario spec for task_type {task_type!r} in this corpus")
        return spec

    def resolve(self, params: Mapping[str, ParamValue]) -> ResolvedScenario:
        """:func:`resolve_scenario` with this corpus's library and the row's spec identity."""
        task_type = _as_str(params, "task_type")
        self.spec_for(task_type)
        return resolve_scenario(
            params, self.library, scenario_config_sha256=self.config_sha256[task_type]
        )


def _family_spec_path(family: TwinFamily | SweepFamily) -> Path:
    return SCENARIO_DIR / f"{family.scenario}.yaml"


def load_scenario_context(config: Pass1Config) -> ScenarioContext:
    """Load and cross-validate every spec of a scenario corpus.

    Raises ``ValueError`` for a legacy config (no ``scenario_mix``), an invalid spec or library,
    two specs for one task type, a family whose scenario differs from its spec's task type, an
    invalid sweep value, a twin with fewer than two robots, or ``n_episodes`` != the total.
    """
    if config.scenario_mix is None:
        raise ValueError("not a scenario corpus: scenario_mix is not set")
    library = load_scenario_library()
    by_path: dict[Path, ScenarioSpec] = {}

    def spec_at(path: Path) -> ScenarioSpec:
        key = path.resolve()
        if key not in by_path:
            by_path[key] = load_scenario_spec(path, library)
        return by_path[key]

    specs: dict[str, ScenarioSpec] = {}
    paths: dict[str, Path] = {}

    def register(spec: ScenarioSpec, path: Path) -> None:
        prior = paths.get(spec.task_type)
        if prior is not None and prior != path.resolve():
            raise ValueError(
                f"two scenario specs for task_type {spec.task_type!r}: "
                f"{_display_path(prior)} and {_display_path(path)}"
            )
        specs[spec.task_type] = spec
        paths[spec.task_type] = path.resolve()

    mix_tasks: list[str] = []
    for mix in config.scenario_mix:
        spec = spec_at(mix.spec_path())
        _with_robots(spec, config.robot_models)
        register(spec, mix.spec_path())
        mix_tasks.append(spec.task_type)
    total = sum(m.n_episodes for m in config.scenario_mix)
    for family in config.families or ():
        path = _family_spec_path(family)
        spec = spec_at(path)
        if spec.task_type != family.scenario:
            raise ValueError(
                f"{spec.path} declares task_type {spec.task_type!r}, not {family.scenario!r}"
            )
        register(spec, path)
        _with_robots(spec, config.robot_models)
        if isinstance(family, TwinFamily):
            members = len(_twin_values(spec, config.robot_models))
        else:
            _check_sweep(family, spec, library)
            members = len(family.values)
        total += family.n_bases * members
    if total != config.n_episodes:
        raise ValueError(
            f"n_episodes={config.n_episodes} but scenario_mix + families total {total}"
        )
    sha = {t: scenario_config_sha256(paths[t]) for t in specs}
    return ScenarioContext(
        library=library,
        specs=dict(sorted(specs.items())),
        config_sha256=dict(sorted(sha.items())),
        library_sha256=scenario_library_sha256(),
        mix_task_types=tuple(mix_tasks),
    )


def plan_scenario_episodes(config: Pass1Config) -> list[PlannedEpisode]:
    """Every episode of a scenario corpus in global index order (pure function of the config).

    Mix entries first (entry order, Sobol index order), then family entries (entry order, then
    ``(base, member)``). See the module docstring for the seeding rules.
    """
    ctx = load_scenario_context(config)
    assert config.scenario_mix is not None  # checked by load_scenario_context
    rows: list[tuple[int, dict[str, ParamValue]]] = []
    for i, (mix, task_type) in enumerate(zip(config.scenario_mix, ctx.mix_task_types, strict=True)):
        spec = ctx.specs[task_type]
        sampler = _with_robots(spec, config.robot_models)
        drawn = sample(sampler, mix.n_episodes, entry_seed(config.run_seed, SCENARIO_TAG, i))
        rows.extend((s.episode_seed, dict(s.params)) for s in drawn)
    for j, family in enumerate(config.families or ()):
        spec = ctx.spec_for(family.scenario)
        sampler = _with_robots(spec, config.robot_models)
        bases = sample(sampler, family.n_bases, entry_seed(config.run_seed, FAMILY_TAG, j))
        robots = _twin_values(spec, config.robot_models) if isinstance(family, TwinFamily) else ()
        rows.extend(expand_family(family, j, bases, run_seed=config.run_seed, robot_models=robots))
    epoch = config.effective_episode_epoch_ms
    return [
        PlannedEpisode(
            index=k,
            episode_id=episode_id_for(config.run_seed, k, epoch),
            seed=seed,
            params=params,
        )
        for k, (seed, params) in enumerate(rows)
    ]
