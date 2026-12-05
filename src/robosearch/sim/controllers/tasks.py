"""Scenario task parameters and scene facts of the Phase 6 programs (ADR-0021 D-2, D-3).

Two things live here:

* :class:`TaskLibrary`, the validated ``configs/sim/library/tasks.yaml``: motion parameters and
  goal thresholds of the scene-place programs (``bin_place``, ``shelf_place``, ``stack``) and of
  ``push_slide``. The file sits outside every directory the Pass 1 config identity hashes
  (ADR-0021 F1) and enters ``scenario_config_sha256`` with the rest of the library (D-4); the
  thresholds of the legacy goals stay in ``configs/sim/controllers/<robot>.yaml``.
* :class:`SceneTask`, the scene facts one scenario episode hands its controller: the place target
  and its height, the environment part bodies (classified ``OTHER_OBJECT`` by the shared collision
  classifier), the bin geometry, the stack base bodies and the push command. Built from the
  ``ScenarioLayout`` by :meth:`SceneTask.from_layout`; a legacy episode has none.

Units SI; frames world.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from robosearch.sim._mjcf.scenario_parts import ScenarioLayout
from robosearch.sim.robot_descriptor import repo_root

__all__ = [
    "TASKS_LIBRARY_PATH",
    "BinTask",
    "PushSlideTask",
    "PusherGeometry",
    "SceneTask",
    "ShelfTask",
    "StackTask",
    "TaskLibrary",
    "load_task_library",
]

TASKS_LIBRARY_PATH: Final[Path] = repo_root() / "configs" / "sim" / "library" / "tasks.yaml"

_Pos = Field(gt=0.0)
_NonNeg = Field(ge=0.0)
_Deg = Field(gt=0.0, lt=90.0)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _ScenePlace(_Frozen):
    """Shared motion parameters of a scene-place program."""

    release_clearance_m: FiniteFloat = _NonNeg  # extra lowering clearance above the support
    transit_hover_m: FiniteFloat = _Pos  # transit tool height above the lowered place pose


class BinTask(_ScenePlace):
    """``bin_place``: success = object centre inside the inner footprint shrunk by the margin,
    below the wall top, at rest, released."""

    footprint_margin_m: FiniteFloat = _NonNeg


class ShelfTask(_ScenePlace):
    """``shelf_place``: success = on the board within ``place_tol_m`` of the place point at the
    board top + rest height (``rest_height_tol_m``), at rest, released."""

    place_tol_m: FiniteFloat = _Pos
    rest_height_tol_m: FiniteFloat = _Pos


class StackTask(_ScenePlace):
    """``stack``: success = on the top base (centre within ``centre_tol_m``, height within
    ``rest_height_tol_m``) and every base displaced < ``base_displacement_max_m`` and tilted <
    ``base_tilt_max_deg``; a base beyond either limit is a collapse (``drop``)."""

    centre_tol_m: FiniteFloat = _Pos
    rest_height_tol_m: FiniteFloat = _Pos
    base_displacement_max_m: FiniteFloat = _Pos
    base_tilt_max_deg: FiniteFloat = _Deg


class PusherGeometry(_Frozen):
    """One robot's closed fingers seen from the tool site (measured on the compiled scene with
    the gripper closed and the tool pointing down; ``tool_down_rotation``)."""

    narrow_axis_yaw_rad: FiniteFloat  # world yaw of the fingers' narrow horizontal axis
    face_half_width_m: FiniteFloat = _Pos  # tool site to the finger face along the narrow axis
    tip_below_tool_m: FiniteFloat = _NonNeg  # lowest finger point below the tool site
    palm_above_tool_m: FiniteFloat = _Pos  # lowest palm (hand) point above the tool site


class PushSlideTask(_Frozen):
    """``push_slide`` program geometry and goal thresholds."""

    close_dwell_sec: FiniteFloat = _Pos  # gripper closing dwell before the approach
    hover_height_m: FiniteFloat = _Pos  # approach height above the push pose
    table_clearance_m: FiniteFloat = _NonNeg  # lowest finger point above the table top
    palm_clearance_m: FiniteFloat = _NonNeg  # palm above the object top
    standoff_m: FiniteFloat = _Pos  # free gap between pusher face and object before the push
    pushers: dict[str, PusherGeometry]
    push_speed_fraction: FiniteFloat = Field(gt=0.0, le=1.0)  # of approach_speed_mps
    retreat_back_m: FiniteFloat = _NonNeg
    retreat_height_m: FiniteFloat = _Pos
    place_tol_m: FiniteFloat = _Pos
    success_tilt_max_deg: FiniteFloat = _Deg
    topple_tilt_deg: FiniteFloat = _Deg

    def pusher(self, robot_model: str) -> PusherGeometry:
        try:
            return self.pushers[robot_model]
        except KeyError:
            raise KeyError(f"tasks.yaml push_slide.pushers lacks {robot_model!r}") from None


class TaskLibrary(_Frozen):
    """``configs/sim/library/tasks.yaml``."""

    version: Literal[1]
    description: str = ""
    bin_place: BinTask
    shelf_place: ShelfTask
    stack: StackTask
    push_slide: PushSlideTask


@cache
def _load(path: str) -> TaskLibrary:
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TaskLibrary.model_validate(raw)


def load_task_library(path: Path | None = None) -> TaskLibrary:
    """Validated ``tasks.yaml`` (default :data:`TASKS_LIBRARY_PATH`; memoized per path)."""
    return _load(str(TASKS_LIBRARY_PATH if path is None else path))


# --------------------------------------------------------------------------- scene facts
@dataclass(frozen=True)
class SceneTask:
    """Scene facts of one scenario episode for its controller (see the module docstring).

    ``place_xy_m`` / ``place_height_m``: the layout's place point and support-surface z (bin
    floor top, shelf board top, top stack base top); ``None`` where the program draws its own
    point or there is none. ``part_bodies``: every environment part (``OTHER_OBJECT``).
    """

    tasks: TaskLibrary
    place_target: str = "table"
    place_xy_m: tuple[float, float] | None = None
    place_height_m: float | None = None
    part_bodies: tuple[str, ...] = ()
    bin_inner_half_m: tuple[float, float] | None = None
    bin_wall_top_z_m: float | None = None
    stack_base_bodies: tuple[str, ...] = ()
    push_direction_rad: float | None = None
    push_distance_m: float | None = None

    @classmethod
    def from_layout(
        cls,
        layout: ScenarioLayout,
        tasks: TaskLibrary,
        *,
        push_direction_rad: float | None = None,
        push_distance_m: float | None = None,
    ) -> SceneTask:
        """Scene facts of ``layout`` (the push command comes from the resolved scenario)."""
        inner: tuple[float, float] | None = None
        wall_top: float | None = None
        for part in layout.parts:
            if part.kind == "bin":
                ihx, ihy, wall_h, _wall_t, floor_t = part.size_m
                inner = (float(ihx), float(ihy))
                wall_top = float(part.pos_m[2]) + float(floor_t) + float(wall_h)
        if (push_direction_rad is None) != (push_distance_m is None):
            raise ValueError("push_direction_rad and push_distance_m come together")
        if push_direction_rad is not None and not math.isfinite(push_direction_rad):
            raise ValueError("push_direction_rad must be finite")
        if push_distance_m is not None and not (
            math.isfinite(push_distance_m) and push_distance_m > 0
        ):
            raise ValueError("push_distance_m must be finite and > 0")
        place_xy = layout.place_xy_m
        return cls(
            tasks=tasks,
            place_target=layout.place_target,
            place_xy_m=None if place_xy is None else (float(place_xy[0]), float(place_xy[1])),
            place_height_m=None if layout.place_height_m is None else float(layout.place_height_m),
            part_bodies=layout.part_bodies,
            bin_inner_half_m=inner,
            bin_wall_top_z_m=wall_top,
            stack_base_bodies=tuple(p.name for p in layout.parts if p.kind == "stack_base"),
            push_direction_rad=push_direction_rad,
            push_distance_m=push_distance_m,
        )

    def require_place(self) -> tuple[tuple[float, float], float]:
        """``(place_xy_m, place_height_m)`` of a scene-place task (``ValueError`` if absent)."""
        if self.place_xy_m is None or self.place_height_m is None:
            raise ValueError(f"place_target {self.place_target!r} has no scene place point")
        return self.place_xy_m, self.place_height_m
