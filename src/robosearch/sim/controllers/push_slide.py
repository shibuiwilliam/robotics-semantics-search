"""``push_slide`` task program (ADR-0021 D-2; the only new Phase 6 controller).

close the gripper -> approach (above the pre-push point, behind the object opposite to the push
direction) -> descend (to the push height) -> push (along ``push_direction_rad`` so the object
centre travels ``push_distance_m``) -> retreat (back and up).

Geometry (world frame; ``d`` = unit push direction in the table plane):

* contact offset ``c`` = the object's support extent along ``d`` (from the compiled geom: type,
  size and geom orientation; the body starts at identity) + the finger face offset
  ``pushers.<robot>.face_half_width_m`` (``configs/sim/library/tasks.yaml``);
* pre-push point = object centre - ``d (c + standoff_m)`` (+ the grasp jitter, as the grasp xy of
  pick-and-place), push end = object centre + ``d (push_distance_m - c)`` (+ the same jitter);
* the tool keeps pointing down and is yawed (within +-90 deg) so the closed fingers' narrow
  horizontal axis (``pushers.<robot>.narrow_axis_yaw_rad``) is the push direction: the finger
  face leads and the palm overhangs the object least;
* push height (tool site) = ``max(table top + tip_below_tool_m + table_clearance_m, object top -
  palm_above_tool_m + palm_clearance_m)``: as low as the fingertips allow (a low push tips the
  object least), with the palm above the object top;
* push speed = ``push_speed_fraction`` x ``approach_speed_mps``.

Success (:class:`~robosearch.sim.controllers.outcomes.PushGoal`): object centre within
``place_tol_m`` of start + ``push_distance_m d``, tilt <= ``success_tilt_max_deg``, at rest, no
failure event. Topple (tilt > ``topple_tilt_deg``) is ``drop``; a palm / arm contact with the
object, table or floor is ``collision``; missing the target is ``timeout``. No grasp is tracked,
so ``slip`` never occurs.

Random draws (episode ``rng``, fixed count and order): push-point jitter (2), hover jitter (1).
``disturbance_force_n`` is not applied (as pick-and-place with ``pick_place_disturbance: false``).
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.sim.controllers.base import MjData, MjModel
from robosearch.sim.controllers.fsm import (
    GripperStep,
    MoveStep,
    ProgramContext,
    ProgramController,
    Step,
)
from robosearch.sim.controllers.outcomes import Goal, PushGoal
from robosearch.sim.controllers.pick_place import (
    _bounded_normal,  # pyright: ignore[reportPrivateUsage]
)

__all__ = ["PushSlideController", "support_extent_m"]

type Vec = NDArray[np.float64]

# mjtGeom values (mujoco is untyped; named once here)
_GEOM_SPHERE: Final[int] = 2
_GEOM_CAPSULE: Final[int] = 3
_GEOM_ELLIPSOID: Final[int] = 4
_GEOM_CYLINDER: Final[int] = 5
_GEOM_BOX: Final[int] = 6


def _quat_matrix(quat: Vec) -> Vec:
    """Rotation matrix ``(3, 3)`` of a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(v) for v in quat / np.linalg.norm(quat))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def support_extent_m(geom_type: int, size: Vec, quat: Vec, direction: Vec) -> float:
    """Support function of a primitive geom along the world ``direction`` (unit 3-vector).

    ``size`` is the MuJoCo geom size, ``quat`` its orientation in a body at identity. Raises
    ``ValueError`` for a geom type without a closed form here (plane, mesh, ...).
    """
    local = _quat_matrix(np.asarray(quat, dtype=np.float64)).T @ np.asarray(direction, float)
    s = np.asarray(size, dtype=np.float64)
    if geom_type == _GEOM_SPHERE:
        return float(s[0])
    if geom_type == _GEOM_BOX:
        return float(np.sum(np.abs(local) * s[:3]))
    if geom_type == _GEOM_ELLIPSOID:
        return float(np.sqrt(np.sum((local * s[:3]) ** 2)))
    if geom_type == _GEOM_CYLINDER:
        return float(s[0] * math.hypot(local[0], local[1]) + s[1] * abs(local[2]))
    if geom_type == _GEOM_CAPSULE:
        return float(s[0] + s[1] * abs(local[2]))
    raise ValueError(f"no support function for geom type {geom_type}")


def _half_turn(angle: float) -> float:
    """``angle`` modulo pi, in ``[-pi/2, pi/2)`` (the fingers are symmetric under a half turn)."""
    return (angle + 0.5 * math.pi) % math.pi - 0.5 * math.pi


class PushSlideController(ProgramController):
    """Scripted differential-IK push along the table (see the module docstring)."""

    task_type = "push_slide"

    def reset(self, model: MjModel, data: MjData, rng: np.random.Generator | None = None) -> None:
        scene = self.require_scene()
        if scene.push_direction_rad is None or scene.push_distance_m is None:
            raise ValueError("push_slide needs push_direction_rad and push_distance_m")
        theta = float(scene.push_direction_rad)
        self._theta = theta
        self._dir: Vec = np.array([math.cos(theta), math.sin(theta), 0.0])
        geom = int(model.geom(self.descriptor.objects[self.params.target_object].geom).id)
        geom_type = int(model.geom_type[geom])
        self._extent = support_extent_m(
            geom_type,
            np.asarray(model.geom_size[geom], dtype=np.float64),
            np.asarray(model.geom_quat[geom], dtype=np.float64),
            self._dir,
        )
        self._top = support_extent_m(
            geom_type,
            np.asarray(model.geom_size[geom], dtype=np.float64),
            np.asarray(model.geom_quat[geom], dtype=np.float64),
            np.array([0.0, 0.0, 1.0]),
        )
        self._check_tilt = geom_type != _GEOM_SPHERE
        pusher = scene.tasks.push_slide.pusher(self.descriptor.robot_model)
        self._yaw = _half_turn(theta - pusher.narrow_axis_yaw_rad)
        super().reset(model, data, rng)

    def tool_rotation(self, tool_down: Vec) -> Vec:
        """Tool down, yawed so the fingers' narrow axis is the push direction."""
        c, s = math.cos(self._yaw), math.sin(self._yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return rz @ tool_down

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        m, p = self.config.motion, self.params
        scene = self.require_scene()
        task = scene.tasks.push_slide
        assert scene.push_distance_m is not None
        rng = ctx.rng
        sigma = p.waypoint_jitter_m
        jitter = _bounded_normal(rng, sigma * m.grasp_jitter_fraction, 2)
        hover_dz = float(_bounded_normal(rng, sigma * m.transit_z_jitter_fraction, 1)[0])

        pusher = task.pusher(self.descriptor.robot_model)
        d = self._dir[:2]
        obj_xy = np.asarray(ctx.obj_pos_m[:2], dtype=np.float64)
        contact = self._extent + pusher.face_half_width_m
        start = obj_xy - d * (contact + task.standoff_m) + jitter
        end = obj_xy + d * (scene.push_distance_m - contact) + jitter
        back = end - d * task.retreat_back_m
        target = obj_xy + d * scene.push_distance_m
        table_z = float(self.descriptor.table_top_z_m)
        obj_top = float(ctx.obj_pos_m[2]) + self._top
        zp = max(
            table_z + pusher.tip_below_tool_m + task.table_clearance_m,
            obj_top - pusher.palm_above_tool_m + task.palm_clearance_m,
        )
        push_speed = task.push_speed_fraction * p.approach_speed_mps

        steps: list[Step] = [
            GripperStep("close", 1.0, task.close_dwell_sec),
            MoveStep(
                "approach",
                (float(start[0]), float(start[1]), zp + task.hover_height_m + hover_dz),
                p.approach_speed_mps,
            ),
            MoveStep("descend", (float(start[0]), float(start[1]), zp), 0.6 * p.approach_speed_mps),
            MoveStep("push", (float(end[0]), float(end[1]), zp), push_speed),
            MoveStep(
                "retreat",
                (float(back[0]), float(back[1]), zp + task.retreat_height_m),
                p.approach_speed_mps,
            ),
        ]
        self._summary = {
            "push_offset_xy_m": [float(jitter[0]), float(jitter[1])],
            "push_start_xy_m": [float(start[0]), float(start[1])],
            "push_end_xy_m": [float(end[0]), float(end[1])],
            "push_target_xy_m": [float(target[0]), float(target[1])],
            "push_contact_offset_m": float(contact),
            "push_tool_z_m": float(zp),
            "push_tool_yaw_rad": float(self._yaw),
        }
        goal = PushGoal(
            target_xy_m=(float(target[0]), float(target[1])),
            place_tol_m=task.place_tol_m,
            success_tilt_max_deg=task.success_tilt_max_deg,
            topple_tilt_deg=task.topple_tilt_deg,
            check_tilt=self._check_tilt,
        )
        return steps, goal
