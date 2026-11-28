"""``pick_and_place`` task program (task_type ``pick_and_place``).

approach (above the object) -> descend -> close gripper -> lift -> transport (random place
offset on the table, away from the other object) -> lower -> open gripper -> retreat.

Randomization (all from the episode ``rng`` / sampled params):

* ``waypoint_jitter_m`` is the std of Gaussian waypoint noise: ``grasp_jitter_fraction`` of it
  moves the grasp xy (the descent is vertical, so a large lateral error lands a finger on the
  object: collision / blocked descent), ``place_jitter_fraction`` moves the place xy and
  ``transit_z_jitter_fraction`` the hover height.
* the place offset length / direction are drawn from ranges in the controller config;
* the disturbance pulse (``disturbance_force_n``) hits the carried object during transport.
"""

from __future__ import annotations

import math

import numpy as np

from robosearch.sim.controllers.base import ControllerParams
from robosearch.sim.controllers.config import MotionConfig
from robosearch.sim.controllers.fsm import (
    GripperStep,
    MoveStep,
    ProgramContext,
    ProgramController,
    Pulse,
    Step,
)
from robosearch.sim.controllers.outcomes import Goal, PlaceGoal

__all__ = ["PickPlaceController", "disturbance_direction", "grasp_prefix"]


def _bounded_normal(rng: np.random.Generator, std: float, size: int) -> np.ndarray:
    """Gaussian noise truncated at +-2.5 std (bounded, deterministic draw count)."""
    z = rng.standard_normal(size)
    return np.clip(z, -2.5, 2.5) * std


def disturbance_direction(rng: np.random.Generator) -> tuple[float, float, float]:
    """Unit horizontal direction (world frame) of a disturbance pulse; one rng draw."""
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    return math.cos(az), math.sin(az), 0.0


def grasp_prefix(
    m: MotionConfig,
    p: ControllerParams,
    ctx: ProgramContext,
    gj_xy: np.ndarray,
    hover_dz: float,
) -> list[Step]:
    """approach -> descend -> grasp -> lift steps shared by both tasks (grasp xy = obj + gj)."""
    zg = float(ctx.obj_pos_m[2]) + m.grasp_z_offset_m
    gx = float(ctx.obj_pos_m[0] + gj_xy[0])
    gy = float(ctx.obj_pos_m[1] + gj_xy[1])
    return [
        MoveStep("approach", (gx, gy, zg + m.hover_height_m + hover_dz), p.approach_speed_mps),
        MoveStep("descend", (gx, gy, zg), 0.6 * p.approach_speed_mps, fine=True),
        GripperStep("grasp", p.grasp_strength, m.grasp_dwell_sec),
        MoveStep("lift", (gx, gy, zg + m.lift_height_m), p.lift_speed_mps),
    ]


class PickPlaceController(ProgramController):
    """Scripted differential-IK pick-and-place."""

    task_type = "pick_and_place"

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        m, p = self.config.motion, self.params
        rng = ctx.rng
        sigma = p.waypoint_jitter_m
        gj = _bounded_normal(rng, sigma * m.grasp_jitter_fraction, 2)
        hover_dz = float(_bounded_normal(rng, sigma * m.transit_z_jitter_fraction, 1)[0])
        tj = _bounded_normal(rng, sigma * m.place_jitter_fraction, 2)
        length = float(rng.uniform(m.place_offset_min_m, m.place_offset_max_m))
        spread = float(rng.uniform(-m.place_direction_spread_rad, m.place_direction_spread_rad))
        side = 1.0 if float(ctx.obj_pos_m[1]) >= 0.0 else -1.0  # away from the other object
        base = math.atan2(side * m.place_direction_y, m.place_direction_x)
        direction = np.array([math.cos(base + spread), math.sin(base + spread)])
        place_xy = ctx.obj_pos_m[:2] + length * direction

        dvec = disturbance_direction(rng)
        force = (
            p.disturbance_force_n * dvec[0],
            p.disturbance_force_n * dvec[1],
            p.disturbance_force_n * dvec[2],
        )
        pulse = (
            Pulse(p.disturbance_time_frac, p.disturbance_duration_sec, force)
            if m.pick_place_disturbance
            else None
        )

        zg = float(ctx.obj_pos_m[2]) + m.grasp_z_offset_m
        zl = zg + m.lift_height_m
        px = float(place_xy[0] + tj[0])
        py = float(place_xy[1] + tj[1])
        steps = grasp_prefix(m, p, ctx, gj, hover_dz)
        steps += [
            MoveStep("transport", (px, py, zl), p.approach_speed_mps, pulse),
            MoveStep("lower", (px, py, zg + m.place_drop_clearance_m), 0.5 * p.approach_speed_mps),
            GripperStep("release", 0.0, m.release_dwell_sec),
            MoveStep("retreat", (px, py, zg + m.retreat_height_m), p.approach_speed_mps),
        ]
        self._summary = {
            "grasp_offset_xy_m": [float(gj[0]), float(gj[1])],
            "place_xy_m": [float(place_xy[0]), float(place_xy[1])],
            "place_jitter_xy_m": [float(tj[0]), float(tj[1])],
            "disturbance_dir_xyz": list(dvec),
        }
        return steps, PlaceGoal((float(place_xy[0]), float(place_xy[1])))
